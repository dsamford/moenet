// The native segment worker. It speaks the same pipe protocol as
// runtime/wan/segment.cpp and accepts the same arguments, but computes with a
// backend library instead of llama.cpp.
#include "flash.hpp"
#include "library.hpp"
#include "expert-pool.hpp"
#include "expert-stats.hpp"
#include "border-worker.hpp"
#include "../../wan/segment-context.hpp"
#include "../../wan/handoff.hpp"
#include <algorithm>
#include <cerrno>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#else
#include <atomic>
#include <csignal>
#include <pthread.h>
#include <time.h>
#include <unistd.h>
#endif

namespace {
using namespace moenet_native;
std::atomic<bool> ending{false}; // this worker gives up reading after an error, which is no stop
void require(bool ok,const char *why) {if(!ok) throw std::runtime_error(why);}
std::string env(const char *name) {const char *v=std::getenv(name); return v?v:"";}

// A process that dies in the middle of a batch leaves the driver to reset the card's engines. So a stop only
// takes effect between two batches, or between two tensors while loading.
//   SIGTERM: the batch in progress ends, then the worker does what it does at the end of its input.
//   SIGINT and SIGHUP reach every process of a terminal. The launcher answers them and then closes our input,
//   so a worker behind a pipe ignores them.
#ifdef _WIN32
constexpr bool stopping=false; // the launcher's workers have no console of their own to interrupt
long long stopped_for() {return -1;}
void finish_batches() {}
#else
std::atomic<bool> stopping{false}; // read by the thread that reads ahead, too
std::atomic<long long> stop_time{0}; // of the first request, in ms
static_assert(std::atomic<bool>::is_always_lock_free && std::atomic<long long>::is_always_lock_free); // for the signal handler
long long clock_ms() {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec*1000ll+t.tv_nsec/1000000;
}
long long stopped_for() {
    const long long at=stop_time.load();
    return at?clock_ms()-at:-1;
}
int no_input=-1;
pthread_t reading;
void stop(int) {
    const int error=errno;
    // A read-ahead thread inside a partial hand-off notice needs the same
    // deadline on decode failure. Keep the original failure exit status.
    if(!stop_time.load()) stop_time.store(clock_ms());
    if(!ending) stopping=true;
    dup2(no_input,0); // also ends a read that starts after this
    if(!pthread_equal(pthread_self(),reading)) pthread_kill(reading,SIGTERM); // interrupts a read in progress
    errno=error;
}
void finish_batches() {
    int ends[2];
    require(!pipe(ends),"cannot prepare a clean stop");
    close(ends[1]);
    no_input=ends[0];
    reading=pthread_self();
    struct sigaction action{};
    action.sa_handler=stop;
    action.sa_flags=SA_RESTART; // drivers and libraries wait undisturbed
    sigemptyset(&action.sa_mask);
    sigaction(SIGTERM,&action,nullptr);
    if(!isatty(0)) for(const int s: {SIGINT,SIGHUP}) std::signal(s,SIG_IGN);
}
#endif

int natural(std::string_view s,const char *why) {
    int v=0;
    const auto r=std::from_chars(s.data(),s.data()+s.size(),v);
    require(!s.empty() && r.ec==std::errc{} && r.ptr==s.data()+s.size() && v>=0,why);
    return v;
}

// MNB_DEVICE lists native device numbers by Vulkan number: "1,0" runs Vulkan0
// on native device 1. The two orders can differ, so it is required with
// several cards.
int native_device(int vulkan,int count) {
    const std::string list=env("MNB_DEVICE");
    if(list.empty()) {
        require(count==1 && vulkan==0,"several cards: set MNB_DEVICE to the native device number of each Vulkan device, in order");
        return 0;
    }
    size_t at=0;
    for(int i=0;;i++) {
        const size_t end=list.find(',',at);
        const int v=natural(std::string_view(list).substr(at,end==std::string::npos?end:end-at),"invalid MNB_DEVICE");
        if(i==vulkan) {require(v<count,"MNB_DEVICE names a missing device"); return v;}
        require(end!=std::string::npos,"MNB_DEVICE has no entry for this Vulkan device");
        at=end+1;
    }
}

int run_vulkan(char **argv) {
#ifndef _WIN32
    const std::string path=mnb::program_dir()+"moenet-segment-vulkan";
    std::fflush(nullptr);
    execv(path.c_str(),argv);
#else
    (void)argv; // a replaced process would leave the parent's pipes on Windows
#endif
    throw std::runtime_error("no native backend supports this card, and the Vulkan worker could not be started");
}

void send_all(const void *data,size_t bytes) {require(std::fwrite(data,1,bytes,stdout)==bytes,"closed coordinator");}
constexpr uint32_t stream_mark=0x31535845u; // EXS1
bool finite(const float *v,size_t n) {
    for(size_t i=0;i<n;i++) if(!std::isfinite(v[i])) return false;
    return true;
}

std::string json_quoted(const std::string &s) {
    std::string q="\"";
    for(const char c: s) if(c=='"' || c=='\\') {q+='\\'; q+=c;} else q+=uint8_t(c)<32 || uint8_t(c)>126?'?':c;
    return q+"\"";
}
// One JSON object with every usable device of the libraries next to this program. For the
// launcher, which matches native and Vulkan devices by their PCI address.
int list_devices() {
    std::string out="{\"kind\":\"moenet-native-info-v1\",\"backends\":[",comma;
    for(const char *name: {MNB_GPU_BACKENDS}) {
        const mnb::Library lib(name);
        std::string error=lib.why,devices;
        if(lib) try {
            for(int i=0;i<lib.device_count();i++) {
                const auto d=mnb::query(lib,i);
                char at[32]={};
                const bool known=lib.device_location && !lib.device_location(i,at,sizeof(at));
                const bool nano_split=known && at[0] && std::string_view(name)=="hip" &&
                    lib.bind_experts_v1 && lib.expert_memory_v1 && (d.flags & MNB_HAS_NANO_EXPERT_SPLIT_V1);
                std::string paths;
                for(const char c: std::string(d.paths)) paths+=c==','?std::string("\",\""):std::string(1,c);
                std::string absent;
                for(const auto &m: mnb::missing(lib,i,d.paths)) absent+=(absent.empty()?"":",")+std::string("{\"path\":")+json_quoted(m.path)+",\"reason\":"+json_quoted(m.why)+"}";
                devices+=(i?",":"")+std::string("{\"index\":")+std::to_string(i)+",\"name\":"+json_quoted(d.name)+",\"arch\":"+json_quoted(d.arch)+
                    ",\"driver\":"+json_quoted(d.driver)+",\"paths\":[\""+paths+"\"]"+(absent.empty()?"":",\"missingPaths\":["+absent+"]")+",\"deviceId\":"+(known?json_quoted(at):"null")+
                    (nano_split?",\"nanoExpertSplit\":true":"")+
                    (known && at[0] && mnb::pool_capable(lib)?",\"expertPoolV1\":true,\"expertAdmissionV2\":true":"")+
                    (known && at[0] && mnb::pool_capable(lib) && lib.has_border()?",\"borderV1\":true":"")+
                    ",\"freeBytes\":"+std::to_string(d.memory_free)+",\"totalBytes\":"+std::to_string(d.memory_total)+"}";
            }
        } catch(const std::exception &e) {error=e.what(); devices.clear();}
        out+=comma+"{\"backend\":\""+name+"\",\"error\":"+(error.empty()?"null":json_quoted(error))+",\"devices\":["+devices+"]}";
        comma=",";
    }
    std::puts((out+"]}").c_str());
    return std::fflush(stdout)?1:0;
}

// The model's last step, for a worker that returns the normalised row instead of the
// residual streams: rms(X hc_head_read, output_norm). It is short enough for the host.
struct Final {
    std::vector<double> read,norm;
    double eps;
    Final(const mnb::Gguf &g,const mnb_segment_desc &d):eps(d.rms_eps) {
        const auto load=[&](const char *name,uint64_t n) {
            const auto t=g.tensors.find(name);
            require(t!=g.tensors.end() && t->second.k==n && t->second.n==1 && t->second.m==1 &&
                    (t->second.type==MNB_F32 || t->second.type==MNB_F16 || t->second.type==MNB_BF16),"unexpected output stage");
            std::vector<double> v(n);
            for(uint64_t i=0;i<n;i++) {
                float f; uint16_t h;
                if(t->second.type==MNB_F32) std::memcpy(&f,t->second.data+4*i,4);
                else {std::memcpy(&h,t->second.data+2*i,2); f=t->second.type==MNB_F16?mnb::half_to_float(h):mnb::bf16_to_float(h);}
                v[i]=f;
            }
            return v;
        };
        read=load("hc_head_read.weight",d.streams);
        norm=load("output_norm.weight",d.width);
    }
    // In place: rows * width * streams values become rows * width. Writes never pass reads.
    void apply(float *x,size_t rows) const {
        const size_t E=norm.size(),S=read.size();
        std::vector<double> y(E);
        for(size_t t=0;t<rows;t++) {
            const float *from=x+t*E*S;
            double sum=0;
            for(size_t e=0;e<E;e++) {
                y[e]=0;
                for(size_t s=0;s<S;s++) y[e]+=double(from[e*S+s])*read[s];
                sum+=y[e]*y[e];
            }
            const double scale=1/std::sqrt(sum/double(E)+eps);
            for(size_t e=0;e<E;e++) x[t*E+e]=float(y[e]*scale*norm[e]);
        }
    }
};

// Local-only copy of what the experts of a batch did. No backend-owned memory may escape a completed decode.
struct Profile {
    struct Route {int block,k; std::vector<int32_t> ids; double ms,main_ms,overlap_ms;};
    int rows;
    std::vector<Route> routes;
    static int record(void *context,int32_t block,uint32_t n,uint32_t k,const int32_t *ids,float ms,float main_ms,float overlap_ms) noexcept {
        auto &p=*static_cast<Profile *>(context);
        if(n!=uint32_t(p.rows)) return -1;
        try {p.routes.push_back({block,int(k),{ids,ids+size_t(n)*k},ms,main_ms,overlap_ms});}
        catch(...) {return -1;}
        return 0;
    }
};

// One frame of the parent, or of the worker before through shared memory.
struct Frame {
    uint32_t h[4];
    bool mark;
    int pos=0,rows=0;
    float *in=nullptr;
    size_t slot=0;
    long long at[2]={};
};

// Reads frames in order. For a card that computes several prompt frames as one batch a thread
// reads ahead, up to `slots` frames, so frames that arrive meanwhile are ready together.
class Input {
public:
    Input(Handoff &h,int block,int context,int rows,size_t values,bool with_marks,size_t frames,bool times):
        handoff(h),first(block),capacity(context),tile(rows),width(values),marks(with_marks),trace(times),
        slots(frames),data(frames*size_t(rows)*values) {
        if(slots>1) thread=std::thread([this] {ahead();});
    }
    Input(const Input &)=delete;
    Input &operator=(const Input &)=delete;
    ~Input() {
        if(!thread.joinable()) return;
        std::unique_lock<std::mutex> hold(lock);
        quit=true;
        change.notify_all();
        // After an error the parent may keep the pipe open. Only this thread is waiting for it.
#ifdef _WIN32
        while(!change.wait_for(hold,std::chrono::milliseconds(20),[&] {return over;})) CancelSynchronousIo(thread.native_handle());
        hold.unlock();
        thread.join();
#else
        const bool blocked=!over;
        hold.unlock();
        if(blocked) {ending=true; stop(SIGTERM);}
        thread.join();
        reading=pthread_self();
#endif
    }
    // The next frame, and with it all waiting frames that continue it, up to `most` rows. Only
    // full tiles of a prompt are joined. Nothing waits for more. Empty at the end of the input.
    std::vector<Frame> next(int most) {
        std::vector<Frame> run;
        if(slots==1) {
            Frame f;
            if(!stopping && read(f,0)) run.push_back(f);
            return run;
        }
        std::unique_lock<std::mutex> hold(lock);
        change.wait(hold,[&] {return !queue.empty() || over;});
        if(queue.empty() && error) std::rethrow_exception(error); // an error counts, stop or not
        if(queue.empty() || stopping) return run;
        do {
            run.push_back(queue.front());
            queue.pop_front();
        } while(!queue.empty() && int(run.size()+1)*tile<=most && continues(run.back(),queue.front()));
        return run;
    }
    // The values of these frames are no longer needed.
    void release(const std::vector<Frame> &run) {
        if(slots==1 || run[0].mark) return;
        const std::lock_guard<std::mutex> hold(lock);
        used-=run.size();
        change.notify_all();
    }

private:
    bool continues(const Frame &a,const Frame &b) const {
        return !a.mark && !b.mark && a.rows==tile && b.rows==tile && b.pos==a.pos+tile && b.h[1]>a.h[1] && b.slot==a.slot+1;
    }
    void stamp(Frame &f,int i) const {
        if(trace) f.at[i]=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    // False at the end of the input, or if a stop cut the frame short.
    bool read(Frame &f,size_t slot) {
        for(;;) {
            size_t n=sizeof(f.h);
            if(stopping || ending) return false;
            if(handoff.receives()) {
                if(!handoff.header(f.h,[] {return bool(stopping || ending);})) return false;
            } else {
                n=std::fread(f.h,1,sizeof(f.h),stdin);
                if(stopping || ending || (!n && std::feof(stdin) && !std::ferror(stdin))) return false;
            }
            f.mark=n==sizeof(f.h) && f.h[0]==stream_mark && (marks || handoff.receives());
            if(f.mark) return true;
            if(n==sizeof(f.h) && !begun && handoff.start(f.h)) continue;
            stamp(f,0);
            require(n==sizeof(f.h) && f.h[2]==uint32_t(first) && decode_window(f.h[0],f.h[3],capacity,f.pos,f.rows),
                    "invalid segment header, sequence, position or batch size");
            require(f.rows<=tile,"strict GPU tile exceeded");
            begun=true;
            f.slot=slot;
            f.in=data.data()+slot*size_t(tile)*width;
            const size_t count=size_t(f.rows)*width;
            if(handoff.receives()) handoff.take(f.in,count); // checks every value while it copies
            else {
                if(std::fread(f.in,sizeof(float),count,stdin)!=count) {
                    // SIGTERM can close the input between the header and the last row.
                    // No work has started for this batch. Drain earlier work as on EOF.
                    require(stopping || ending,"truncated segment payload");
                    return false;
                }
                require(finite(f.in,count),"nonfinite segment input");
            }
            stamp(f,1);
            return true;
        }
    }
    void ahead() {
#ifndef _WIN32
        reading=pthread_self();
#endif
        size_t slot=0;
        try {
            for(;;) {
                {
                    std::unique_lock<std::mutex> hold(lock);
                    change.wait(hold,[&] {return used<slots || quit;});
                    if(quit) break;
                }
                Frame f;
                if(!read(f,slot)) break;
                const std::lock_guard<std::mutex> hold(lock);
                queue.push_back(f);
                if(!f.mark) {used++; slot=(slot+1)%slots;}
                change.notify_all();
            }
        } catch(...) {error=std::current_exception();}
        const std::lock_guard<std::mutex> hold(lock);
        over=true;
        change.notify_all();
    }
    Handoff &handoff;
    const int first,capacity,tile;
    const size_t width;
    const bool marks,trace;
    const size_t slots;
    std::vector<float> data;
    bool begun=false;
    // Shared with the reading thread, under the lock.
    std::mutex lock;
    std::condition_variable change;
    std::deque<Frame> queue;
    size_t used=0;
    bool over=false,quit=false;
    std::exception_ptr error;
    std::thread thread; // last: starts when everything else is ready
};

// One line per placed block. OWN: device times of the owner. HOST: from the first look at the
// numbers to the start of the helpers, then the owner's wait for them. HELPER: its device times.
void print_exchange(const mnb::Session &s,mnb::Helpers &h,uint32_t sequence,std::vector<mnb_place_times> &own) {
    s.ok(s.lib.place_times_v1(s.seg,own.data(),uint32_t(own.size())));
    for(const auto &b: h.batches) for(const auto &o: own) if(o.block==b.block)
        std::fprintf(stderr,"MOENET_EXPERT_EXCHANGE %u BLOCK %d ROWS %u JOBS %u OWN SEND %.4f EXPERTS %.4f WAIT %.4f HOST %.4f %.4f HELPER %.4f %.4f %.4f\n",
            sequence,b.block,b.rows,b.jobs,o.send_ms,o.experts_ms,o.wait_ms,b.send_ms,b.waited_ms,b.helper.in_ms,b.helper.work_ms,b.helper.out_ms);
    h.batches.clear();
}

void serve(const mnb::Session &s,const mnb_segment_desc &d,int first,int next,int layer_count,bool cpu,const Final *tail,
           mnb::ExpertStats *stats,mnb::Helpers *helpers,mnb::border::First *border_next=nullptr,mnb::border::Second *border_here=nullptr,int tile=0) {
    // The parent sends frames of up to `tile` rows. A larger d.max_rows lets prompt frames be joined.
    const int rows_limit=tile?tile:int(d.max_rows),most=int(d.max_rows),drafts=int(d.max_rollback),capacity=int(d.capacity);
    // Exchanges with helpers and border messages carry one frame, and the messages arrive between
    // the frames, where a thread that reads ahead would take them for frames.
    require(most==rows_limit || (!helpers && !border_next && !border_here),"joined frames with experts elsewhere");
    // The backend times every placed block. A received border registers one
    // too, even when only the other blocks have helpers on this machine.
    std::vector<mnb_place_times> exchange;
    if(helpers) {
        const auto &blocks=helpers->blocks;
        const bool extra=border_here && std::none_of(blocks.begin(),blocks.end(),
            [&](const auto &b){return border_here->owns(b.first);});
        exchange.resize(blocks.size()+extra);
    }
    const int prefix=warm_prefix(capacity);
    const auto prompt=env("MNB_EXPERT_PROMPT_TOKENS");
    const int prefill=stats && !prompt.empty()?natural(prompt,"invalid expert prompt length"):0;
    require(prefill<=capacity,"expert prompt length exceeds capacity");
    // With marks, everything outside a marked stream is warm-up. Older launchers send none.
    const bool marks=stats && env("MNB_EXPERT_FRAMES")=="1";
    mnb::ExpertPhases phases(prefix!=0,prefill,marks);
    int prompt_length=prefill;
    const size_t width=size_t(d.width)*d.streams;
    std::vector<float> out(most*width);
    const uint64_t bytes=s.memory().state;
    Handoff handoff;
    handoff.stops_when(stopped_for);
    const bool ahead=send_ahead(); // the backend's rollback window spans batches by itself
    const uint32_t flags=uint32_t(cpu)|(ahead?cross_batch:0)|(tail?normalized_reply:0)|(rows_limit!=8?uint32_t(rows_limit)<<8:0)|(drafts!=3?uint32_t(drafts)<<16:0)|
        (border_next?mnb::border::sends_border:0)|(border_here?mnb::border::expects_border:0)|
        handoff.offer(first,next,rows_limit*width*sizeof(float));
    // Flash uses RDG4 so the supervisor can reject a stale or mismatched worker before the first frame.
    const uint32_t magic=(d.parts & MNB_PART_LOGIT_ROUTER_V1)?0x34474452u:0x33474452u;
    const uint32_t ready[]={magic,uint32_t(layer_count),d.capacity,flags,uint32_t(bytes),uint32_t(bytes>>32)};
    send_all(ready,sizeof(ready));
    require(!std::fflush(stdout),"ready failed");

    const bool timing=!env("MOENET_GPU_TIMING").empty();
    // For measurements only: when each step of a batch ended, in ns of the monotonic
    // clock, which the parent reads as well.
    const bool trace=env("MOENET_HOP_TRACE")=="1";
    const auto now=[&] {
        return trace || timing?static_cast<long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count()):0;
    };
    // A stop of the whole site can end the next worker first. Nobody waits for the batch then.
    // Any other error ends this worker as an error, stop or not.
    const auto passed=[](auto send) {
        try {send();}
        catch(const PeerEnded &) {
            if(!stopping) throw;
            return false;
        }
        return true;
    };
    uint32_t last=0;
    int end=0,previous=0;
    long long finished=0; // the batch before
    // Room for the batch being computed and the next one.
    Input input(handoff,first,capacity,rows_limit,width,marks,most>rows_limit?2*size_t(most/rows_limit):1,trace || timing);
    for(bool open=true;open;) {
        const auto run=input.next(most);
        if(run.empty()) break;
        const auto &head=run[0];
        if(head.mark) {
            // [EXS1, 1 = start, prompt tokens or 0] or [EXS1, 2 = end, final position or 0], then 0. No reply.
            const uint32_t *h=head.h;
            require((h[1]==1 || h[1]==2) && h[2]<=uint32_t(capacity) && !h[3],"invalid expert stream mark");
            // Only the first worker of a row reads marks from its parent. The others get them
            // here, between the same two batches. A worker that counts nothing passes them on.
            if(handoff.sends() && !passed([&] {handoff.note(h);})) break;
            if(!marks) continue;
            if(h[1]==1) {prompt_length=int(h[2]); phases.start(prompt_length);}
            else phases.end();
            if(stats) {
                try {
                    if(h[1]==1) stats->stream_start(prompt_length);
                    else stats->stream_end(int(h[2]));
                } catch(const std::exception &) {
                    // A failed diagnostic enqueue must not stop inference.
                    stats->abandon();
                    stats=nullptr;
                }
            }
            continue;
        }
        const int pos=head.pos,rows=int(run.size()-1)*rows_limit+run.back().rows;
        const double frames=double(run.size());
        require(head.h[1]>last,"invalid segment header, sequence, position or batch size");
        const bool seed=warm_seed(prefix,last,head.h[1],end,previous,pos,head.rows,rows_limit);
        const int back=end-pos;
        require(pos==0 || seed || (previous>0 && back>=0 && back<=drafts && (ahead || back<previous)),
                "segment position skips or exceeds retained history");
        const size_t count=size_t(rows)*width;
        // The neighbours of a border layer are other machines.
        require(!(border_here && handoff.receives()) && !(border_next && handoff.sends()),"border layer beside a hand-off");
        if(border_here) border_here->expect(head.h[1],uint32_t(pos),uint32_t(rows));
        const auto start=std::chrono::steady_clock::now();
        const long long started=now();
        if(pos==0) s.ok(s.lib.segment_reset(s.seg));
        else if(seed) s.ok(s.lib.segment_seek(s.seg,uint32_t(pos)));
        else if(back) s.ok(s.lib.segment_rollback(s.seg,uint32_t(pos)));
        const auto decode_start=stats?std::chrono::steady_clock::now():start;
        const long long called=now();
        try {s.decode(uint32_t(pos),uint32_t(rows),head.in,out.data());}
        catch(const std::exception &) {
            // SIGTERM can also close the input inside the message. The batch has no reply then.
            if(stopping && border_here && border_here->ended()) break;
            if(border_here && !border_here->error().empty()) throw std::runtime_error(border_here->error());
            throw;
        }
        if(border_here) border_here->done();
        const long long decoded=now();
        const double decode_ms=stats?std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-decode_start).count():0;
        // A hand-off checks every value while it copies.
        require(handoff.sends() || finite(out.data(),count),"invalid segment output");
        size_t row_values=width;
        if(tail) {
            tail->apply(out.data(),size_t(rows));
            row_values=d.width;
            require(finite(out.data(),size_t(rows)*row_values),"invalid segment output");
        }
        const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        // One line per run of the card, before those of its frames: ID (the first frame's sequence number), frames, rows,
        // ms as in the frames' lines, ms of the backend's decode call, ms from when the first frame could have started
        // until it did, and ms since that frame arrived. The worker takes only frames that are here, so the wait is about 0.
        if(timing && most>rows_limit) std::fprintf(stderr,"MOENET_GPU_BATCH %u %zu %d %.3f %.3f %.3f %.3f\n",
            head.h[1],run.size(),rows,ms,double(decoded-called)*1e-6,double(std::max(0ll,started-std::max(head.at[1],finished)))*1e-6,double(std::max(0ll,started-head.at[1]))*1e-6);
        // One reply per frame, in order, as if each had been computed alone.
        for(size_t i=0;i<run.size() && open;i++) {
            const auto &f=run[i];
            const float *result=out.data()+i*size_t(rows_limit)*row_values;
            const size_t produced=size_t(f.rows)*row_values;
            if(timing) std::fprintf(stderr,"MOENET_GPU_SEGMENT %u %d %d %.3f\n",f.h[1],f.pos,f.rows,ms/frames);
            if(handoff.receives() && handoff.echoes()) {send_all(f.h,sizeof(f.h)); send_all(f.in,size_t(f.rows)*width*sizeof(float));}
            if(handoff.sends() && !passed([&] {handoff.give(f.h,result,produced);})) {open=false; break;}
            const long long given=now();
            send_all(f.h,sizeof(f.h));
            if(!handoff.sends() || handoff.echoes()) send_all(result,produced*sizeof(float));
            require(!std::fflush(stdout),"reply failed");
            if(border_next) { // a batch of one frame
                // The frame is on its way already. The next machine starts the block's mixer with it.
                const auto message=border_next->message(f.h[1],uint32_t(f.pos),uint32_t(f.rows));
                send_all(message.data(),message.size());
                require(!std::fflush(stdout),"reply failed");
            }
            if(timing && (border_next || border_here)) std::fprintf(stderr,"MOENET_GPU_BORDER %u ROUTE %.3f EXPERTS %.3f WAIT %.3f\n",f.h[1],
                border_next?border_next->route_ms:0,border_next?border_next->experts_ms:0,border_here?border_here->wait_ms:0);
            if(trace) std::fprintf(stderr,"MOENET_GPU_HOP %u %d %lld %lld %lld %lld %lld %lld\n",f.h[1],f.rows,f.at[0],f.at[1],started,decoded,given,now());
        }
        input.release(run);
        finished=now();
        if(!open) break;
        if(helpers) print_exchange(s,*helpers,head.h[1],exchange);
        if(stats) {
            // The replies are out already. Counting may stop here, the session may not.
            try {
                Profile p{rows,{}};
                require(!s.lib.expert_read_v2(s.seg,Profile::record,&p),"no expert windows");
                const auto share=[&](double t) {return t>0?t/frames:t;};
                for(size_t i=0;i<run.size();i++) {
                    const auto &f=run[i];
                    // Only classify a batch when the prompt boundary is known.
                    const char *phase=phases.next(!last && !i,f.pos,f.rows);
                    for(const auto &r: p.routes)
                        stats->record(r.block,f.rows,r.k,r.ids.data()+i*size_t(rows_limit)*size_t(r.k),share(r.ms),phase,share(r.main_ms),share(r.overlap_ms));
                    stats->batch(f.rows,share(decode_ms),!i && pos>0 && !seed?back:0,phase,f.pos,prompt_length);
                }
            } catch(const std::exception &) {
                stats->abandon();
                stats=nullptr;
            }
        }
        end=pos+rows;
        previous=run.back().rows;
        last=run.back().h[1];
    }
    handoff.finish();
    if(stats) stats->flush();
}

constexpr uint32_t frame_rows=16; // of the prompt frames that can be joined
// How many rows of waiting prompt frames this worker computes as one batch. The launcher asks with
// MOENET_GPU_JOIN_ROWS, the most it wants. The backend and the memory left on the card may allow less.
uint32_t joined_rows(const mnb::Session &s,const mnb_segment_desc &d,const std::vector<const mnb::Gguf *> &views,uint64_t free) {
    const auto wish=env("MOENET_GPU_JOIN_ROWS");
    if(wish.empty()) return d.max_rows;
    const int want=natural(wish,"invalid MOENET_GPU_JOIN_ROWS");
    require(want>=int(frame_rows) && want<=MNB_MAX_PROMPT_ROWS && !(want&(want-1)),"invalid MOENET_GPU_JOIN_ROWS");
    if(d.max_rows!=frame_rows) return d.max_rows;
    // Before anything is loaded, so with margins: 1 GiB for the driver and other programs, 16 MiB of
    // state per recurrent layer, 256 MiB for scores and tables. Then half of the rest at most, at 28 times
    // the size of a row for each further row.
    uint64_t needed=(1ull<<30)+(256ull<<20);
    mnb::each_tensor(views,d,[&](const mnb_tensor &t) {needed+=t.bytes+t.bytes/32;});
    for(uint32_t i=0;i<d.n_layers;i++)
        needed+=d.layers[i].mixer==MNB_MIXER_ATTENTION?uint64_t(2*d.head_dim+d.index_dim)*4*d.capacity:16ull<<20;
    const uint64_t spare=free>needed?(free-needed)/2/(28ull*d.width*d.streams*4):0;
    uint32_t rows=std::min(uint32_t(want),mnb::most_rows(s.lib,s.dev,d).max_rows);
    while(rows>frame_rows && (rows>spare || rows&(rows-1))) rows=rows&(rows-1)?rows&(rows-1):rows/2;
    return std::max<uint32_t>(rows,frame_rows);
}

// Libraries and devices of the helper cards, for as long as their pools.
struct OpenHelpers {
    std::vector<std::unique_ptr<mnb::Library>> libraries;
    std::vector<std::unique_ptr<mnb::Session>> sessions;
    mnb::Helpers at; // first to go
};
void open_helpers(OpenHelpers &h,const std::vector<mnb::Placed> &list,const mnb::Library &own,mnb::Session &s,int index,
                  const mnb_device_info &info,const mnb_segment_desc &d,int threads,int32_t border) {
    char owner[32]={};
    require(!own.device_location(index,owner,sizeof(owner)) && owner[0],"unknown location of the owner's card");
    for(const auto &p: list) {
        const auto &c=h.at.cards;
        const auto prior=std::find_if(c.begin(),c.end(),[&](const auto &k) {return k.pci==p.pci;});
        if(prior!=c.end()) {
            require(prior->backend==p.backend && (p.path.empty() || p.path==prior->lib->path(prior->dev)),
                    "conflicting paths for one helper");
            continue;
        }
        require(mnb::expert_pci(p.pci) && p.pci!=owner,"an expert helper must be another card");
        const mnb::Library *lib=&own;
        if(p.backend!=own.backend_name()) {
            h.libraries.push_back(std::make_unique<mnb::Library>(p.backend));
            lib=h.libraries.back().get();
            if(!*lib) throw std::runtime_error(p.backend+" helper: "+lib->why);
        }
        require(lib->has_pool() && (p.path.empty() || mnb::pool_capable(*lib)),"this backend cannot help with experts");
        int found=-1;
        for(int i=0;i<lib->device_count();i++) {
            char at[32]={};
            if(!lib->device_location(i,at,sizeof(at)) && p.pci==at) {
                require(found<0,"ambiguous expert helper PCI address");
                found=i;
            }
        }
        require(found>=0,"expert helper not found");
        const auto other=mnb::query(*lib,found);
        // The same library on the same kind of card gives the same bits. Between makers the last bits differ.
        const bool same=lib==&own && info.arch[0] && std::string(info.arch)==other.arch;
        if(!p.path.empty()) require((","+std::string(other.paths)+",").find(","+p.path+",")!=std::string::npos,
                                    "expert helper path unavailable");
        const char *path=p.path.empty()?(same?own.path(s.dev):""):p.path.c_str();
        h.sessions.push_back(std::make_unique<mnb::Session>(*lib,found,path,threads));
        auto *dev=h.sessions.back()->dev;
        require(p.path.empty() || p.path==lib->path(dev),"expert helper path mismatch");
        mnb_pool_desc o{sizeof(o),d.latent,d.expert_width,d.max_rows*d.experts_used,d.relu_clamp};
        mnb::Helpers::Card card;
        card.lib=lib; card.dev=dev; card.backend=p.backend; card.pci=p.pci;
        card.ok(lib->pool_create_v1(dev,&o,&card.pool));
        h.at.cards.push_back(std::move(card));
        std::fprintf(stderr,"MOENET_EXPERT_HELPER %s %s path %s%s\n",p.backend.c_str(),p.pci.c_str(),lib->path(dev),same?"":" NOT BIT-IDENTICAL");
    }
    h.at.used=d.experts_used; h.at.latent=d.latent; h.at.max_rows=d.max_rows;
    h.at.measure=!env("MOENET_EXPERT_TIMES").empty() && own.place_times_v1;
    if(!env("MOENET_EXPERT_TIMES").empty() && !h.at.measure) std::fprintf(stderr,"MOENET_GPU_EXPERT_WARNING EXCHANGE_TIMES this library cannot measure them\n");
    h.at.add(list,d.experts);
    const auto calls=h.at.callbacks();
    // The border layer joins its helpers with the products of the other machine.
    for(const auto &b: h.at.blocks) if(b.first!=border) s.ok(own.place_experts_v1(s.seg,b.first,mnb::local_slots(list,b.first,d.experts).data(),&calls));
}

int run(int argc,char **argv) {
    if(argc==2 && std::string_view(argv[1])=="--devices") return list_devices();
    require(argc>=5,"usage: moenet-segment GGUF Vulkan<N> threads blockList [moreGGUF ...]");
    const std::string_view device(argv[2]);
    const std::string want=env("MNB_BACKEND");
    const std::string model=env("MNB_MODEL"),move=env("MNB_HIP_EXPERT_MOVE");
    const std::string pool=env("MNB_EXPERT_POOL_MOVE"),place=env("MOENET_EXPERT_PLACEMENT");
    const std::string list=env("MNB_EXPERT_LIST"),approval=env("MOENET_EXPERT_ADMISSION");
    const bool standalone=env("MOENET_EXPERT_STANDALONE")=="1";
    require(!move.empty()+!pool.empty()+!place.empty()+!list.empty()<=1,"conflicting expert placement directives");
    const std::string border_first=env("MNB_BORDER_FIRST"),border_second=env("MNB_BORDER_SECOND"),border_file=env("MNB_BORDER_GGUF");
    require(border_first.empty()==border_file.empty(),"the first machine of a border layer needs its file");
    const bool bordered=!border_first.empty() || !border_second.empty();
    if(bordered) require(!env("MOENET_STRICT_GPU").empty() && !want.empty() && want!="vulkan" && !env("MNB_PATH").empty() && layer_files() &&
                         move.empty() && pool.empty() && place.empty(),"invalid border layer launch");
    require(!standalone || (!place.empty() && approval.empty()),"standalone requires an unadmitted placement file");
    require(approval.empty() || !place.empty() || !list.empty(),"expert admission without a placement");
    if(!pool.empty() || !list.empty())
        require(!env("MOENET_STRICT_GPU").empty() && mnb::pool_path(want,env("MNB_PATH")) &&
                layer_files(),"invalid native expert pool launch");
    if(!place.empty()) require(!env("MOENET_STRICT_GPU").empty() && want!="vulkan","expert placement requires a native worker");
    const bool flash=model=="mistral-5-flash-mxfp4";
    require(model.empty() || flash,"unknown MNB_MODEL");
    require(move.empty() || (want=="hip" && !env("MOENET_STRICT_GPU").empty()),"expert moves require strict native HIP");
#ifdef __APPLE__
    if(flash) require(!env("MOENET_STRICT_GPU").empty() && want=="metal",
#else
    if(flash) require(!env("MOENET_STRICT_GPU").empty() && (want=="cuda" || want=="hip" || want=="sycl"),
#endif
                      "Flash requires an explicit native GPU backend");
    // Everything but a strict GPU worker belongs to the llama.cpp worker.
    if(want=="vulkan" || env("MOENET_STRICT_GPU").empty()) return run_vulkan(argv);
    require(device==env("MOENET_STRICT_GPU") && device.substr(0,6)=="Vulkan","strict worker device mismatch");
    const int vulkan=natural(device.substr(6),"invalid device");
    const int threads=natural(argv[3],"invalid thread count");
    const bool layered=layer_files();
    require(!flash || layered,"Flash requires per-layer GGUFs");
    const auto nano=flash?Slice{}:parse_slice(argv[4]);
    const auto part=flash?mnb::flash_slice(argv[4]):mnb::FlashSlice{nano.begin,nano.end};
    const int first=flash?part.first():nano.first(),last=flash?part.last():nano.last();
    const int inputs=layered?part.end-part.begin:nano.files();
    require(argc-4==inputs,layered?"expected one file per routed layer":"expected one file per intersected V4 shard");

    const bool normalized=return_head();
    const char *tail=std::getenv("MOENET_TAIL_GGUF");
    require(normalized?part.end==(flash?mnb::flash_count:route_count) && tail && *tail:!tail,"return head requires a strict final worker and tail GGUF");
    if(tail) for(int i=0;i<inputs;i++) require(std::string_view(tail)!=argv[i==0?1:4+i],"tail requires a separate GGUF");

    std::unique_ptr<mnb::Library> lib;
    for(const std::string &name: want.empty()?std::vector<std::string>{MNB_GPU_BACKENDS}:std::vector<std::string>{want}) {
        auto candidate=std::make_unique<mnb::Library>(name);
        if(*candidate && candidate->device_count()>0) {lib=std::move(candidate); break;}
        if(!want.empty()) throw std::runtime_error(name+" backend: "+(*candidate?"no supported device":candidate->why));
    }
    if(!lib) return run_vulkan(argv);
    const bool cpu=want=="cpu";
    finish_batches();
    const int index=cpu?0:native_device(vulkan,lib->device_count());
    // Even the free-memory query can select a HIP device. Check the launcher's
    // ordinals before that query, mapping weights, or opening a session.
    const auto card=[&](int i) {
        char at[32]={};
        return lib->device_location && i>=0 && i<lib->device_count() && !lib->device_location(i,at,sizeof(at))?std::string(at):std::string();
    };
    const std::string expected=env("MNB_DEVICE_PCI");
    require(expected.empty() || (!cpu && card(index)==expected),
            "the native device number names another card than the launcher chose. Nothing was loaded");
    mnb::PoolMove choice{};
    if(!pool.empty()) choice=flash?mnb::pool_move(pool,first,last,mnb::flash_blocks):mnb::pool_move(pool,first,last,routed);
    mnb::ExpertMove split{};
    if(!move.empty()) split=flash?mnb::flash_move(move,first,last):mnb::expert_move(move,first,last,routed);
    // A helper from another maker is checked against its own library at binding.
    if(!move.empty() || (!pool.empty() && choice.backend==want)) {
        const auto &helped=move.empty()?choice.move:split;
        require(helped.target!=index && card(helped.target)==helped.pci,
                "the expert helper is another card than the launcher chose. Nothing was loaded");
    }
    const auto info=mnb::query(*lib,index);
    const std::string stats_file=env("MNB_EXPERT_FILE");
    const bool overlap=env("MOENET_EXPERT_OVERLAP")=="1";
    if(!stats_file.empty() || overlap)
        require(lib->expert_read_v2,"expert experiment requires matching host and native library");
    // Other backends can list experts without having a second stream.
    if(overlap) require(want=="cuda" || want=="hip","concurrent experts need CUDA or HIP");
    require(!flash || (info.flags & MNB_HAS_LOGIT_ROUTER_V1),"Flash logit routing unavailable");

    std::vector<std::unique_ptr<mnb::Gguf>> files;
    std::vector<const mnb::Gguf *> views;
    for(int i=0;i<inputs;i++) {
        files.push_back(std::make_unique<mnb::Gguf>(argv[i==0?1:4+i]));
        views.push_back(files.back().get());
    }
    std::unique_ptr<Final> final_step;
    if(tail) {
        files.push_back(std::make_unique<mnb::Gguf>(tail));
        views.push_back(files.back().get());
    }
    if(flash) for(const auto *g: views) mnb::validate_flash(*g);
    // With a tail, the last two dense blocks follow in the same segment.
    std::vector<mnb_layer> layers;
    auto d=mnb::describe(*views[0],first,tail?(flash?51:39):last,layers,flash);
    if(tail) final_step=std::make_unique<Final>(*views.back(),d);
    d.capacity=uint32_t(context_size());
    const std::string rows=env("MOENET_GPU_ROWS");
    require(rows.empty() || rows=="8" || (rows=="16" && d.capacity<=uint32_t(max_context)/2),
            "MOENET_GPU_ROWS must be 8 or 16 and fit the context");
    d.max_rows=rows=="16"?16:8;
    d.max_rollback=uint32_t(gpu_drafts());

    // Both parts are checked before any card is opened.
    mnb::border::Share next_part,here_part;
    if(!border_first.empty()) {
        require(!tail,"nothing follows the output stage");
        next_part=mnb::border::share(border_first,env("MNB_MODEL_SHA256"),d.experts);
        files.push_back(std::make_unique<mnb::Gguf>(border_file.c_str())); // not one of `views`
        if(flash) mnb::validate_flash(*files.back());
    }
    const mnb::Gguf *border_layer=border_first.empty()?nullptr:files.back().get();
    if(!border_second.empty()) here_part=mnb::border::share(border_second,env("MNB_MODEL_SHA256"),d.experts);

    // The CPU reference needs more than the launcher's two threads.
    const std::string path=env("MNB_PATH");
    // The owner's segment drops its peer allocations before either device closes.
    std::unique_ptr<mnb::Session> peer;
    std::unique_ptr<mnb::ResidentPool> helper;
    if(!pool.empty()) {
        require(choice.move.block==(flash?mnb::flash_blocks[part.end-1]:routed[part.end-1]),
                "expert pool requires the final routed block of the segment");
        mnb::check_move_weights(choice.move,d,views);
    }
    std::vector<mnb::Placed> placed;
    if(!place.empty() || !list.empty()) {
        // Before any card is opened. Without a launcher the user must say so.
        require(lib->place_experts_v1 && lib->device_location,"expert placement unavailable");
        std::vector<int32_t> loaded;
        for(uint32_t i=0;i<d.n_layers;i++) if(d.layers[i].ffn==MNB_FFN_ROUTED) loaded.push_back(d.layers[i].block);
        char at[32]={};
        require(!lib->device_location(index,at,sizeof(at)) && at[0],"unknown location of the owner's card");
        const auto owner=std::string(lib->backend_name())+"/"+at;
        if(!list.empty()) {
            require(mnb::pool_capable(*lib) && mnb::expert_pci(at) &&
                    (","+std::string(info.paths)+",").find(","+path+",")!=std::string::npos,"expert owner path unavailable");
            std::istringstream in(list);
            placed=mnb::admitted_list(in,approval,owner,loaded,d.experts,env("MNB_MODEL_SHA256"));
        } else {
            std::ifstream in(place);
            require(bool(in),"cannot read MOENET_EXPERT_PLACEMENT");
            if(standalone) {
                // One list can serve all owners of a machine: keep the lines of the blocks loaded here.
                placed=mnb::placement(in,d.experts);
                placed.erase(std::remove_if(placed.begin(),placed.end(),[&](const auto &p) {
                    return std::find(loaded.begin(),loaded.end(),p.block)==loaded.end();
                }),placed.end());
            } else placed=mnb::admitted(in,approval,owner,loaded,d.experts);
        }
        for(const auto &p: placed) std::fprintf(stderr,"MOENET_EXPERT_PLACED BLOCK %d TO %s %s EXPERTS %zu\n",p.block,p.backend.c_str(),p.pci.c_str(),p.ids.size());
        if(!list.empty()) for(const auto &p:placed) mnb::check_expert_projections(p.block,d,views);
    }
    OpenHelpers helpers; // outlives the segment that calls it
    std::unique_ptr<mnb::border::Second> border_here; // this too
    mnb::Session s(*lib,index,path.c_str(),cpu?0:threads,cpu?"":env("MNB_OPTIONS"));
    if(!list.empty()) require(path==lib->path(s.dev),"expert owner path mismatch");
    std::fprintf(stderr,"MOENET_GPU_DEVICE %s %s (native %s %d, path %s)\n",argv[2],info.name,lib->backend_name(),index,lib->path(s.dev));
    const int tile=int(d.max_rows);
    // An exchange with a helper card carries at most MNB_MAX_ROWS rows.
    if(move.empty() && pool.empty() && placed.empty() && !bordered) d.max_rows=joined_rows(s,d,views,info.memory_free);
    if(!env("MOENET_GPU_JOIN_ROWS").empty()) std::fprintf(stderr,"MOENET_GPU_JOIN_ROWS %u\n",d.max_rows);
    s.create(d);
    if(!move.empty()) {
        require(lib->bind_experts_v1 && lib->expert_memory_v1 && lib->device_location,"HIP expert partition unavailable");
        require(split.target!=index && split.target<lib->device_count(),"invalid expert move device");
        mnb::check_move_weights(split,d,views);
        const auto candidate=mnb::query(*lib,split.target);
        char pci[32]={},owner[32]={};
        require(!lib->device_location(split.target,pci,sizeof(pci)) && !lib->device_location(index,owner,sizeof(owner)),
                "expert move GPU identity unavailable");
        mnb::check_move_devices(split,flash,info,candidate,lib->path(s.dev),owner,pci);
        peer=std::make_unique<mnb::Session>(*lib,split.target,lib->path(s.dev),threads);
        s.ok(lib->bind_experts_v1(s.seg,peer->dev,split.block,uint32_t(split.first)));
    } else if(!pool.empty()) {
        split=choice.move;
        helper=std::make_unique<mnb::ResidentPool>();
        helper->bind(s,index,choice,d,threads);
        std::fprintf(stderr,"MOENET_GPU_EXPERT_POOL OWNER %s HELPER %s PATH %s\n",
                     want.c_str(),choice.backend.c_str(),choice.path.c_str());
    }
    if(!placed.empty()) open_helpers(helpers,placed,*lib,s,index,info,d,threads,here_part.block);
    std::unique_ptr<mnb::border::First> border_next; // its pool belongs to the card of `s`
    if(bordered) require(path==lib->path(s.dev),"border layer path mismatch");
    if(!border_first.empty()) border_next=std::make_unique<mnb::border::First>(s,d,last,next_part);
    if(!border_second.empty()) border_here=std::make_unique<mnb::border::Second>(s,d,first,here_part,placed,helpers.at,[](void *to,size_t bytes) {
        return std::fread(to,1,bytes,stdin)==bytes;
    });
    mnb::ExpertIdentity identity;
    if(!stats_file.empty()) {
        identity.model_sha256=env("MNB_MODEL_SHA256");
        for(uint32_t i=0;i<d.n_layers;i++) {
            const bool routed=d.layers[i].ffn==MNB_FFN_ROUTED;
            identity.layers.push_back({d.layers[i].block,routed?d.experts:0,routed?d.experts_used:0});
        }
    }
    mnb::each_tensor(views,d,[&](const mnb_tensor &t) {
        require(!stopping,"stopped while loading");
        for(auto &l:identity.layers) if(l.block==t.block) l.add(t.name,t.type,t.data,t.bytes);
        if(flash && t.m>1) require(t.type==MNB_MXFP4,"Flash requires MXFP4 routed experts");
        if(helper) helper->upload(t);
        if(mnb::projection(t.name)) for(const auto &p: placed) if(p.block==t.block) for(auto &c: helpers.at.cards)
            if(c.backend==p.backend && c.pci==p.pci) {
                c.ok(c.lib->pool_tensor_v1(c.pool,&t,p.ids.data(),uint32_t(p.ids.size())));
                c.payload+=t.bytes/t.m*p.ids.size();
            }
        s.ok(lib->segment_tensor(s.seg,&t));
    });
    if(border_next) border_next->load(*border_layer,flash);
    s.ok(lib->segment_finish(s.seg));
    if(peer || helper) {
        mnb_memory moved{}; moved.struct_size=sizeof(moved);
        if(helper) helper->memory(moved);
        else s.ok(lib->expert_memory_v1(s.seg,&moved));
        const uint64_t bytes=2ull*(d.experts-split.first)*d.latent*d.expert_width/32*17;
        require(moved.weights==bytes && !moved.state,"incorrect expert partition allocation");
        std::fprintf(stderr,"MOENET_GPU_EXPERT_MOVE BLOCK %d FIRST %d WEIGHTS %llu SCRATCH %llu HOST %llu\n",
            split.block,split.first,static_cast<unsigned long long>(moved.weights),
            static_cast<unsigned long long>(moved.scratch),static_cast<unsigned long long>(moved.host));
    }
    s.ok(lib->segment_warm(s.seg));
    if(border_next) border_next->report();
    if(border_here) border_here->ready();
    for(const auto &c: helpers.at.cards) {
        mnb_memory m{}; m.struct_size=sizeof(m);
        c.ok(c.lib->pool_memory_v1(c.pool,&m));
        require(m.weights>=c.payload && !m.state,"incorrect expert pool allocation");
        // A backend can account for its index tables in either weights
        // or scratch. The extra allocation shares the one IPC allowance.
        if(!list.empty()) require(m.scratch && m.scratch<=(16ull<<20) &&
                                  m.weights-c.payload<=(16ull<<20)-m.scratch,"expert pool exceeds approved allocation");
        std::fprintf(stderr,"MOENET_EXPERT_HELPER_MEMORY %s %s PAYLOAD %llu WEIGHTS %llu SCRATCH %llu HOST %llu\n",c.backend.c_str(),c.pci.c_str(),static_cast<unsigned long long>(c.payload),static_cast<unsigned long long>(m.weights),
            static_cast<unsigned long long>(m.scratch),static_cast<unsigned long long>(m.host));
    }
    helpers.at.batches.clear();
    std::unique_ptr<mnb::ExpertStats> stats;
    if(!stats_file.empty()) {
        require(!lib->expert_read_v2(s.seg,nullptr,nullptr),"failed to arm native expert profiling");
        std::vector<mnb::ExpertPlace> away;
        for(const auto &p: placed) away.push_back({p.block,p.backend,p.ids});
        stats=std::make_unique<mnb::ExpertStats>(stats_file,flash?model:"mistral-5-nano-mxfp4",
            lib->backend_name(),info.arch,lib->path(s.dev),index,overlap,
            peer||helper?split.block:-1,peer||helper?split.first:0,peer||helper?split.target:-1,
            int(d.max_rollback),env("MNB_EXPERT_FRAMES")=="1",env("MNB_EXPERT_PAIRS")!="0",identity,away,choice.backend);
    }
    if(stats || overlap) std::fprintf(stderr,"MOENET_GPU_EXPERT_OPTIONS PROFILE %d OVERLAP %d\n",int(bool(stats)),int(overlap));
    if(stats && env("MNB_EXPERT_FRAMES")=="1") std::fprintf(stderr,"MOENET_GPU_EXPERT_FRAMES 1\n");
    const auto m=s.memory();
    std::fprintf(stderr,"MOENET_GPU_SLICE %d %d WEIGHT_BYTES %llu CACHE_BYTES %llu\n",first,last,
        static_cast<unsigned long long>(m.weights),static_cast<unsigned long long>(m.state));
    std::fprintf(stderr,"MOENET_GPU_MEMORY WEIGHTS %llu STATE %llu SCRATCH %llu HOST %llu\n",static_cast<unsigned long long>(m.weights),
        static_cast<unsigned long long>(m.state),static_cast<unsigned long long>(m.scratch),static_cast<unsigned long long>(m.host));
    const int next=part.end>=(flash?mnb::flash_count:route_count)?0:flash?mnb::flash_blocks[part.end]:routed[part.end];
    serve(s,d,first,next,part.end-part.begin,cpu,final_step.get(),stats.get(),helpers.at.measure?&helpers.at:nullptr,border_next.get(),border_here.get(),tile);
    return 0;
}
}

int main(int argc,char **argv) {
#ifdef _WIN32
    _setmode(_fileno(stdin),_O_BINARY);
    _setmode(_fileno(stdout),_O_BINARY);
#endif
    try {return run(argc,argv);}
    catch(const std::exception &e) {std::fprintf(stderr,"moenet-segment: %s\n",e.what()); return 1;}
}
