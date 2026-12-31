// Private per-process demand counters for the native Nano and Flash workers.
// Only completed batches enter the bounded queue. The consumer owns every
// histogram and discards the slot lists after aggregating them. A second
// thread writes the file, so a slow or full disk delays neither the counts nor
// the worker. Nothing here ever ends a running session: a failed write is
// reported once and tried again with the next snapshot, and counts that were
// lost are marked in the file.
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstddef>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <locale>
#include <map>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <tuple>
#include <vector>

namespace mnb {
// A negotiated Nano long warm-up starts at zero, seeks once and exercises
// the rollback window. The next position-zero frame starts the real prompt.
// Flash does its decoder warm-up locally, without segment frames.
class ExpertPhases {
    bool warming;
    int boundary;
    const bool marked; // the launcher marks where every stream starts and ends
public:
    ExpertPhases(bool long_warmup,int prompt,bool marks=false):warming(long_warmup || marks),boundary(prompt),marked(marks) {}
    void start(int prompt) {warming=false; boundary=prompt;}
    void end() {warming=true;}
    const char *next(bool first,int pos,int rows) {
        if(!first && !pos && !marked) warming=false;
        if(warming) return "warmup";
        if(!boundary || (pos<boundary && pos+rows>boundary)) return "inference";
        return pos>=boundary?"verify":"prefill";
    }
};

// What was loaded, for telling profiles apart. The fingerprint covers a small sample of each
// tensor. It separates two versions of a model, but proves nothing. That takes model_sha256,
// which the launcher knows.
struct ExpertIdentity {
    struct Layer {
        int block;
        uint32_t experts,used;
        uint64_t fingerprint=14695981039346656037ull; // FNV-1a
        void add(const void *data,size_t size) {
            const auto *p=static_cast<const unsigned char *>(data);
            for(size_t i=0;i<size;i++) fingerprint=(fingerprint^p[i])*1099511628211ull;
        }
        void add(const std::string &name,uint32_t type,const void *data,uint64_t size) {
            const auto sample=size_t(std::min<uint64_t>(size,4096));
            add(name.c_str(),name.size()+1);
            add(&type,sizeof(type));
            add(&size,sizeof(size));
            add(data,sample);
            add(static_cast<const unsigned char *>(data)+(size-sample)/2,sample);
        }
    };
    std::string model_sha256; // empty if unknown
    std::vector<Layer> layers;
};

// Experts of one block on one helper card.
struct ExpertPlace {
    int block;
    std::string backend;
    std::vector<uint32_t> experts;
};

class ExpertStats {
    using clock=std::chrono::steady_clock;
    using count=uint64_t;
    static constexpr int experts=512,max_slots=16*10;
    static void check(bool ok) {if(!ok) throw std::runtime_error("invalid expert observation");}
    static std::string phase_name(const char *name) {
        check(name!=nullptr);
        const std::string p(name);
        check(p=="prefill" || p=="verify" || p=="inference" || p=="warmup");
        return p;
    }
    static std::string quote(const std::string &name) {
        std::string out="\"";
        for(unsigned char c:name) {
            if(c=='"' || c=='\\') out+='\\';
            out+=c<32 || c>126?'?':char(c);
        }
        return out+'"';
    }
    // Fixed-memory quantiles. Eight buckets per octave, in milliseconds.
    struct Times {
        std::array<count,256> bins{};
        double sum=0,low=0,high=0;
        count n=0;
        void add(double ms) {
            if(!n || ms<low) low=ms;
            high=std::max(high,ms);
            sum+=ms;
            ++n;
            int exponent=0;
            const double m=std::frexp(ms,&exponent);
            const int index=ms==0?0:(exponent+12)*8+int(m*16)-8;
            ++bins[size_t(std::clamp(index,0,255))];
        }
        double quantile(count pct) const {
            count left=(pct*n+99)/100;
            for(int i=0;i<255;i++) {
                if(left<=bins[size_t(i)]) return std::min(high,std::ldexp((9+i%8)/16.,i/8-12));
                left-=bins[size_t(i)];
            }
            return high;
        }
        void print(std::ostream &out) const {
            out<<"{\"sum\":"<<sum<<",\"mean\":"<<sum/double(n)<<",\"min\":"<<low<<",\"max\":"<<high
               <<",\"p50\":"<<quantile(50)<<",\"p95\":"<<quantile(95)<<"}";
        }
    };
    struct Route {
        int block,k;
        double ms,main_ms,overlap_ms;
        std::array<int32_t,max_slots> ids;
    };
    struct Batch {
        std::string phase;
        int rows=0,rollback=0,pos=-1; // pos<0: unknown, only the batch tables count it
        count revision=0; // of the recorder when this batch was queued
        double decode_ms=0;
        enum {ROWS,START,END} kind=ROWS;
        int value=0; // rows and START: prompt length, 0 if unknown. END: final position
        bool gap=false; // a batch before this one was left out
        std::vector<Route> routes;
    };
    struct Block {
        Times time,main_time,overlap_time;
        std::array<count,experts> activations{};
        // For any contiguous high-ID split at k, the sum over maxima
        // >= k gives exactly how many rows or batches would use a helper.
        // No row order or per-token routing list leaves the aggregator.
        std::array<count,experts> row_max{},batch_max{},batch_min{},presence{};
        count batches=0,slots=0,distinct=0,helper_slots=0,helper_batches=0,helper_rows=0;
        struct Part {count slots=0,batches=0,rows=0;};
        std::vector<Part> parts; // per helper of an expert list
    };
    struct Pairs {
        // A packed lower triangle per observed block/phase, shared by all row widths.
        std::vector<count> hits=std::vector<count>(experts*(experts-1)/2);
        count total=0;
        static int slot(int lo,int hi) {return hi*(hi-1)/2+lo;}
        void add(int a,int b) {
            if(a>b) std::swap(a,b);
            ++hits[size_t(slot(a,b))];
            ++total;
        }
        void print(std::ostream &out) const {
            using Pair=std::tuple<count,int,int>;
            std::vector<Pair> top;
            for(int hi=1;hi<experts;hi++) for(int lo=0;lo<hi;lo++) {
                const auto n=hits[size_t(slot(lo,hi))];
                if(n) top.emplace_back(n,-lo,-hi);
            }
            const size_t length=std::min<size_t>(64,top.size());
            std::partial_sort(top.begin(),top.begin()+ptrdiff_t(length),top.end(),std::greater<Pair>());
            out<<"\"pairs\":"<<total<<",\"distinctPairs\":"<<top.size()<<",\"top\":[";
            for(size_t i=0;i<length;i++) {
                const auto [n,lo,hi]=top[i];
                out<<(i?",":"")<<"["<<-lo<<","<<-hi<<","<<n<<"]";
            }
            out<<"]";
        }
    };
    struct Service {Times time; count rollback=0;};

    // ---- rows by stream and since loading ----
    // Evaluated: every row the cards computed, the load. Kept: rows that stayed in the
    // text. A row is undecided while a rollback can still reach it. The rest was rejected.
    enum Phase {PREFILL,VERIFY,INFERENCE,PHASES};
    struct Demand {
        count evaluated_rows=0,kept_rows=0,undecided_rows=0;
        std::array<count,experts> evaluated{},kept{};
    };
    using Demands=std::map<std::pair<int,int>,Demand>; // block, phase
    struct Held { // one row that may still be rolled back
        struct Choice {int block,k; std::array<int16_t,10> ids;};
        int pos;
        Phase phase;
        std::vector<Choice> choices;
    };
    struct Stream {
        count number=0;
        int64_t started=0,updated=0;
        int prompt=0,final_pos=-1,top=0;
        bool open=true,complete=true;
        Demands demand;
        std::deque<Held> held; // ascending positions
    };
    static constexpr size_t shown_streams=5; // the last one and four before it
    Demands totals;
    std::deque<Stream> streams;
    count stream_count=0;

    static int64_t wall() {
        using namespace std::chrono;
        return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
    }
    Stream *running() {return !streams.empty() && streams.back().open?&streams.back():nullptr;}
    template<class F> void both(Stream &s,int block,Phase phase,F f) {
        f(s.demand[{block,phase}]);
        f(totals[{block,phase}]);
    }
    void settle(Stream &s,const Held &row,bool kept) {
        for(const auto &c:row.choices) both(s,c.block,row.phase,[&](Demand &d) {
            --d.undecided_rows;
            if(!kept) return;
            ++d.kept_rows;
            for(int i=0;i<c.k;i++) ++d.kept[size_t(c.ids[size_t(i)])];
        });
    }
    void finish(int final) {
        auto *s=running();
        if(!s) return;
        // A position that this stream cannot have ended at decides nothing.
        const int end=s->held.empty()?s->top:s->held.back().pos+1;
        // EXS1 uses zero when the request did not finish. Even for a short
        // stream an end cannot reject the known prompt itself.
        if(final>0 && final>=s->prompt && final<=end && final>=s->top-window) {
            s->final_pos=final;
            for(const auto &row:s->held) settle(*s,row,row.pos<final);
        }
        s->held.clear(); // without a final position these rows stay undecided
        s->open=false;
        s->updated=wall();
    }
    void begin(int prompt) {
        finish(-1);
        streams.emplace_back();
        auto &s=streams.back();
        s.number=++stream_count;
        s.started=s.updated=wall();
        s.prompt=prompt;
        if(streams.size()>shown_streams) streams.pop_front();
    }
    void follow(const Batch &b) {
        if(b.pos<0 || b.phase=="warmup") return;
        // Without marks a stream starts at position 0.
        if(!marked && !b.pos) begin(b.value);
        auto *s=running();
        if(!s) return;
        if(b.pos<s->top-window) { // the batch at position 0 was left out
            if(marked) return;
            begin(b.value);
            s=running();
            s->complete=false;
        }
        s->updated=wall();
        while(!s->held.empty() && s->held.back().pos>=b.pos) {
            settle(*s,s->held.back(),false);
            s->held.pop_back();
        }
        for(int t=0;t<b.rows;t++) {
            const int pos=b.pos+t;
            Held row{pos,!s->prompt?INFERENCE:pos<s->prompt?PREFILL:VERIFY,{}};
            for(const auto &r:b.routes) {
                Held::Choice c{r.block,r.k,{}};
                for(int i=0;i<r.k;i++) c.ids[size_t(i)]=int16_t(r.ids[size_t(t*r.k+i)]);
                both(*s,r.block,row.phase,[&](Demand &d) {
                    ++d.evaluated_rows;
                    ++d.undecided_rows;
                    for(int i=0;i<c.k;i++) ++d.evaluated[size_t(c.ids[size_t(i)])];
                });
                row.choices.push_back(c);
            }
            s->held.push_back(std::move(row));
        }
        // The window counts from the furthest position, as in the backends.
        s->top=std::max(s->top,b.pos+b.rows);
        while(!s->held.empty() && s->held.front().pos<s->top-window) {
            settle(*s,s->held.front(),true);
            s->held.pop_front();
        }
    }
    static void print(std::ostream &out,const Demands &demand) {
        static const char *names[]={"prefill","verify","inference"};
        out<<"[";
        bool comma=false;
        for(const auto &[key,d]:demand) {
            out<<(comma?",":"")<<"{\"block\":"<<key.first<<",\"phase\":\""<<names[key.second]
               <<"\",\"evaluatedRows\":"<<d.evaluated_rows<<",\"keptRows\":"<<d.kept_rows
               <<",\"undecidedRows\":"<<d.undecided_rows;
            histogram(out,"evaluated",d.evaluated);
            histogram(out,"kept",d.kept);
            out<<"}";
            comma=true;
        }
        out<<"]";
    }
    static void histogram(std::ostream &out,const char *name,const std::array<count,experts> &values) {
        out<<",\""<<name<<"\":[";
        for(size_t i=0;i<values.size();i++) out<<(i?",":"")<<values[i];
        out<<"]";
    }
    std::map<std::pair<std::string,int>,Service> batches;
    std::map<std::tuple<int,std::string,int>,Block> blocks;
    std::map<std::pair<int,std::string>,Pairs> pairs;
    const std::filesystem::path target;
    const std::string metadata;
    // The helper that holds an expert, -1 on the owner. Only blocks with experts elsewhere.
    std::map<int,std::array<int8_t,experts>> away;
    std::map<int,size_t> helpers; // blocks of an expert list, and how many helpers each has
    const int window; // the furthest a rollback reaches back
    const bool marked; // the launcher marks where every stream starts and ends
    const bool pairing;
    // Opt-in: every selection in order, for studies of which experts are used together.
    // "MOEROWS2", int32 length and that much JSON (the same identity as the profile), then
    // little-endian records of int32 kind, value, rows, blocks and phase. Kind 0: a batch at
    // position `value`. Per block follow int16 block and IDs per row, then the int16 IDs.
    // 1: a stream starts, with its prompt length. 2: it ends, with its final position.
    // 3: batches are missing here. 4: the last record, with the number of batches. A file
    // without it is not complete. Warm-up is left out.
    std::FILE *rows_out=nullptr;
    int32_t sampled=0;
    void put(const void *data,size_t bytes) {
        if(rows_out && std::fwrite(data,1,bytes,rows_out)!=bytes) close_rows(false);
    }
    void put(int kind,int value,int rows=0,int parts=0,int phase=0) {
        const int32_t head[5]={kind,value,rows,parts,phase};
        put(head,sizeof(head));
    }
    void close_rows(bool whole) {
        if(!rows_out) return;
        std::FILE *file=rows_out;
        if(whole) put(4,sampled);
        if(!rows_out) return; // that write failed and closed it
        rows_out=nullptr;
        if(std::fclose(file)) whole=false;
        if(!whole) warn("ROWS_INCOMPLETE the sample of selections cannot be used");
    }
    void sample(const Batch &b) {
        if(!rows_out) return;
        if(b.gap) put(3,0);
        if(b.kind==Batch::START || b.kind==Batch::END) return put(b.kind==Batch::START?1:2,b.value);
        if(b.phase=="warmup") return;
        put(0,b.pos,b.rows,int(b.routes.size()),b.phase=="prefill"?PREFILL:b.phase=="verify"?VERIFY:INFERENCE);
        for(const auto &r:b.routes) {
            std::array<int16_t,2+max_slots> out;
            out[0]=int16_t(r.block);
            out[1]=int16_t(r.k);
            const int n=b.rows*r.k;
            for(int i=0;i<n;i++) out[size_t(2+i)]=int16_t(r.ids[size_t(i)]);
            put(out.data(),size_t(2+n)*sizeof(int16_t));
        }
        ++sampled;
        if(rows_out && std::fflush(rows_out)) close_rows(false);
    }
    void aggregate(const Batch &b) {
        sample(b);
        if(auto *s=b.gap?running():nullptr) s->complete=false;
        if(b.kind==Batch::START) return begin(b.value);
        if(b.kind==Batch::END) return finish(b.value);
        follow(b);
        auto &service=batches[{b.phase,b.rows}];
        service.time.add(b.decode_ms);
        service.rollback+=count(b.rollback);
        for(const auto &r:b.routes) {
            auto &block=blocks[{r.block,b.phase,b.rows}];
            Pairs *co=pairing?&pairs[{r.block,b.phase}]:nullptr;
            ++block.batches;
            if(r.ms>=0) block.time.add(r.ms);
            if(r.main_ms>=0) {
                block.main_time.add(r.main_ms);
                block.overlap_time.add(r.overlap_ms);
            }
            const auto split=away.find(r.block);
            const auto count_of=helpers.find(r.block);
            if(count_of!=helpers.end()) block.parts.resize(count_of->second);
            std::bitset<32> touched;
            std::bitset<experts> ids;
            int helper=0,batch_max=0,batch_min=experts;
            for(int t=0;t<b.rows;t++) {
                const int32_t *row=r.ids.data()+t*r.k;
                const int before=helper;
                int row_max=0;
                std::bitset<32> row_touched;
                for(int i=0;i<r.k;i++) {
                    const auto e=size_t(row[i]);
                    ++block.activations[e];
                    row_max=std::max(row_max,int(row[i]));
                    batch_min=std::min(batch_min,int(row[i]));
                    if(!ids.test(e)) ++block.presence[e];
                    ids.set(e);
                    if(const int at=split==away.end()?-1:split->second[e]; at>=0) {
                        ++helper;
                        row_touched.set(size_t(at));
                        if(!block.parts.empty()) ++block.parts[size_t(at)].slots;
                    }
                    if(co) for(int j=0;j<i;j++) co->add(row[j],row[i]);
                }
                ++block.row_max[size_t(row_max)];
                batch_max=std::max(batch_max,row_max);
                if(helper>before) ++block.helper_rows;
                touched|=row_touched;
                for(size_t h=0;h<block.parts.size();h++) if(row_touched.test(h)) ++block.parts[h].rows;
            }
            ++block.batch_max[size_t(batch_max)];
            ++block.batch_min[size_t(batch_min)];
            block.slots+=count(b.rows*r.k);
            block.distinct+=ids.count();
            block.helper_slots+=count(helper);
            if(helper) ++block.helper_batches;
            for(size_t h=0;h<block.parts.size();h++) if(touched.test(h)) ++block.parts[h].batches;
        }
    }
    std::string snapshot(count lost,bool complete) const {
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out.precision(12);
        out<<"{\"kind\":\"moenet-expert-stats-v1\","<<metadata<<",\"complete\":"<<(complete?"true":"false")
           <<",\"droppedBatches\":"<<lost<<",\"updatedAt\":"<<wall()<<",\"batches\":[";
        bool comma=false;
        for(const auto &[key,b]:batches) {
            out<<(comma?",":"")<<"{\"phase\":"<<quote(key.first)<<",\"rows\":"<<key.second
               <<",\"count\":"<<b.time.n<<",\"rolledBackRows\":"<<b.rollback<<",\"decodeMs\":";
            b.time.print(out);
            out<<"}";
            comma=true;
        }
        out<<"],\"blocks\":[";
        comma=false;
        for(const auto &[key,b]:blocks) {
            const auto &[id,phase,rows]=key;
            out<<(comma?",":"")<<"{\"block\":"<<id<<",\"phase\":"<<quote(phase)<<",\"rows\":"<<rows
               <<",\"count\":"<<b.batches<<",\"selections\":"<<b.slots<<",\"distinctExpertSum\":"<<b.distinct
               <<",\"helperSelections\":"<<b.helper_slots<<",\"helperBatches\":"<<b.helper_batches
               <<",\"helperRows\":"<<b.helper_rows;
            if(!b.parts.empty()) {
                out<<",\"placed\":[";
                for(size_t h=0;h<b.parts.size();h++) out<<(h?",":"")<<"{\"selections\":"<<b.parts[h].slots
                    <<",\"batches\":"<<b.parts[h].batches<<",\"rows\":"<<b.parts[h].rows<<"}";
                out<<"]";
            }
            if(b.time.n) {
                check(b.time.n==b.batches);
                out<<",\"routedMs\":";
                b.time.print(out);
            }
            if(b.main_time.n) {
                check(b.main_time.n==b.time.n && b.overlap_time.n==b.time.n);
                out<<",\"mainMs\":";
                b.main_time.print(out);
                out<<",\"overlapMs\":";
                b.overlap_time.print(out);
            }
            histogram(out,"activationCounts",b.activations);
            histogram(out,"rowMaxCounts",b.row_max);
            histogram(out,"batchMaxCounts",b.batch_max);
            histogram(out,"batchMinCounts",b.batch_min);
            histogram(out,"batchPresence",b.presence);
            out<<"}";
            comma=true;
        }
        out<<"],\"coactivations\":[";
        comma=false;
        for(const auto &[key,p]:pairs) {
            out<<(comma?",":"")<<"{\"block\":"<<key.first<<",\"phase\":"<<quote(key.second)<<",";
            p.print(out);
            out<<"}";
            comma=true;
        }
        out<<"],\"totals\":";
        print(out,totals);
        out<<",\"streams\":[";
        comma=false;
        for(const auto &s:streams) {
            const auto known=[&](const char *name,int value,bool is) {
                out<<",\""<<name<<"\":";
                if(is) out<<value; else out<<"null";
            };
            out<<(comma?",":"")<<"{\"stream\":"<<s.number<<",\"open\":"<<(s.open?"true":"false")
               <<",\"startedAt\":"<<s.started<<",\"updatedAt\":"<<s.updated
               <<",\"complete\":"<<(s.complete?"true":"false");
            known("promptTokens",s.prompt,s.prompt>0);
            known("finalPosition",s.final_pos,s.final_pos>=0);
            out<<",\"blocks\":";
            print(out,s.demand);
            out<<"}";
            comma=true;
        }
        out<<"]}\n";
        if(!out) throw std::runtime_error("expert profile serialization failed");
        return out.str();
    }
    static std::string hex(uint64_t value,int digits) {
        std::string out;
        for(int shift=4*digits-4;shift>=0;shift-=4) out+="0123456789abcdef"[(value>>shift)&15];
        return out;
    }
    static std::string random_id() {
        std::random_device source;
        // The clock keeps two processes apart if their random numbers repeat.
        const auto now=uint64_t(std::chrono::system_clock::now().time_since_epoch().count());
        const uint64_t high=uint64_t(source())<<32|uint32_t(source()),low=uint64_t(source())<<32|uint32_t(source());
        return hex(high^now,16)+hex(low,16);
    }
    // A name of our own in the same folder, so that the rename stays atomic. Other files
    // are never touched, whatever they are called.
    static std::filesystem::path own_name(std::filesystem::path name) {
        // The platform random source can repeat (including all zeros on
        // some virtual machines). Never rely on it for writer separation.
        static std::atomic<uint64_t> sequence{0};
        return name+="."+random_id()+"."+std::to_string(sequence.fetch_add(1,std::memory_order_relaxed))+".tmp";
    }
    static std::string describe(const ExpertIdentity &identity) {
        const auto &sha=identity.model_sha256;
        check(sha.empty() || (sha.size()==64 && sha.find_first_not_of("0123456789abcdef")==std::string::npos));
        std::string out=",\"runId\":"+quote(random_id())+",\"startedAt\":"+std::to_string(wall())+
            ",\"modelSha256\":"+(sha.empty()?"null":quote(sha))+",\"notCounted\":[\"draft\"],\"layers\":[";
        for(size_t i=0;i<identity.layers.size();i++) {
            const auto &l=identity.layers[i];
            out+=std::string(i?",":"")+"{\"block\":"+std::to_string(l.block)+",\"experts\":"+std::to_string(l.experts);
            if(l.experts) out+=",\"topK\":"+std::to_string(l.used)+",\"sharedExperts\":1";
            out+=",\"fingerprint\":"+quote(hex(l.fingerprint,16))+"}";
        }
        return out+"]";
    }
    static std::string describe(const std::vector<ExpertPlace> &placed) {
        std::string out;
        for(const auto &p:placed) {
            out+=(out.empty()?",\"placed\":[":",")+std::string("{\"block\":")+std::to_string(p.block)+",\"backend\":"+quote(p.backend)+",\"experts\":[";
            for(size_t i=0;i<p.experts.size();i++) out+=(i?",":"")+std::to_string(p.experts[i]);
            out+="]}";
        }
        return out.empty()?out:out+"]";
    }
    // Creates a file that nobody else has or can read. Null, and why, if that fails.
    static std::FILE *create(const std::filesystem::path &name,int &error) {
        std::FILE *file=nullptr;
#ifdef _WIN32
        error=_wfopen_s(&file,name.c_str(),L"wbx");
#else
        file=std::fopen(name.c_str(),"wbx");
        error=file?0:errno;
        if(file) {
            namespace fs=std::filesystem;
            std::error_code ec;
            fs::permissions(name,fs::perms::owner_read|fs::perms::owner_write,ec);
            if(ec) {
                std::fclose(file);
                fs::remove(name,ec);
                file=nullptr;
                error=EACCES;
            }
        }
#endif
        return file;
    }
    void publish(const std::string &json,bool probe=false) {
        // A previous successful rename gives up ownership of its temporary
        // name. Never remove a path before this attempt's exclusive create.
        std::filesystem::path temp;
        std::FILE *file=nullptr;
        for(int attempt=0;attempt<8;attempt++) {
            temp=own_name(target);
            int error=0;
            file=create(temp,error);
            if(file || error!=EEXIST) break;
        }
        if(!file) throw std::runtime_error("cannot create private expert profile");
        try {
            const auto bytes=std::fwrite(json.data(),1,json.size(),file);
            const int closed=std::fclose(file);
            file=nullptr;
            if(bytes!=json.size() || closed) throw std::runtime_error("expert profile write failed");
            if(probe) check(std::filesystem::remove(temp));
            else {
#ifdef _WIN32
                // Concurrent replacement can briefly deny access on Windows.
                // Only the file thread retries. Keep unrelated errors visible.
                for (int attempt=0;;++attempt) {
                    std::error_code ec;
                    std::filesystem::rename(temp,target,ec);
                    if (!ec) break;
                    // Win32 ERROR_ACCESS_DENIED (5) or ERROR_SHARING_VIOLATION (32).
                    if (attempt>=4 || ec.category()!=std::system_category() ||
                        (ec.value()!=5 && ec.value()!=32))
                        throw std::system_error(ec,"expert profile rename");
                    std::this_thread::sleep_for(std::chrono::milliseconds(1<<attempt));
                }
#else
                std::filesystem::rename(temp,target);
#endif
            }
        } catch(...) {
            if(file) std::fclose(file);
            std::error_code ec;
            std::filesystem::remove(temp,ec);
            throw;
        }
    }

    // Single producer. Only the counting thread touches the aggregate tables,
    // only the file thread touches the disk.
    Batch current;
    std::mutex lock;
    std::condition_variable changed;
    std::deque<Batch> queue;
    std::string text; // the snapshot that the file thread should write next
    bool stop=false,counted=false,busy=false,last_try=false; // last_try: no further attempt to write `text`
    bool lost_rows=false; // the next queued item follows a batch that was left out
    bool dirty=false,failed=false,warned_write=false,warned_drop=false; // dirty: the file misses something
    // Every change that the file should show raises the revision: a queued batch, a batch
    // left out, the end of counting, a failed write. The others are revisions as well:
    // what a flush asked for, what the newest snapshot has, what the disk was given.
    count revision=0,requested=0,offered=0,tried=0,published=0,dropped=0;
    clock::time_point periodic{};
    std::thread counter,writer;
    static void warn(const char *what) {std::fprintf(stderr,"MOENET_GPU_EXPERT_WARNING %s\n",what);}

    // How old the file may become while the model runs, also without a pause.
    static constexpr std::chrono::milliseconds interval{2000};

    // These need the lock.
    // What a snapshot taken now would have: all changes before the oldest waiting batch.
    count counted_to() const {return queue.empty()?revision:queue.front().revision-1;}
    void mark() {
        if(!dirty) periodic=clock::now()+interval;
        dirty=true;
    }
    void give_up() {
        if(failed) return;
        failed=true;
        queue.clear();
        ++revision;
        mark();
        periodic=clock::now();
        warn("COUNTING_STOPPED the profile is incomplete");
        changed.notify_all();
    }
    void push(Batch &&b) {
        b.gap=lost_rows;
        b.revision=++revision;
        lost_rows=false;
        queue.push_back(std::move(b));
        changed.notify_all();
    }
    void not_written() {
        if(!last_try) { // the next snapshot has everything
            ++revision;
            mark();
        }
        if(warned_write) return;
        warned_write=true;
        warn("PROFILE_NOT_WRITTEN counting goes on, writing will be tried again");
    }

    void consume() {
        std::unique_lock<std::mutex> guard(lock);
        for(;;) {
            const bool ending=stop && queue.empty();
            const auto now=clock::now();
            // A snapshot waits for the previous one to reach the disk.
            if(dirty && !busy && (ending || (requested>offered && counted_to()>=requested) || now>=periodic)) {
                const count lost=dropped,at=counted_to();
                if(auto *s=failed || (lost_rows && queue.empty())?running():nullptr) s->complete=false;
                const bool complete=!failed && !lost;
                dirty=false;
                last_try=ending;
                guard.unlock();
                std::string next;
                try {next=snapshot(lost,complete);} catch(...) {}
                guard.lock();
                offered=at;
                if(next.empty()) {tried=at; not_written();}
                else {text=std::move(next); busy=true;}
                changed.notify_all();
                continue;
            }
            if(queue.empty()) {
                if(ending && !busy) return; // nothing dirty here
                if(busy || !dirty) changed.wait(guard);
                else changed.wait_until(guard,periodic);
                continue;
            }
            const Batch b=std::move(queue.front());
            queue.pop_front();
            guard.unlock();
            bool ok=true;
            try {aggregate(b);} catch(...) {ok=false;}
            guard.lock();
            if(!ok) give_up();
            if(failed) continue;
            mark();
        }
    }
    void store() {
        std::unique_lock<std::mutex> guard(lock);
        for(;;) {
            changed.wait(guard,[&]{return busy || counted;});
            if(!busy) return;
            const count at=offered;
            const std::string next=std::move(text);
            guard.unlock();
            bool ok=true;
            try {publish(next);} catch(...) {ok=false;}
            guard.lock();
            busy=false;
            tried=at;
            if(ok) published=at;
            else not_written();
            changed.notify_all();
        }
    }
    void mark_stream(decltype(Batch::kind) kind,int value) {
        Batch b;
        b.kind=kind;
        b.value=value;
        std::lock_guard<std::mutex> guard(lock);
        if(failed) return;
        push(std::move(b)); // also into a full queue
        if(kind==Batch::END) requested=revision; // the result of a stream should not wait
    }
public:
    ExpertStats(const std::string &file,const std::string &model,const std::string &backend,
                const std::string &arch,const std::string &path,int device,bool overlap,
                int moved_block=-1,int first_moved=0,int peer_device=-1,int rollback=7,bool marks=false,
                bool pair_counts=true,const ExpertIdentity &identity={},const std::vector<ExpertPlace> &placed={},
                const std::string &peer_backend={}):
        target(std::filesystem::u8path(file)),
        metadata("\"model\":"+quote(model)+",\"backend\":"+quote(backend)+",\"arch\":"+quote(arch)+
                 ",\"path\":"+quote(path)+",\"device\":"+std::to_string(device)+",\"overlap\":"+(overlap?"true":"false")+",\"pairs\":"+(pair_counts?"true":"false")+
                 (moved_block<0?"":",\"helper\":{\"block\":"+std::to_string(moved_block)+
                  ",\"firstExpert\":"+std::to_string(first_moved)+",\"device\":"+std::to_string(peer_device)+
                  (peer_backend.empty() || peer_backend==backend?"":",\"backend\":"+quote(peer_backend))+"}")+describe(placed)+describe(identity)),
        window(rollback),marked(marks),pairing(pair_counts) {
        check(rollback>=0 && rollback<64);
        const bool mixed=peer_backend!=backend && (peer_backend=="hip" || peer_backend=="cuda" || peer_backend=="sycl");
        check(!file.empty() && device>=0 && (moved_block<0 || (placed.empty() && moved_block<64 && first_moved>0 &&
              first_moved<experts && peer_device>=0 && (mixed || peer_device!=device))));
        if(moved_block>=0) {
            auto &at=away[moved_block];
            for(int e=0;e<experts;e++) at[size_t(e)]=int8_t(e<first_moved?-1:0);
        }
        for(const auto &p:placed) {
            check(p.block>=0 && p.block<64 && !p.experts.empty() && helpers[p.block]<32);
            if(!away.count(p.block)) away[p.block].fill(-1);
            const auto h=int8_t(helpers[p.block]++);
            for(const uint32_t e:p.experts) {
                check(e<uint32_t(experts) && away[p.block][e]<0);
                away[p.block][e]=h;
            }
        }
        if(std::filesystem::exists(target)) throw std::runtime_error("expert profile already exists");
        // Check the same exclusive create and cleanup path before reporting
        // worker readiness. No empty JSON snapshot is exposed to readers.
        publish({},true);
#ifdef _WIN32
        char setting[2]={};
        size_t size_needed=0;
        const bool sample_rows=getenv_s(&size_needed,setting,sizeof(setting),"MNB_EXPERT_ROWS")==0 && setting[0]=='1';
#else
        const char *on=std::getenv("MNB_EXPERT_ROWS");
        const bool sample_rows=on && on[0]=='1' && !on[1];
#endif
        if(sample_rows) {
            auto name=target;
            name+=".rows";
            int error=0;
            rows_out=create(name,error);
            if(!rows_out) throw std::runtime_error(error==EEXIST?"expert sample already exists":"cannot write the expert sample");
            const std::string about="{\"kind\":\"moenet-expert-rows-v2\","+metadata+",\"window\":"+std::to_string(window)+",\"marked\":"+(marked?"true":"false")+"}";
            const auto length=int32_t(about.size());
            put("MOEROWS2",8);
            put(&length,sizeof(length));
            put(about.data(),about.size());
        }
        counter=std::thread([this] {
            consume();
            std::lock_guard<std::mutex> guard(lock);
            counted=true;
            changed.notify_all();
        });
        try {writer=std::thread([this] {store();});}
        catch(...) {
            {
                std::lock_guard<std::mutex> guard(lock);
                stop=true;
                changed.notify_all();
            }
            counter.join();
            close_rows(false);
            throw;
        }
    }
    ~ExpertStats() {
        {
            std::lock_guard<std::mutex> guard(lock);
            stop=true;
            changed.notify_all();
        }
        counter.join();
        writer.join();
        close_rows(!failed && !lost_rows);
    }
    // Something about this batch cannot be trusted: keep what was counted before it,
    // mark the profile incomplete and ignore everything that follows.
    void abandon() {
        current=Batch{};
        std::lock_guard<std::mutex> guard(lock);
        give_up();
    }
    void record(int block,int rows,int topK,const int32_t *ids,double elapsed_ms,const char *phase,
                double main_ms=-1,double overlap_ms=-1) {
        const auto p=phase_name(phase);
        check(block>=0 && block<64 && rows>0 && rows<=16 && topK>0 && topK<=10 && ids &&
              std::isfinite(elapsed_ms) && (elapsed_ms>=0 || (elapsed_ms==-1 && main_ms==-1)));
        check((main_ms==-1 && overlap_ms==-1) ||
              (std::isfinite(main_ms) && std::isfinite(overlap_ms) && overlap_ms>=0 &&
               overlap_ms<=main_ms && overlap_ms<=elapsed_ms));
        check(current.routes.empty() || (current.phase==p && current.rows==rows));
        for(const auto &r:current.routes) check(r.block!=block);
        for(int t=0;t<rows;t++) {
            std::bitset<experts> seen;
            for(int i=0;i<topK;i++) {
                const auto id=ids[t*topK+i];
                check(id>=0 && id<experts && !seen.test(size_t(id)));
                seen.set(size_t(id));
            }
        }
        current.phase=p;
        current.rows=rows;
        current.routes.emplace_back();
        auto &r=current.routes.back();
        r.block=block;
        r.k=topK;
        r.ms=elapsed_ms;
        r.main_ms=main_ms;
        r.overlap_ms=overlap_ms;
        std::copy_n(ids,topK*rows,r.ids.data());
    }
    // The launcher's marks. prompt: number of tokens, 0 if unknown. final: how many
    // positions belong to the text, zero or -1 if unknown.
    void stream_start(int prompt) {mark_stream(Batch::START,prompt);}
    void stream_end(int final) {mark_stream(Batch::END,final);}
    // pos: position of the first row, which streams and kept rows need. prompt as above.
    void batch(int rows,double decode_ms,int rolled_back_rows,const char *phase,int pos=-1,int prompt=0) {
        const auto p=phase_name(phase);
        check(rows>0 && rows<=16 && std::isfinite(decode_ms) && decode_ms>=0 && rolled_back_rows>=0);
        check(current.routes.empty() || (current.phase==p && current.rows==rows));
        current.rows=rows;
        current.phase=p;
        current.rollback=rolled_back_rows;
        current.decode_ms=decode_ms;
        current.pos=pos;
        current.value=prompt;
        Batch next=std::move(current);
        current=Batch{};
        std::lock_guard<std::mutex> guard(lock);
        if(failed) return;
        // Never wait here: this thread runs the model.
        if(queue.size()>=32) {
            ++dropped;
            ++revision;
            lost_rows=true;
            mark();
            if(!warned_drop) {
                warned_drop=true;
                warn("BATCHES_DROPPED this computer is too busy to count every batch");
            }
            return;
        }
        push(std::move(next));
    }
    // Waits until the file shows everything that happened before this call, or one more
    // attempt to write it has failed.
    // Inference tolerates a failed snapshot. A diagnostic must distinguish
    // an attempted write from a complete file for the requested revision.
    bool flush() {
        std::unique_lock<std::mutex> guard(lock);
        const count wanted=revision;
        requested=wanted;
        changed.notify_all();
        changed.wait(guard,[&]{return tried>=wanted || counted;});
        return wanted && published>=wanted && !failed && !dropped;
    }
};
} // namespace mnb
