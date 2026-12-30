// The native segment worker. It speaks the same pipe protocol as
// runtime/wan/segment.cpp and accepts the same arguments, but computes with a
// backend library instead of llama.cpp.
#include "gguf.hpp"
#include "library.hpp"
#include "../../wan/segment-context.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace {
using namespace moenet_native;
void require(bool ok,const char *why) {if(!ok) throw std::runtime_error(why);}
std::string env(const char *name) {const char *v=std::getenv(name); return v?v:"";}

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
bool finite(const std::vector<float> &v,size_t n) {
    for(size_t i=0;i<n;i++) if(!std::isfinite(v[i])) return false;
    return true;
}

std::string quoted(const std::string &s) {
    std::string q="\"";
    for(const char c: s) if(c=='"' || c=='\\') {q+='\\'; q+=c;} else q+=uint8_t(c)<32 || uint8_t(c)>126?'?':c;
    return q+"\"";
}
// One JSON object with every usable device of the libraries next to this program. For the
// launcher, which matches native and Vulkan devices by their PCI address.
int list_devices() {
    std::string out="{\"kind\":\"moenet-native-info-v1\",\"backends\":[",comma;
    for(const char *name: {"hip","cuda","sycl"}) {
        const mnb::Library lib(name);
        std::string error=lib.why,devices;
        if(lib) try {
            for(int i=0;i<lib.device_count();i++) {
                const auto d=mnb::query(lib,i);
                char at[32]={};
                const bool known=lib.device_location && !lib.device_location(i,at,sizeof(at));
                std::string paths;
                for(const char c: std::string(d.paths)) paths+=c==','?std::string("\",\""):std::string(1,c);
                devices+=(i?",":"")+std::string("{\"index\":")+std::to_string(i)+",\"name\":"+quoted(d.name)+",\"arch\":"+quoted(d.arch)+
                    ",\"driver\":"+quoted(d.driver)+",\"paths\":[\""+paths+"\"],\"deviceId\":"+(known?quoted(at):"null")+
                    ",\"freeBytes\":"+std::to_string(d.memory_free)+",\"totalBytes\":"+std::to_string(d.memory_total)+"}";
            }
        } catch(const std::exception &e) {error=e.what(); devices.clear();}
        out+=comma+"{\"backend\":\""+name+"\",\"error\":"+(error.empty()?"null":quoted(error))+",\"devices\":["+devices+"]}";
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

void serve(const mnb::Session &s,const mnb_segment_desc &d,const Slice &part,bool cpu,const Final *tail) {
    const int rows_limit=int(d.max_rows),drafts=int(d.max_rollback),capacity=int(d.capacity);
    const int first=part.first(),prefix=warm_prefix(capacity);
    const size_t width=size_t(d.width)*d.streams;
    std::vector<float> in(rows_limit*width),out(rows_limit*width);
    const uint64_t bytes=s.memory().state;
    const bool ahead=send_ahead(); // the backend's rollback window spans batches by itself
    const uint32_t flags=uint32_t(cpu)|(ahead?cross_batch:0)|(tail?normalized_reply:0)|(rows_limit!=8?uint32_t(rows_limit)<<8:0)|(drafts!=3?uint32_t(drafts)<<16:0);
    const uint32_t ready[]={0x33474452u,uint32_t(part.end-part.begin),d.capacity,flags,uint32_t(bytes),uint32_t(bytes>>32)};
    send_all(ready,sizeof(ready));
    require(!std::fflush(stdout),"ready failed");

    const bool timing=!env("MOENET_GPU_TIMING").empty();
    uint32_t last=0;
    int end=0,previous=0;
    for(;;) {
        uint32_t h[4];
        const size_t n=std::fread(h,1,sizeof(h),stdin);
        if(!n && std::feof(stdin) && !std::ferror(stdin)) return;
        int pos=0,rows=0;
        require(n==sizeof(h) && h[1]>last && h[2]==uint32_t(first) && decode_window(h[0],h[3],capacity,pos,rows),
                "invalid segment header, sequence, position or batch size");
        require(rows<=rows_limit,"strict GPU tile exceeded");
        const bool seed=warm_seed(prefix,last,h[1],end,previous,pos,rows,rows_limit);
        const int back=end-pos;
        require(pos==0 || seed || (previous>0 && back>=0 && back<=drafts && (ahead || back<previous)),
                "segment position skips or exceeds retained history");
        const size_t count=size_t(rows)*width;
        require(std::fread(in.data(),sizeof(float),count,stdin)==count,"truncated segment payload");
        const auto start=std::chrono::steady_clock::now();
        require(finite(in,count),"nonfinite segment input");
        if(pos==0) s.ok(s.lib.segment_reset(s.seg));
        else if(seed) s.ok(s.lib.segment_seek(s.seg,uint32_t(pos)));
        else if(back) s.ok(s.lib.segment_rollback(s.seg,uint32_t(pos)));
        s.decode(uint32_t(pos),uint32_t(rows),in.data(),out.data());
        require(finite(out,count),"invalid segment output");
        size_t produced=count;
        if(tail) {
            tail->apply(out.data(),size_t(rows));
            produced=size_t(rows)*d.width;
            require(finite(out,produced),"invalid segment output");
        }
        if(timing) std::fprintf(stderr,"MOENET_GPU_SEGMENT %u %d %d %.3f\n",h[1],pos,rows,
            std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());
        send_all(h,sizeof(h));
        send_all(out.data(),produced*sizeof(float));
        require(!std::fflush(stdout),"reply failed");
        end=pos+rows;
        previous=rows;
        last=h[1];
    }
}

int run(int argc,char **argv) {
    if(argc==2 && std::string_view(argv[1])=="--devices") return list_devices();
    require(argc>=5,"usage: moenet-segment GGUF Vulkan<N> threads blockList [moreGGUF ...]");
    const std::string_view device(argv[2]);
    const std::string want=env("MNB_BACKEND");
    // Everything but a strict GPU worker belongs to the llama.cpp worker.
    if(want=="vulkan" || env("MOENET_STRICT_GPU").empty()) return run_vulkan(argv);
    require(device==env("MOENET_STRICT_GPU") && device.substr(0,6)=="Vulkan","strict worker device mismatch");
    const int vulkan=natural(device.substr(6),"invalid device");
    const int threads=natural(argv[3],"invalid thread count");
    const Slice part=parse_slice(argv[4]);
    const bool layered=layer_files();
    const int inputs=layered?part.end-part.begin:part.files();
    require(argc-4==inputs,layered?"expected one file per routed layer":"expected one file per intersected V4 shard");

    const bool normalized=return_head();
    const char *tail=std::getenv("MOENET_TAIL_GGUF");
    require(normalized?part.end==route_count && tail && *tail:!tail,"return head requires a strict final worker and tail GGUF");
    if(tail) for(int i=0;i<inputs;i++) require(std::string_view(tail)!=argv[i==0?1:4+i],"tail requires a separate GGUF");

    std::unique_ptr<mnb::Library> lib;
    for(const std::string &name: want.empty()?std::vector<std::string>{"hip","cuda","sycl"}:std::vector<std::string>{want}) {
        auto candidate=std::make_unique<mnb::Library>(name);
        if(*candidate && candidate->device_count()>0) {lib=std::move(candidate); break;}
        if(!want.empty()) throw std::runtime_error(name+" backend: "+(*candidate?"no supported device":candidate->why));
    }
    if(!lib) return run_vulkan(argv);
    const bool cpu=want=="cpu";
    const int index=cpu?0:native_device(vulkan,lib->device_count());
    const auto info=mnb::query(*lib,index);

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
    // With a tail, the dense blocks 38 and 39 simply follow in the same segment.
    std::vector<mnb_layer> layers;
    auto d=mnb::describe(*views[0],part.first(),tail?39:part.last(),layers);
    if(tail) final_step=std::make_unique<Final>(*views.back(),d);
    d.capacity=uint32_t(context_size());
    const std::string rows=env("MOENET_GPU_ROWS");
    require(rows.empty() || rows=="8" || (rows=="16" && d.capacity<=uint32_t(max_context)/2),
            "MOENET_GPU_ROWS must be 8 or 16 and fit the context");
    d.max_rows=rows=="16"?16:8;
    d.max_rollback=uint32_t(gpu_drafts());

    // The CPU reference needs more than the launcher's two threads.
    const std::string path=env("MNB_PATH");
    mnb::Session s(*lib,index,path.c_str(),cpu?0:threads);
    std::fprintf(stderr,"MOENET_GPU_DEVICE %s %s (native %s %d, path %s)\n",argv[2],info.name,lib->backend_name(),index,lib->path(s.dev));
    s.create(d);
    mnb::each_tensor(views,d,[&](const mnb_tensor &t) {s.ok(lib->segment_tensor(s.seg,&t));});
    s.ok(lib->segment_finish(s.seg));
    s.ok(lib->segment_warm(s.seg));
    const auto m=s.memory();
    std::fprintf(stderr,"MOENET_GPU_SLICE %d %d WEIGHT_BYTES %llu CACHE_BYTES %llu\n",part.first(),part.last(),
        static_cast<unsigned long long>(m.weights),static_cast<unsigned long long>(m.state));
    std::fprintf(stderr,"MOENET_GPU_MEMORY WEIGHTS %llu STATE %llu SCRATCH %llu HOST %llu\n",static_cast<unsigned long long>(m.weights),
        static_cast<unsigned long long>(m.state),static_cast<unsigned long long>(m.scratch),static_cast<unsigned long long>(m.host));
    serve(s,d,part,cpu,final_step.get());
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
