// A read-only GGUF mapping: just what a moenet segment file needs.
#pragma once
#include "../tensors.hpp"
#include <algorithm>
#include <map>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace mnb {
class Gguf {
    const uint8_t *base=nullptr;
    uint64_t size=0,at=0;

    const uint8_t *take(uint64_t n) {
        if(n>size-at) throw std::runtime_error("truncated GGUF");
        const uint8_t *p=base+at;
        at+=n;
        return p;
    }
    template<class T> T get() {T v; std::memcpy(&v,take(sizeof(T)),sizeof(T)); return v;}
    std::string text() {const auto n=get<uint64_t>(); return std::string(reinterpret_cast<const char *>(take(n)),n);}
    double number(uint32_t type) {
        switch(type) {
            case 0: case 7: return get<uint8_t>();
            case 1: return get<int8_t>();
            case 2: return get<uint16_t>();
            case 3: return get<int16_t>();
            case 4: return get<uint32_t>();
            case 5: return get<int32_t>();
            case 6: return get<float>();
            case 10: return double(get<uint64_t>());
            case 11: return double(get<int64_t>());
            case 12: return get<double>();
            default: throw std::runtime_error("unknown GGUF value type");
        }
    }
public:
    struct Tensor {uint32_t type; uint64_t k,n,m; const uint8_t *data; uint64_t bytes;};
    std::map<std::string,std::vector<double>> values;
    std::map<std::string,std::string> strings;
    std::map<std::string,Tensor> tensors;

    explicit Gguf(const char *path) {
#ifdef _WIN32
        HANDLE f=CreateFileA(path,GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,0,nullptr);
        LARGE_INTEGER n{};
        if(f==INVALID_HANDLE_VALUE || !GetFileSizeEx(f,&n)) throw std::runtime_error("cannot open GGUF");
        HANDLE map=CreateFileMappingA(f,nullptr,PAGE_READONLY,0,0,nullptr);
        CloseHandle(f);
        if(!map) throw std::runtime_error("cannot map GGUF");
        base=static_cast<const uint8_t *>(MapViewOfFile(map,FILE_MAP_READ,0,0,0));
        CloseHandle(map);
        size=uint64_t(n.QuadPart);
#else
        const int f=open(path,O_RDONLY|O_CLOEXEC);
        struct stat s{};
        if(f<0 || fstat(f,&s)) {if(f>=0) ::close(f); throw std::runtime_error("cannot open GGUF");}
        size=uint64_t(s.st_size);
        void *p=mmap(nullptr,size,PROT_READ,MAP_PRIVATE,f,0);
        ::close(f);
        base=p==MAP_FAILED?nullptr:static_cast<const uint8_t *>(p);
#endif
        if(!base) throw std::runtime_error("cannot map GGUF");
        if(get<uint32_t>()!=0x46554747 || get<uint32_t>()<2) throw std::runtime_error("not a GGUF file");
        const auto n_tensors=get<uint64_t>(),n_values=get<uint64_t>();
        for(uint64_t i=0;i<n_values;i++) {
            const std::string key=text();
            const auto type=get<uint32_t>();
            if(type==8) strings[key]=text();
            else if(type==9) {
                const auto item=get<uint32_t>();
                const auto n=get<uint64_t>();
                std::vector<double> v;
                for(uint64_t j=0;j<n;j++) {
                    if(item==8) text();
                    else if(n<=4096) v.push_back(number(item));
                    else number(item);
                }
                if(!v.empty()) values[key]=v;
            } else values[key]={number(type)};
        }
        std::vector<std::pair<std::string,uint64_t>> offsets;
        for(uint64_t i=0;i<n_tensors;i++) {
            const std::string name=text();
            const auto dims=get<uint32_t>();
            if(!dims || dims>4) throw std::runtime_error("invalid GGUF tensor");
            uint64_t ne[4]={1,1,1,1};
            for(uint32_t j=0;j<dims;j++) ne[j]=get<uint64_t>();
            const auto type=get<uint32_t>();
            offsets.push_back({name,get<uint64_t>()});
            if(ne[3]!=1 || ne[0]>1u<<24 || ne[1]>1u<<24 || ne[2]>1u<<16) throw std::runtime_error("invalid GGUF shape");
            tensors[name]={type,ne[0],ne[1],ne[2],nullptr,row_bytes(type,ne[0])*ne[1]*ne[2]};
        }
        const auto a=values.find("general.alignment");
        const uint64_t align=a==values.end()?32:uint64_t(a->second[0]);
        if(!align || align>1u<<20) throw std::runtime_error("invalid GGUF alignment");
        const uint64_t start=(at+align-1)/align*align;
        for(const auto &o: offsets) {
            auto &t=tensors[o.first];
            if(start>size || o.second>size-start || t.bytes>size-start-o.second) throw std::runtime_error("GGUF tensor outside the file");
            t.data=base+start+o.second;
        }
    }
    ~Gguf() {
#ifdef _WIN32
        if(base) UnmapViewOfFile(base);
#else
        if(base) munmap(const_cast<uint8_t *>(base),size);
#endif
    }
    Gguf(const Gguf &)=delete;
    Gguf &operator=(const Gguf &)=delete;

    double value(const std::string &key,int64_t index=0) const {
        const auto i=values.find("nemochonk."+key);
        if(i==values.end()) throw std::runtime_error("missing GGUF value "+key);
        if(i->second.size()==1) return i->second[0];
        if(index<0 || uint64_t(index)>=i->second.size()) throw std::runtime_error("short GGUF list "+key);
        return i->second[size_t(index)];
    }
    bool has(const std::string &key) const {return values.count("nemochonk."+key)>0;}
    void release(const Tensor &t) const { // drop the pages again after an upload
#ifndef _WIN32
#ifdef __APPLE__
        const uintptr_t page=uintptr_t(getpagesize()), // 16 KiB on Apple Silicon
#else
        const uintptr_t page=4096,
#endif
            a=(uintptr_t(t.data)+page-1)/page*page,b=(uintptr_t(t.data)+t.bytes)/page*page;
        if(b>a) madvise(reinterpret_cast<void *>(a),b-a,MADV_DONTNEED);
#else
        (void)t;
#endif
    }
};

// The model sizes and blocks first..last. `layers` must outlive the result.
inline mnb_segment_desc describe(const Gguf &g,int first,int last,std::vector<mnb_layer> &layers,bool flash=false) {
    const auto arch=g.strings.find("general.architecture"),space=g.strings.find("nemochonk.router_bias_space");
    if(arch==g.strings.end() || arch->second!="nemochonk") throw std::runtime_error("expected a NemoChonk GGUF");
    if(space==g.strings.end() || space->second!=(flash?"logit":"score") || g.value("expert_gating_func")!=2 ||
       g.value("expert_shared_count")!=1 || g.value("expert_weights_norm")!=1)
        throw std::runtime_error("unsupported NemoChonk router");
    const auto u=[&](const char *key) {
        const double v=g.value(key);
        if(v<1 || v>1u<<24) throw std::runtime_error(std::string("invalid GGUF value ")+key);
        return uint32_t(v);
    };
    layers.clear();
    mnb_segment_desc d{};
    d.struct_size=sizeof(d);
    d.parts=MNB_PART_LAYERS|(flash?MNB_PART_LOGIT_ROUTER_V1:0);
    d.width=u("embedding_length"); d.streams=u("hyper_connection.count");
    d.heads=uint32_t(g.value("attention.head_count",first)); d.head_dim=u("attention.key_length");
    if(g.value("attention.value_length")!=d.head_dim) throw std::runtime_error("unsupported attention sizes");
    d.index_heads=u("attention.indexer.head_count"); d.index_dim=u("attention.indexer.key_length");
    d.index_top_k=u("attention.indexer.top_k");
    d.rnn_heads=u("ssm.group_count"); d.rnn_key=u("ssm.state_size"); d.rnn_value=u("ssm.inner_size")/d.rnn_heads;
    d.rnn_steps=3; d.rnn_conv=u("ssm.conv_kernel"); // three update steps are fixed in this architecture
    d.experts=u("expert_count"); d.experts_used=u("expert_used_count"); d.latent=u("moe_latent_size");
    d.rms_eps=float(g.value("attention.layer_norm_rms_epsilon")); d.norm_eps=float(g.value("attention.layer_norm_epsilon"));
    d.expert_scale=float(g.value("expert_weights_scale"));
    d.relu_clamp=16;
    d.decay_min=g.has("ssm.decay_min")?float(g.value("ssm.decay_min")):0;
    const auto same=[](uint32_t &slot,double v) {
        if(slot && slot!=uint32_t(v)) throw std::runtime_error("blocks differ in width");
        slot=uint32_t(v);
    };
    for(int b=first;b<=last;b++) {
        const double dense=g.value("feed_forward_length",b),routed=g.value("expert_feed_forward_length",b);
        if(dense>0) same(d.dense_width,dense);
        if(routed>0) same(d.expert_width,routed);
        layers.push_back({b,g.value("attention.head_count_kv",b)>0?MNB_MIXER_ATTENTION:MNB_MIXER_RECURRENT,
            routed>0?MNB_FFN_ROUTED:dense>0?MNB_FFN_DENSE:MNB_FFN_NONE,0});
    }
    d.layers=layers.data();
    d.n_layers=uint32_t(layers.size());
    return d;
}

inline mnb_tensor upload(const char *name,int32_t block,const Gguf::Tensor &t) {
    mnb_tensor u{};
    u.struct_size=sizeof(u); u.type=t.type; u.block=block; u.name=name;
    u.k=t.k; u.n=t.n; u.m=t.m; u.data=t.data; u.bytes=t.bytes;
    return u;
}

// The move preflight and the upload must identify the same unique file.
inline const Gguf &tensor_source(const std::vector<const Gguf *> &files,const std::string &id) {
    const Gguf *from=nullptr;
    for(const Gguf *g: files) if(g->tensors.count(id)) {
        if(from) throw std::runtime_error("tensor in two files: "+id);
        from=g;
    }
    if(!from) throw std::runtime_error("missing tensor "+id);
    return *from;
}

// Calls add(mnb_tensor) for every tensor of the blocks, each from the file that has it.
template<class F> void each_tensor(const std::vector<const Gguf *> &files,const mnb_segment_desc &d,F add) {
    for(uint32_t i=0;i<d.n_layers;i++) for(const Shape &s: block_tensors(d,d.layers[i])) {
        const std::string id="blk."+std::to_string(d.layers[i].block)+"."+s.name;
        const auto &from=tensor_source(files,id);
        const auto &t=from.tensors.at(id);
        add(upload(s.name,d.layers[i].block,t));
        from.release(t);
    }
}
} // namespace mnb
