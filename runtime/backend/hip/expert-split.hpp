// Host-side staging for a same-machine HIP expert split. The device owns
// packed matrices, only the selected latent rows and their products record
// a round trip through host memory. Keep this logic GPU-independent so
// byte ranges and job ordering can be tested on every supported host.
#pragma once
#include "../tensors.hpp"
#include <algorithm>
#include <vector>

namespace mnb {
// The router stays on the owner. Only the two projections use shared
// staging, so accept the exact score-space Nano and logit-space Flash
// geometries independently. Older callers may use unaligned Flash cuts.
inline bool split_geometry(const mnb_segment_desc &d,uint32_t first) {
    if(!first || first>=d.experts || d.experts!=512 || d.experts_used!=10 || !d.max_rows || d.max_rows>16) return false;
    if(d.parts==(MNB_PART_LAYERS|MNB_PART_LOGIT_ROUTER_V1))
        return d.latent==1536 && d.expert_width==7168;
    return d.parts==MNB_PART_LAYERS && d.width==3072 && d.streams==3 &&
           d.latent==768 && d.expert_width==4096 && first%32==0;
}

inline bool projection(const char *name) {
    return !std::strcmp(name,"ffn_up_exps.weight") || !std::strcmp(name,"ffn_down_exps.weight");
}

// Called after check_tensor has validated the full, mapped input.
inline mnb_tensor expert_range(const mnb_tensor &full,uint32_t first,uint32_t count) {
    if(!full.data || !full.name || !projection(full.name) || !full.m || !count ||
       first>=full.m || count>full.m-first || full.type!=MNB_MXFP4 ||
       full.bytes%full.m!=0 || full.bytes/full.m!=row_bytes(full.type,full.k)*full.n)
        throw std::runtime_error("invalid expert tensor range");
    mnb_tensor t=full;
    const uint64_t bytes=full.bytes/full.m;
    t.m=count; t.bytes=bytes*count;
    t.data=static_cast<const uint8_t *>(full.data)+uint64_t(first)*bytes;
    return t;
}

// Submit from one host thread. The caller records the input dependency
// before either branch starts. A split may wait on host-side packing, so
// enqueue independent mixer work first in that case. Queue selection and
// scratch selection use the same flag, restored even on submission errors.
template<class Main,class Experts,class Join,class Drain>
inline void enqueue_experts(bool split,bool &issuing,Main main_path,Experts expert_path,Join join,Drain drain) {
    if(issuing) throw std::runtime_error("nested HIP expert submission");
    try {
        if(split) main_path();
        issuing=true;
        expert_path();
        issuing=false;
        if(!split) main_path();
        join();
    } catch(...) {
        issuing=false;
        drain();
        throw;
    }
}

// Select exactly one side for each original slot. For the two compacted
// batches, latent rows are expanded by job, so both matrix products use the
// same job index. Scatter outputs before the normal device reduction.
template<class Run,class Finish>
inline std::vector<float> split_products(const std::vector<float> &latent,const std::vector<int32_t> &ids,
        uint32_t width,uint32_t top,uint32_t experts,uint32_t first,Run run,Finish finish) {
    if(!width || !top || !first || first>=experts || top>experts || ids.empty() ||
       ids.size()%top || latent.size()!=ids.size()/top*width)
        throw std::runtime_error("invalid split expert input");
    for(size_t j=0;j<ids.size();j++)
        if(uint32_t(ids[j])>=experts || (j%top && ids[j]<=ids[j-1]))
            throw std::runtime_error("invalid expert slot");
    std::vector<float> merged(ids.size()*width);
    struct Side {
        std::vector<int32_t> matrix;
        std::vector<size_t> slots;
        std::vector<float> batch;
    } sides[2];
    // Let a stream-based caller submit both devices before waiting for
    // either of them. All slot vectors remain valid through both joins.
    for(bool peer: {false,true}) {
        auto &[matrix,slots,batch]=sides[peer];
        for(size_t j=0;j<ids.size();j++) if((uint32_t(ids[j])>=first)==peer) {
            slots.push_back(j);
            matrix.push_back(ids[j]-int32_t(peer?first:0));
            const float *x=latent.data()+(j/top)*width;
            batch.insert(batch.end(),x,x+width);
        }
        if(slots.empty()) continue;
        run(peer,matrix,batch);
    }
    for(bool peer: {false,true}) {
        auto &slots=sides[peer].slots;
        if(slots.empty()) continue;
        auto &batch=sides[peer].batch;
        finish(peer,batch);
        if(batch.size()!=slots.size()*width) throw std::runtime_error("invalid split expert outputs");
        for(size_t j=0;j<slots.size();j++)
            std::copy_n(batch.data()+j*width,width,merged.data()+slots[j]*width);
    }
    return merged;
}

// Synchronous API used by the portable reference checks.
template<class Run>
inline std::vector<float> split_products(const std::vector<float> &latent,const std::vector<int32_t> &ids,
        uint32_t width,uint32_t top,uint32_t experts,uint32_t first,Run run) {
    return split_products(latent,ids,width,top,experts,first,run,[](bool,std::vector<float>&){});
}
} // namespace mnb
