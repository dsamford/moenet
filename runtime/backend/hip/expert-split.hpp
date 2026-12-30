// Host-side staging for a same-machine HIP expert split. The device owns
// packed matrices, only the selected latent rows and their products record
// a round trip through host memory. Keep this logic GPU-independent so
// byte ranges and job ordering can be tested on every supported host.
#pragma once
#include "../tensors.hpp"
#include <algorithm>
#include <vector>

namespace mnb {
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

// Select exactly one side for each original slot. For the two compacted
// batches, latent rows are expanded by job, so both matrix products use the
// same job index. Scatter outputs before the normal device reduction.
template<class Run>
inline std::vector<float> split_products(const std::vector<float> &latent,const std::vector<int32_t> &ids,
        uint32_t width,uint32_t top,uint32_t experts,uint32_t first,Run run) {
    if(!width || !top || !first || first>=experts || top>experts || ids.empty() ||
       ids.size()%top || latent.size()!=ids.size()/top*width)
        throw std::runtime_error("invalid split expert input");
    for(size_t j=0;j<ids.size();j++)
        if(uint32_t(ids[j])>=experts || (j%top && ids[j]<=ids[j-1]))
            throw std::runtime_error("invalid expert slot");
    std::vector<float> merged(ids.size()*width);
    for(bool peer: {false,true}) {
        std::vector<int32_t> matrix;
        std::vector<size_t> slots;
        std::vector<float> batch;
        for(size_t j=0;j<ids.size();j++) if((uint32_t(ids[j])>=first)==peer) {
            slots.push_back(j);
            matrix.push_back(ids[j]-int32_t(peer?first:0));
            const float *x=latent.data()+(j/top)*width;
            batch.insert(batch.end(),x,x+width);
        }
        if(slots.empty()) continue;
        run(peer,matrix,batch);
        if(batch.size()!=slots.size()*width) throw std::runtime_error("invalid split expert outputs");
        for(size_t j=0;j<slots.size();j++)
            std::copy_n(batch.data()+j*width,width,merged.data()+slots[j]*width);
    }
    return merged;
}
} // namespace mnb
