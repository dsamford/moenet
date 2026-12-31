// Local suffix binding shared by the Nano and Flash segment launchers.
#pragma once
#include "gguf.hpp"
#include "../hip/expert-split.hpp"
#include <charconv>
#include <string_view>

namespace mnb {
struct ExpertMove {
    int block,first,target;
    std::string pci;
};

inline bool expert_pci(std::string_view pci) {
    if(pci.size()!=12) return false;
    for(size_t i=0;i<pci.size();i++) {
        const char c=pci[i];
        if(i==4 || i==7 ? c!=':' : i==10 ? c!='.' : i==11 ? c<'0' || c>'7' :
           !((c>='0'&&c<='9') || (c>='a'&&c<='f'))) return false;
    }
    return true;
}

// Both model maps end with an exclusive sentinel. A block in the slice
// may still be dense, or belong to the tail, so check the routed IDs too.
template<size_t N>
inline ExpertMove expert_move(std::string_view encoded,int begin,int end,const int (&blocks)[N]) {
    const auto field=[&]{
        int v=-1;
        const auto r=std::from_chars(encoded.data(),encoded.data()+encoded.size(),v);
        if(r.ec!=std::errc{} || v<0 || encoded.front()=='-' || r.ptr==encoded.data()+encoded.size() || *r.ptr!=',')
            throw std::runtime_error("invalid MNB_HIP_EXPERT_MOVE");
        encoded.remove_prefix(size_t(r.ptr-encoded.data())+1);
        return v;
    };
    const int block=field(),first=field(),target=field();
    if(block<begin || block>end || !std::binary_search(blocks,blocks+N-1,block) ||
       first<=0 || first>=512 || first%32!=0 || target>=65535 || !expert_pci(encoded))
        throw std::runtime_error("invalid HIP expert move");
    return {block,first,target,std::string(encoded)};
}

// Check the actual mapped matrices before opening a helper. Ordinary Nano
// segments may still use quantizations that cannot be partitioned here.
inline void check_expert_projections(int block,const mnb_segment_desc &d,const std::vector<const Gguf *> &files) {
    for(const char *name: {"ffn_up_exps.weight","ffn_down_exps.weight"}) {
        const auto key="blk."+std::to_string(block)+"."+name;
        const auto t=upload(name,block,tensor_source(files,key).tensors.at(key));
        if(t.type!=MNB_MXFP4) throw std::runtime_error("expert moves require MXFP4 projections");
        check_tensor(d,&t);
    }
}
inline void check_move_weights(const ExpertMove &move,const mnb_segment_desc &d,const std::vector<const Gguf *> &files) {
    if(!split_geometry(d,uint32_t(move.first))) throw std::runtime_error("unsupported HIP split geometry");
    check_expert_projections(move.block,d,files);
}

inline void check_move_devices(const ExpertMove &move,bool flash,const mnb_device_info &owner,
                               const mnb_device_info &candidate,const char *path,const char *from,const char *to) {
    if(!from[0] || move.pci==from || move.pci!=to || !owner.arch[0] || std::strcmp(owner.arch,candidate.arch))
        throw std::runtime_error("expert move GPU identity mismatch");
    if(!flash && !(owner.flags & candidate.flags & MNB_HAS_NANO_EXPERT_SPLIT_V1))
        throw std::runtime_error("Nano expert moves require an updated HIP library");
    if(!path || !*path || (","+std::string(candidate.paths)+",").find(","+std::string(path)+",")==std::string::npos)
        throw std::runtime_error("expert move GPU path mismatch");
}
} // namespace mnb
