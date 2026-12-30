// Checked native-only Flash geometry. Keep the released Nano Slice and
// llama.cpp build independent of the additional GGUF block map.
#pragma once
#include "gguf.hpp"
#include <charconv>
#include <string_view>

namespace mnb {
static constexpr int flash_blocks[]={3,4,5,7,8,9,11,12,13,15,16,17,19,20,21,23,24,25,
    27,28,29,30,32,33,34,36,37,38,40,41,42,44,45,46,48,49,50}; // exclusive sentinel
static constexpr int flash_attention[]={3,7,11,15,19,23,27,32,36,40,44,48};
static constexpr int flash_count=36;
static_assert(sizeof(flash_blocks)/sizeof(int)==flash_count+1);

struct FlashSlice {
    int begin,end;
    int first() const {return flash_blocks[begin];}
    int last() const {return flash_blocks[end]-1;}
};
inline FlashSlice flash_slice(std::string_view ids) {
    int begin=-1,end=0;
    for(;;) {
        int block=-1;
        const auto r=std::from_chars(ids.data(),ids.data()+ids.size(),block);
        if(r.ec!=std::errc{} || ids.empty() || ids[0]<'1' || ids[0]>'9')
            throw std::runtime_error("invalid Flash block");
        if(begin<0) {
            while(end<flash_count && flash_blocks[end]!=block) ++end;
            begin=end;
        }
        if(end>=flash_count || flash_blocks[end]!=block)
            throw std::runtime_error("expected consecutive Flash routed blocks");
        ++end;
        ids.remove_prefix(size_t(r.ptr-ids.data()));
        if(ids.empty()) return {begin,end};
        if(ids.front()!=',') throw std::runtime_error("invalid Flash block list");
        ids.remove_prefix(1);
    }
}

// Called before allocating any weights. Authentication and payload checksums
// remain the launcher's responsibility. Only the split text trunk is accepted.
inline void validate_flash(const Gguf &g) {
    const auto check=[](bool ok) {if(!ok) throw std::runtime_error("wrong Flash model geometry");};
    const auto eq=[&](const char *key,double expected) {check(g.value(key)==expected);};
    eq("block_count",52); eq("context_length",1048576); eq("embedding_length",5632);
    eq("hyper_connection.count",3); eq("vocab_size",262144);
    eq("attention.head_count",32); eq("attention.key_length",256); eq("attention.value_length",256);
    eq("attention.indexer.head_count",8); eq("attention.indexer.key_length",128);
    eq("attention.indexer.top_k",2048); eq("attention.layer_norm_rms_epsilon",1e-5f);
    eq("attention.layer_norm_epsilon",1e-6f);
    eq("ssm.group_count",40); eq("ssm.state_size",128); eq("ssm.inner_size",2560);
    eq("ssm.conv_kernel",4); eq("ssm.decay_min",-20);
    eq("expert_count",512); eq("expert_used_count",10); eq("expert_weights_scale",3.16f);
    eq("moe_latent_size",1536);
    for(int b=0;b<52;b++) {
        const bool routed=std::binary_search(flash_blocks,flash_blocks+flash_count,b);
        const bool attn=std::binary_search(flash_attention,flash_attention+12,b);
        check(g.value("attention.head_count_kv",b)==(attn?1:0));
        check(g.value("feed_forward_length",b)==(b<=1 || b>=50?22528:0));
        check(g.value("expert_feed_forward_length",b)==(routed?7168:0));
    }
    std::vector<mnb_layer> layers;
    describe(g,3,49,layers,true); // reject other architectures and score-space selection
}

struct FlashMove {
    int block,first,target;
    std::string pci;
};
inline FlashMove flash_move(std::string_view encoded,int begin,int end) {
    const auto field=[&]{
        int v=-1;
        const auto r=std::from_chars(encoded.data(),encoded.data()+encoded.size(),v);
        if(r.ec!=std::errc{} || v<0 || encoded.front()=='-' || r.ptr==encoded.data()+encoded.size() || *r.ptr!=',')
            throw std::runtime_error("invalid MNB_HIP_EXPERT_MOVE");
        encoded.remove_prefix(size_t(r.ptr-encoded.data())+1);
        return v;
    };
    const int block=field(),first=field(),target=field();
    if(block<begin || block>end || !std::binary_search(flash_blocks,flash_blocks+flash_count,block) ||
       first<=0 || first>=512 || first%32!=0 || encoded.size()!=12)
        throw std::runtime_error("invalid Flash expert move");
    for(size_t i=0;i<encoded.size();i++) {
        const char c=encoded[i];
        if(i==4 || i==7 ? c!=':' : i==10 ? c!='.' : !((c>='0'&&c<='9') || (c>='a'&&c<='f')))
            throw std::runtime_error("invalid Flash move device identity");
    }
    return {block,first,target,std::string(encoded)};
}
} // namespace mnb
