// The tensors of one block, by name and shape. Shared by the host and by
// backends written in C++. Header only, no dependencies.
#pragma once
#include "moenet_backend.h"
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace mnb {
struct Shape {
    const char *name;
    uint64_t k, n, m;
    bool quantized; // may be Q8_0 (or MXFP4 for experts); otherwise only F32, F16 or BF16
};

inline std::vector<Shape> block_tensors(const mnb_segment_desc &d, const mnb_layer &l) {
    const uint64_t E=d.width, S=d.streams;
    std::vector<Shape> t={{"attn_norm.weight",E,1,1,false},{"hc_attn_read.weight",S,1,1,false},
        {"hc_attn_write.weight",S,1,1,false},{"hc_attn_mix.weight",S,S,1,false}};
    const auto add=[&](std::vector<Shape> more) {t.insert(t.end(),more.begin(),more.end());};
    if(l.mixer==MNB_MIXER_ATTENTION) {
        const uint64_t A=uint64_t(d.heads)*d.head_dim, I=d.index_dim;
        add({{"attn_q.weight",E,A,1,true},{"attn_k.weight",E,d.head_dim,1,true},{"attn_v.weight",E,d.head_dim,1,true},
             {"attn_output.weight",A,E,1,true},{"indexer.attn_k.weight",E,I,1,true},
             {"indexer.attn_q_b.weight",E,I*d.index_heads,1,true},{"indexer.proj.weight",E,d.index_heads,1,true},
             {"indexer.k_norm.weight",I,1,1,false},{"indexer.k_norm.bias",I,1,1,false},
             {"indexer.q_norm.weight",E,1,1,false},{"indexer.q_norm.bias",E,1,1,false}});
    } else {
        const uint64_t H=d.rnn_heads, D=d.rnn_key*H, V=d.rnn_value*H, R=d.rnn_steps;
        add({{"attn_q.weight",E,D,1,true},{"attn_k.weight",E,D*R,1,true},{"attn_v.weight",E,V*R,1,true},
             {"attn_output.weight",V,E,1,true},{"attn_gate.weight",E,V,1,true},{"ssm_alpha.weight",E,H,1,true},
             {"ssm_beta.weight",E,H*R,1,true},{"ssm_conv1d.weight",d.rnn_conv,D+R*(D+V),1,false},
             {"ssm_a.weight",H,1,1,false},{"ssm_dt.bias",H,1,1,false},{"ssm_norm.weight",V,1,1,false}});
    }
    if(l.ffn!=MNB_FFN_NONE)
        add({{"ffn_norm.weight",E,1,1,false},{"hc_ffn_read.weight",S,1,1,false},{"hc_ffn_write.weight",S,1,1,false},
             {"hc_ffn_mix.weight",S,S,1,false}});
    if(l.ffn==MNB_FFN_DENSE)
        add({{"ffn_up.weight",E,d.dense_width,1,true},{"ffn_down.weight",d.dense_width,E,1,true}});
    if(l.ffn==MNB_FFN_ROUTED) {
        const uint64_t L=d.latent, F=d.expert_width, X=d.experts;
        add({{"hc_moe_read.weight",S,1,1,false},{"ffn_pre_exp_norm.weight",E,1,1,false},{"ffn_gate_inp.weight",E,X,1,true},
             {"exp_probs_b.bias",X,1,1,false},{"ffn_latent_down.weight",E,L,1,true},{"ffn_latent_up.weight",L,E,1,true},
             {"ffn_routed_norm.weight",L,1,1,false},{"ffn_up_exps.weight",L,F,X,true},{"ffn_down_exps.weight",F,L,X,true},
             {"ffn_up_shexp.weight",E,F,1,true},{"ffn_down_shexp.weight",F,E,1,true}});
    }
    return t;
}

inline uint64_t row_bytes(uint32_t type, uint64_t k) {
    const bool blocks=k%32==0;
    switch(type) {
        case MNB_F32: return 4*k;
        case MNB_F16: case MNB_BF16: return 2*k;
        case MNB_Q8_0: return blocks?k/32*34:0;
        case MNB_MXFP4: return blocks?k/32*17:0;
        default: return 0;
    }
}

// most: what the backend offers in mnb_rows_v1, if it has it.
inline void check_desc(const mnb_segment_desc *d,uint32_t most=MNB_MAX_ROWS) {
    const auto need=[](bool ok,const char *why) {if(!ok) throw std::runtime_error(why);};
    need(d && d->struct_size>=sizeof(mnb_segment_desc),"segment description too small");
    need((d->parts & ~MNB_PART_LOGIT_ROUTER_V1)==MNB_PART_LAYERS,"this backend runs layers only");
    need(d->layers && d->n_layers>0,"no layers");
    need(d->max_rows>=1 && d->max_rows<=most && d->max_rollback<=MNB_MAX_ROLLBACK,"invalid rows or rollback");
    need(d->capacity>=d->max_rows && d->capacity<=1u<<20,"invalid capacity");
    need(d->width && d->width%32==0 && d->streams,"invalid width");
    for(uint32_t i=0;i<d->n_layers;i++) {
        const auto &l=d->layers[i];
        need(i==0 || l.block==d->layers[i-1].block+1,"blocks are not consecutive");
        need(l.mixer==MNB_MIXER_ATTENTION || l.mixer==MNB_MIXER_RECURRENT,"unknown mixer");
        need(l.ffn<=MNB_FFN_ROUTED,"unknown feed-forward part");
        if(l.mixer==MNB_MIXER_ATTENTION) need(d->heads && d->head_dim && d->index_heads && d->index_dim && d->index_top_k,"invalid attention sizes");
        else need(d->rnn_heads && d->rnn_key && d->rnn_value && d->rnn_steps && d->rnn_conv,"invalid recurrent sizes");
        if(l.ffn==MNB_FFN_ROUTED) need(d->experts_used && d->experts_used<=d->experts && d->latent && d->expert_width,"invalid expert sizes");
        if(l.ffn==MNB_FFN_DENSE) need(d->dense_width,"invalid dense width");
    }
}

// What the first machine of a border layer loads of that block, besides its experts.
inline std::vector<Shape> border_tensors(const mnb_segment_desc &d) {
    const uint64_t E=d.width;
    return {{"hc_moe_read.weight",d.streams,1,1,false},{"ffn_pre_exp_norm.weight",E,1,1,false},
        {"ffn_gate_inp.weight",E,d.experts,1,true},{"exp_probs_b.bias",d.experts,1,1,false},{"ffn_latent_down.weight",E,d.latent,1,true}};
}

// Validates one upload. Returns its shape entry. `border`: the block of border_tensors(), or -1.
inline Shape check_tensor(const mnb_segment_desc &d, const mnb_tensor *t, int32_t border=-1) {
    if(!t || t->struct_size<sizeof(mnb_tensor) || !t->name || !t->data) throw std::runtime_error("invalid tensor");
    std::vector<Shape> known;
    for(uint32_t i=0;i<d.n_layers;i++) if(d.layers[i].block==t->block) known=block_tensors(d,d.layers[i]);
    if(border>=0 && t->block==border) known=border_tensors(d);
    if(!known.empty()) {
        for(const Shape &s: known) if(!std::strcmp(s.name,t->name)) {
            const std::string id="blk."+std::to_string(t->block)+"."+t->name;
            if(s.k!=t->k || s.n!=t->n || s.m!=t->m) throw std::runtime_error("wrong shape: "+id);
            const bool codes=t->type==MNB_Q8_0 || t->type==MNB_MXFP4;
            const uint64_t row=row_bytes(t->type,t->k);
            if(!row || (codes && !s.quantized)) throw std::runtime_error("unsupported type: "+id);
            if(t->bytes!=row*t->n*t->m) throw std::runtime_error("wrong size: "+id);
            return s;
        }
        throw std::runtime_error(std::string("unknown tensor: ")+t->name);
    }
    throw std::runtime_error("tensor of a block outside this segment");
}

inline float half_to_float(uint16_t h) {
    const uint32_t sign=uint32_t(h&0x8000)<<16, e=(h>>10)&31, f=h&1023;
    float v;
    if(e==0) {v=float(f)*5.9604644775390625e-8f; return sign?-v:v;}
    const uint32_t bits=sign|(e==31?0x7f800000u:(e+112)<<23)|(f<<13);
    std::memcpy(&v,&bits,4);
    return v;
}
inline uint16_t float_to_half(float x) { // round half to even
    uint32_t u; std::memcpy(&u,&x,4);
    const uint32_t sign=(u>>16)&0x8000; u&=0x7fffffff;
    if(u>=0x7f800000) return uint16_t(sign|(u>0x7f800000?0x7e00:0x7c00));
    if(u>=0x477ff000) return uint16_t(sign|0x7c00);
    const uint32_t e=u>>23;
    if(e<102) return uint16_t(sign);
    uint32_t m,shift;
    if(e<113) {m=(u&0x7fffff)|0x800000; shift=126-e;}
    else {m=u-(112u<<23); shift=13;}
    const uint32_t half=1u<<(shift-1), rest=m&((1u<<shift)-1);
    uint32_t r=m>>shift;
    if(rest>half || (rest==half && (r&1))) ++r;
    return uint16_t(sign|r);
}
inline float bf16_to_float(uint16_t h) {const uint32_t u=uint32_t(h)<<16; float v; std::memcpy(&v,&u,4); return v;}
inline float scale_mxfp4(uint8_t e) { // 2^(e-128)
    const uint32_t u=e<2?0x00200000u<<e:uint32_t(e-1)<<23; float v; std::memcpy(&v,&u,4); return v;
}
constexpr int8_t mxfp4_code[16]={0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
} // namespace mnb
