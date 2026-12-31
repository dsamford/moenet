import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtempSync,rmSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {flashRouted,flashSparse} from '../runtime/wan/flash-model.mjs';

test('native Flash routing, layer boundaries and HIP expert staging preserve Nano and original slot order',t=>{
  const win=process.platform==='win32',compiler=process.env.CXX||(win?'cl.exe':'c++');
  if(spawnSync(compiler,[win?'/?':'--version'],{windowsHide:true}).error?.code==='ENOENT')
    return t.skip('Needs a C++17 compiler');
  const cwd=mkdtempSync(join(tmpdir(),'moenet-flash-native-'));
  t.after(()=>rmSync(cwd,{recursive:true,force:true}));
  const backend=fileURLToPath(new URL('../runtime/backend',import.meta.url));
  writeFileSync(join(cwd,'test.cpp'),`
#include "host/flash.hpp"
#include "hip/expert-split.hpp"
#include <cassert>
#include <cmath>
using namespace mnb;

template<class F> void fails(F f) {try {f();assert(false);} catch(const std::runtime_error &) {}}

// Logged submissions, no device required. Test both orders and recovery
// from a failed submission at every stage, including a failed join.
void check_overlap() {
    for(bool split: {false,true}) for(char fail: {'-', 'm', 'e', 'j'}) {
        bool issuing=false;
        std::string calls;
        const auto record=[&](char part) {
            assert(issuing==(part=='e'));
            calls+=part;
            if(part==fail) throw std::runtime_error("mock submission failed");
        };
        const auto submit=[&] {
            enqueue_experts(split,issuing,[&]{record('m');},[&]{record('e');},
                            [&]{record('j');},[&]{record('d');});
        };
        const std::string order=split?"mej":"emj";
        if(fail=='-') {
            submit();
            assert(calls==order);
        } else {
            fails(submit);
            assert(calls==order.substr(0,order.find(fail)+1)+"d");
        }
        assert(!issuing);
    }
}

void check_router(mnb_device *dev,bool flash) {
    mnb_layer layer{3,MNB_MIXER_ATTENTION,MNB_FFN_ROUTED,0};
    mnb_segment_desc d{};
    d.struct_size=sizeof(d); d.parts=MNB_PART_LAYERS;
    d.width=32; d.streams=3; d.layers=&layer; d.n_layers=1;
    d.heads=32; d.head_dim=32; d.index_top_k=1; d.index_heads=8; d.index_dim=32;
    d.latent=32; d.expert_width=32; d.experts=512; d.experts_used=10;
    d.capacity=d.max_rows=1; d.expert_scale=3.16f;
    mnb_segment *s=nullptr;
    d.parts|=MNB_PART_HEAD;
    assert(mnb_segment_create(dev,&d,&s)!=0 && !s);
    d.parts=MNB_PART_LAYERS|(flash?MNB_PART_LOGIT_ROUTER_V1:0);
    assert(!mnb_segment_create(dev,&d,&s));
    for(const Shape &shape: block_tensors(d,layer)) {
        mnb_tensor w{};
        w.type=MNB_F32; w.struct_size=sizeof(w); w.block=3;
        w.k=shape.k; w.n=shape.n; w.m=shape.m; w.name=shape.name;
        std::vector<float> values(w.k*w.n*w.m);
        // The tenth selection flips. Bias 0.25 beats the probability
        // difference between logits 1 and 2, but not the logit difference.
        if(!std::strcmp(w.name,"ffn_gate_inp.weight")) {
            for(int i=0;i<9;i++) values[i*32]=4;
            values[9*32]=values[10*32]=2; values[11*32]=1;
        }
        if(!std::strcmp(w.name,"exp_probs_b.bias")) values[11]=0.25f;
        w.data=values.data(); w.bytes=values.size()*4;
        assert(!mnb_segment_tensor(s,&w));
    }
    assert(!mnb_segment_finish(s));
    float x[32]={1},y[20]={};
    mnb_check_args c{}; c.struct_size=sizeof(c); c.op=MNB_CHECK_ROUTER; c.rows=1; c.block=3;
    c.in=x;c.in_count=32;c.out=y;c.out_count=20;
    assert(!mnb_segment_check(s,&c));
    for(int i=0;i<9;i++) assert(y[i]==i);
    assert(y[9]==(flash?9:11));
    const double p=1/(1+std::exp(flash?-2.0:-1.0)),q=1/(1+std::exp(-4.0));
    assert(std::abs(y[19]-3.16*p/(9*q+p))<1e-6);
    mnb_segment_destroy(s);
}
int main() {
    check_overlap();
    mnb_device_info info{}; info.struct_size=sizeof(info);
    assert(mnb_abi_version()==1 && !mnb_device_query(0,&info) && (info.flags&MNB_HAS_LOGIT_ROUTER_V1));
    mnb_open_options o{}; o.struct_size=sizeof(o); o.threads=1;
    mnb_device *dev=nullptr;
    assert(!mnb_open(&o,&dev));
    check_router(dev,false);
    check_router(dev,true);
    mnb_close(dev);
    const auto span=flash_slice("${flashRouted.join(',')}");
    assert(span.first()==3 && span.last()==49 && span.end==36);
    const int attention[]={${flashSparse.join(',')}};
    assert(std::equal(attention,attention+12,flash_attention));
    for(int i=0;i<36;i++) {
        const auto one=flash_slice(std::to_string(flash_blocks[i]));
        assert(one.begin==i && one.end==i+1 && one.last()==flash_blocks[i+1]-1);
    }
    for(const char *bad: {"","3,","3,5","5,6","-1","03","50","49,50"})
        fails([&]{flash_slice(bad);});
    const auto move=flash_move("9,320,1,0000:44:00.0",4,9);
    assert(move.block==9 && move.first==320 && move.target==1 && move.pci=="0000:44:00.0");
    for(int first=32;first<=480;first+=32)
        assert(flash_move("9,"+std::to_string(first)+",1,0000:44:00.0",4,9).first==first);
    for(const char *bad: {"9,250,1,0000:44:00.0","9,31,1,0000:44:00.0","9,481,1,0000:44:00.0",
                         "","3,320,1,0000:44:00.0","6,320,1,0000:44:00.0","9,512,1,0000:44:00.0",
                         "9,0,1,0000:44:00.0","9,320,1,0000:zz:00.0","9,320,1,0000:44:00.0,extra"})
        fails([&]{flash_move(bad,4,9);});
    std::vector<uint8_t> bytes(17*32*512);
    mnb_tensor full{};
    full.k=full.n=32; full.m=512; full.bytes=bytes.size(); full.data=bytes.data();
    full.name="ffn_up_exps.weight"; full.type=MNB_MXFP4;
    const auto a=expert_range(full,0,320),b=expert_range(full,320,192);
    assert(a.data==full.data && b.data==bytes.data()+a.bytes && a.bytes+b.bytes==full.bytes);
    fails([&]{expert_range(full,320,193);});
    const std::vector<float> latent={1,2,3,4};
    const auto run=[](bool peer,const std::vector<int32_t> &ids,std::vector<float> &batch) {
        assert(ids.size()*2==batch.size());
        for(size_t j=0;j<ids.size();j++) {
            assert(ids[j]>=0 && ids[j]<(peer?192:320));
            for(int i=0;i<2;i++) batch[j*2+i]+=float((peer?320:0)+ids[j]);
        }
    };
    for(const std::vector<int32_t> &ids: {std::vector<int32_t>{0,320,511,3,4,320},
                                          std::vector<int32_t>{1,2,3,0,1,2},
                                          std::vector<int32_t>{320,321,322,509,510,511}}) {
        const auto out=split_products(latent,ids,2,3,512,320,run);
        for(size_t i=0;i<out.size();i++) assert(out[i]==latent[(i/6)*2+i%2]+ids[i/2]);
        // Defer writes until finish, preserving original slot order even
        // across repeated IDs in adjacent rows. No call for an unused GPU.
        std::string calls;
        std::vector<int32_t> staged[2];
        const auto submit=[&](bool peer,const auto &matrix,auto &batch) {
            assert(!matrix.empty() && !batch.empty());
            calls+=peer?'p':'o';
            staged[peer]=matrix;
        };
        const auto finish=[&](bool peer,auto &batch) {
            calls+=peer?'P':'O';
            run(peer,staged[peer],batch);
        };
        assert(split_products(latent,ids,2,3,512,320,submit,finish)==out);
        const bool owner=std::any_of(ids.begin(),ids.end(),[](int i){return i<320;});
        const bool helper=std::any_of(ids.begin(),ids.end(),[](int i){return i>=320;});
        assert(calls==(owner&&helper?"opOP":owner?"oO":"pP"));
    }
    fails([&]{split_products(latent,{0,320},2,1,512,320,run,[](bool,auto &out){out.clear();});});
    fails([&]{split_products(latent,{0,512},2,1,512,320,run);});
    fails([&]{split_products(latent,{0,0,3,4},2,2,512,320,run);});
}`);
  const exe=join(cwd,win?'test.exe':'test');
  const source=join(backend,'cpu','moenet_cpu.cpp');
  const build=spawnSync(compiler,win?['/nologo','/std:c++17','/EHsc','/D_CRT_SECURE_NO_WARNINGS','/I'+backend,'test.cpp',source,'/Fe:test.exe']:
    ['-std=c++17','-ffp-contract=off','-I'+backend,'test.cpp',source,'-o',exe],{cwd,encoding:'utf8',windowsHide:true});
  assert.equal(build.status,0,build.stdout+build.stderr);
  const result=spawnSync(exe,[],{cwd,encoding:'utf8',windowsHide:true});
  assert.equal(result.status,0,result.stdout+result.stderr);
});
