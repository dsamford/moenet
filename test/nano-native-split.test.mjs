import test from 'node:test';
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {mkdtempSync,rmSync,writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';

test('native Nano HIP suffix checks geometry, mapped weights and helper identity before dispatch',t=>{
  const win=process.platform==='win32',compiler=process.env.CXX||(win?'cl.exe':'c++');
  if(spawnSync(compiler,[win?'/?':'--version'],{windowsHide:true}).error?.code==='ENOENT')
    return t.skip('Needs a C++17 compiler');
  const cwd=mkdtempSync(join(tmpdir(),'moenet-nano-split-'));
  t.after(()=>rmSync(cwd,{recursive:true,force:true}));
  const include=fileURLToPath(new URL('../runtime/backend',import.meta.url));
  // Empty mapped GGUF. The test injects tensor metadata only, without model data.
  const header=Buffer.alloc(32);
  header.write('GGUF');
  header.writeUInt32LE(3,4);
  writeFileSync(join(cwd,'empty.gguf'),header);
  writeFileSync(join(cwd,'test.cpp'),`
#include "host/flash.hpp"
#include "../wan/segment-context.hpp"
#include <cassert>
using namespace mnb;
using namespace moenet_native;
template<class F> void fails(F f) {try {f();assert(false);} catch(const std::runtime_error &) {}}

int main() {
    const auto parse=[](const std::string &line){return expert_move(line,9,12,routed);};
    const auto move=parse("10,384,1,0000:44:00.0");
    assert(move.block==10 && move.first==384 && move.target==1 && move.pci=="0000:44:00.0");
    fails([]{flash_move("10,384,1,0000:44:00.0",9,12);}); // Flash skips block 10
    for(const char *bad: {"8,384,1","11,384,1","13,384,1","10,0,1","10,383,1","10,512,1","10,384,-1","10,384,65535"})
        fails([&]{parse(std::string(bad)+",0000:44:00.0");});
    fails([&]{parse("10,384,1,0000:44:00.8");});
    fails([]{expert_move("38,384,1,0000:44:00.0",3,39,routed);}); // tail

    mnb_layer layer{10,MNB_MIXER_RECURRENT,MNB_FFN_ROUTED,0};
    mnb_segment_desc d{};
    d.layers=&layer; d.n_layers=1; d.parts=MNB_PART_LAYERS;
    d.width=3072; d.streams=3; d.experts=512; d.experts_used=10;
    d.latent=768; d.expert_width=4096; d.max_rows=16;
    Gguf g("empty.gguf");
    const uint8_t stub=0;
    const uint64_t bytes=uint64_t(768)*4096*512/32*17;
    auto &up=g.tensors["blk.10.ffn_up_exps.weight"];
    up={MNB_MXFP4,768,4096,512,&stub,bytes};
    fails([&]{check_move_weights(move,d,{&g});}); // missing down
    g.tensors["blk.10.ffn_down_exps.weight"]={MNB_MXFP4,4096,768,512,&stub,bytes};
    check_move_weights(move,d,{&g});
    fails([&]{check_move_weights(move,d,{&g,&g});});
    up.type=MNB_Q8_0;
    fails([&]{check_move_weights(move,d,{&g});});
    up.type=MNB_MXFP4; --up.bytes;
    fails([&]{check_move_weights(move,d,{&g});});
    ++up.bytes; layer.ffn=MNB_FFN_DENSE;
    fails([&]{check_move_weights(move,d,{&g});});
    layer.ffn=MNB_FFN_ROUTED;
    d.parts|=MNB_PART_LOGIT_ROUTER_V1;
    assert(!split_geometry(d,384));
    d.width=5632; d.latent=1536; d.expert_width=7168;
    assert(split_geometry(d,384));
    d.parts=MNB_PART_LAYERS;
    assert(!split_geometry(d,384));
    d.width=3072; d.latent=768; d.expert_width=4096;
    assert(!split_geometry(d,383));

    mnb_device_info owner{};
    owner.flags=MNB_HAS_NANO_EXPERT_SPLIT_V1;
    std::memcpy(owner.arch,"gfx1201",8);
    std::memcpy(owner.paths,"matrix,dot,baseline",20);
    auto peer=owner;
    const auto devices=[&]{check_move_devices(move,false,owner,peer,"matrix","0000:33:00.0","0000:44:00.0");};
    devices();
    fails([&]{check_move_devices(move,false,owner,peer,"matrix","0000:44:00.0","0000:44:00.0");});
    fails([&]{check_move_devices(move,false,owner,peer,"matrix","0000:33:00.0","0000:55:00.0");});
    peer.flags=0;
    fails(devices);
    peer=owner; peer.arch[4]='0';
    fails(devices);
    peer=owner; peer.paths[0]='x';
    fails(devices);

    // Real Nano row dimensions with synthetic products. Each suffix may
    // receive none, some or all of a row. Reconstruct the original slot order.
    for(uint32_t rows: {8u,16u}) for(uint32_t cut=32;cut<=480;cut+=32) {
        d.max_rows=rows;
        assert(split_geometry(d,cut));
        std::vector<int32_t> ids;
        std::vector<float> latent;
        for(uint32_t r=0;r<rows;r++) {
            const int start=r%3==0?0:r%3==1?int(cut)-5:502;
            for(int i=0;i<10;i++) ids.push_back(start+i);
            latent.insert(latent.end(),d.latent,float(r*512));
        }
        const auto out=split_products(latent,ids,d.latent,10,512,cut,
            [&](bool other,const auto &matrix,auto &batch) {
                for(size_t j=0;j<matrix.size();j++) {
                    assert(uint32_t(matrix[j])<(other?512-cut:cut));
                    for(size_t i=0;i<d.latent;i++) batch[j*d.latent+i]+=float(matrix[j]+int(other?cut:0));
                }
            });
        for(size_t j=0;j<ids.size();j++) for(size_t i=0;i<d.latent;i++)
            assert(out[j*d.latent+i]==float((j/10)*512+ids[j]));
    }
}`);
  const exe=join(cwd,win?'test.exe':'test');
  const flags=win?['/nologo','/std:c++17','/EHsc','/I'+include,'test.cpp']:
    ['-std=c++17','-Wall','-Wextra','-I'+include,'test.cpp','-o',exe];
  for(const [bin,args] of [[compiler,flags],[exe,[]]]) {
    const r=spawnSync(bin,args,{cwd,encoding:'utf8',windowsHide:true,timeout:60000});
    assert.ifError(r.error);
    assert.equal(r.status,0,r.stdout+r.stderr);
  }
});
