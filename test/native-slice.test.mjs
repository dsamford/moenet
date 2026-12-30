import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtempSync,readFileSync,rmSync,writeFileSync} from 'node:fs';
import {spawnSync} from 'node:child_process';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {fileURLToPath} from 'node:url';
import {flashRouted} from '../runtime/wan/flash-model.mjs';
import {routed} from '../runtime/wan/network.mjs';
import {sliceWeights} from '../runtime/wan/compact-loader.mjs';

const source=file=>readFileSync(new URL('../runtime/wan/'+file,import.meta.url),'utf8');
const original='void llama_model_nemochonk::load_arch_hparams(llama_model_loader & ml) {\n}';
const filtered=sliceWeights(original);

test('a cached Nano graph can gain and reverse shard filtering without relaxing tensor validation',()=>{
  assert.equal(sliceWeights(original,true),original);
  assert.equal(sliceWeights(filtered),filtered);
  assert.equal(sliceWeights(filtered,true),original);
  assert.throws(()=>sliceWeights(original+original),/shard filter/);
  assert.throws(()=>sliceWeights(filtered.replace('--ml.n_tensors;',''),true),/shard filter/);
  assert.match(filtered,/!ml.load_mtp && moenet_partial_shard\(\)/);
  assert.doesNotMatch(filtered,/n_created|done_getting_tensors/);
  const profiles=[...source('segment-context.hpp').matchAll(/constexpr int routed\[\] = \{([^}]+)\}/g)];
  assert.deepEqual(profiles.map(m=>m[1].split(',').map(Number)),[[...flashRouted,50],[...routed,38]]);
});

// Compile only the pure slice parser, tensor selector and injected loader
// code. No llama.cpp checkout, Vulkan runtime or actual GGUF is required.
test('all 406 native assignments preserve dense ownership and exact loader accounting',t=>{
  const msvc=process.platform==='win32',compiler=msvc?'cl.exe':'c++';
  const version=spawnSync(compiler,[msvc?'/?':'--version'],{windowsHide:true});
  if(version.error?.code==='ENOENT') return t.skip('Needs a C++17 compiler on PATH');
  const dir=mkdtempSync(join(tmpdir(),'moenet-slices-'));
  t.after(()=>rmSync(dir,{recursive:true,force:true}));
  const bridge=source('segment-bridge.inc');
  const selector=bridge.slice(bridge.indexOf('bool moenet_partial_shard()'),bridge.indexOf('extern "C" __declspec(dllexport) void moenet_batch'));
  writeFileSync(join(dir,'test.cpp'),`
#include "segment-context.hpp"
#include <map>
#include <string>
#include <cassert>
using namespace moenet_native;
int shard_first,shard_last,worker_first,worker_last;
void fail(const char *msg) { throw std::runtime_error(msg); }
${selector}
struct Weight {int tensor=1;};
int ggml_nbytes(int) {return 8;}
int ggml_nelements(int) {return 2;}
struct llama_model_loader {
    bool load_mtp=false;
    int n_bytes=0,n_elements=0,n_tensors=0;
    std::map<std::string,Weight> weights_map;
};
struct llama_model_nemochonk {void load_arch_hparams(llama_model_loader &);};
${filtered}
int main() {
    llama_model_nemochonk model;
    for(int a=0;a<route_count;++a) {
        std::string ids;
        for(int b=a+1;b<=route_count;++b) {
            ids+=(b==a+1?"":",")+std::to_string(routed[b-1]);
            auto span=parse_slice(ids);
            assert(span.begin==a && span.end==b);
            int layer=routed[a],files=span.files();
            while(span.begin<span.end) {
                auto part=span.front();
                assert(part.one_shard() && part.first()==layer);
                shard_first=routed[part.shard()*7];
                shard_last=routed[part.shard()*7+7]-1;
                worker_first=part.first();
                worker_last=part.last();
                llama_model_loader loader;
                for(int i=shard_first;i<=shard_last;++i) {
                    loader.weights_map["blk."+std::to_string(i)+".weight"]={};
                    ++loader.n_tensors;
                    loader.n_elements+=2;
                    loader.n_bytes+=8;
                }
                model.load_arch_hparams(loader);
                const int n=worker_last-worker_first+1;
                assert(n==loader.n_tensors && 2*n==loader.n_elements && 8*n==loader.n_bytes);
                for(;layer<=worker_last;++layer)
                    assert(loader.weights_map.count("blk."+std::to_string(layer)+".weight"));
                span.begin=part.end;
                --files;
            }
            assert(layer==routed[b] && files==0);
        }
    }
    for(auto bad:{"","0","03","38","3,","3,5","3,3","4,3","5,6,7","-3","3, 4","3,,4","3 4","99999999999"}) {
        try {parse_slice(bad); assert(false);} catch(const std::runtime_error &) {}
    }
    for(auto bad:{"blk.3.weight","output.weight","blk.029.weight","blk.29","blk.29."}) {
        try {moenet_skip_tensor(bad); assert(false);} catch(const std::runtime_error &) {}
    }

    // A normalized reply moves only the dense tail and final read. The
    // coordinator still projects the vocabulary, and MTP keeps its own head.
    shard_first=spine_without_tail;
    llama_model_loader spine;
    for(auto name:{"blk.0.weight","blk.38.weight","blk.39.weight","hc_head_read.weight",
                   "output_norm.weight","output.weight","token_embd.weight"}) {
        spine.weights_map[name]={};
        ++spine.n_tensors;
        spine.n_elements+=2;
        spine.n_bytes+=8;
    }
    auto mtp=spine;
    mtp.load_mtp=true;
    model.load_arch_hparams(mtp);
    assert(mtp.n_tensors==7 && mtp.weights_map.size()==7);
    model.load_arch_hparams(spine);
    assert(spine.n_tensors==3 && spine.n_bytes==24 && spine.n_elements==6);
    for(auto keep:{"blk.0.weight","output.weight","token_embd.weight"})
        assert(spine.weights_map.count(keep)==1);
    for(auto keep:{"blk.380.weight","blk.3.weight","blk.40.weight","output_norm.weight.aux"})
        assert(!moenet_skip_tensor(keep));
}
`);
  const include=fileURLToPath(new URL('../runtime/wan/',import.meta.url));
  const exe=join(dir,msvc?'test.exe':'test');
  const args=msvc?['/nologo','/EHsc','/std:c++17','/I',include,'test.cpp']:
    ['-std=c++17','-I',include,'test.cpp','-o',exe];
  for(const [bin,argv] of [[compiler,args],[exe,[]]]) {
    const result=spawnSync(bin,argv,{cwd:dir,encoding:'utf8',windowsHide:true,timeout:60000});
    assert.ifError(result.error);
    assert.equal(result.status,0,result.stdout+result.stderr);
  }
});
