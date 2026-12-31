// The real worker with a stand-in for the HIP library, which writes down every device it opens.
import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtempSync,readFileSync,rmSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {flashRouted,flashSparse} from '../runtime/wan/flash-model.mjs';

const library=String.raw`
#include "moenet_backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
struct mnb_device {int i;};
struct mnb_segment {int i;};
struct mnb_pool {int i;};
static void log(const char *what,int i) {FILE *f=std::fopen(std::getenv("STUB_LOG"),"a"); std::fprintf(f,"%s %d\n",what,i); std::fclose(f);}
API uint32_t mnb_abi_version() {return MNB_ABI_VERSION;}
API const char *mnb_backend_name() {return "hip";}
API int mnb_device_count() {return 3;}
API int mnb_device_query(int,mnb_device_info *i) {i->flags=MNB_HAS_LOGIT_ROUTER_V1; std::strcpy(i->arch,"gfx1201"); return 0;}
API int mnb_device_location(int i,char *out,size_t n) {std::snprintf(out,n,"0000:0%d:00.0",i); return 0;}
API int mnb_open(const mnb_open_options *o,mnb_device **d) {log("open",o->index); *d=new mnb_device{o->index}; return 0;}
API void mnb_close(mnb_device *d) {delete d;}
API const char *mnb_path(mnb_device *) {return "matrix";}
API const char *mnb_last_error(mnb_device *) {return "stand-in";}
API int mnb_segment_create(mnb_device *,const mnb_segment_desc *,mnb_segment **s) {*s=new mnb_segment{}; return 0;}
API int mnb_segment_tensor(mnb_segment *,const mnb_tensor *) {return 0;}
API int mnb_segment_finish(mnb_segment *) {return 0;}
API void mnb_segment_destroy(mnb_segment *s) {delete s;}
API int mnb_segment_reset(mnb_segment *) {return 0;}
API int mnb_segment_decode(mnb_segment *,uint32_t,uint32_t,const float *,float *) {return 0;}
API int mnb_segment_rollback(mnb_segment *,uint32_t) {return 0;}
API int mnb_segment_seek(mnb_segment *,uint32_t) {return 0;}
API int mnb_segment_warm(mnb_segment *) {return 0;}
API int mnb_segment_memory(mnb_segment *,mnb_memory *) {return 0;}
API int mnb_segment_check(mnb_segment *,const mnb_check_args *) {return 0;}
API int mnb_place_experts_v1(mnb_segment *,int32_t block,const int32_t *,const mnb_helpers *) {log("place",block); return 0;}
API int mnb_pool_create_v1(mnb_device *d,const mnb_pool_desc *,mnb_pool **p) {log("pool",d->i); *p=new mnb_pool{}; return 0;}
API void mnb_pool_destroy_v1(mnb_pool *p) {delete p;}
API int mnb_pool_tensor_v1(mnb_pool *,const mnb_tensor *,const uint32_t *,uint32_t) {return 0;}
API int mnb_pool_start_v1(mnb_pool *,int32_t,const mnb_pool_job *,uint32_t,const float *) {return 0;}
API int mnb_pool_finish_v1(mnb_pool *,const float **,mnb_pool_times *) {return 0;}
API int mnb_pool_memory_v1(mnb_pool *,mnb_memory *) {return 0;}
`;

// The header of a Flash layer file: all sizes, no tensors.
function header() {
  const parts=[],u32=v=>{const b=Buffer.alloc(4);b.writeUInt32LE(v);return b;},u64=v=>{const b=Buffer.alloc(8);b.writeBigUInt64LE(BigInt(v));return b;};
  const text=s=>Buffer.concat([u64(Buffer.byteLength(s)),Buffer.from(s)]),f32=v=>{const b=Buffer.alloc(4);b.writeFloatLE(v);return b;};
  let count=0;
  const put=(key,...value)=>{count++;parts.push(text(key),...value);};
  const string=(key,v)=>put(key,u32(8),text(v)),list=(key,f)=>put('nemochonk.'+key,u32(9),u32(4),u64(52),...Array.from({length:52},(_,b)=>u32(f(b))));
  string('general.architecture','nemochonk');
  string('nemochonk.router_bias_space','logit');
  for(const [key,v] of Object.entries({block_count:52,context_length:1048576,embedding_length:5632,'hyper_connection.count':3,vocab_size:262144,
    'attention.head_count':32,'attention.key_length':256,'attention.value_length':256,'attention.indexer.head_count':8,'attention.indexer.key_length':128,
    'attention.indexer.top_k':2048,'ssm.group_count':40,'ssm.state_size':128,'ssm.inner_size':2560,'ssm.conv_kernel':4,expert_count:512,expert_used_count:10,
    moe_latent_size:1536,expert_gating_func:2,expert_shared_count:1,expert_weights_norm:1})) put('nemochonk.'+key,u32(4),u32(v));
  for(const [key,v] of Object.entries({'attention.layer_norm_rms_epsilon':1e-5,'attention.layer_norm_epsilon':1e-6,'ssm.decay_min':-20,expert_weights_scale:3.16}))
    put('nemochonk.'+key,u32(6),f32(v));
  list('attention.head_count_kv',b=>flashSparse.includes(b)?1:0);
  list('feed_forward_length',b=>b<=1||b>=50?22528:0);
  list('expert_feed_forward_length',b=>flashRouted.includes(b)?7168:0);
  return Buffer.concat([u32(0x46554747),u32(3),u64(0),u64(count),...parts,Buffer.alloc(64)]);
}

test('a worker refuses every list that was not approved before it opens any card',t=>{
  const win=process.platform==='win32',mac=process.platform==='darwin',compiler=process.env.CXX||(win?'cl.exe':'c++');
  if(mac) return t.skip('A Mac has no helper cards');
  if(spawnSync(compiler,[win?'/?':'--version'],{windowsHide:true}).error?.code==='ENOENT')
    return t.skip('Needs a C++17 compiler');
  const cwd=mkdtempSync(join(tmpdir(),'moenet-admission-'));
  t.after(()=>rmSync(cwd,{recursive:true,force:true}));
  const backend=fileURLToPath(new URL('../runtime/backend',import.meta.url)),worker=join(cwd,win?'worker.exe':'worker');
  writeFileSync(join(cwd,'stub.cpp'),library);
  const source=join(backend,'host','segment.cpp');
  for(const args of win?[['/nologo','/std:c++17','/EHsc','/O1','/I'+backend,source,'/Fe:'+worker],['/nologo','/std:c++17','/EHsc','/LD','/I'+backend,'stub.cpp','/Fe:moenet_hip.dll']]:
    [['-std=c++17','-O1','-Wall','-Wextra','-Werror','-pthread','-o',worker,source,'-ldl'],['-std=c++17','-shared','-fPIC','-I'+backend,'stub.cpp','-o','libmoenet_hip.so']]) {
    const built=spawnSync(compiler,args,{cwd,encoding:'utf8',windowsHide:true});
    assert.equal(built.status,0,built.stdout+built.stderr);
  }
  const gguf=join(cwd,'layer.gguf'),file=join(cwd,'a.list'),log=join(cwd,'log'),model='a'.repeat(64),route='b'.repeat(64);
  writeFileSync(gguf,header());
  const ids=[3,64,511],owner='hip/0000:00:00.0',helper='hip/0000:01:00.0';
  const text=({m=model,r=route,block=9,to=helper,list=ids}={})=>'model '+m+'\nroute '+r+'\n'+block+' '+to+' '+list.join(',')+'\n';
  const admit=({m=model,r=route,from=owner,block=9,to=helper,count=ids.length,list=ids}={})=>
    ['moenet-expert-admission-v2',m,r,from,block,to,count,list.join(',')].join(' ');
  const run=(list,env)=>{
    writeFileSync(file,list);
    writeFileSync(log,'');
    const keep=Object.fromEntries(Object.entries(process.env).filter(([k])=>!/^(MOENET|MNB|LLAMA)_/i.test(k)));
    const r=spawnSync(worker,[gguf,'Vulkan0','1','9'],{cwd,encoding:'utf8',windowsHide:true,timeout:30000,env:{...keep,STUB_LOG:log,
      MNB_BACKEND:'hip',MNB_MODEL:'mistral-5-flash-mxfp4',MNB_DEVICE:'0',MOENET_STRICT_GPU:'Vulkan0',MOENET_LAYER_FILES:'1',
      MOENET_CONTEXT:'4096',MOENET_EXPERT_PLACEMENT:file,...env}});
    return {status:r.status,err:r.stderr,log:readFileSync(log,'utf8')};
  };
  const MOENET_EXPERT_ADMISSION=admit();
  // An approved list opens the owner, then the helper. It ends at the tensors that this file lacks.
  for(const env of [{MOENET_EXPERT_ADMISSION},{MOENET_EXPERT_STANDALONE:'1'}]) {
    const ok=run(text(),env);
    assert.match(ok.err,/MOENET_EXPERT_PLACED BLOCK 9 TO hip 0000:01:00\.0 EXPERTS 3/);
    assert.match(ok.err,/missing tensor/);
    assert.equal(ok.log,'open 0\nopen 1\npool 1\nplace 9\n');
  }
  // One block on two helpers. The library here has three cards.
  const two=run(text()+'9 hip/0000:02:00.0 5\n',{MOENET_EXPERT_ADMISSION:MOENET_EXPERT_ADMISSION+' 9 hip/0000:02:00.0 1 5'});
  assert.match(two.err,/missing tensor/);
  assert.equal(two.log,'open 0\nopen 1\npool 1\nopen 2\npool 2\nplace 9\n');
  for(const [list,env,why] of [
    [text(),{},/no approved split/],
    [text(),{MOENET_EXPERT_ADMISSION:'yes'},/no approved split/],
    [text(),{MOENET_EXPERT_ADMISSION:admit().replace('-v2','-v1')},/no approved split/],
    [text({m:'c'.repeat(64)}),{MOENET_EXPERT_ADMISSION},/another model/],
    [text().replace(/^model.*\n/,''),{MOENET_EXPERT_ADMISSION},/another model/],
    [text({r:'c'.repeat(64)}),{MOENET_EXPERT_ADMISSION},/another route/],
    [text().replace(/route.*\n/,''),{MOENET_EXPERT_ADMISSION},/another route/],
    [text(),{MOENET_EXPERT_ADMISSION:admit({from:'hip/0000:02:00.0'})},/another card/],
    // Equal bytes, but the experts of a block that this worker doesn't hold, or that wasn't approved.
    [text({block:8}),{MOENET_EXPERT_ADMISSION},/another block/],
    [text(),{MOENET_EXPERT_ADMISSION:admit({block:8})},/another block/],
    [text({to:'hip/0000:02:00.0'}),{MOENET_EXPERT_ADMISSION},/another helper/],
    [text({to:'sycl/0000:01:00.0'}),{MOENET_EXPERT_ADMISSION},/another helper/],
    [text({to:owner}),{MOENET_EXPERT_ADMISSION:admit({to:owner})},/another helper/],
    [text()+'9 hip/0000:02:00.0 5\n',{MOENET_EXPERT_ADMISSION},/another block/],
    // Approved twice, cut off, or with an entry that the list lacks.
    [text(),{MOENET_EXPERT_ADMISSION:MOENET_EXPERT_ADMISSION+' 9 '+helper+' 3 3,64,511'},/approved twice/],
    [text(),{MOENET_EXPERT_ADMISSION:MOENET_EXPERT_ADMISSION+' 9 hip/0000:02:00.0'},/no approved split/],
    [text(),{MOENET_EXPERT_ADMISSION:MOENET_EXPERT_ADMISSION+' 9 hip/0000:02:00.0 1 5'},/another helper/],
    [text(),{MOENET_EXPERT_ADMISSION:MOENET_EXPERT_ADMISSION.split(' ').slice(0,4).join(' ')},/another block/],
    [text({list:[3,64]}),{MOENET_EXPERT_ADMISSION},/another number/],
    [text({list:[3,65,511]}),{MOENET_EXPERT_ADMISSION},/other experts/],
    [text({list:[3,3,511]}),{MOENET_EXPERT_ADMISSION},/ascend/],
    [text({list:[64,3,511]}),{MOENET_EXPERT_ADMISSION},/ascend/],
    [text({list:[3,64,512]}),{MOENET_EXPERT_ADMISSION},/exist/],
    [text()+'9 '+helper+' 5\n',{MOENET_EXPERT_ADMISSION},/two lines/],
    ['',{MOENET_EXPERT_ADMISSION},/empty|placement/]]) {
    const r=run(list,env);
    assert.notEqual(r.status,0,why+' was accepted');
    assert.match(r.err,why);
    assert.doesNotMatch(r.err,/MOENET_EXPERT_PLACED/);
    assert.equal(r.log,'','a card was opened: '+why);
  }
});
