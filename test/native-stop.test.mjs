import test from 'node:test';
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {mkdtempSync,rmSync,writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';

// Interrupt the real segment loop after exactly one float of a batch. Wrapping
// fread avoids a race between a test timer and the worker reading its header.
// No model or card is needed. Neither partial frame may reach segment_decode.
const source=`
#define main segment_entry
#include "segment.cpp"
#undef main
static bool interrupt=false;
extern "C" size_t __real_fread(void *,size_t,size_t,FILE *);
extern "C" size_t __wrap_fread(void *buf,size_t size,size_t n,FILE *f) {
    if(f!=stdin || !interrupt || size!=sizeof(float)) return __real_fread(buf,size,n,f);
    require(n>1 && __real_fread(buf,size,1,f)==1,"expected a partial payload");
    std::raise(SIGTERM);
    return 1+__real_fread(static_cast<float *>(buf)+1,size,n-1,f);
}
int main(int argc,char **) try {
    interrupt=argc>1;
    finish_batches();
    mnb::Library lib("");
    lib.open=[](const mnb_open_options *,mnb_device **){return 0;};
    lib.close=[](mnb_device *){};
    lib.segment_memory=[](mnb_segment *,mnb_memory *){return 0;};
    mnb::Session s(lib,0,"",1);
    mnb_segment_desc d{};
    d.width=512; d.streams=3; d.capacity=4096; d.max_rows=8; d.max_rollback=3;
    serve(s,d,3,0,1,true,nullptr,nullptr,nullptr,nullptr,nullptr);
    return 0;
} catch(const std::exception &e) {std::fprintf(stderr,"%s",e.what()); return 1;}
`;

test('SIGTERM during a partial segment payload drains cleanly, ordinary truncation remains an error',t=>{
  const compiler=process.env.CXX||'c++';
  if(process.platform!=='linux'||spawnSync(compiler,['--version']).status!==0)
    return t.skip('Needs Linux and a C++17 compiler');
  const cwd=mkdtempSync(join(tmpdir(),'moenet-stop-'));
  t.after(()=>rmSync(cwd,{recursive:true,force:true}));
  writeFileSync(join(cwd,'stop.cpp'),source);
  const include=fileURLToPath(new URL('../runtime/backend/host/',import.meta.url));
  const exe=join(cwd,'stop');
  const built=spawnSync(compiler,['-std=c++17','-pthread','-I',include,'stop.cpp','-Wl,--wrap=fread','-ldl','-o',exe],{cwd,encoding:'utf8'});
  assert.equal(built.status,0,built.stderr);
  const input=Buffer.alloc(20);
  input.write('MSG1');input.writeUInt32LE(1,4);input.writeUInt32LE(3,8);input.writeUInt32LE(1,12);
  for(const stop of [false,true]) {
    const run=spawnSync(exe,stop?['stop']:[],{input,timeout:5000,killSignal:'SIGKILL',env:{}});
    assert.equal(run.status,stop?0:1,run.stderr.toString());
    assert.equal(run.stdout.length,24); // RDG3 only
    assert.equal(run.stderr.toString(),stop?'':'truncated segment payload');
  }
});

// The second machine of a border layer reads its message inside the decode. A card isn't needed for
// that either: this library only asks for the choice, as every backend does.
const border=`
#define main segment_entry
#include "segment.cpp"
#undef main
static bool interrupt=false;
extern "C" size_t __real_fread(void *,size_t,size_t,FILE *);
extern "C" size_t __wrap_fread(void *buf,size_t size,size_t n,FILE *f) {
    if(f==stdin && interrupt && size==1 && n!=16) {interrupt=false; std::raise(SIGTERM);}
    return __real_fread(buf,size,n,f);
}
static int (*ask)(void *,int32_t,uint32_t,int32_t *,float *)=nullptr;
static void *whom=nullptr;
int main(int argc,char **) try {
    interrupt=argc>1;
    finish_batches();
    mnb::Library lib("");
    lib.open=[](const mnb_open_options *,mnb_device **){return 0;};
    lib.close=[](mnb_device *){};
    lib.last_error=[](mnb_device *){return "decode failed";};
    lib.backend_name=[] {return "stub";};
    lib.segment_memory=[](mnb_segment *,mnb_memory *){return 0;};
    lib.segment_reset=[](mnb_segment *){return 0;};
    lib.segment_decode=[](mnb_segment *,uint32_t,uint32_t rows,const float *in,float *out) {
        int32_t ids[8]; float weights[8];
        if(ask(whom,3,rows,ids,weights)) return -1;
        std::copy(in,in+rows*12,out);
        return 0;
    };
    lib.border_choice_v1=[](mnb_segment *,int32_t,decltype(ask) f,void *to) {ask=f; whom=to; return 0;};
    lib.place_experts_v1=[](mnb_segment *,int32_t,const int32_t *,const mnb_helpers *) {return 0;};
    lib.border_bind_v1=[](mnb_segment *,int32_t) {return 0;};
    lib.border_route_v1=[](mnb_segment *,uint32_t,const float *,int32_t *,float *,float *) {return 0;};
    lib.pool_create_v1=[](mnb_device *,const mnb_pool_desc *,mnb_pool **) {return 0;};
    lib.pool_destroy_v1=[](mnb_pool *) {};
    lib.pool_tensor_v1=[](mnb_pool *,const mnb_tensor *,const uint32_t *,uint32_t) {return 0;};
    lib.pool_start_v1=[](mnb_pool *,int32_t,const mnb_pool_job *,uint32_t,const float *) {return 0;};
    lib.pool_finish_v1=[](mnb_pool *,const float **,mnb_pool_times *) {return 0;};
    lib.pool_memory_v1=[](mnb_pool *,mnb_memory *) {return 0;};
    mnb::Session s(lib,0,"",1);
    mnb_layer layer{};
    layer.block=3; layer.ffn=MNB_FFN_ROUTED;
    mnb_segment_desc d{};
    d.layers=&layer; d.n_layers=1;
    d.width=4; d.streams=3; d.capacity=4096; d.max_rows=8; d.max_rollback=3;
    d.experts=8; d.experts_used=1; d.expert_width=4; d.latent=2;
    const auto part=mnb::border::share(env("PART"),env("MNB_MODEL_SHA256"),d.experts);
    mnb::Helpers none;
    mnb::border::Second here(s,d,3,part,{},none,[](void *to,size_t n) {return std::fread(to,1,n,stdin)==n;});
    here.ready();
    serve(s,d,3,0,1,true,nullptr,nullptr,nullptr,nullptr,&here);
    std::fprintf(stderr,"done");
    return 0;
} catch(const std::exception &e) {std::fprintf(stderr,"%s",e.what()); return 1;}
`;

test('SIGTERM inside the message of a border layer ends the worker cleanly, a cut message remains an error',t=>{
  const compiler=process.env.CXX||'c++';
  if(process.platform!=='linux'||spawnSync(compiler,['--version']).status!==0)
    return t.skip('Needs Linux and a C++17 compiler');
  const cwd=mkdtempSync(join(tmpdir(),'moenet-stop-border-'));
  t.after(()=>rmSync(cwd,{recursive:true,force:true}));
  writeFileSync(join(cwd,'stop.cpp'),border);
  const include=fileURLToPath(new URL('../runtime/backend/host/',import.meta.url));
  const exe=join(cwd,'stop');
  const built=spawnSync(compiler,['-std=c++17','-pthread','-I',include,'stop.cpp','-Wl,--wrap=fread','-ldl','-o',exe],{cwd,encoding:'utf8'});
  assert.equal(built.status,0,built.stderr);
  // One row, whose expert 5 the first machine holds.
  const frame=Buffer.alloc(16+48);
  frame.write('MSG1');frame.writeUInt32LE(1,4);frame.writeUInt32LE(3,8);frame.writeUInt32LE(1,12);
  const message=Buffer.alloc(48+2+4+4+8);
  message.write('MBL1');message.writeUInt32LE(message.length-48,4);message.writeUInt32LE(1,8);
  message[16]=1;message[17]=1;message.writeUInt16LE(2,18);message.writeUInt16LE(1,20);
  message.writeUInt16LE(5,48);message.writeFloatLE(1,50);message.writeFloatLE(.5,58);message.writeFloatLE(.25,62);
  const model='ab'.repeat(32),env={MNB_MODEL_SHA256:model,PART:['moenet-border-v1',model,'cd'.repeat(32),2,3,'none','1,5'].join(' ')};
  const run=(input,...args)=>spawnSync(exe,args,{input,timeout:5000,killSignal:'SIGKILL',env});
  const says=r=>r.stderr.toString().replace(/^MOENET_BORDER SECOND .*\n/,'').replace(/^MOENET_GPU_.*\n/gm,'');
  const whole=run(Buffer.concat([frame,message]));
  assert.equal(whole.status,0,whole.stderr.toString());
  assert.deepEqual(whole.stdout.subarray(24),frame);
  // A message that is here already still completes its batch.
  const last=run(Buffer.concat([frame,message]),'stop');
  assert.equal(last.status,0,last.stderr.toString());
  assert.deepEqual(last.stdout.subarray(24),frame);
  for(const size of [0,20,48,60]) {
    const stopped=run(Buffer.concat([frame,message.subarray(0,size)]),'stop');
    assert.equal(stopped.status,0,stopped.stderr.toString());
    assert.equal(stopped.stdout.length,24); // no reply for the unfinished batch
    assert.equal(says(stopped),'done');
    const short=run(Buffer.concat([frame,message.subarray(0,size)]));
    assert.equal(short.status,1);
    assert.equal(short.stdout.length,24);
    assert.equal(says(short),'border layer: border message missing');
  }
});
