import test from 'node:test';
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {mkdtempSync,rmSync,writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';

// The CPU pool and the real worker loop need no GPU. The stand-in for HIP
// enforces its timing ABI, one record per distinct block with placed experts.
const source=String.raw`
#include "cpu/moenet_cpu.cpp"
#define main worker_entry
#include "host/segment.cpp"
#undef main

void check_pool() {
    mnb_device dev;
    mnb_pool_desc d{sizeof(d),32,32,16,1.f};
    mnb_pool *p=nullptr;
    require(!mnb_pool_create_v1(&dev,&d,&p),"pool creation failed");
    uint8_t data[32*17]{};
    uint32_t ids[]={0};
    mnb_tensor t{};
    t.struct_size=sizeof(t); t.block=3; t.type=MNB_MXFP4;
    t.k=t.n=32; t.m=1; t.bytes=sizeof(data); t.data=data;
    for(const char *name:{"ffn_up_exps.weight","ffn_down_exps.weight"}) {
        t.name=name;
        require(!mnb_pool_tensor_v1(p,&t,ids,1),"pool tensor failed");
    }
    float latent[17*32]{}; // Invalid index 16 has backing storage even on an unfixed build.
    mnb_pool_job jobs[]={{0,15},{0,16}};
    require(mnb_pool_start_v1(p,3,jobs,2,latent)!=0,"pool accepted row 16");
    require(!mnb_pool_start_v1(p,3,jobs,1,latent),"pool failed to recover with row 15");
    const float *out=nullptr;
    require(!mnb_pool_finish_v1(p,&out,nullptr) && out,"pool finish failed");
    mnb_pool_destroy_v1(p);
}

static mnb_choice_fn ask=nullptr;
static void *whom=nullptr;
static int local_block=4;
int main(int argc,char **argv) try {
    if(argc==1) {check_pool();return 0;}
#ifdef _WIN32
    _setmode(_fileno(stdin),_O_BINARY);
    _setmode(_fileno(stdout),_O_BINARY);
#endif
    local_block=std::atoi(argv[1]);
    mnb::Library lib("");
    lib.open=[](const mnb_open_options *,mnb_device **){return 0;};
    lib.close=[](mnb_device *){};
    lib.last_error=[](mnb_device *){return "wrong timing record count or failed decode";};
    lib.backend_name=[] {return "stub";};
    lib.segment_memory=[](mnb_segment *,mnb_memory *){return 0;};
    lib.segment_reset=[](mnb_segment *){return 0;};
    lib.segment_decode=[](mnb_segment *,uint32_t,uint32_t rows,const float *in,float *out) {
        int32_t ids[8]; float weights[8];
        if(ask(whom,3,rows,ids,weights)) return -1;
        std::copy(in,in+rows*12,out);
        return 0;
    };
    lib.border_choice_v1=[](mnb_segment *,int32_t,mnb_choice_fn f,void *to) {ask=f; whom=to; return 0;};
    lib.place_experts_v1=[](mnb_segment *,int32_t,const int32_t *,const mnb_helpers *) {return 0;};
    lib.place_times_v1=[](mnb_segment *,mnb_place_times *times,uint32_t count) {
        if(count!=(local_block==3?1u:2u)) return -1;
        for(uint32_t i=0;i<count;i++) times[i].block=3+int(i);
        return 0;
    };
    lib.border_bind_v1=mnb_border_bind_v1;
    lib.border_route_v1=mnb_border_route_v1;
    lib.pool_create_v1=mnb_pool_create_v1;
    lib.pool_destroy_v1=mnb_pool_destroy_v1;
    lib.pool_tensor_v1=mnb_pool_tensor_v1;
    lib.pool_start_v1=mnb_pool_start_v1;
    lib.pool_finish_v1=mnb_pool_finish_v1;
    lib.pool_memory_v1=mnb_pool_memory_v1;
    mnb::Session s(lib,0,"",1);
    mnb_layer layers[]={{3,0,MNB_FFN_ROUTED,0},{4,0,MNB_FFN_ROUTED,0}};
    mnb_segment_desc d{};
    d.layers=layers; d.n_layers=2;
    d.width=4; d.streams=3; d.capacity=4096; d.max_rows=8; d.max_rollback=3;
    d.experts=8; d.experts_used=1; d.expert_width=4; d.latent=2;
    const auto part=mnb::border::share(env("PART"),env("MNB_MODEL_SHA256"),d.experts);
    mnb::Helpers local;
    local.blocks.resize(1); local.blocks.front().first=local_block;
    local.batches.push_back({local_block,1,1,0,0,{}});
    mnb::border::Second here(s,d,3,part,{},local,[](void *to,size_t n){return std::fread(to,1,n,stdin)==n;});
    here.ready();
    serve(s,d,3,0,2,true,nullptr,nullptr,&local,nullptr,&here);
    return 0;
} catch(const std::exception &e) {std::fprintf(stderr,"%s",e.what()); return 1;}
`;

test('native helper timing counts distinct local and border blocks, CPU pool checks every row',t=>{
  const win=process.platform==='win32',compiler=process.env.CXX||(win?'cl.exe':'c++');
  if(spawnSync(compiler,[win?'/?':'--version'],{windowsHide:true}).error?.code==='ENOENT')
    return t.skip('Needs a C++17 compiler on PATH');
  const cwd=mkdtempSync(join(tmpdir(),'moenet-border-times-'));
  t.after(()=>rmSync(cwd,{recursive:true,force:true}));
  const include=fileURLToPath(new URL('../runtime/backend/',import.meta.url));
  writeFileSync(join(cwd,'test.cpp'),source);
  const exe=join(cwd,win?'test.exe':'test');
  const flags=win?['/nologo','/EHsc','/std:c++17','/I',include,'test.cpp']:
    ['-std=c++17','-pthread','-I',include,'test.cpp','-ldl','-o',exe];
  const result=spawnSync(compiler,flags,{cwd,windowsHide:true,encoding:'utf8',timeout:90000});
  assert.ifError(result.error);
  assert.equal(result.status,0,result.stdout+result.stderr);
  const model='ab'.repeat(32),env={MNB_MODEL_SHA256:model,PART:['moenet-border-v1',model,'cd'.repeat(32),2,3,'none','1,5'].join(' ')};
  const run=(args,input)=>{
    const r=spawnSync(exe,args,{cwd,env,input,windowsHide:true,timeout:10000});
    assert.ifError(r.error);
    assert.equal(r.status,0,r.stderr.toString());
    return r;
  };
  run([]);
  const frame=Buffer.alloc(16+48);
  frame.write('MSG1');frame.writeUInt32LE(1,4);frame.writeUInt32LE(3,8);frame.writeUInt32LE(1,12);
  const message=Buffer.alloc(66);
  message.write('MBL1');message.writeUInt32LE(message.length-48,4);message.writeUInt32LE(1,8);
  message[16]=1;message[17]=1;message.writeUInt16LE(2,18);message.writeUInt16LE(1,20);
  message.writeUInt16LE(5,48);message.writeFloatLE(1,50);message.writeFloatLE(.5,58);message.writeFloatLE(.25,62);
  for(const block of ['3','4']) {
    const r=run([block],Buffer.concat([frame,message]));
    assert.deepEqual(r.stdout.subarray(24),frame);
    assert.deepEqual(r.stderr.toString().match(/MOENET_EXPERT_EXCHANGE 1 BLOCK \d+/g),['MOENET_EXPERT_EXCHANGE 1 BLOCK '+block]);
  }
});
