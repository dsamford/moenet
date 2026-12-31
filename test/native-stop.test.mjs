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
    serve(s,d,3,0,1,true,nullptr,nullptr,nullptr);
    return 0;
} catch(const std::exception &e) {std::fprintf(stderr,"%s",e.what()); return 1;}
`;

function build(t,text,flags) {
  const compiler=process.env.CXX||'c++';
  if(process.platform!=='linux'||spawnSync(compiler,['--version']).status!==0) {
    t.skip('Needs Linux and a C++17 compiler');
    return;
  }
  const cwd=mkdtempSync(join(tmpdir(),'moenet-stop-'));
  t.after(()=>rmSync(cwd,{recursive:true,force:true}));
  writeFileSync(join(cwd,'stop.cpp'),text);
  const include=fileURLToPath(new URL('../runtime/backend/host/',import.meta.url));
  const exe=join(cwd,'stop');
  const built=spawnSync(compiler,['-std=c++17','-D_GNU_SOURCE','-pthread','-I',include,'stop.cpp',...flags,'-ldl','-o',exe],{cwd,encoding:'utf8'});
  assert.equal(built.status,0,built.stderr);
  return exe;
}

test('SIGTERM during a partial segment payload drains cleanly, ordinary truncation remains an error',t=>{
  const exe=build(t,source,['-Wl,--wrap=fread']);
  if(!exe) return;
  const input=Buffer.alloc(20);
  input.write('MSG1');input.writeUInt32LE(1,4);input.writeUInt32LE(3,8);input.writeUInt32LE(1,12);
  for(const stop of [false,true]) {
    const run=spawnSync(exe,stop?['stop']:[],{input,timeout:5000,killSignal:'SIGKILL',env:{}});
    assert.equal(run.status,stop?0:1,run.stderr.toString());
    assert.equal(run.stdout.length,24); // RDG3 only
    assert.equal(run.stderr.toString(),stop?'':'truncated segment payload');
  }
});

// Two workers of one machine get SIGTERM together. The next one is idle and ends at once,
// this one is still computing and then has nobody to give its batch to.
const handoffSource=`
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#define main segment_entry
#include "segment.cpp"
#undef main
static bool interrupt=false;
int main(int argc,char **) try {
    interrupt=argc>1;
    const uint32_t bytes=8*512*3*4,area[]={handoff_magic,handoff_slots,bytes,3,5};
    const int file=memfd_create("area",0);
    int bell[2];
    require(file>=0 && !socketpair(AF_UNIX,SOCK_STREAM,0,bell) && !ftruncate(file,4096+handoff_slots*bytes) &&
            pwrite(file,area,sizeof(area),0)==sizeof(area),"no test area");
    const int out=fcntl(bell[0],F_DUPFD,20),next=fcntl(bell[1],F_DUPFD,20),shared=fcntl(file,F_DUPFD,20);
    require(dup2(shared,5)==5 && dup2(out,6)==6 && dup2(next,21)==21,"no test descriptors");
    for(int fd=3;fd<64;fd++) if(fd!=5 && fd!=6 && fd!=21) close(fd);
    setenv("MOENET_HANDOFF_OUT","1",1);
    finish_batches();
    mnb::Library lib("");
    lib.open=[](const mnb_open_options *,mnb_device **){return 0;};
    lib.close=[](mnb_device *){};
    lib.segment_memory=[](mnb_segment *,mnb_memory *){return 0;};
    lib.segment_reset=[](mnb_segment *){return 0;};
    lib.segment_decode=[](mnb_segment *,uint32_t,uint32_t,const float *,float *) {
        close(21);
        if(interrupt) std::raise(SIGTERM);
        return 0;
    };
    mnb::Session s(lib,0,"",1);
    mnb_segment_desc d{};
    d.width=512; d.streams=3; d.capacity=4096; d.max_rows=8; d.max_rollback=3;
    serve(s,d,3,5,1,true,nullptr,nullptr,nullptr);
    return 0;
} catch(const std::exception &e) {std::fprintf(stderr,"%s",e.what()); return 1;}
`;

test('SIGTERM for two workers at once is a clean stop, a next worker that dies alone remains an error',t=>{
  const exe=build(t,handoffSource,[]);
  if(!exe) return;
  const input=Buffer.alloc(32+512*3*4);
  input.write('MHO1');input.writeUInt32LE(16,4);
  input.write('MSG1',16);input.writeUInt32LE(1,20);input.writeUInt32LE(3,24);input.writeUInt32LE(1,28);
  for(const stop of [false,true]) {
    const run=spawnSync(exe,stop?['stop']:[],{input,timeout:5000,killSignal:'SIGKILL',env:{}});
    assert.equal(run.status,stop?0:1,run.stderr.toString());
    assert.equal(run.stdout.length,24); // no reply for the lost batch
    assert.equal(run.stderr.toString(),stop?'':'the next worker ended');
  }
});
