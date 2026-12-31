import test from 'node:test';
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {mkdtempSync,readFileSync,rmSync,writeFileSync} from 'node:fs';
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

// Two workers of one machine get SIGTERM together. The next one is idle and ends at once, this one
// is still computing and then has nobody to give its batch to. Everything happens in the last of
// BATCHES. The next worker never takes a batch, so the fifth finds no free slot.
// stop BATCHES PROFILE [stop] [dead] [nan] [owner] [mark] [full] [slow] [wait]
// With "mark" the end of a stream follows the batches, and everything happens while it is passed on.
// "full" fills the bell first. "slow" takes the oldest batch one second later.
const handoffSource=`
#include <cmath>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <thread>
#define main segment_entry
#include "segment.cpp"
#undef main
static int left=0;
static bool stop_now=false,dead=false,nan_out=false,owner=false,at_mark=false,full=false,slow=false;
static uint32_t *area=nullptr;
extern "C" ssize_t __real_send(int,const void *,size_t,int);
static void event() {
    if(full) while(__real_send(6,"fill",4,MSG_NOSIGNAL|MSG_DONTWAIT)>0);
    if(slow) std::thread([] {usleep(1000000); __atomic_store_n(area+16+16+1,1,__ATOMIC_RELEASE);}).detach(); // ticket 1
    if(dead) close(30);
    if(stop_now) std::raise(SIGTERM);
}
extern "C" ssize_t __wrap_send(int fd,const void *data,size_t bytes,int flags) {
    if(at_mark && bytes>=4 && !std::memcmp(data,"EXS1",4)) event();
    return __real_send(fd,data,bytes,flags);
}
int main(int argc,char **argv) try {
    left=std::atoi(argv[1]);
    for(int i=3;i<argc;i++) {
        const std::string a=argv[i];
        if(a=="wait") continue; // nothing happens, the next worker only never reads
        (a=="stop"?stop_now:a=="dead"?dead:a=="nan"?nan_out:a=="mark"?at_mark:a=="full"?full:a=="slow"?slow:owner)=true;
    }
    const uint32_t bytes=8*512*3*4,head[]={handoff_magic,handoff_slots,bytes,3,5};
    const int file=memfd_create("area",0);
    int bell[2];
    require(file>=0 && !socketpair(AF_UNIX,SOCK_STREAM,0,bell) && !ftruncate(file,4096+handoff_slots*bytes) &&
            pwrite(file,head,sizeof(head),0)==sizeof(head),"no test area");
    area=static_cast<uint32_t *>(mmap(nullptr,4096,PROT_READ|PROT_WRITE,MAP_SHARED,file,0));
    const int out=fcntl(bell[0],F_DUPFD,20),next=fcntl(bell[1],F_DUPFD,20),shared=fcntl(file,F_DUPFD,20);
    require(area!=MAP_FAILED && dup2(shared,5)==5 && dup2(out,6)==6 && dup2(next,30)==30,"no test descriptors");
    for(int fd=3;fd<64;fd++) if(fd!=5 && fd!=6 && fd!=30) close(fd);
    setenv("MOENET_HANDOFF_OUT","1",1);
    if(at_mark) setenv("MNB_EXPERT_FRAMES","1",1);
    finish_batches();
    mnb::Library lib("");
    lib.open=[](const mnb_open_options *,mnb_device **){return 0;};
    lib.close=[](mnb_device *){};
    lib.segment_memory=[](mnb_segment *,mnb_memory *){return 0;};
    lib.segment_reset=[](mnb_segment *){return 0;};
    lib.segment_decode=[](mnb_segment *,uint32_t pos,uint32_t,const float *,float *y) {
        if(--left || at_mark) return 0;
        if(nan_out) y[7]=NAN;
        // "written" and "taken" of the slot for this batch
        if(owner) area[16+(pos+1)%handoff_slots*16+(stop_now?0:1)]=99;
        event();
        return 0;
    };
    lib.expert_read_v2=[](mnb_segment *,mnb_expert_sink_v2_fn sink,void *to) {
        const int32_t ids[]={0,1,2,3,4,5,6,7,8,9};
        return sink(to,3,1,10,ids,1,-1,-1);
    };
    mnb::Session s(lib,0,"",1);
    mnb_segment_desc d{};
    d.width=512; d.streams=3; d.capacity=4096; d.max_rows=8; d.max_rollback=3;
    mnb::ExpertStats stats(argv[2],"test","cpu","test","baseline",0,false,-1,0,-1,7,at_mark);
    serve(s,d,3,5,1,true,nullptr,&stats,nullptr);
    _exit(0); // no destructor: serve() itself has to store the counts
} catch(const std::exception &e) {std::fprintf(stderr,"%s",e.what()); return 1;}
`;

test('A stop forgives only the end of the next worker, never wrong data or a damaged hand-off',t=>{
  const exe=build(t,handoffSource,['-Wl,--wrap=send']);
  if(!exe) return;
  const ended='the next worker ended',stalled='the next worker stopped reading',data='invalid segment output',owner='hand-off slot changed owner';
  let n=0;
  for(const [batches,what,error] of [
    [2,'stop dead',''],[5,'stop dead',''],[2,'dead',ended],[5,'dead',ended],
    [2,'stop nan',data],[2,'nan',data],[2,'stop nan dead',data],[5,'stop nan dead',data],
    [1,'mark stop dead',''],[1,'mark dead',ended],[1,'mark stop',''],
    [2,'stop owner',owner],[5,'stop owner',owner],[5,'stop owner nan dead',owner],[2,'owner',owner],[2,'stop owner dead',owner],[5,'stop owner dead',owner],
    // The next worker lives. A free slot or room in the bell is all that a batch needs.
    [2,'stop',''],[5,'stop slow',''],[5,'stop',stalled],[5,'stop nan',data],[1,'mark stop full',stalled],[1,'mark stop full dead',''],
    // Without a stop there is no limit.
    [5,'slow',''],[5,'wait',null],[1,'mark full',null],
  ]) {
    const batch=16+512*3*4,mark=what.startsWith('mark'),input=Buffer.alloc(16+batches*batch+(mark?16:0));
    input.write('MHO1');input.writeUInt32LE(16,4);
    for(let i=0;i<batches;i++) {
      const at=16+i*batch;
      input.write('MSG1',at);input.writeUInt32LE(i+1,at+4);input.writeUInt32LE(3,at+8);input.writeUInt32LE((i<<16|1)>>>0,at+12);
    }
    if(mark) {input.write('EXS1',16+batches*batch);input.writeUInt32LE(2,16+batches*batch+4);}
    const profile=exe+'-'+n+++'.json',name=batches+' batches, '+what,began=performance.now();
    const run=spawnSync(exe,[String(batches),profile,...what.split(' ')],{input,timeout:error===null?4000:10000,killSignal:'SIGKILL',env:{}});
    if(error===null) {assert.equal(run.signal,'SIGKILL',name);continue;}
    // The launcher kills a worker 5 seconds after its first signal.
    if(what.startsWith('stop')||what.startsWith('mark stop')) assert.ok(performance.now()-began<4500,name+' took too long');
    assert.equal(run.stderr.toString(),error,name);
    assert.equal(run.status,error?1:0,name);
    // No reply for a batch that nobody could take. A clean end
    // stores every other batch in serve() itself.
    const passed=mark||['stop','stop slow','slow'].includes(what)&&!error?batches:batches-1;
    assert.equal(run.stdout.length,24+16*passed,name);
    // An error too leaves the counts of all answered batches.
    if(passed) assert.equal(JSON.parse(readFileSync(profile)).batches[0].count,passed,name);
  }
});

// The other side: the worker before lives but is silent. "race" stops between the last look at the flag
// and poll(), after stdin was closed. "part" stops while half a notice is there.
const receiverSource=`
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#define main segment_entry
#include "segment.cpp"
#undef main
static bool race=false,part=false;
static int reads=0;
extern "C" int __real_poll(pollfd *,nfds_t,int);
extern "C" int __wrap_poll(pollfd *p,nfds_t n,int ms) {
    if(race && n==2 && p[1].fd<0) {race=false; std::raise(SIGTERM);}
    return __real_poll(p,n,ms);
}
extern "C" ssize_t __real_recv(int,void *,size_t,int);
extern "C" ssize_t __wrap_recv(int fd,void *to,size_t n,int flags) {
    if(part && ++reads==2) std::raise(SIGTERM);
    return __real_recv(fd,to,n,flags);
}
int main(int,char **argv) try {
    (argv[1][0]=='r'?race:part)=true;
    const uint32_t bytes=8*512*3*4,head[]={handoff_magic,handoff_slots,bytes,2,3};
    const int file=memfd_create("area",0);
    int bell[2];
    require(file>=0 && !socketpair(AF_UNIX,SOCK_STREAM,0,bell) && !ftruncate(file,4096+handoff_slots*bytes) &&
            pwrite(file,head,sizeof(head),0)==sizeof(head),"no test area");
    const int mine=fcntl(bell[0],F_DUPFD,20),other=fcntl(bell[1],F_DUPFD,20),shared=fcntl(file,F_DUPFD,20);
    require(dup2(shared,3)==3 && dup2(mine,4)==4 && dup2(other,30)==30,"no test descriptors");
    if(part) require(write(30,"0123456789",10)==10,"no notice");
    setenv("MOENET_HANDOFF_IN","1",1);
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

test('A stop also ends the wait for a silent worker before',t=>{
  const exe=build(t,receiverSource,['-Wl,--wrap=poll','-Wl,--wrap=recv']);
  if(!exe) return;
  const input=Buffer.alloc(16);
  input.write('MHO1');input.writeUInt32LE(8,4);
  for(const [what,error] of [['race',''],['part','the worker before stopped inside a notice']]) {
    const began=performance.now(),run=spawnSync(exe,[what],{input,timeout:10000,killSignal:'SIGKILL',env:{}});
    assert.equal(run.stderr.toString(),error,what);
    assert.equal(run.status,error?1:0,what);
    assert.ok(performance.now()-began<4500,what+' took too long');
  }
});
