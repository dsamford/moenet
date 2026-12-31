import test from 'node:test';
import assert from 'node:assert/strict';
import {spawn,spawnSync} from 'node:child_process';
import {closeSync,mkdtempSync,readFileSync,rmSync,writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {handoffStdio,Neighbours,openArea,receives,sends,startFrame} from '../runtime/wan/handoff.mjs';

// The real segment loop with a stand-in for the card. Every decode takes 30 ms and is logged. A
// row's result depends on its values and position, so a reply with another frame's rows shows up.
const source=`
#include <sys/mman.h>
#include <sys/socket.h>
#define main segment_entry
#include "segment.cpp"
#undef main
static int fail_at=-1,held=0; // rows in the cache
int main(int argc,char **argv) try {
    const int most=std::atoi(argv[1]);
    const char *profile=argc>2 && *argv[2]?argv[2]:nullptr;
    if(argc>3) fail_at=std::atoi(argv[3]);
    if(std::getenv("STALLED")) {
        // Play the preceding worker too. Ring once, then leave the next notice unfinished.
        int bell[2];
        require(!socketpair(AF_UNIX,SOCK_STREAM,0,bell) && dup2(bell[0],4)==4 &&
                dup2(bell[1],6)==6 && dup2(3,5)==5,"no bell");
        Handoff before;
        setenv("MOENET_HANDOFF_OUT","1",1);
        require(before.offer(2,3,16*48*4)==handoff_sends,"no area");
        unsetenv("MOENET_HANDOFF_OUT");
        setenv("MOENET_HANDOFF_IN","1",1);
        const uint32_t h[]={0x3147534d,1,2,16};
        const float x[16*48]={};
        before.give(h,x,16*48);
        require(send(6,"x",1,0)==1,"no partial notice");
    }
    finish_batches();
    mnb::Library lib("");
    lib.open=[](const mnb_open_options *,mnb_device **){return 0;};
    lib.close=[](mnb_device *){};
    lib.last_error=[](mnb_device *){return "broken card";};
    lib.backend_name=[]{return "test";};
    lib.segment_memory=[](mnb_segment *,mnb_memory *){return 0;};
    lib.segment_reset=[](mnb_segment *){held=0; return 0;};
    lib.segment_seek=[](mnb_segment *,uint32_t pos){held=int(pos); std::fprintf(stderr,"seek %u\\n",pos); return 0;};
    lib.segment_rollback=[](mnb_segment *,uint32_t pos){held=int(pos); std::fprintf(stderr,"rollback %u\\n",pos); return 0;};
    static int rows=0;
    lib.segment_decode=[](mnb_segment *,uint32_t pos,uint32_t n,const float *x,float *y) {
        if(std::getenv("STALLED")) {
            // Wait until read-ahead has consumed the partial notice before failing the card.
            char c;
            while(recv(4,&c,1,MSG_PEEK|MSG_DONTWAIT)>0) usleep(1000);
            std::fprintf(stderr,"reader inside notice\\n");
        }
        if(int(pos)!=held || (fail_at>=0 && int(pos)<=fail_at && fail_at<int(pos+n))) return 1;
        std::fprintf(stderr,"decode %u %u\\n",pos,n);
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        for(uint32_t t=0;t<n;t++) for(int e=0;e<48;e++) y[t*48+e]=x[t*48+e]*2+float(pos+t);
        held=int(pos+n); rows=int(n);
        return 0;
    };
    lib.expert_read_v2=[](mnb_segment *,mnb_expert_sink_v2_fn sink,void *to) {
        std::vector<int32_t> ids;
        for(int t=0;t<rows;t++) for(int i=0;i<10;i++) ids.push_back((held-rows+t)%50*10+i);
        return sink(to,3,uint32_t(rows),10,ids.data(),8,-1,-1);
    };
    mnb::Session s(lib,0,"",1);
    mnb_segment_desc d{};
    d.width=16; d.streams=3; d.capacity=4096; d.max_rows=most; d.max_rollback=3;
    std::unique_ptr<mnb::ExpertStats> stats;
    if(profile) stats=std::make_unique<mnb::ExpertStats>(profile,"test","cpu","test","baseline",0,false,-1,0,-1,3,true);
    const char *first=std::getenv("FIRST"),*next=std::getenv("NEXT");
    mnb::Helpers helpers;
    // The refusal comes before anything looks at the border layer.
    alignas(64) static char room[std::max(sizeof(mnb::border::First),sizeof(mnb::border::Second))];
    const char *border=std::getenv("BORDER");
    auto *border_next=border && *border=='1'?reinterpret_cast<mnb::border::First *>(room):nullptr;
    auto *border_here=border && *border=='2'?reinterpret_cast<mnb::border::Second *>(room):nullptr;
    serve(s,d,first?std::atoi(first):3,next?std::atoi(next):0,1,true,nullptr,stats.get(),std::getenv("HELPERS")?&helpers:nullptr,border_next,border_here,16);
    return 0;
} catch(const std::exception &e) {std::fprintf(stderr,"%s\\n",e.what()); return 1;}
`;

function build(t) {
  const compiler=process.env.CXX||'c++';
  if(process.platform!=='linux'||spawnSync(compiler,['--version']).status!==0) {
    t.skip('Needs Linux and a C++17 compiler');
    return;
  }
  const cwd=mkdtempSync(join(tmpdir(),'moenet-join-'));
  t.after(()=>rmSync(cwd,{recursive:true,force:true}));
  writeFileSync(join(cwd,'join.cpp'),source);
  const include=fileURLToPath(new URL('../runtime/backend/host/',import.meta.url));
  const exe=join(cwd,'join');
  const built=spawnSync(compiler,['-std=c++17','-D_GNU_SOURCE','-pthread','-I',include,'join.cpp','-ldl','-o',exe],{cwd,encoding:'utf8'});
  assert.equal(built.status,0,built.stderr);
  return exe;
}

const width=48;
function frame(seq,pos,rows,bad) {
  const b=Buffer.alloc(16+rows*width*4);
  b.write('MSG1');b.writeUInt32LE(seq,4);b.writeUInt32LE(3,8);b.writeUInt32LE((pos<<16|rows)>>>0,12);
  for(let i=0;i<rows*width;i++) b.writeFloatLE(((pos*width+i)*7)%1000,16+4*i);
  if(bad) b.writeFloatLE(NaN,16);
  return b;
}
function mark(kind,value) {
  const b=Buffer.alloc(16);
  b.write('EXS1');b.writeUInt32LE(kind,4);b.writeUInt32LE(value,8);
  return b;
}
function reply(f) {
  const b=Buffer.from(f),place=f.readUInt32LE(12),pos=place>>>16;
  for(let i=0;i<(f.length-16)/4;i++) b.writeFloatLE(f.readFloatLE(16+4*i)*2+pos+Math.floor(i/width),16+4*i);
  return b;
}
const prompt=(rows,seq=1,pos=0)=>{
  const list=[];
  for(let at=pos;at<rows;at+=16) list.push(frame(seq++,at,Math.min(16,rows-at)));
  return list;
};
const decodes=text=>[...text.matchAll(/^decode (\d+) (\d+)$/gm)].map(m=>[Number(m[1]),Number(m[2])]);
const run=(exe,args,parts,env={})=>{
  const r=spawnSync(exe,args.map(String),{input:Buffer.concat(parts),timeout:20000,killSignal:'SIGKILL',env,maxBuffer:1<<26});
  return {...r,text:r.stderr.toString(),replies:r.stdout.subarray(24)};
};

test('A native worker joins waiting prompt frames and answers every frame separately, in order',t=>{
  const exe=build(t);
  if(!exe) return;
  const frames=prompt(1000),want=Buffer.concat(frames.map(reply));
  for(const most of [16,64,256]) {
    const r=run(exe,[most],frames,{MOENET_GPU_TIMING:'1'});
    assert.equal(r.status,0,r.text);
    assert.ok(r.replies.equals(want),'replies at '+most);
    // The parent still sees frames of at most 16 rows in the ready frame
    assert.equal(r.stdout.readUInt32LE(12)>>>8&255,16);
    const sizes=decodes(r.text);
    assert.equal(sizes.reduce((n,[,rows])=>n+rows,0),1000);
    assert.equal(Math.max(...sizes.map(x=>x[1])),most);
    assert.deepEqual(sizes.at(-1),[992,8]); // the last odd frame runs alone
    assert.equal([...r.text.matchAll(/^MOENET_GPU_SEGMENT /gm)].length,63);
    // One line per run of the card: its frames, rows and times
    const runs=[...r.text.matchAll(/^MOENET_GPU_BATCH (\d+) (\d+) (\d+) ([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+)$/gm)].map(m=>m.slice(1).map(Number));
    assert.equal(runs.length,most>16?sizes.length:0);
    let frame=1;
    for(const [i,[id,count,rows,ms,decode,wait,here]] of runs.entries()) {
      assert.deepEqual([id,rows],[frame,sizes[i][1]]);
      assert.equal(count,Math.ceil(rows/16));
      assert.ok(decode<=ms&&wait<=here);
      frame+=count;
    }
  }
});

test('Output rounds, marks, a second request and the warm-up jump are never joined',t=>{
  const exe=build(t);
  if(!exe) return;
  // Both requests end in short rounds, one with a rollback into the last prompt batch.
  const first=prompt(160),second=prompt(96,14);
  const frames=[...first,frame(11,158,4),frame(12,162,4),frame(13,163,2),...second];
  const r=run(exe,[256,exe+'-marks.json'],[mark(1,160),...first,frame(11,158,4),frame(12,162,4),frame(13,163,2),mark(2,165),mark(1,96),...second,mark(2,96)],{MNB_EXPERT_FRAMES:'1'});
  assert.equal(r.status,0,r.text);
  assert.ok(r.replies.equals(Buffer.concat(frames.map(reply))));
  const sizes=decodes(r.text);
  for(const [pos,rows] of sizes) assert.ok(rows%16===0||[[158,4],[162,4],[163,2]].some(x=>x[0]===pos&&x[1]===rows),pos+' '+rows);
  assert.match(r.text,/^rollback 158$/m);
  assert.match(r.text,/^rollback 163$/m);
  const warm=run(exe,[256],[frame(1,0,16),frame(2,2040,16),frame(3,2056,16)],{MOENET_WARM_PREFIX:'2056'});
  assert.equal(warm.status,0,warm.text);
  assert.deepEqual(decodes(warm.text).slice(0,1),[[0,16]]);
  assert.match(warm.text,/^seek 2040$/m);
});

test('Joined batches are counted per frame, as without joining',t=>{
  const exe=build(t);
  if(!exe) return;
  const counts=most=>{
    const file=exe+most+'.json';
    const r=run(exe,[most,file],[mark(1,512),...prompt(512),mark(2,512)],{MNB_EXPERT_FRAMES:'1'});
    assert.equal(r.status,0,r.text);
    return JSON.parse(readFileSync(file));
  };
  const strip=x=>JSON.stringify(x,(k,v)=>/ms|time|started|updated|created|run|at$/i.test(k)?undefined:v);
  assert.equal(strip(counts(256)),strip(counts(16)));
});

test('Errors and stops with joined frames in flight',async t=>{
  const exe=build(t);
  if(!exe) return;
  // An error keeps every reply before it and never sends a wrong one.
  const frames=prompt(640);
  for(const [name,args,parts,error] of [
    ['card',[256,'',300],frames,/^test: broken card$/m],
    ['nonfinite',[256],[...frames.slice(0,20),frame(21,320,16,true),...frames.slice(21)],/^nonfinite segment input$/m],
    ['cut',[256],[...frames.slice(0,20),frames[20].subarray(0,500)],/^truncated segment payload$/m],
    ['sequence',[256],[...frames.slice(0,20),frame(20,320,16)],/^invalid segment header, sequence, position or batch size$/m],
    ['gap',[256],[...frames.slice(0,20),frame(21,352,16)],/^segment position skips or exceeds retained history$/m],
  ]) {
    const r=run(exe,args,parts),want=Buffer.concat(frames.slice(0,20).map(reply));
    assert.equal(r.status,1,name+': '+r.text);
    assert.match(r.text,error,name);
    assert.ok(r.replies.length%(16+16*width*4)===0,name);
    assert.ok(want.subarray(0,r.replies.length).equals(r.replies),name);
    if(name!=='card') assert.equal(r.replies.length,want.length,name);
  }
  // The parent keeps the pipe open: neither an error nor a stop may wait for more input.
  const open=(args,parts,after)=>new Promise((resolve,reject)=>{
    const child=spawn(exe,args.map(String),{env:{}}),out=[];
    let text='';
    const timer=setTimeout(()=>{child.kill('SIGKILL');reject(Error('the worker hangs'));},10000);
    child.stdin.on('error',()=>{});
    child.stdout.on('data',b=>out.push(b));
    child.stderr.on('data',b=>{text+=b;});
    child.on('close',(code,signal)=>{clearTimeout(timer);resolve({code,signal,text,replies:Buffer.concat(out).subarray(24)});});
    child.stdin.write(Buffer.concat(parts));
    after?.(child);
  });
  const broken=await open([256,'',300],frames);
  assert.equal(broken.code,1,broken.text);
  const stopped=await open([64],frames,child=>child.stdout.once('data',()=>setTimeout(()=>child.kill('SIGTERM'),50)));
  assert.equal(stopped.code,0,stopped.text);
  assert.ok(stopped.replies.length<Buffer.concat(frames).length);
  assert.ok(Buffer.concat(frames.map(reply)).subarray(0,stopped.replies.length).equals(stopped.replies));
  const idle=await open([64],frames.slice(0,3),child=>setTimeout(()=>child.kill('SIGTERM'),400));
  assert.equal(idle.code,0,idle.text);
  assert.equal(idle.replies.length,3*(16+16*width*4));
});

test('A failed joined decode stops read-ahead inside a partial hand-off notice',t=>{
  const exe=build(t);
  if(!exe) return;
  const fd=openArea(16*width*4,2,3);
  assert.notEqual(fd,null);
  t.after(()=>closeSync(fd));
  const r=spawnSync(exe,['64','','0'],{input:startFrame(receives),stdio:['pipe','pipe','pipe',fd],
    env:{STALLED:'1'},timeout:7000,killSignal:'SIGKILL'});
  const text=r.stderr.toString();
  assert.match(text,/reader inside notice/);
  assert.equal(r.status,1,text+' '+r.error);
  assert.match(text,/test: broken card/);
  assert.equal(r.stdout.length,24);
});

test('Joining works through shared memory between three workers, with fewer slots than frames in flight',async t=>{
  const exe=build(t);
  if(!exe) return;
  const blocks=[3,5,8],row=new Neighbours('shared',16*width*4,blocks),workers=[];
  for(let i=0;i<3;i++) workers.push(await row.open(i,handoff=>{
    const child=spawn(exe,['256',exe+'-shared-'+i+'.json'],{stdio:handoffStdio(handoff),env:{MNB_EXPERT_FRAMES:'1',FIRST:String(blocks[i]),NEXT:String(blocks[i+1]??0),
      ...(handoff.receive&&{MOENET_HANDOFF_IN:'1'}),...(handoff.send&&{MOENET_HANDOFF_OUT:'1'})}}),out=[];
    const worker={child,bell:handoff.send&&child.stdio[6],out,text:''};
    child.stdout.on('data',b=>out.push(b));
    child.stderr.on('data',b=>{worker.text+=b;});
    worker.closed=new Promise(done=>child.on('close',done));
    return worker;
  }));
  row.close();
  t.after(()=>workers.forEach(w=>w.child.kill('SIGKILL')));
  workers.forEach((w,i)=>w.child.stdin.write(startFrame((i?receives:0)|(i<2?sends:0))));
  const frames=[...prompt(800),frame(51,800,5),frame(52,803,2)];
  workers[0].child.stdin.write(Buffer.concat([mark(1,800),...frames,mark(2,805)]));
  for(const w of workers) w.child.stdin.end();
  const codes=await Promise.all(workers.map(w=>w.closed));
  assert.deepEqual(codes,[0,0,0],workers.map(w=>w.text).join('\n'));
  let want=frames;
  for(let i=0;i<3;i++) want=want.map(reply);
  const last=Buffer.concat(want);
  for(let at=0,i=0;i<frames.length;at+=frames[i++].length) last.writeUInt32LE(8,at+8);
  assert.ok(Buffer.concat(workers[2].out).subarray(24).equals(last));
  for(const w of workers) {
    assert.ok(Math.max(...decodes(w.text).map(x=>x[1]))>64,w.text);
    assert.match(w.text,/^rollback 803$/m);
  }
  // Marks keep their place in the order, so every worker counted the same rows.
  const counted=workers.map((_,i)=>JSON.parse(readFileSync(exe+'-shared-'+i+'.json')).streams);
  assert.equal(counted[0].length,1);
  const rows=list=>JSON.stringify(list,(k,v)=>/start|update|time/i.test(k)?undefined:v);
  assert.equal(rows(counted[1]),rows(counted[0]));
  assert.equal(rows(counted[2]),rows(counted[0]));
});

test('A worker with experts or a border layer elsewhere refuses larger batches than one frame',t=>{
  const exe=build(t);
  if(!exe) return;
  const run=(rows,env)=>spawnSync(exe,[String(rows)],{input:Buffer.alloc(0),env:{...process.env,...env},encoding:'latin1'});
  for(const env of [{HELPERS:'1'},{BORDER:'1'},{BORDER:'2'}]) {
    const large=run(32,env);
    assert.equal(large.status,1);
    assert.match(large.stderr,/joined frames with experts elsewhere/);
  }
  assert.equal(run(16,{HELPERS:'1'}).status,0);
  assert.equal(run(32,{}).status,0);
});
