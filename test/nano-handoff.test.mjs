// Nano workers of one machine: shared memory between native neighbours, and batches
// written ahead. The launcher, the site and handoff.hpp are the real ones. Only the
// arithmetic of a worker is a stand-in.
import test from 'node:test';
import {placeholder} from './gpu-placeholder.mjs';
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {mkdirSync,mkdtempSync,readdirSync,readFileSync,rmSync,writeFileSync} from 'node:fs';
import {mkdtemp,rm} from 'node:fs/promises';
import {connect,createServer} from 'node:net';
import {once} from 'node:events';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {setTimeout as pause} from 'node:timers/promises';
import {fileURLToPath} from 'node:url';
import {connectGpuSite,startGpuListener} from '../runtime/wan/gpu-site.mjs';
import {nativeWorker} from '../runtime/wan/gpu-native.mjs';
import {handoffMode,joinStages,Neighbours} from '../runtime/wan/handoff.mjs';
import {layerIndex} from '../runtime/wan/layer-files.mjs';
import {limit} from '../runtime/wan/peer.mjs';
import {profiles,replySize,segmentRowBytes} from '../runtime/wan/network.mjs';
import {launch,reader} from '../runtime/wan/transport.mjs';
import {siteConfig} from '../tools/gpu-plan.mjs';
import {calculator,frame} from './chain-fakes.mjs';

const include=fileURLToPath(new URL('../runtime/wan/',import.meta.url));
const compiler=process.platform==='linux'&&spawnSync('c++',['--version']).status===0;
const native={skip:compiler?false:'Needs Linux and a C++17 compiler on PATH',timeout:60000};
const root=compiler?mkdtempSync(join(tmpdir(),'moenet-nano-handoff-')):undefined;
if(root) {
  // The launcher finds its workers below the home directory.
  process.env.HOME=root;
  process.on('exit',()=>rmSync(root,{recursive:true,force:true}));
}
const worker=`
#include <cmath>
#include <sys/ioctl.h>
#include <unistd.h>
#include <vector>
#include <string>
#include "segment-context.hpp"
#include "handoff.hpp"
using namespace moenet_native;
constexpr size_t width=9216;
static void need(bool ok,const char *why) {if(!ok) throw std::runtime_error(why);}
static void put(const void *p,size_t n) {need(std::fwrite(p,1,n,stdout)==n,"closed coordinator");}
static int number(const std::string &name,int other) {const char *v=std::getenv(name.c_str()); return v?std::atoi(v):other;}
int main(int argc,char **argv) try {
    need(argc>4,"arguments");
    const std::string device=argv[2],blocks=argv[4];
    const int first=std::atoi(blocks.c_str()),count=1+int(std::count(blocks.begin(),blocks.end(),','));
    const bool tail=std::getenv("MOENET_RETURN_HEAD");
    static const int routed[]={ROUTED,0};
    int at=0; while(routed[at]!=first) at++;
    const int next=routed[at+count];
    const int rows_limit=number("MOENET_GPU_ROWS",8),drafts=gpu_drafts(),capacity=context_size();
    const int slow=number("SLOW_"+device,0),bad=number("BAD_"+device,0),die=number("DIE_"+device,0),odd=number("ODD_"+device,0);
    Handoff handoff;
    const uint32_t flags=(tail?2:0)|(send_ahead()?cross_batch:0)|(uint32_t(rows_limit!=8?rows_limit:0)<<8)|(drafts!=3?uint32_t(drafts)<<16:0)|
        (std::getenv("OLD") && device==std::getenv("OLD")?0:handoff.offer(first,next,rows_limit*width*4));
    std::fprintf(stderr,"MOENET_GPU_DEVICE %s card (native cuda 0, path matrix)\\n",device.c_str());
    if(std::getenv("MNB_EXPERT_FILE")) std::fprintf(stderr,"MOENET_GPU_EXPERT_OPTIONS PROFILE 1 OVERLAP 0\\nMOENET_GPU_EXPERT_FRAMES 1\\n");
    std::fprintf(stderr,"MOENET_GPU_MEMORY WEIGHTS 1 STATE 8 SCRATCH 1 HOST 1\\n");
    const uint32_t ready[]={0x33474452u,uint32_t(count),uint32_t(capacity),flags,8,0};
    put(ready,sizeof(ready)); std::fflush(stdout);
    std::vector<float> in(rows_limit*width),out(in.size()),state(1);
    uint32_t last=0;
    for(;;) {
        uint32_t h[4];
        size_t n=sizeof(h);
        if(!handoff.receives()) n=std::fread(h,1,sizeof(h),stdin);
        else if(!handoff.header(h)) n=0;
        if(!n) {handoff.finish(); std::fprintf(stderr,"MOENET_GPU_ENDED AFTER %u\\n",last); return 0;}
        if(n==sizeof(h) && h[0]==0x31535845u) {
            std::fprintf(stderr,"MOENET_GPU_MARK %u %u AFTER %u\\n",h[1],h[2],last);
            if(handoff.sends()) handoff.note(h);
            continue;
        }
        if(n==sizeof(h) && !last && handoff.start(h)) {
            std::fprintf(stderr,"MOENET_GPU_JOINED IN %d OUT %d\\n",handoff.receives(),handoff.sends());
            continue;
        }
        int pos=0,rows=0;
        need(n==sizeof(h) && h[1]>last && h[2]==uint32_t(first) && decode_window(h[0],h[3],capacity,pos,rows),"invalid segment header");
        const size_t size=size_t(rows)*width;
        if(handoff.receives()) {
            handoff.take(in.data(),size);
            const float was=in[9];
            if(odd==int(h[1])) in[9]+=1;
            if(handoff.echoes()) {put(h,sizeof(h)); put(in.data(),size*4);}
            in[9]=was;
        } else need(std::fread(in.data(),4,size,stdin)==size,"truncated");
        if(slow) {
            usleep(slow);
            int waiting=0;
            if(!handoff.receives() && !ioctl(0,FIONREAD,&waiting) && waiting) std::fprintf(stderr,"MOENET_GPU_AHEAD %u\\n",h[1]);
        }
        need(die!=int(h[1]),"the card failed");
        need(size_t(pos)<state.size(),"gap");
        state.resize(pos+1);
        // The result depends on the order, the position and all rows before.
        for(int r=0;r<rows;r++) {
            const float sum=state.back()*0.5f+in[r*width];
            state.push_back(sum);
            for(size_t i=r*width;i<(r+1)*width;i++) out[i]=in[i]*0.75f+float(first)*0.01f+float(i%977)*0.001f+sum*0.001f;
        }
        if(bad==int(h[1])) out[5]=NAN;
        // As the real host does.
        for(size_t i=0;i<size;i++) need(std::isfinite(out[i]),"nonfinite output");
        const size_t produced=tail?size/3:size;
        if(handoff.sends()) handoff.give(h,out.data(),size);
        put(h,sizeof(h));
        if(!handoff.sends() || handoff.echoes()) put(out.data(),produced*4);
        need(!std::fflush(stdout),"reply failed");
        last=h[1];
    }
} catch(const std::exception &e) {std::fprintf(stderr,"%s\\n",e.what()); return 1;}
`;
if(compiler) {
  const {routed}=await import('../runtime/wan/network.mjs');
  const bin=join(root,'.cache','moenet-phase0-vulkan','build','bin'),src=join(root,'worker.cpp');
  mkdirSync(bin,{recursive:true});
  writeFileSync(src,'#include <algorithm>\n'+worker.replace('ROUTED',routed.join(',')));
  const made=spawnSync('c++',['-std=c++17','-O2','-Wall','-Wextra','-Werror','-I',include,'-o',join(bin,nativeWorker()),src],{encoding:'utf8'});
  assert.equal(made.status,0,made.stderr);
}

const index=layerIndex('mxfp4-q8'),cards=['Vulkan1','Vulkan2','Vulkan3'];
const example=site=>JSON.parse(readFileSync(new URL('../examples/gpu-'+site+'.json',import.meta.url),'utf8'));
const entry=id=>({id,backend:'cuda',index:0,path:'matrix',experts:'int8',slots:'0'});
const left=()=>readdirSync('/dev/shm').filter(f=>f.startsWith('moenet-'));

// Every session starts from the variables that this file was started with.
const original={...process.env};
function environment(values) {
  for(const k of Object.keys(process.env)) if(!Object.hasOwn(original,k)) delete process.env[k];
  Object.assign(process.env,original,values);
}
// A coordinator with one stand-in card and a machine with three native workers.
async function session(t,{mode='1',returnHead=true,depth=8,rows=8,env={},without=[]}={}) {
  environment({MOENET_GPU_TIMING:'0',MOENET_HANDOFF:mode,...env});
  const log=t.mock.method(console,'error',()=>{});
  const dir=await mkdtemp(join(tmpdir(),'moenet-nano-'));
  t.after(()=>rm(dir,{recursive:true,force:true,maxRetries:5,retryDelay:100}));
  for(const {file,bytes} of [...index.layers,index.tail]) await placeholder(join(dir,file),bytes);
  const make=site=>siteConfig({...example(site),profile:'mxfp4-q8',layerFiles:true,layerCounts:[5,9,6,8],linuxDevices:cards},16384,16,
    {rows,draftMode:'adaptive',depth,returnHead});
  const [main,site]=[make('windows'),make('linux')];
  for(const s of [main,site]) s.verifyShard=async()=>true;
  site.natives=Object.fromEntries(cards.filter(c=>!without.includes(c)).map(c=>[c,entry(c)]));
  const server=createServer().listen(0,'127.0.0.1');
  await once(server,'listening');
  const other=once(server,'connection'),a=connect(server.address().port,'127.0.0.1');
  const [[b]]=await Promise.all([other,once(a,'connect')]);
  server.close();
  for(const s of [a,b]) {s.on('error',()=>{});t.after(()=>s.destroy());}
  const l=await startGpuListener(index,site,dir,launch,{socket:b,read:reader(b,true)});
  l.done.catch(()=>{});
  t.after(()=>l.close());
  const route=await connectGpuSite(index,main,dir,o=>calculator(o),{socket:a,read:reader(a,true)},depth);
  t.after(()=>route.close());
  return {route,l,said:()=>log.mock.calls.map(c=>c.arguments.join(' '))};
}

// Prompt batches in flight at once, then rounds with rollbacks.
async function request(route,first,rows=8,batches=12) {
  route.begin(profiles.loopback);
  const sent=[],out=[];
  let seq=first;
  for(let i=0;i<batches;i++) {
    if(sent.length-out.length===route.depth) out.push(await sent[out.length]);
    sent.push(route.compute(frame(seq++,i*rows,rows)));
    sent.at(-1).catch(()=>{});
  }
  while(out.length<sent.length) out.push(await sent[out.length]);
  let pos=batches*rows;
  for(const [n,keep] of [[4,4],[5,2],[1,1],[4,3]]) {
    out.push(await route.compute(frame(seq++,pos,n,n)));
    pos+=keep;
  }
  return {out,seq};
}
// The ledger wants a whole decoder request, which these tests do not run.
const body=out=>out.map(b=>Buffer.from(b.subarray(16)));
const joined=lines=>lines.filter(l=>l.includes('MOENET_GPU_JOINED')).sort();
const all=['W1 MOENET_GPU_JOINED IN 0 OUT 1','W2 MOENET_GPU_JOINED IN 1 OUT 1','W3 MOENET_GPU_JOINED IN 1 OUT 0'];
const plain=new Map();
async function pipes(t,options={}) {
  const key=JSON.stringify(options);
  if(!plain.has(key)) {
    const s=await session(t,{mode:'0',...options});
    plain.set(key,body((await request(s.route,1,options.rows)).out));
    assert.deepEqual(joined(s.said()),[]);
    await s.route.close();await s.l.close();
  }
  return plain.get(key);
}
function same(got,wanted) {
  assert.equal(got.length,wanted.length);
  for(const [i,b] of got.entries()) assert.ok(b.equals(wanted[i]),'different bits in batch '+(i+1));
}

for(const options of [{},{returnHead:false},{rows:16,depth:16},{rows:16,depth:64}])
  test('shared memory returns the same bits as pipes: '+JSON.stringify(options),native,async t=>{
    const wanted=await pipes(t,options);
    for(const mode of ['1','check']) {
      const s=await session(t,{mode,...options});
      same(body((await request(s.route,1,options.rows)).out),wanted);
      assert.deepEqual(joined(s.said()),all);
      await s.route.close();await s.l.close();
      assert.deepEqual(left(),[]);
      assert.equal(s.said().filter(l=>l.includes('MOENET_GPU_ENDED')).length,3);
    }
  });

test('a worker gets the next batch while it still computes',native,async t=>{
  const wanted=await pipes(t);
  for(const mode of ['0','1']) {
    const s=await session(t,{mode,env:{SLOW_Vulkan1:'15000',SLOW_Vulkan3:'15000'}});
    same(body((await request(s.route,1)).out),wanted);
    assert.ok(s.said().filter(l=>/W1 MOENET_GPU_AHEAD/.test(l)).length>=5,'Nothing was written ahead');
  }
});

test('a Vulkan or older worker keeps its neighbours on pipes, and the log says so',native,async t=>{
  const wanted=await pipes(t),older=await session(t,{env:{OLD:'Vulkan3'}});
  same(body((await request(older.route,1)).out),wanted);
  assert.deepEqual(joined(older.said()),['W1 MOENET_GPU_JOINED IN 0 OUT 1','W2 MOENET_GPU_JOINED IN 1 OUT 0']);
  assert.equal(older.said().filter(l=>l.startsWith('No shared memory between')).length,1);
});

test('a nonfinite value ends the session at the worker that made it',native,async t=>{
  for(const mode of ['0','1']) {
    const s=await session(t,{mode,env:{BAD_Vulkan2:'5'}});
    await assert.rejects(limit(request(s.route,1),20000));
    await assert.rejects(limit(s.l.done,20000),/W2.*nonfinite output/s);
    assert.deepEqual(left(),[]);
  }
});

test('the site names the worker that failed, not its neighbour',native,async t=>{
  for(const mode of ['0','1']) for(const card of cards) {
    const s=await session(t,{mode,env:{['DIE_'+card]:'6'}});
    await assert.rejects(limit(request(s.route,1),20000));
    await assert.rejects(limit(s.l.done,20000),e=>{
      assert.match(e.message,new RegExp('W'+card.at(-1)+'.*the card failed','s'));
      assert.equal(e.gpuWorker,Number(card.at(-1)));
      return true;
    });
  }
});

test('the check mode notices a batch that changed on the way',native,async t=>{
  const s=await session(t,{mode:'check',env:{ODD_Vulkan2:'4'}});
  await assert.rejects(limit(request(s.route,1),20000));
  await assert.rejects(limit(s.l.done,20000),/W2.*Hand-off changed a batch/s);
});

test('a site that is closed with batches in flight ends its workers quickly',native,async t=>{
  for(const mode of ['0','1']) {
    const s=await session(t,{mode,env:{SLOW_Vulkan2:'30000'}});
    const job=request(s.route,1);
    job.catch(()=>{});
    await pause(120);
    const start=performance.now();
    await s.l.close();
    assert.ok(performance.now()-start<2000,'The workers had to be stopped');
    assert.equal(s.said().filter(l=>l.includes('MOENET_GPU_ENDED')).length,3);
    await assert.rejects(limit(job,5000));
    assert.deepEqual(left(),[]);
  }
});

test('stream marks reach every worker at the same place with pipes and shared memory',native,async t=>{
  const seen=[];
  for(const mode of ['0','1','check']) {
    const dir=mkdtempSync(join(root,'profile-'));
    environment({MOENET_GPU_TIMING:'0',MOENET_HANDOFF:mode,MOENET_EXPERT_PROFILE:dir});
    const log=t.mock.method(console,'error',()=>{});
    const {workers}=siteConfig({...example('linux'),profile:'mxfp4-q8',layerFiles:true,layerCounts:[5,9,6,8],linuxDevices:cards},16384,16,{rows:8,draftMode:'adaptive'});
    const starts=[],sources=[],recorder={expertSource(i,x) {(starts[i]??=[]).push(x.stream);sources[i]=x;}};
    const neighbours=new Neighbours(handoffMode(),8*segmentRowBytes,workers.map(w=>w.blocks[0]));
    const files=workers.map(w=>w.segments.map(n=>'layer'+n));
    const open=workers.map((o,i)=>neighbours.launch(i,handoff=>launch(o,files[i][0],2,{layerFiles:files[i],native:entry(o.device),handoff,recorder,expertWarmup:true})));
    t.after(()=>Promise.all(open.map(w=>w.close())));
    await Promise.all(open.map(w=>w.ready()));
    assert.deepEqual(await joinStages(open,handoffMode()),[undefined,...Array(2).fill(mode==='0'?'pipe':'shared')]);
    const send=async(seq,pos)=>{
      let x=frame(seq,pos,8);
      for(const [i,w] of open.entries()) {
        x.writeUInt32LE(workers[i].blocks[0],8);
        if(!w.takes) await w.submit(x);
        x=await w.receive(x,replySize(8,false));
      }
      return x;
    };
    // The warm-up has no mark. The second request fails, the third is still open at the end.
    await send(1,0);
    await send(2,0);await send(3,8);
    for(const x of sources) x?.finish({status:'ok',finalPosition:15});
    await send(4,0);
    for(const x of sources) x?.finish({status:'failed'});
    await send(5,0);
    await Promise.all(open.map(w=>w.close()));
    neighbours.close();
    assert.deepEqual(starts.slice(1),[[1,2,3],[1,2,3],[1,2,3]]);
    const lines=log.mock.calls.map(c=>c.arguments.join(' ')).filter(l=>l.includes('MOENET_GPU_MARK'));
    log.mock.restore();
    const each=[1,2,3].map(i=>lines.filter(l=>l.startsWith('W'+i)).map(l=>l.slice(3)));
    assert.deepEqual(each[0].map(l=>l.replace('MOENET_GPU_MARK ','')),
      ['1 16384 AFTER 1','2 15 AFTER 3','1 16384 AFTER 3','2 0 AFTER 4','1 16384 AFTER 4','2 0 AFTER 5']);
    assert.deepEqual(each[1],each[0]);assert.deepEqual(each[2],each[0]);
    seen.push(each);
  }
  assert.deepEqual(seen[1],seen[0]);assert.deepEqual(seen[2],seen[0]);
});
