// Shared memory between the Flash workers of one machine. openStage, serveFlashHop and
// handoff.hpp are the real ones. Only the arithmetic of a worker is a stand-in.
import test from 'node:test';
import assert from 'node:assert/strict';
import childProcess,{spawnSync} from 'node:child_process';
import {closeSync,fstatSync,mkdirSync,mkdtempSync,readFileSync,readdirSync,rmSync,writeFileSync} from 'node:fs';
import {syncBuiltinESMExports} from 'node:module';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {duplexPair} from 'node:stream';
import {setTimeout as delay} from 'node:timers/promises';
import {fileURLToPath} from 'node:url';
import {gzipSync} from 'node:zlib';
import {serveFlashHop} from '../runtime/wan/flash-chain.mjs';
import {flashCodec} from '../runtime/wan/flash-codec.mjs';
import {joinStages,openStage,turn} from '../runtime/wan/flash-runtime.mjs';
import {nativeWorker} from '../runtime/wan/gpu-native.mjs';
import {handoffMode,Neighbours,openArea} from '../runtime/wan/handoff.mjs';
import {checkPart,packParts,partKind,readParts} from '../runtime/wan/run-report.mjs';

const include=fileURLToPath(new URL('../runtime/wan/',import.meta.url));
const header=readFileSync(join(include,'handoff.hpp'),'utf8');
const compiler=process.platform==='linux'&&spawnSync('c++',['--version']).status===0;
const native={skip:compiler?false:'Needs Linux and a C++17 compiler on PATH',timeout:60000};
const root=compiler?mkdtempSync(join(tmpdir(),'moenet-handoff-')):undefined;
if(root) process.on('exit',()=>rmSync(root,{recursive:true,force:true}));

const worker=`
#include "segment-context.hpp"
#include "handoff.hpp"
#include <cmath>
#include <unistd.h>
#include <vector>
using namespace moenet_native;
constexpr size_t width=16896;
static void need(bool ok,const char *why) {if(!ok) throw std::runtime_error(why);}
static void put(const void *p,size_t n) {need(std::fwrite(p,1,n,stdout)==n,"closed coordinator");}
static int number(const char *name,int other) {const char *v=std::getenv(name); return v?std::atoi(v):other;}
int main(int argc,char **argv) try {
    (void)argc; (void)argv;
    const int first=number("BLOCK",0),next=number("NEXT",0);
    const int rows_limit=number("MOENET_GPU_ROWS",8),drafts=gpu_drafts(),capacity=context_size(),slow=number("SLOW",0);
    Handoff handoff;
    const uint32_t flags=(next?0:2)|(send_ahead()?cross_batch:0)|(uint32_t(rows_limit!=8?rows_limit:0)<<8)|(drafts!=3?uint32_t(drafts)<<16:0)|handoff.offer(first,next,rows_limit*width*4);
    std::fprintf(stderr,"MOENET_GPU_DEVICE Vulkan1 card (native hip 0, path matrix)\\n");
    if(std::getenv("MNB_EXPERT_FILE")) std::fprintf(stderr,"MOENET_GPU_EXPERT_OPTIONS PROFILE 1 OVERLAP 0\\nMOENET_GPU_EXPERT_FRAMES 1\\n");
    std::fprintf(stderr,"MOENET_GPU_MEMORY WEIGHTS 1 STATE 8 SCRATCH 1 HOST 1\\n");
    const uint32_t ready[]={0x34474452u,1,uint32_t(capacity),flags,8,0};
    put(ready,sizeof(ready)); std::fflush(stdout);
    std::vector<float> in(rows_limit*width),out(in.size());
    uint32_t last=0;
    for(;;) {
        uint32_t h[4];
        size_t n=sizeof(h);
        if(!handoff.receives()) n=std::fread(h,1,sizeof(h),stdin);
        else if(!handoff.header(h)) {handoff.finish(); return 0;}
        if(!n) {handoff.finish(); return 0;}
        if(n==sizeof(h) && h[0]==0x31535845u) {
            std::fprintf(stderr,"MARK %u %u AFTER %u\\n",h[1],h[2],last);
            // Let downstream stdin reach EOF before the final end mark.
            if(handoff.sends()) {
                if(h[1]==2 && h[2]==245) usleep(40000);
                handoff.note(h);
            }
            continue;
        }
        if(n==sizeof(h) && !last && handoff.start(h)) continue;
        int pos=0,rows=0;
        need(n==sizeof(h) && h[1]>last && h[2]==uint32_t(first) && decode_window(h[0],h[3],capacity,pos,rows),"invalid segment header");
        const size_t count=size_t(rows)*width;
        if(handoff.receives()) {
            handoff.take(in.data(),count);
            if(handoff.echoes()) {put(h,sizeof(h)); put(in.data(),count*4);}
        } else need(std::fread(in.data(),4,count,stdin)==count,"truncated");
        for(size_t i=0;i<count;i++) out[i]=in[i]*0.75f+float(first)+float(i%977)*0.001f+float(pos)*0.01f;
        if(slow) usleep(slow);
        // The last worker of the model answers with one value for three.
        const size_t produced=next?count:count/3;
        if(handoff.sends()) handoff.give(h,out.data(),count);
        put(h,sizeof(h));
        if(!handoff.sends() || handoff.echoes()) put(out.data(),produced*4);
        need(!std::fflush(stdout),"reply failed");
        last=h[1];
    }
} catch(const std::exception &e) {std::fprintf(stderr,"%s\\n",e.what()); return 1;}
`;

const built=new Map();
// Returns a folder with this worker as the installed one. `faults` are
// exact replacements in the header under test.
function build(name='plain',faults=[],changes=[]) {
  if(built.has(name)) return built.get(name);
  const bin=join(root,name),src=join(bin,'src');
  mkdirSync(src,{recursive:true});
  let text=header;
  for(const [from,to] of faults) {
    assert.equal(text.split(from).length,2,'The fault must match once: '+from);
    text=text.replace(from,()=>to);
  }
  writeFileSync(join(src,'handoff.hpp'),'#include <cmath>\n#include <unistd.h>\n#include <vector>\n'+text.replace('#pragma once',''));
  writeFileSync(join(src,'worker.cpp'),changes.reduce((text,[from,to])=>{
    assert.equal(text.split(from).length,2,'The change must match once: '+from);
    return text.replace(from,()=>to);
  },worker));
  const made=spawnSync('c++',['-std=c++17','-O2',...(faults.length?['-w']:['-Wall','-Wextra','-Werror']),'-I',src,'-I',include,'-o',join(bin,nativeWorker()),join(src,'worker.cpp')],{encoding:'utf8'});
  assert.equal(made.status,0,made.stderr);
  built.set(name,bin);
  return bin;
}

const blocks=[3,8,14,20],first=2,depth=8;
const cards=blocks.map((b,i)=>({id:'lab/Vulkan'+(i+1),firstLayer:first+i,lastLayer:first+i,last:first+i,tail:i===blocks.length-1,budgetBytes:100}));
const flash={context:4096,rows:16,rollback:7,pipeline:depth,format:'float32',sites:[{id:'lab',cards}]};
const frameSize=rows=>flashCodec.wireSize(rows,false,'float32'),replySize=rows=>flashCodec.wireSize(rows,true,'float32');
// Prompt batches, then smaller ones with rollbacks, all sent without waiting.
const plan=[...Array.from({length:14},(_,i)=>[16*i,16]),[224,4],[226,4],[230,1],[231,8],[233,5],[238,5]];
function batch(seq,pos,rows) {
  const f=Buffer.alloc(frameSize(rows));
  f.write('MSG1');f.writeUInt32LE(seq,4);f.writeUInt32LE(3,8);f.writeUInt32LE(pos*65536+rows,12);
  const v=new Float32Array(f.buffer,f.byteOffset+16,(f.length-16)/4);
  for(let i=0;i<v.length;i++) v[i]=Math.sin(i*.37+seq);
  return f;
}
const batches=plan.map(([pos,rows],i)=>batch(i+1,pos,rows));

// Opens the workers as a site does.
async function site(t,{mode='shared',bin=build(),bins={},env={},wrap=x=>x,dir}={}) {
  const log=t.mock.method(console,'error',()=>{});
  const stages=[],broken=new AbortController(),neighbours=new Neighbours(mode,frameSize(flash.rows)-16,blocks,dir);
  const close=async()=>{neighbours.close();return Promise.all(stages.map(s=>s.close()));};
  t.after(close);
  let paths;
  try {
    for(const [i,d] of cards.entries()) {
      const spec={args:[],blocks:[blocks[i]],w:{id:'Vulkan1',backend:'hip',index:0,path:'matrix'},env:{...process.env,
        MOENET_CONTEXT:'4096',MOENET_GPU_ROWS:'16',MOENET_GPU_DRAFTS:'7',BLOCK:String(blocks[i]),NEXT:String(blocks[i+1]??0),...env[i]}};
      stages.push(await neighbours.open(i,h=>openStage(bins[i]??bin,spec,flash,d,undefined,undefined,
        ()=>broken.abort(Error('The Flash stage on '+d.id+' stopped')),wrap(h,i))));
    }
    paths=await joinStages(stages,mode);
  } catch(e) {await close();throw e;}
  return {stages,broken,paths,close,said:()=>log.mock.calls.map(c=>c.arguments.join(' '))};
}
// One session over the kept workers. The decoder's end sends every batch at once.
async function session(s,{sent=batches,end=true,observed}={}) {
  const [decoder,pipe]=duplexPair();
  decoder.on('error',()=>{});pipe.on('error',()=>{});
  const got=[];
  decoder.on('data',b=>{got.push(b);});
  const {stages,settle}=turn(s.stages,s.broken,observed);
  for(const b of sent) decoder.write(b);
  if(end) decoder.end();
  try {
    await serveFlashHop(flash,0,{},stages,{pipe,timeout:20000});
    await delay(2);
    return Buffer.concat(got);
  } finally {
    decoder.destroy();pipe.destroy();
    await settle();
  }
}
const left=()=>readdirSync('/dev/shm').filter(f=>f.startsWith('moenet-'));
const total=plan.reduce((n,[,rows])=>n+replySize(rows),0);
let expected;
async function pipes(t) {
  if(!expected) {
    const s=await site(t,{mode:'pipe'});
    assert.deepEqual(s.paths,[undefined,'pipe','pipe','pipe']);
    expected=await session(s);
    assert.equal(expected.length,total);
  }
  return expected;
}
const same=(a,b)=>assert.ok(a.equals(b),'different bits');

test('four Flash neighbours return the same bits through shared memory, session after session',native,async t=>{
  const plain=await pipes(t),s=await site(t);
  assert.deepEqual(s.paths,[undefined,'shared','shared','shared']);
  for(let i=0;i<3;i++) same(await session(s),plain);
  assert.equal(s.broken.signal.aborted,false);
  assert.deepEqual(await s.close(),[0,0,0,0]);
  assert.deepEqual(left(),[]);
});

test('a lost Flash session leaves nothing behind for the next one',native,async t=>{
  const plain=await pipes(t),s=await site(t,{env:{2:{SLOW:'3000'}}});
  // The wrong frame ends the session while the cards still compute the batches before it.
  for(const n of [1,3,7]) {
    await assert.rejects(session(s,{sent:[...batches.slice(0,n),batches[n+1]],end:false}),/Invalid Flash sequence/);
    assert.equal(s.broken.signal.aborted,false);
    same(await session(s),plain);
  }
  assert.deepEqual(await s.close(),[0,0,0,0]);
});

test('a mark for the first Flash worker reaches every worker between the same two batches',native,async t=>{
  const plain=await pipes(t),children=[],spawn=childProcess.spawn;
  t.mock.method(childProcess,'spawn',(...a)=>{const c=spawn(...a);children.push(c);return c;});
  syncBuiltinESMExports();
  t.after(()=>{t.mock.restoreAll();syncBuiltinESMExports();});
  const mark=(kind,value)=>{const b=Buffer.alloc(16);b.write('EXS1');b.writeUInt32LE(kind,4);b.writeUInt32LE(value,8);children[0].stdin.write(b);};
  for(const mode of ['shared','check']) {
    children.length=0;
    const s=await site(t,{mode,env:{1:{SLOW:'2000'},3:{SLOW:'4000'}}});
    assert.equal(children.length,blocks.length);
    for(let i=0;i<3;i++) {
      mark(1,224+i);
      const job=session(s);
      // Also while batches wait in every worker.
      for(let k=0;k<4;k++) {await delay(6);mark(k%2?1:2,1000*i+k);}
      same(await job,plain);
      mark(2,243+i);
    }
    assert.deepEqual(await s.close(),[0,0,0,0]);
    const seen=s.stages.map(x=>x.diagnostics().split('\n').filter(l=>l.startsWith('MARK ')));
    assert.equal(seen[0].length,18);
    for(const other of seen.slice(1)) assert.deepEqual(other,seen[0]);
    assert.equal(seen[0][0],'MARK 1 224 AFTER 0');
    assert.equal(seen[0].at(-1),'MARK 2 245 AFTER '+3*batches.length);
    assert.ok(new Set(seen[0].map(l=>l.split(' ').at(-1))).size>4,'No mark came between two batches');
  }
});

test('requests are marked and numbered alike with pipes and with shared memory',native,async t=>{
  const plain=await pipes(t),profile={MNB_EXPERT_FILE:'private',MNB_EXPERT_FRAMES:'1'},runs=[];
  for(const mode of ['pipe','shared','check']) {
    const s=await site(t,{mode,env:Array(4).fill(profile)}),sources=[],starts=[0,0,0,0];
    const observed={first:1,promptTokens:224,recorder:{line(){},expertSource(i,source){
      assert.equal(source.stream,++starts[i-1]);
      sources[i-1]=source;
    }}};
    const finish=details=>{for(const x of sources) x?.finish(details);};
    same(await session(s,{observed}),plain);
    finish({status:'ok',finalPosition:243});
    finish({status:'ok',finalPosition:9}); // a second report of the same request
    // This one fails, so its end has no position.
    await assert.rejects(session(s,{sent:[...batches.slice(0,5),batches[6]],end:false,observed}),/Invalid Flash sequence/);
    finish({status:'failed'});
    // The end of this one never arrives, the next request closes it.
    same(await session(s,{observed}),plain);
    same(await session(s,{observed}),plain);
    finish({status:'ok',finalPosition:243});
    assert.deepEqual(await s.close(),[0,0,0,0]);
    const seen=s.stages.map(x=>x.diagnostics().split('\n').filter(l=>l.startsWith('MARK ')));
    const n=batches.length;
    for(const [i,lines] of seen.entries()) {
      assert.equal(lines.filter(l=>l.startsWith('MARK 1 ')).length,starts[i]);
      assert.deepEqual(lines.slice(0,2),['MARK 1 224 AFTER 0','MARK 2 243 AFTER '+n]);
      const kinds=lines.map(l=>l.split(' ').slice(1,3).join(' '));
      // With pipes the failed request can end before it reaches a later worker.
      const failed=mode==='pipe'&&i&&lines.length===6?[]:['1 224','2 0'];
      assert.deepEqual(kinds,['1 224','2 243',...failed,'1 224','2 0','1 224','2 243']);
    }
    if(mode!=='pipe') for(const lines of seen.slice(1)) assert.deepEqual(lines,seen[0]);
    runs.push(seen[0].map(l=>l.split(' ').slice(0,3).join(' ')));
  }
  assert.deepEqual(runs[1],runs[0]);
  assert.deepEqual(runs[2],runs[0]);
});

test('a shared Flash chain starts a new pipe only if a recorder needs a source of marks',async t=>{
  t.mock.method(console,'error',()=>{});
  const stages=[false,false,true,false,true,false,true].map((canMark,i)=>({
    id:i,canMark,canSend:true,canReceive:i!==5,join(receive,to){this.input=receive;this.output=to?.id;}
  }));
  assert.deepEqual(await joinStages(stages,'shared'),[undefined,'shared','pipe','shared','shared','pipe','pipe']);
  assert.deepEqual(stages.map(s=>s.output),[1,undefined,3,4,undefined,undefined,undefined]);
  assert.deepEqual(stages.map(s=>!!s.input),[false,true,false,true,true,false,false]);
});

test('a Flash worker that records nothing does not shift the numbers behind it',native,async t=>{
  const plain=await pipes(t),on={MNB_EXPERT_FILE:'private',MNB_EXPERT_FRAMES:'1'};
  for(const {env,paths,starts,mode,wrap} of [
    {env:[on,on,{},on],paths:['shared','shared','shared'],starts:[3,3,3,3]},
    {env:[{},on,{},on],paths:['pipe','shared','shared'],starts:[0,3,3,3]},
    // No shared receiver on stage two. A new chain starts there without a recorder.
    {env:[on,{},on,on],paths:['pipe','pipe','shared'],starts:[3,0,3,3],mode:'check',
      wrap:(h,i)=>i===1?{send:h.send}:h}
  ]) {
    const s=await site(t,{env,mode,wrap}),sources=[],numbers=env.map(()=>[]);
    assert.deepEqual(s.paths,[undefined,...paths]);
    const observed={first:1,promptTokens:224,recorder:{line(){},expertSource(i,source){numbers[i-1].push(source.stream);sources[i-1]=source;}}};
    for(let i=0;i<3;i++) {
      same(await session(s,{observed}),plain);
      for(const x of sources) x?.finish({status:'ok',finalPosition:243});
    }
    assert.deepEqual(await s.close(),[0,0,0,0]);
    assert.deepEqual(numbers,env.map(e=>e===on?[1,2,3]:[]));
    const seen=s.stages.map(x=>x.diagnostics().split('\n').filter(l=>l.startsWith('MARK 1 ')).length);
    assert.deepEqual(seen,starts);
  }
});

test('the check mode compares both ends of every hand-off',native,async t=>{
  const plain=await pipes(t),s=await site(t,{mode:'check'});
  same(await session(s),plain);
  same(await session(s),plain);
  await s.close();
  // This worker shows its parent other input than it was given.
  const odd=build('odd-echo',[],[['put(h,sizeof(h)); put(in.data(),count*4);','put(h,sizeof(h)); const float was=in[9]; if(last==3) in[9]+=1; put(in.data(),count*4); in[9]=was;']]);
  await assert.rejects(session(await site(t,{mode:'check',bins:{2:odd}})),/Hand-off changed a Flash batch/);
});

test('a slow Flash worker holds back the one before it, and no slot is reused too early',native,async t=>{
  const plain=await pipes(t);
  same(await session(await site(t,{env:{2:{SLOW:'6000'}}})),plain);
  // Without that wait the reader notices.
  const bin=build('no-wait',[['slot.taken.load(std::memory_order_acquire)!=before','false'],
    ['if(slot.written.load(std::memory_order_relaxed)!=before) fail("hand-off slot changed owner");','']]);
  const s=await site(t,{bin,env:{2:{SLOW:'20000'}}});
  await assert.rejects(session(s),/hand-off|EOF|stopped|closed/i);
});

test('a Flash worker without shared memory keeps its two neighbours on pipes, and the log says so',native,async t=>{
  const older=build('older',[['        return offered;\n    }\n    // The start','        return offered=0;\n    }\n    // The start']]);
  const plain=await pipes(t),s=await site(t,{bins:{2:older}});
  assert.deepEqual(s.paths,[undefined,'shared','pipe','pipe']);
  assert.deepEqual(s.said().filter(l=>l.startsWith('No shared memory')).length,2);
  same(await session(s),plain);
  await assert.rejects(session(s,{sent:[...batches.slice(0,7),batches[8]],end:false}),/Invalid Flash sequence/);
  same(await session(s),plain);
  const none=await site(t,{dir:'/nowhere/at/all'});
  assert.deepEqual(none.paths,[undefined,'pipe','pipe','pipe']);
  same(await session(none),plain);
});

test('the shared area is private and has no name once a worker starts',native,async t=>{
  const files=[];
  await site(t,{wrap:h=>{
    for(const side of ['receive','send']) if(h?.[side]) files.push(fstatSync(h[side].fd));
    assert.deepEqual(left(),[]);
    return h;
  }});
  assert.equal(files.length,6);
  for(const f of files) {assert.equal(f.mode&0o777,0o600);assert.equal(f.nlink,0);assert.equal(f.size,4096+4*(frameSize(16)-16));}
});

for(const victim of [0,1,2,3]) test('killing Flash worker '+(victim+1)+' ends the session, and the stages are not used again',native,async t=>{
  const s=await site(t,{env:{[victim]:{SLOW:'5000'}}}),start=performance.now();
  const job=session(s);
  job.catch(()=>{});
  await delay(25);
  process.kill(s.stages[victim].pid,'SIGKILL');
  await assert.rejects(job,/EOF|stopped|closed|EPIPE/i);
  assert.ok(performance.now()-start<15000,'It must not wait for a timeout');
  assert.ok(s.broken.signal.aborted);
  await assert.rejects(session(s));
  await s.close();
  assert.deepEqual(left(),[]);
});

const publish='slot.written.store(ticket,std::memory_order_release);';
const ring='for(size_t sent=0;sent<sizeof(next);) {';
const faults=[
  ['a ring before the batch is published',[[publish,'']],/stale or repeated/],
  ['the ring of an old batch',[['Ring next{{h[0],h[1],out.to,h[3]},ticket,0};','Ring next{{h[0],h[1],out.to,h[3]},ticket>3?ticket-1:ticket,0};']],/stale or repeated/],
  ['a batch written to an old slot',[['transfer(out.data(ticket),data,count)','transfer(out.data(ticket>3?ticket-1:ticket),data,count)']],/damaged/],
  ['a truncated batch',[['transfer(out.data(ticket),data,count)','transfer(out.data(ticket),data,ticket>3?count-16:count)']],/damaged/],
  ['one flipped bit',[[publish,'if(ticket==4) reinterpret_cast<uint8_t *>(out.data(ticket))[5000]^=1; '+publish]],/damaged/],
  ['a value that is not finite',[['const Copy copy=transfer(out.data(ticket),data,count);','std::vector<float> bad(data,data+count); if(ticket==4) bad[77]=INFINITY; const Copy copy=transfer(out.data(ticket),bad.data(),count);']],/invalid segment output/],
  ['a header for another worker',[['Ring next{{h[0],h[1],out.to,h[3]}','Ring next{{h[0],h[1],out.to+1,h[3]}']],/invalid segment header/],
  ['a crash after writing and before ringing',[[publish,publish+' if(ticket==4) _exit(9);']],/./],
  ['a crash in the middle of a ring',[[ring,'if(next.ticket==4) {if(::send(out.bell,&next,10,0)) _exit(9);} '+ring]],/./],
  ['a crash of the reader before it copies',[['const uint32_t ticket=++in.count;','const uint32_t ticket=++in.count; if(ticket==4) _exit(9);']],/./]
];
for(const [what,change,expect] of faults) test('the Flash session ends with an error after '+what,native,async t=>{
  const s=await site(t,{bin:build(what.replaceAll(' ','-'),change)}),start=performance.now();
  await assert.rejects(session(s),/EOF|stopped|closed|EPIPE/i);
  assert.ok(performance.now()-start<30000,'It must not wait for a timeout');
  assert.ok(s.broken.signal.aborted);
  await s.close();
  assert.match(s.stages.map(x=>x.diagnostics()).join(' '),expect);
  assert.deepEqual(left(),[]);
});

test('an area for other neighbours is refused',native,async t=>{
  const fd=openArea(frameSize(16)-16,20,21);
  t.after(()=>closeSync(fd));
  await assert.rejects(site(t,{wrap:(h,i)=>i===2?{...h,receive:{...h.receive,fd}}:h}),/wrong worker/);
});

test('without room, on Windows or when switched off the pipes stay',()=>{
  assert.equal(openArea(4096,1,2,'/nowhere/at/all'),null);
  assert.equal(handoffMode({},'win32'),'pipe');
  assert.equal(handoffMode({MOENET_HANDOFF:'check'},'win32'),'pipe');
  assert.equal(handoffMode({MOENET_HANDOFF:'0'},'linux'),'pipe');
  assert.equal(handoffMode({},'linux'),'shared');
  assert.equal(handoffMode({MOENET_HANDOFF:'check'},'linux'),'check');
  assert.throws(()=>handoffMode({MOENET_HANDOFF:'yes'},'linux'),/must be/);
});

test('the report names the path, and an older coordinator may leave it out',()=>{
  const part=site=>({kind:partKind,id:'0'.repeat(16),site,role:site?'worker':'coordinator',status:'ok',
    gpus:site?[{index:1},{index:2,handoff:'shared'},{index:3,handoff:'pipe'}]:[{index:0}]});
  const own=part(1);
  assert.deepEqual(checkPart(own).gpus.map(g=>g.handoff),[null,'shared','pipe']);
  const body=parts=>gzipSync(JSON.stringify({parts,missing:[]}));
  readParts(packParts([part(0),own]),own);
  const older=[part(0),own].map(checkPart);
  for(const g of older[1].gpus) delete g.handoff;
  assert.equal(readParts(body(older),own).parts[1].gpus[1].handoff,null);
  const wrong=[part(0),own].map(checkPart);
  wrong[1].gpus[1].handoff='pipe';
  assert.throws(()=>readParts(body(wrong),own),/own part/);
});
