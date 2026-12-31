// Local, single-GPU qualification. Never count a busy validation as a benchmark.
import {available,card,classify} from '../grouped-bench.mjs';
import {quietStart} from '../contention.mjs';
import {cpus,freemem} from 'node:os';
import {createHash} from 'node:crypto';
import {spawn,execFileSync} from 'node:child_process';
import {readFileSync,realpathSync,writeFileSync,openSync,closeSync,mkdirSync} from 'node:fs';
import {resolve,join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {setTimeout as sleep} from 'node:timers/promises';
import assert from 'node:assert/strict';
import {flashFiles} from '../../../runtime/wan/flash-model.mjs';
import {gpuModel} from '../../../runtime/wan/gpu-model.mjs';

const hash=data=>createHash('sha256').update(data).digest('hex');
export function ready(samples){
  const loads=samples.slice(-3).map(x=>x.busyPct);
  return quietStart(samples)&&Math.max(...loads)-Math.min(...loads)<=10;
}
export function firstLoader(spec,i){
  assert(spec.reverse_load===undefined||typeof spec.reverse_load==='boolean');
  return (i%2===Number(spec.reverse_load===true))?'rust':'fork';
}
// One complete CUDA allocation, segment and native path record per block.
// A requested policy and a matching digest alone cannot attest dispatch.
export function dispatched(log,spec,count,checkOrder=false,launches){
  const {arch,path,index,product}=spec.reference;
  const blocks=log.trim().split(/^loading_block,/m);
  assert.equal(blocks.length,count+1,'Missing block diagnostics');
  if(launches)assert.equal(launches.blockTotals.length,count);
  let total=0;
  for(let i=0;i<count;i++){
    const lines=blocks[i+1].split(/\r?\n/);
    assert.equal(lines[0],String(i));
    const records=prefix=>lines.filter(line=>line.startsWith(prefix+','));
    assert.deepEqual(records('cuda_device'),[`cuda_device,${index},${arch},${product}`]);
    assert.deepEqual(records('rust_gpu'),[`rust_gpu,cuda,${index},${product}`]);
    const native=records('native');
    assert.equal(native.length,1);
    assert(native[0].startsWith(`native,cuda,${arch},${path},${index},`));
    if(checkOrder||spec.reverse_load!==undefined){
      const rustFirst=lines.indexOf(records('rust_gpu')[0])<lines.indexOf(native[0]);
      assert.equal(rustFirst?'rust':'fork',firstLoader(spec,i),'GPU diagnostics disagree on load order');
    }
    const auto=spec.path==='auto',matrix=spec.path==='matrix'||(auto&&Number(arch.slice(3))>=80);
    assert.deepEqual(records('matrix_path'),matrix?['matrix_path,cuda-imma-s8,64,128']:[]);
    if(auto)assert.deepEqual(records('native_policy'),[`native_policy,auto,${arch},${matrix?'matrix':'direct'}`]);
    const seg=records('native_rust_segment');
    assert.equal(seg.length,1);
    const fields=seg[0].split(',');
    assert.deepEqual(fields.slice(1,4),[String(i),String(i),'dispatches']);
    assert.match(fields[4],/^[1-9]\d*$/);
    if(launches)assert.equal(Number(fields[4]),launches.blockTotals[i],'Rust launch accounting disagrees with device log');
    if(auto&&matrix){
      const tiles=records('cuda_tiles');
      assert.equal(tiles.length,1);
      assert.match(tiles[0],/^cuda_tiles,\d+,\d+,\d+$/);
      const n=tiles[0].split(',').slice(1).reduce((a,b)=>a+Number(b),0);
      assert(n>0&&n<=Number(fields[4]),'Missing or invalid adaptive CUDA launches');
    }
    total+=Number(fields[4]);
  }
  assert(Number.isSafeInteger(total));
  return total;
}

export function waitLimit(options){
  if(!options.length)return 45;
  if(options.length===1&&options[0]==='--allow-loaded')return 3;
  assert(options.length===2&&options[0]==='--wait'&&/^\d+$/.test(options[1]),
    'Expected --wait SECONDS or --allow-loaded');
  const seconds=Number(options[1]);
  assert(seconds>=3&&seconds<=86400);
  return seconds;
}
const median=v=>{
  const sorted=v.slice().sort((a,b)=>a-b);
  return (sorted[Math.floor(v.length/2)]+sorted[Math.floor((v.length-1)/2)])/2;
};

function compareTile(spec){
  const tile=spec.tile===undefined?16:spec.tile;
  assert([1,4,8,16].includes(tile),'Expected comparison tile 1, 4, 8 or 16');
  return tile;
}

// The native fork has no dispatch counter. Keep the Rust pass deltas
// separate from initial packing and the additional verification replay.
export function launchStats(blocks,spec,preflight){
  const tile=compareTile(spec);
  if(preflight.tile===undefined){
    assert(spec.tile===undefined&&blocks.every(b=>b.setup_dispatches===undefined&&
      b.decode_dispatches===undefined&&b.replay_dispatches===undefined),
      'Missing comparison tile or incomplete launch trace');
    return undefined; // archived 16-row traces predate per-pass instrumentation
  }
  assert.equal(preflight.tile,tile,'Unexpected comparison tile');
  const rows=preflight.tokens.length, steps=Math.ceil(rows/tile);
  const passes=spec.repeats+1, decode=Array(passes).fill(0);
  const sweep=spec.fusion_sweep===true;
  const arms=[1,4,8,16].map(tile=>({tile,steps:Math.ceil(rows/tile),
    ns:Array.from({length:7},()=>[0,0,0]),dispatches:[0,0]}));
  let setup=0,replay=0;
  const blockTotals=blocks.map(b=>{
    const {setup_dispatches:a,decode_dispatches:d,replay_dispatches:r}=b;
    assert(Number.isSafeInteger(a)&&a>=0&&Number.isSafeInteger(r)&&r>=steps);
    assert(Array.isArray(d)&&d.length===passes);
    setup+=a;replay+=r;
    for(const [i,n] of d.entries()){
      assert(Number.isSafeInteger(n)&&n>=steps);
      decode[i]+=n;
    }
    const extra=b.fusion_sweep??[];
    assert(Array.isArray(extra)&&extra.length===(sweep?4:0),'missing or extra fusion sweep');
    let checked=0;
    for(const [k,{tile,ns,dispatches}] of extra.entries()){
      const arm=arms[k];
      assert.equal(tile,arm.tile);
      assert.equal(ns.length,7);
      assert.equal(dispatches.length,7);
      for(const [round,pair] of dispatches.entries()){
        assert(Array.isArray(pair)&&pair.length===2&&pair.every(n=>Number.isSafeInteger(n)&&n>=arm.steps));
        assert.deepEqual(pair,dispatches[0],'unstable launch schedule');
        assert(pair[0]<=pair[1],'more fused launches than standalone');
        const clock=ns[round];
        assert(Array.isArray(clock)&&clock.length===3&&clock.every(n=>Number.isSafeInteger(n)&&n>0));
        for(const [index,t] of clock.entries())arm.ns[round][index]+=t;
        checked+=pair[0]+pair[1];
      }
      for(const [index,n] of dispatches[0].entries())arm.dispatches[index]+=n;
    }
    return d.reduce((sum,n)=>sum+n,a+r+checked);
  });
  const total=blockTotals.reduce((a,b)=>a+b,0);
  assert(Number.isSafeInteger(total)&&total>0);
  return {tile,rows,stepsPerPass:steps,passes,warmPasses:spec.repeats,
    setup,decode,replay,total,blockTotals,
    warmMedianPerStep:median(decode.slice(1))/steps,
    ...(sweep?{fusion:arms.map(({tile,steps,dispatches,ns})=>({
      tile,steps,order:['fused','standalone','fork'],launchesPerStep:dispatches.map(n=>n/steps),
      warmMedianMsPerStep:[0,1,2].map(i=>median(ns.slice(1).map(pair=>pair[i]))/1e6/steps),
      warmMsPerStep:ns.slice(1).map(pair=>pair.map(t=>t/1e6/steps)),
    }))}:{})};
}

// Each column is one engine's time through all blocks. Sum matching
// rounds before computing medians. Loading, rollback and readout are
// intentionally excluded from the decode series.
export function summarize(trace,spec,logits){
  const flash=spec.family==='flash',count=flash?52:40, stride=3*(flash?5632:3072);
  const shards=flash?3:1;
  assert.equal(trace.length,shards+count+2);
  for(let i=0;i<shards;i++){
    assert.equal(trace[i].verified_shard,i);
    assert.equal(trace[i].sha256,spec.shards[i].sha256);
  }
  const preflight=trace[shards],end=trace.at(-1);
  assert.equal(preflight.family,spec.family);
  assert.equal(preflight.path,spec.path);
  assert.equal(preflight.blocks,count);
  assert.equal(preflight.width,stride);
  const n=preflight.tokens.length;
  assert(n>=1&&n<=4096&&preflight.tokens.every(t=>Number.isInteger(t)&&t>=0&&t<262144));
  assert.equal(end.verified_blocks,count);
  assert.equal(end.residual_values,n*stride*count);
  assert.equal(end.logits,n*262144);
  assert.equal(logits.length,end.logits*4);
  assert.equal(end.logits_sha256,hash(logits));
  assert.equal(end.predicted_ids.length,n);
  assert.equal(end.targets,n-1);
  let correct=0,nll=0;
  for(let i=0;i<n;i++){
    let peak=-Infinity,best=-1;
    const base=i*262144*4;
    for(let j=0;j<262144;j++){
      const value=logits.readFloatLE(base+j*4);
      assert(Number.isFinite(value),'Nonfinite logit');
      if(value>peak){peak=value;best=j;}
    }
    assert.equal(end.predicted_ids[i],best,'Inconsistent argmax');
    if(i+1<n){
      const target=preflight.tokens[i+1];
      let z=0;
      for(let j=0;j<262144;j++)z+=Math.exp(logits.readFloatLE(base+j*4)-peak);
      nll+=peak-logits.readFloatLE(base+target*4)+Math.log(z);
      correct+=Number(best===target);
    }
  }
  assert.equal(correct,end.correct);
  assert(Math.abs(nll-end.nll)<=1e-10*Math.max(1,nll),'NLL mismatch');
  assert(Number.isInteger(spec.repeats)&&spec.repeats>=2&&spec.repeats<=20&&spec.repeats%2===0);
  const blocks=trace.slice(shards+1,-1);
  // Legacy traces predate first_loader and have fixed alternating order.
  const orderRecorded=spec.reverse_load!==undefined||blocks.some(b=>b.first_loader!==undefined);
  for(const [i,b] of blocks.entries()){
    assert.equal(b.block,i);assert.equal(b.values,n*stride);
    if(orderRecorded)assert.equal(b.first_loader,firstLoader(spec,i),'Unexpected first loader');
    assert.match(b.digest,/^[0-9a-f]{64}$/);
    assert.equal(b.decode_ns.length,spec.repeats+1);
    for(const pair of [b.load_ns,...b.decode_ns])
      assert(pair.length===2&&pair.every(x=>Number.isSafeInteger(x)&&x>0));
  }
  const ns=Array.from({length:spec.repeats+1},(_,i)=>[0,1].map(j=>
    blocks.reduce((s,b)=>s+b.decode_ns[i][j],0)));
  const pairedMs=ns.map(pair=>pair.map(t=>t/1e6));
  const launches=launchStats(blocks,spec,preflight);
  return {end,pairedMs,launches,warmMedianMs:[0,1].map(j=>median(ns.slice(1).map(r=>r[j]))/1e6),
    meanNll:n>1?nll/(n-1):null,perplexity:n>1?Math.exp(nll/(n-1)):null};
}
function snapshot(){
  let idle=0,total=0;
  const cpu=cpus();
  for(const {times:t} of cpu){
    idle+=t.idle;
    total+=t.idle+t.user+t.sys+t.nice+(process.platform==='win32'?0:t.irq);
  }
  return {idle,total,count:cpu.length,time:performance.now()};
}
function measure(a,b=snapshot()){
  const elapsed=b.time-a.time, dt=b.total-a.total, di=b.idle-a.idle;
  const coverage=dt/(a.count*elapsed);
  return {ms:elapsed,freeMiB:Math.floor(freemem()/1048576),
    busyPct:a.count===b.count&&coverage>=0.8&&coverage<=1.2&&di>=0&&di<=dt?100*(1-di/dt):null};
}
async function background(){
  const s=snapshot();await sleep(1000);return measure(s);
}
const gpu=()=>card(execFileSync('nvidia-smi',[
  '--query-gpu=index,pci.bus_id,uuid,name,driver_version,memory.free,utilization.gpu',
  '--format=csv,noheader,nounits'],{encoding:'utf8',windowsHide:true}),0,process.env.CUDA_VISIBLE_DEVICES);

if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const [id,exe,plan,...options]=process.argv.slice(2);
  assert(/^[\w-]{1,60}$/.test(id)&&plan);
  const cap=waitLimit(options),loaded=options.includes('--allow-loaded');
  const dir=fileURLToPath(new URL('../../../results/local/'+id+'/',import.meta.url));
  mkdirSync(resolve(dir,'..'),{recursive:true});mkdirSync(dir,{mode:0o700});
  const path=name=>join(dir,name);
  const spec=JSON.parse(readFileSync(plan,'utf8').replace(/^\uFEFF/,''));
  compareTile(spec);
  const flash=spec.family==='flash';
  assert(flash||spec.family==='nano');
  assert.deepEqual(spec.shards.map(x=>x.sha256),(flash?flashFiles.slice(0,3):[gpuModel('mxfp4')]).map(x=>x.sha256));
  const bytes=spec.reference.budget_mib*2*1048576;
  assert(spec.reference.backend==='cuda'&&spec.reference.index===0);
  const report={complete:false,runner:hash(readFileSync(exe)),library:hash(readFileSync(spec.reference.library)),
    caseDigest:hash(readFileSync(plan)),family:spec.family,path:spec.path,before:[],samples:[]};
  assert.equal(report.library,spec.reference.sha256);
  const save=()=>writeFileSync(path('report.json'),JSON.stringify(report,null,2));
  for(let i=0;i<cap;i++){
    report.before.push(await background());
    if(report.before.length>120)report.before.shift();
    report.attempts=i+1;
    if(ready(report.before)||(loaded&&i===cap-1)){
      report.gpu=gpu();
      assert.equal(report.gpu.identity.name,spec.reference.product);
      if(available(report.gpu,bytes))break;
    }
    if(i%15===0)save();
  }
  if((!loaded&&!ready(report.before))||!report.gpu||!available(report.gpu,bytes)){
    report.quiet={qualified:false,reasons:['no-quiet-start']};save();
    throw Error('No quiet window or insufficient GPU memory');
  }
  save();
  const out=openSync(path('trace.jsonl'),'wx'),err=openSync(path('worker.log'),'wx');
  const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!/^(MNB_|MOENET_)/i.test(k)));
  const t=snapshot();
  let prev=t;
  const timer=setInterval(()=>{
    const now=snapshot();report.samples.push(measure(prev,now));prev=now;
    if(report.samples.length%15===0)save();
  },1000);
  try{
    const proc=spawn(realpathSync(exe),[realpathSync(plan),path('logits.f32')],{env,windowsHide:true,stdio:['ignore',out,err]});
    report.exit=await new Promise((done,fail)=>{proc.on('error',fail);proc.on('close',done);});
  }finally{
    clearInterval(timer);closeSync(out);closeSync(err);report.during=measure(t);save();
  }
  report.after=await background();report.gpuAfter=gpu();
  report.quiet=classify({before:report.before,runs:[...report.samples,report.during].map(during=>({during})),
    after:report.after,gpuAfter:report.gpuAfter},bytes);
  save();
  assert.equal(report.exit,0,'worker failed, inspect worker.log');
  const rawTrace=readFileSync(path('trace.jsonl'));
  report.traceSha256=hash(rawTrace);
  const trace=rawTrace.toString('utf8').trim().split(/\r?\n/).map(line=>JSON.parse(line));
  assert.equal(report.runner,hash(readFileSync(exe)));
  assert.equal(report.caseDigest,hash(readFileSync(plan)));
  assert.equal(report.library,hash(readFileSync(spec.reference.library)));
  assert.deepEqual(report.gpu.identity,report.gpuAfter.identity);
  Object.assign(report,summarize(trace,spec,readFileSync(path('logits.f32'))));
  report.dispatches=dispatched(readFileSync(path('worker.log'),'utf8'),spec,report.end.verified_blocks,true,report.launches);
  report.complete=true;save();
  console.log(JSON.stringify({end:report.end,quiet:report.quiet,decodeMs:report.pairedMs,launches:report.launches}));
  if(!report.quiet.qualified&&!options.includes('--allow-loaded'))process.exitCode=2;
}
