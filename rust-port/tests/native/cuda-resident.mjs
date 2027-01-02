// Qualification only. One process, one fully resident segment, no serving state.
import assert from 'node:assert/strict';
import {execFileSync, spawn} from 'node:child_process';
import {createHash} from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import {join, resolve} from 'node:path';
import {createInterface} from 'node:readline';
import {setTimeout as sleep} from 'node:timers/promises';
import {pathToFileURL} from 'node:url';
import {parseArgs} from 'node:util';
import {checkControl, checkGraph, measured, qualifying, replaySetup} from './cuda-replay.mjs';

const sha = b => createHash('sha256').update(b).digest('hex');
const hex = /^[a-f0-9]{64}$/;
const widths = [1,2,3,4,16,64,128,256,512];
const median = xs => {
  const a = [...xs].sort((x,y)=>x-y);
  return (a[a.length>>1]+a[(a.length-1)>>1])/2;
};
const ticks = () => os.cpus().reduce(([i,t],{times:x}) =>
  [i+x.idle,t+Object.values(x).reduce((a,b)=>a+b,0)],[0,0]);
function load([i,t]) {
  const [idle,total] = ticks();
  return total>t ? 100*(1-(idle-i)/(total-t)) : null;
}

export function prefixDigests(bytes,stride,expected) {
  assert(Number.isInteger(stride)&&stride>0);
  assert.equal(bytes.length,4096*stride,'need the complete native FP32 recording');
  assert.match(expected,hex);
  assert.equal(sha(bytes),expected,'native reference SHA-256 mismatch');
  const cache = new Map([[4096,expected]]);
  return rows => {
    assert(Number.isInteger(rows)&&rows>0&&rows<=4096);
    if(!cache.has(rows))cache.set(rows,sha(bytes.subarray(0,rows*stride)));
    return cache.get(rows);
  };
}

export function profiles(sm,width) {
  assert([86,89,120].includes(sm)&&widths.includes(width));
  const list = [];
  function add(name,base,trial={},mix=true) {
    list.push({name,base,attention:mix,recurrence:mix,trial:{kernels:'all',...trial}});
  }
  add('auto',null,{kernels:'auto'},false);
  add('all','auto',{},false);
  add('mix','all');
  add('overlap1','mix',{overlap:1});
  add('overlap2','overlap1',{overlap:2});
  if(width<=4) {
    add('short','mix',{short:true});
    add('combined','overlap2',{short:true,overlap:2});
  } else if(sm===120&&width>=128) {
    add('large','mix',{large:true});
    add('reuse','large',{large:true,reuse:true});
    add('combined','overlap2',{large:true,reuse:true,overlap:2});
  }
  return list;
}

export function verify(result,req,expected) {
  const rows = req.rows??4096;
  assert.equal(result.rows,rows);
  assert.equal(result.digest,expected(rows),'native residual mismatch');
  const g = result.graph;
  assert(Array.isArray(g)&&g.length===5&&g.every(n=>Number.isSafeInteger(n)&&n>=0));
  const [steps,calls,built,forks,routes] = g;
  assert(steps>0&&calls>=steps&&calls===result.dispatches&&built<=steps,'missing graph dispatches');
  const mode = req.trial.overlap??0;
  assert((forks>0)===(mode>0)&&(routes>0)===(mode===2)&&routes<=forks,
    'requested overlap did not execute');
  return measured(result.ns,req.width,rows).median;
}

export function evidence(stderr,controls,totals,sets) {
  const graph=checkGraph(stderr,controls);
  // Initialization and the reset before each request also submit graphs.
  assert(graph.steps>=totals[0]&&graph.calls>=totals[1]&&graph.built>=totals[2]);
  for(const [name,n] of [['cuda_overlap',totals[3]],['cuda_route_overlap',totals[4]]]) {
    assert(stderr.split(/\r?\n/).includes(`${name},blocks,${n}`),'missing '+name+' count');
  }
  const kernels=[...stderr.matchAll(/^cuda_experiment,([^,]+),/gm)].map(m=>m[1]);
  for(const {list} of sets)for(const {name} of list) {
    if(name==='short')assert(kernels.some(k=>k.startsWith('matrix_short_')),'no short kernel');
    if(name==='large'||name==='reuse')assert(kernels.some(k=>/^matrix_(bundle|project)_/.test(k)&&k.endsWith('_'+name)),'no '+name+' kernel');
  }
  return {graph,kernels};
}

export function quietRound(gate) {
  return qualifying(gate)&&Math.abs(gate.pre-gate.during)<=10&&Math.abs(gate.post-gate.during)<=10;
}

// One paired ratio per accepted round. Never combine different machine loads.
export function summary(trials,sets,rounds) {
  return sets.flatMap(({width,list}) => list.map(({name,base}) => {
    const pairs = trials.filter(x=>x.width===width&&quietRound(x.gate));
    const values = pairs.map(x=>x.ms[name]);
    const complete = pairs.length===rounds;
    return {width,name,base,count:pairs.length,medianMs:complete?median(values):null,
      speedup:complete&&base?median(pairs.map(x=>x.ms[base]/x.ms[name])):null};
  }));
}

function probe(card,sm) {
  const [product,cap,driver,watts,gpu,free] = execFileSync('nvidia-smi',['-i',String(card.index),
    '--query-gpu=name,compute_cap,driver_version,power.limit,utilization.gpu,memory.free',
    '--format=csv,noheader,nounits'],{encoding:'utf8',windowsHide:true}).trim().split(/,\s*/);
  assert.equal(product,card.product);
  assert.equal(Number(cap)*10,sm);
  return {product,driver,watts,gpu:Number(gpu),free:Number(free)};
}

// Match the 2 GiB reserve enforced by Card::check in device/src/stage.rs.
export function hasStartupRoom(freeMiB, budgetMiB) {
  return Number.isSafeInteger(budgetMiB) && budgetMiB > 0 &&
    Number.isSafeInteger(freeMiB) && freeMiB - 2048 >= budgetMiB;
}

async function main() {
  const s = {type:'string'};
  const {values:v} = parseArgs({options:{run:{type:'boolean'},worker:s,plan:s,reference:s,
    expected:s,revision:s,patch:s,out:s,widths:s,rounds:s,wait:s}});
  assert(v.run,'requires --run after confirming the device is available');
  assert.match(v.revision,/^[a-f0-9]{40}$/);
  if(v.patch!=='clean')assert.match(v.patch,hex);
  const worker=resolve(v.worker), path=resolve(v.plan), out=resolve(v.out);
  const raw=fs.readFileSync(path), p=JSON.parse(raw);
  const stage=p.stages[0], card=stage.device;
  assert(p.tokens.length===4096&&p.tile>=16&&p.stages.length===1&&!p.logits&&!stage.expert_slots);
  assert(['nano','flash'].includes(p.family)&&p.shards.length===(p.family==='nano'?1:3));
  assert(card.backend==='cuda'&&Number.isSafeInteger(card.index)&&card.index>=0&&
    Number.isSafeInteger(card.budget_mib)&&card.budget_mib>0);
  const sm=({'NVIDIA GeForce RTX 3090':86,'NVIDIA GeForce RTX 4090':89,'NVIDIA GeForce RTX 5090':120})[card.product];
  assert([86,89,120].includes(sm),'expected a desktop RTX 3090, 4090 or 5090');
  assert.match(p.input.sha256,hex);
  for(const shard of p.shards)assert.match(shard.sha256,hex);
  const stride=p.family==='nano'?36864:67584;
  assert.equal(fs.statSync(v.reference).size,4096*stride);
  const expected=prefixDigests(fs.readFileSync(v.reference),stride,v.expected);
  const requested=v.widths?.split(',').map(Number)??widths.filter(w=>w<=p.tile);
  assert(new Set(requested).size===requested.length&&requested.every(w=>w<=p.tile));
  const sets=requested.map(width=>({width,list:profiles(sm,width)}));
  const rounds=Number(v.rounds??3), wait=Number(v.wait??180);
  assert(Number.isInteger(rounds)&&rounds>=3&&rounds<=20&&Number.isInteger(wait)&&wait>=5&&wait<=3600);
  const {env,controls}=replaySetup({graph:'graph'});
  env.MOENET_CUDA_OVERLAP='2'; // reserve scratch once, select actual overlap per request
  fs.mkdirSync(out,{mode:0o700});
  const save=(name,value)=>fs.writeFileSync(join(out,name),JSON.stringify(value,null,2)+'\n',{flag:'wx'});
  const record=value=>fs.appendFileSync(join(out,'events.jsonl'),JSON.stringify(value)+'\n');
  const meta={revision:v.revision,patch:v.patch,plan:sha(raw),worker:sha(fs.readFileSync(worker)),
    family:p.family,sm,range:[stage.first,stage.end],input:p.input.sha256,
    weights:p.shards.map(x=>x.sha256),reference:v.expected,sets,rounds};
  save('meta.json',meta);
  async function sample() {
    const t=ticks();
    await sleep(1100); // allow the previous GPU utilization sample to age out
    return {cpu:load(t),device:probe(card,sm)};
  }
  async function quiet(start=false) {
    let consecutive=0;
    const until=Date.now()+wait*1000;
    do {
      const x=await sample(), {cpu,device:d}=x;
      record({gate:x,start});
      if(cpu!=null&&cpu>=0&&cpu<=20&&d.gpu>=0&&d.gpu<=15&&d.free>0&&
          (!start||hasStartupRoom(d.free,card.budget_mib)&&os.freemem()>4*2**30)) {
        if(++consecutive>=(start?3:1))return x;
      } else consecutive=0;
    } while(Date.now()<until);
    throw Error('No quiet CUDA window');
  }
  await quiet(true);
  assert.equal(sha(fs.readFileSync(worker)),meta.worker);
  assert.equal(sha(fs.readFileSync(path)),meta.plan);
  const log=join(out,'worker.log'), fd=fs.openSync(log,'wx');
  const child=spawn(worker,['cuda-replay',path],{env,stdio:['pipe','pipe',fd],windowsHide:true});
  fs.closeSync(fd);
  const closed=new Promise(resolve=>child.on('close',resolve));
  child.on('error',e=>record({spawnError:e.code}));
  child.stdin.on('error',e=>record({pipeError:e.code}));
  const lines=createInterface({input:child.stdout})[Symbol.asyncIterator]();
  async function reply() {
    const item=await lines.next();
    assert(!item.done,'worker exited, inspect worker.log');
    return JSON.parse(item.value);
  }
  const trials=[], totals=[0,0,0,0,0];
  async function run(width,{name,base,...params},rollback,rows) {
    const req={width,rollback,rows,...params};
    child.stdin.write(JSON.stringify(req)+'\n');
    const result=await reply();
    record({name,req,result});
    const ms=verify(result,req,expected);
    result.graph.forEach((n,i)=>totals[i]+=n);
    return ms;
  }
  try {
    const ready=await reply();
    assert(ready.ready&&ready.device_bytes>0);
    save('opened.json',ready);
    const logText=fs.readFileSync(log,'utf8');
    checkControl(logText,controls);
    assert(logText.includes(`cuda_device,${card.index},sm_${sm},${card.product}`));
    await run(16,{name:'reference',attention:false,recurrence:false,trial:{}},true);
    for(const {width,list} of sets) {
      for(const profile of list)await run(width,profile,true,width*2);
      let count=0;
      for(let attempt=0;attempt<rounds*3&&count<rounds;attempt++) {
        const before=await quiet(), start=ticks(), ms={};
        const order=[...list];
        if(attempt%3===1)order.reverse();
        if(attempt%3===2)order.push(...order.splice(0,order.length>>1));
        for(const profile of order)ms[profile.name]=await run(width,profile,false,width<=4?252:4096);
        const during=load(start), after=await sample();
        const gate={pre:before.cpu,during,post:after.cpu,before:before.device,after:after.device};
        const ok=quietRound(gate);
        record({width,attempt,gate,ok,ms});
        trials.push({width,gate,ms});
        if(ok)count++;
      }
    }
  } finally {
    child.stdin.end();
    assert.equal(await closed,0,'replay failed, inspect worker.log');
  }
  const stderr=fs.readFileSync(log,'utf8');
  const reports=evidence(stderr,controls,totals,sets);
  const results=summary(trials,sets,rounds);
  save('summary.json',{totals,...reports,results});
  console.table(results);
  if(results.some(x=>x.count!==rounds))process.exitCode=3;
}

if(process.argv[1]&&import.meta.url===pathToFileURL(resolve(process.argv[1])).href)await main();
