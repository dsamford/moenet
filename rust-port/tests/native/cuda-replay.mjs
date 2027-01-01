// Windows or Linux. Benchmark a local qualification worker on one resident
// segment. Inputs, absolute plans and raw logs stay in a private directory.
// --kernels auto|all|off (auto) and --graph off|graph (off) select the
// underlying PR #87 path for all four profiles. Fusion stays at "all".
import assert from 'node:assert/strict';
import {spawn, execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import {resolve,join} from 'node:path';
import {createInterface} from 'node:readline';
import {setTimeout as sleep} from 'node:timers/promises';
import {parseArgs} from 'node:util';
import {pathToFileURL} from 'node:url';

const sha=x=>createHash('sha256').update(x).digest('hex');
const checkInt=(n,lo,hi)=>{assert(Number.isSafeInteger(n)&&lo<=n&&n<=hi);return n};
const ticks=()=>os.cpus().reduce(([idle,total],{times:t})=>
  [idle+t.idle,total+Object.values(t).reduce((a,b)=>a+b,0)],[0,0]);
const load=([a,b],[c,d]=ticks())=>d>b?Math.round(1e4*(1-(c-a)/(d-b)))/100:null;
const cpuOk=x=>Number.isFinite(x)&&x>=0&&x<=20;
const sample=async ms=>{const a=ticks(); await sleep(ms);return load(a)};
const median=xs=>{const s=[...xs].sort((a,b)=>a-b);return (s[(s.length-1)>>1]+s[s.length>>1])/2};
export function measured(ns,width,rows) {
  checkInt(rows,1,4096);
  checkInt(width,1,rows);
  assert.equal(rows%width,0);
  assert.equal(ns.length,rows/width);
  assert(ns.every(n=>Number.isSafeInteger(n)&&n>0));
  const ms=ns.map(n=>n/1e6);
  const mean=xs=>xs.length?xs.reduce((a,b)=>a+b,0)/xs.length:null;
  return {median:median(ms),mean:mean(ms),
    dense:mean(ms.filter((_,i)=>(i+1)*width<=2048)),
    sparse:mean(ms.filter((_,i)=>i*width>=2048))};
}

export function qualifying({pre,during,post,before,after}) {
  return [pre,during,post].every(cpuOk)&&Math.abs(pre-post)<=10&&
    [before,after].every(s=>Number.isFinite(s.gpu)&&s.gpu>=0&&s.gpu<=15)
    &&Math.abs(before.free-after.free)<=512;
}

const profiles={control:[false,false],attention:[true,false],recurrence:[false,true],both:[true,true]};
export function replaySetup({kernels='auto',graph='off'}={},parent=process.env) {
  assert(['auto','all','off'].includes(kernels),'--kernels requires auto, all or off');
  assert(['off','graph'].includes(graph),'--graph requires off or graph');
  // Do not let an inherited mixer, a backend override or a global baseline
  // flag silently replace the policy selected for this comparison.
  const env=Object.fromEntries(Object.entries(parent).filter(([k])=>!/^(MNB_|MOENET_)/i.test(k)));
  env.MOENET_FUSION='all';
  env.MOENET_CUDA_GRAPH=graph;
  if(kernels!=='auto')env.MOENET_CUDA_KERNELS=kernels;
  return {env,controls:{kernels,graph,fusion:'all'}};
}

export function checkControl(stderr,{kernels}) {
  const lines=stderr.split(/\r?\n/);
  assert(lines.some(l=>l.startsWith('matrix_path,cuda-')),'missing CUDA matrix path');
  assert(lines.includes('kernel_fusion,All'),'missing full kernel fusion');
  assert.deepEqual(lines.filter(l=>l.startsWith('cuda_kernels,')),
    kernels==='auto'?[]:['cuda_kernels,'+kernels],'unexpected CUDA kernel selection');
  assert(!lines.some(l=>/^(kernels,baseline|cuda_mixer16,|cuda_experiment,)/.test(l)),
    'unexpected kernel override during control');
}

// The driver reports execution when the context closes. A graph request
// alone does not establish that a graph was ever built and submitted.
export function checkGraph(stderr,{graph}) {
  const reports=stderr.split(/\r?\n/).filter(l=>l.startsWith('cuda_steps,'));
  if(graph==='off') {
    assert.equal(reports.length,0,'unexpected CUDA steps during direct launches');
    return null;
  }
  const active=[];
  for(const line of reports) {
    const match=/^cuda_steps,Graph,steps,(\d+),calls,(\d+),updates,(\d+),built,(\d+),/.exec(line);
    assert(match,'unexpected CUDA graph report');
    const [steps,calls,updates,built]=match.slice(1).map(Number);
    if(steps>0) {
      assert(calls>=steps&&built>0,'missing graph work');
      active.push({steps,calls,updates,built});
    }
  }
  assert.equal(active.length,1,'expected one active CUDA graph context');
  return active[0];
}

function inspect(ordinal) {
  const raw=execFileSync('nvidia-smi',['-i',String(ordinal),
    '--query-gpu=name,driver_version,power.limit,utilization.gpu,memory.free',
    '--format=csv,noheader,nounits'],{encoding:'utf8',windowsHide:true}).trim().split(/,\s*/);
  return {product:raw[0],driver:raw[1],watts:raw[2],gpu:Number(raw[3]),free:Number(raw[4])};
}
async function main() {
  const s={type:'string'};
  const {values:v}=parseArgs({options:{worker:s,plan:s,out:s,widths:s,rounds:s,wait:s,expected:s,
    kernels:s,graph:s,'audit-first':{type:'boolean'}}});
  const {env,controls}=replaySetup(v);
  const worker=resolve(v.worker),path=resolve(v.plan),out=resolve(v.out);
  const bytes=fs.readFileSync(path),plan=JSON.parse(bytes);
  const rows=plan.tokens.length;
  const widths=(v.widths??'16,128,256').split(',').map(s=>checkInt(Number(s),16,plan.tile));
  assert.equal(new Set(widths).size,widths.length);
  assert(widths.every(w=>rows%w===0)&&plan.tile>=16&&rows%16===0);
  const rounds=checkInt(Number(v.rounds??3),1,20);
  const wait=checkInt(Number(v.wait??120),5,3600);
  let digest=v.expected;
  if(digest)assert.match(digest,/^[a-f0-9]{64}$/);
  const card=plan.stages[0].device;
  assert.equal(plan.stages.length,1);
  assert.equal(card.backend,'cuda');
  const probe=()=>inspect(checkInt(card.index,0,1023));
  fs.mkdirSync(out);
  const save=(name,value)=>fs.writeFileSync(join(out,name),JSON.stringify(value,null,2)+'\n',{flag:'wx'});
  const append=(name,value)=>fs.appendFileSync(join(out,name),JSON.stringify(value)+'\n');
  const meta={plan:sha(bytes),worker:sha(fs.readFileSync(worker)),family:plan.family,rows,widths,rounds,controls,
    input:plan.input.sha256,weights:plan.shards.map(x=>x.sha256),range:[plan.stages[0].first,plan.stages[0].end]};
  save('meta.json',meta);
  async function quiet(initial,audit=false) {
    const history=[],deadline=Date.now()+wait*1000;
    do {
      const pre=await sample(initial?1000:600);
      const before=probe();
      assert.equal(before.product,card.product);
      append('gate.jsonl',{initial,audit,pre,before});
      // An untimed audit can start with a busy CPU. Always require idle
      // device samples and reserve the full memory budget plus headroom.
      if((cpuOk(pre)||audit)&&before.gpu>=0&&before.gpu<=15&&(!initial||before.free>=card.budget_mib+2048&&os.freemem()>4*2**30)) {
        if(!initial)return {pre,before};
        history.push(pre);
        if(history.length>3)history.shift();
        if(history.length===3&&(audit||Math.max(...history)-Math.min(...history)<=10))return {pre,before};
      } else history.length=0;
    } while(Date.now()<deadline);
    throw Error('No quiet window');
  }
  const start=await quiet(true,v['audit-first']);
  assert.equal(sha(fs.readFileSync(worker)),meta.worker,'worker changed during admission');
  assert.equal(sha(fs.readFileSync(path)),meta.plan,'plan changed during admission');
  console.log('CUDA replay controls',controls);
  const log=join(out,'worker.log'),fd=fs.openSync(log,'wx');
  const child=spawn(worker,['cuda-replay',path],{env,stdio:['pipe','pipe',fd],windowsHide:true});
  fs.closeSync(fd);
  const closed=new Promise(resolve=>child.on('close',code=>resolve(code)));
  const lines=createInterface({input:child.stdout})[Symbol.asyncIterator]();
  const reply=async()=>{const item=await lines.next();assert(!item.done,'worker exited, see worker.log');return JSON.parse(item.value)};
  const accepted=[];
  try {
    const opened=await reply();
    assert.equal(opened.ready,true);
    save('opened.json',{start,...opened});
    async function run(width,name,rollback,round) {
      const [attention,recurrence]=profiles[name];
      const gate=await quiet(false,rollback&&v['audit-first']);
      const time=ticks();
      child.stdin.write(JSON.stringify({width,attention,recurrence,rollback})+'\n');
      const result=await reply();
      const during=load(time);
      assert.equal(result.rows,rows);
      assert.match(result.digest,/^[a-f0-9]{64}$/);
      digest??=result.digest;
      assert.equal(result.digest,digest,'residual mismatch');
      const post=await sample(1050);
      const after=probe();
      const stats=measured(result.ns,width,rows);
      const entry={width,name,rollback,round,...gate,during,post,after,...result,...stats};
      entry.qualified=!rollback&&qualifying(entry);
      append('trials.jsonl',entry);
      if(rollback)console.log(width,name,'reset and rollback exact',digest);
      else console.log(width,name,round,entry.qualified?'quiet':'excluded',stats.median.toFixed(4),during);
      return entry;
    }
    // Reset/replay and forced seven-row rewind are separate from timings.
    await run(16,'control',true,0);
    checkControl(fs.readFileSync(log,'utf8'),controls);
    for(const width of widths)await run(width,'both',true,0);
    const stderr=fs.readFileSync(log,'utf8');
    const entries=['attn_score_reuse','attn_value_reuse','cuda_rnn_conv','cuda_rnn_update'];
    if(rows>2048)entries.push('attn_find_reuse');
    for(const entry of entries) {
      assert(stderr.includes('cuda_experiment,'+entry+','),'missing '+entry);
    }
    save('audit.json',{digest,rows,widths,entries,controls,exact:true});
    for(let round=1;round<=rounds;round++) {
      const order=round%2?widths:[...widths].reverse();
      for(const width of order) {
        const names=Object.keys(profiles);
        if(round%2===0)names.reverse();
        for(const name of names) {
          for(let trial=0;trial<3;trial++) {
            const e=await run(width,name,false,round);
            if(e.qualified) {accepted.push(e);break}
          }
        }
      }
    }
  } finally {
    child.stdin.end();
    assert.equal(await closed,0,'replay failed, see worker.log');
  }
  const graphStats=checkGraph(fs.readFileSync(log,'utf8'),controls);
  const summary=[];
  for(const width of widths)for(const name of Object.keys(profiles)) {
    const subset=accepted.filter(x=>x.width===width&&x.name===name);
    const metric=k=>subset.length&&subset.every(e=>e[k]!=null)?median(subset.map(e=>e[k])):null;
    summary.push({width,name,count:subset.length,median:metric('median'),mean:metric('mean'),
      dense:metric('dense'),sparse:metric('sparse'),cpu:metric('during')});
  }
  save('summary.json',{digest,controls,graphStats,summary});
  if(summary.some(x=>x.count!==rounds))process.exitCode=3;
}
if(process.argv[1]&&import.meta.url===pathToFileURL(resolve(process.argv[1])).href)await main();
