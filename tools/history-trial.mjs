// Source-only, opt-in paired benchmark. One measured run per policy per
// case in alternating order. Never use forced outputs for quality.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdir,readFile,writeFile} from 'node:fs/promises';
import {join,resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {parseArgs,isDeepStrictEqual} from 'node:util';
import {setTimeout as delay} from 'node:timers/promises';
import {stageFixture,validatePrefixes} from './native-long.mjs';
import {scoreHandover} from './gpu-quality.mjs';
import {qualityCaseIds,qualityFixture,scoreQualityCase} from './quality-cases.mjs';
import {workloadIds} from './history-workloads.mjs';
import {compliantCases} from './compliant-handover.mjs';
import {briefFactsCases} from './brief-renderer.mjs';
import {control,defaultState} from './gpu-registration.mjs';
import {loadReport,reportFiles} from './gpu-report.mjs';
import {experiment} from '../runtime/wan/gpu-experiment.mjs';
import {aheadSuffix} from '../runtime/wan/wan-history.mjs';
import {wireSize} from '../runtime/wan/link-format.mjs';
import {gpuModel} from '../runtime/wan/gpu-model.mjs';
import {routed} from '../runtime/wan/network.mjs';

const sha=text=>createHash('sha256').update(text).digest('hex');
const save=(dir,name,data)=>writeFile(join(dir,name),JSON.stringify(data)+'\n',{flag:'wx'});
const read=async path=>JSON.parse(await readFile(path,'utf8'));
const mean=a=>a.length?a.reduce((s,x)=>s+x,0)/a.length:null;
const sum=(rows,key)=>rows.reduce((s,x)=>s+x[key],0);
const base='fixed-4',variant='extend',n=16384;
export const historyCases=['original','handover-briefs',...workloadIds,'brief-facts','ledger','python','revision','unknown'];
const named=['original',...compliantCases,...briefFactsCases,...workloadIds,...qualityCaseIds];
export function schedule(ids=historyCases) {
  if(!ids.length||ids.some(id=>!named.includes(id))||new Set(ids).size!==ids.length) throw Error('Choose unique public case IDs');
  const entries=[{label:'primer',id:'original',policy:base,cap:256}];
  for(const [i,id] of ids.entries())for(const policy of i%2?[variant,base]:[base,variant]){
    entries.push({label:id+'-'+policy,id,policy,cap:qualityCaseIds.includes(id)?64:4096});
  }
  return entries;
}
export function fixture(id,cap){
  return id==='original'?stageFixture(n,cap,true):qualityFixture(id,n,cap);
}
export async function scoreAnswer(id,r){
  const stage=await fixture(id,r.outputTokens);
  assert.equal(r.modelSha256,gpuModel('mxfp4').sha256);
  assert.equal(r.promptTokens,n);
  assert.equal(r.promptSha256,sha(stage.inputs.check));
  assert.equal(r.generatedTokens,r.tokens.length);
  assert.ok(r.tokens.length&&r.tokens.length<=stage.cap&&r.tokens.every(i=>Number.isInteger(i)&&i>=0&&i<262144));
  assert.ok(r.stop==='eog'||(r.stop==='cap'&&r.tokens.length===stage.cap));
  return id==='original'?scoreHandover(stage,r):scoreQualityCase(stage,r);
}
function timeBytes(rows,tail) {return rows.reduce((acc,k)=>acc+wireSize(k,tail,'int8'),0);}
export function auditRounds(r,policy) {
  const extension=policy===variant;
  assert.equal(r.draftPolicy,policy);
  assert.equal(r.extendPolicyVersion,extension?2:undefined);
  assert.equal(r.steps.length,r.decodeSweeps);
  let start=1,proposed=0,hits=0;
  for(const [i,s] of r.steps.entries()){
    assert.equal(s.position,n+start-1);
    const room=r.outputTokens-start-1;
    const mtp=s.proposals.slice(0,4);
    const suffix=extension?aheadSuffix(r.tokens.slice(0,start),mtp,Math.min(7,room),2):[];
    assert.deepEqual(s.proposals.slice(4),suffix);
    assert.ok(s.proposals.length<=room&&s.committed>=1&&s.committed<=s.proposals.length+1);
    const actual=r.tokens.slice(start,start+s.committed);
    assert.equal(actual.length,s.committed);
    let accepted=0;
    while(accepted<Math.min(actual.length,s.proposals.length)&&s.proposals[accepted]===actual[accepted])accepted++;
    assert.equal(s.accepted,accepted);
    assert.ok(accepted===s.committed-1||accepted===s.committed&&i===r.steps.length-1&&r.stop==='eog');
    if(i<r.steps.length-1)assert.equal(s.trimmed,s.proposals.length-accepted);
    if(extension){
      assert.equal(s.extendProposed,suffix.length);
      assert.equal(s.extendAccepted,Math.max(0,accepted-4));
      proposed+=s.extendProposed;hits+=s.extendAccepted;
    }
    start+=s.committed;
  }
  assert.equal(start,r.generatedTokens);
  return {proposed,hits};
}
// Price extension hits against all proposed rows, including extensions
// discarded when one of the four MTP guesses is wrong. Also record the
// precision conditional on the target reaching the first history guess.
export function acceptance(steps){
  const extra=steps.filter(s=>s.proposals.length>4);
  const reached=extra.filter(s=>s.accepted>=4);
  const sumBy=(rows,fn)=>rows.reduce((n,s)=>n+fn(s),0);
  const proposed=sumBy(extra,s=>s.proposals.length-4);
  const eligible=sumBy(reached,s=>s.proposals.length-4);
  const hits=sumBy(reached,s=>s.accepted-4);
  return {mtpOffered:sumBy(steps,s=>Math.min(4,s.proposals.length)),
    mtpAccepted:sumBy(steps,s=>Math.min(4,s.accepted)),extendedRounds:extra.length,
    reachedRounds:reached.length,unreachable:proposed-eligible,eligible,
    conditionalPrecision:eligible?hits/eligible:null,
    rows:sumBy(steps,s=>1+s.proposals.length)};
}
export async function audit(entry,r,t){
  const {label,id,policy,cap}=entry;
  const quality=await scoreAnswer(id,r);
  assert.deepEqual(quality,r.quality);
  assert.ok(r.strictGpu&&r.coordinator.backend==='cuda'&&r.coordinator.draftKernels==='native-q8'&&r.coordinator.overlap);
  assert.equal(r.outputTokens,cap);
  assert.equal(r.prefillRows,16);
  assert.equal(r.pipeline,12);
  assert.equal(r.returnMode,'head');
  assert.equal(r.linkFormat,'int8');
  assert.equal(r.transfer?.transferredBytes??0,0);
  assert.ok(r.residency.enabled&&(label==='primer'||r.residency.reused));
  assert.equal(r.instructionTemplateVersion,(await fixture(id,cap)).inputs.check.startsWith('[MODEL_SETTINGS]')?1:undefined);
  assert.deepEqual(r.coverage.flatMap(x=>x.blocks),routed);
  assert.equal(r.coverage.length,r.workers.length);
  assert.deepEqual(r.coverage.map(w=>w.blocks.length),r.placement.layerCounts);
  validatePrefixes(r,n);
  const extensions=auditRounds(r,policy);
  assert.ok(t.complete&&t.status==='ok'&&t.sites.length===2);
  const site=t.sites[0],link=t.links.find(l=>l.from===0);
  assert.equal(site.options.request,r.residency.request);
  assert.equal(site.options.policy,policy);
  assert.equal(site.result.outputTokens,r.generatedTokens);
  assert.ok(Math.abs(site.result.wallMs-r.timings.nativeMs)<0.05);
  const rows=r.steps.map(s=>s.proposals.length+1),all=[...Array(n/16).fill(16),...rows];
  for(const w of r.coverage)assert.equal(w.calls,all.length);
  for(const part of t.sites){
    assert.equal(part.batches.omitted,0);
    assert.deepEqual(part.batches.columns.rows,all);
  }
  assert.equal(link.sentBytes,timeBytes(all,false));
  assert.equal(link.receivedBytes,timeBytes(all,true));
  const decodeMs=site.result.wallMs-site.result.firstTokenMs;
  const ms=r.steps.map(s=>s.ms).sort((a,b)=>a-b);
  return {label,id,policy,report:t.id,split:r.placement.layerCounts,decoder:site.software.decoderSha256,
    generated:r.generatedTokens,stop:r.stop,firstMs:site.result.firstTokenMs,decodeMs,
    tps:1000*(r.generatedTokens-1)/decodeMs,rounds:r.steps.length,
    meanMs:mean(ms),p95Ms:ms[Math.ceil(ms.length*0.95)-1],rtt:link.rttMs.start?.p50,
    bytes:timeBytes(rows,false)+timeBytes(rows,true),...extensions,acceptance:acceptance(r.steps),
    verificationMs:mean(r.steps.map(s=>s.targetMs)),draftMs:mean(r.steps.map(s=>s.draftMs)),
    commitMs:mean(r.steps.map(s=>s.commitMs)),rttEnd:link.rttMs.end?.p50,
    quality:quality.gates.passed,
    failures:quality.gates.failed,continued:quality.continuation??false};
}
export function summarize(rows){
  assert.ok(rows.length&&rows.length%2===0);
  const pooled={};
  for(const mode of [base,variant]){
    const data=rows.filter(x=>x.policy===mode);
    assert.equal(data.length,rows.length/2);
    const generated=sum(data,'generated'),decodeMs=sum(data,'decodeMs');
    const rounds=sum(data,'rounds'),bytes=sum(data,'bytes'),proposed=sum(data,'proposed'),hits=sum(data,'hits');
    pooled[mode]={generated,rounds,bytes,decodeMs,tps:1000*(generated-data.length)/decodeMs,
      passes:data.filter(r=>r.quality).length,rawPasses:data.filter(r=>r.quality&&!r.continued).length,
      proposed,hits,precision:proposed?hits/proposed:null,
      roundsPerThousand:1000*rounds/(generated-data.length),bytesPerToken:bytes/(generated-data.length)};
  }
  return {pooled,gain:pooled[variant].tps/pooled[base].tps-1};
}
export async function scoreDirectory(dir){
  const {cases}=await read(join(dir,'plan.json'));
  const rows=[],pairs=[];
  let session;
  const left=new Map();
  for(const entry of schedule(cases)){
    const path=join(dir,entry.label);
    const r=await read(path+'.json'),t=await loadReport(path+'.timing.json');
    const row=await audit(entry,r,t);
    const route=[row.split,r.workers,r.coordinator,row.decoder,r.residency.decoderPid];
    session??=route;
    assert.deepEqual(route,session,'Placement or runtime changed');
    if(entry.label==='primer')continue;
    rows.push(row);
    if(left.has(row.id)){
      const other=left.get(row.id),fixed=row.policy===base?r:other,extend=row.policy===base?other:r;
      assert.equal(fixed.promptSha256,extend.promptSha256);
      const first=fixed.tokens.findIndex((x,i)=>extend.tokens[i]!==x);
      pairs.push({id:entry.id,order:other.draftPolicy,sameText:fixed.text===extend.text,sameTokens:isDeepStrictEqual(fixed.tokens,extend.tokens),
        firstDifference:first<0?(fixed.tokens.length===extend.tokens.length?null:fixed.tokens.length+1):first+1,
        checkpoints:fixed.prefixes.filter((p,i)=>p[1]===extend.prefixes[i][1]).length,
        qualityDelta:Number(extend.quality.gates.passed)-Number(fixed.quality.gates.passed)});
    }else left.set(row.id,r);
  }
  const sameOutput=new Set(pairs.filter(p=>p.sameTokens).map(p=>p.id));
  const identical=rows.filter(r=>sameOutput.has(r.id));
  const noExtras=new Set(rows.filter(r=>r.policy===variant&&!r.proposed).map(r=>r.id));
  const controls=rows.filter(r=>noExtras.has(r.id));
  return {...summarize(rows),pairs,rows,identical:identical.length?summarize(identical):null,
    noExtension:controls.length?summarize(controls):null};
}
export function validateTimingStart(t,start,count) {
  // Combined reports store ISO timestamps. The harness uses epoch milliseconds.
  assert.ok(Number.isFinite(start)&&Date.parse(t.started)>=start&&t.sites[0].options.request===count,
    'Timing report does not belong to the current request');
}

export async function runTrial(dir,worker,cases,keep=false,resume=false){
  const order=schedule(cases);
  const status=async()=>{
    const server=await control(defaultState,{command:'list'});
    const w=server.workers.find(x=>x.id===worker);
    assert.ok(server.historyTrial===2&&server.coordinator==='cuda'&&server.profile==='mxfp4'&&w?.allowInference&&w.cacheOnly&&w.tail&&w.resident&&w.link?.class==='internet'&&w.linkFormats.includes('int8'),'Expected updated resident CUDA/INT8 WAN site');
    return w;
  };
  const initial=await status();
  let count=initial.requests,last,decoder,skip=0;
  if(resume){
    assert.equal(initial.status,'resident');
    assert.ok(count>=1&&count<=order.length);
    assert.deepEqual(await read(join(dir,'plan.json')),{cases,order});
    for(const entry of order.slice(0,count)){
      const stem=join(dir,entry.label),r=await read(stem+'.json');
      await audit(entry,r,await loadReport(stem+'.timing.json'));
      assert.equal(await readFile(stem+'.txt','utf8'),r.text);
      assert.equal(r.residency.request,++skip);
      decoder??=r.residency.decoderPid;
      assert.equal(r.residency.decoderPid,decoder);
      last='Report written to '+stem+'.json';
    }
    assert.equal(initial.last,last);
  } else {
    assert.equal(initial.status,'ready');
    assert.equal(count,0);
    await mkdir(dir);
    await save(dir,'plan.json',{cases,order});
  }
  for(const entry of order.slice(skip)){
    const {id,policy,cap,label}=entry;
    const w=await status();
    assert.equal(w.status,last?'resident':'ready');
    assert.equal(w.requests,count);
    if(last)assert.equal(w.last,last);
    assert.deepEqual(w.gpuWorkers,initial.gpuWorkers);
    const out=join(dir,label+'.json'),start=Date.now();
    console.log(new Date().toISOString(),'start',label);
    await control(defaultState,{command:'run',id:worker,tokens:n,outputTokens:cap,out,
      ...(id==='original'?{extendedHandover:true}:{qualityCase:id}),
      rows:16,pipeline:12,warmup:true,returnMode:'head',wanFormat:'int8',...experiment(policy)});
    for(;;){
      await delay(750);
      const now=await status();
      if(now.status==='resident'&&now.requests===count+1&&now.last==='Report written to '+out){
        count++;last=now.last;break;
      }
      if(!['starting','running','rebalancing'].includes(now.status)||now.requests!==count||Date.now()-start>1200000)
        throw Error('Interrupted '+label+' '+now.status+' '+now.last);
    }
    const r=await read(out);
    const file=(await reportFiles(join(defaultState,'reports'))).at(-1);
    const t=await loadReport(file);
    validateTimingStart(t,start,count);
    await writeFile(join(dir,label+'.timing.json'),await readFile(file),{flag:'wx'});
    await writeFile(join(dir,label+'.txt'),r.text,{flag:'wx'});
    const row=await audit(entry,r,t);
    decoder??=r.residency.decoderPid;
    assert.equal(r.residency.decoderPid,decoder);
    console.log(new Date().toISOString(),JSON.stringify(row));
  }
  if(!keep){
    const w=await status();
    if(w.status==='resident'&&w.requests===count&&w.last===last)await control(defaultState,{command:'release',id:worker});
  }
  const summary=await scoreDirectory(dir);
  await save(dir,'summary.json',summary);
  return summary;
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){
  const {values:v}=parseArgs({options:{worker:{type:'string'},cases:{type:'string'},out:{type:'string'},score:{type:'string'},keep:{type:'boolean'},resume:{type:'boolean'}}});
  if(!v.score&&(!v.worker||!v.out))throw Error('Use --worker ID --out NEW_DIRECTORY [--cases ID,ID] [--resume] or --score DIRECTORY');
  const report=v.score?await scoreDirectory(resolve(v.score)):await runTrial(resolve(v.out),v.worker,v.cases?.split(',')??historyCases,v.keep,v.resume);
  console.log(JSON.stringify(report.pooled));
}
