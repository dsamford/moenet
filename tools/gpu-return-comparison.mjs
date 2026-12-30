// Compare real two-site Northport requests in acquisition order. Timing comes
// from the Windows clock. We need both byte counters even for the control.
import {readFile} from 'node:fs/promises';
import {join} from 'node:path';
import {pathToFileURL} from 'node:url';
import {isDeepStrictEqual as same} from 'node:util';
import {gpuProfiles,gpuModel,nativeExperts} from '../runtime/wan/gpu-model.mjs';
import {peerWorkers} from '../runtime/wan/gpu-native.mjs';
import {routed,replySize,segmentRowBytes} from '../runtime/wan/network.mjs';
import {lookupProposal} from '../runtime/wan/wan-history.mjs';
import {validatePrefixes} from './native-long.mjs';
import {gpuRates} from './gpu-benchmark.mjs';
import {scoreSavedHandover} from './gpu-quality.mjs';

const modes={
  marginal:['marginal','full'], history:['history','full'],
  reduced:['marginal','head'], combined:['history','head']
};
const check=(ok,message)=>{if(!ok) throw Error(message);};
const sum=(a,f)=>a.reduce((s,x)=>s+f(x),0);
const ratio=(n,d)=>d?n/d:null;
const ms=x=>Number.isFinite(x)&&x>=0;
const round=x=>Number(x.toFixed(4));
const bytes=frames=>({sent:sum(frames,x=>x.bytes),received:sum(frames,x=>x.replyBytes)});
const stats=values=>{
  if(!values.length) return null;
  const a=values.sort((a,b)=>a-b),n=a.length;
  return {mean:round(sum(a,x=>x)/n),median:round((a[(n-1)>>1]+a[n>>1])/2),p95:round(a[Math.ceil(.95*n)-1])};
};

// An alpha.11 coordinator omitted workers entirely. A newer coordinator
// talking to an older Linux site marks both remote workers as unreported.
function validateWorkers({workers,coverage},profile) {
  if(workers===undefined) return;
  check(Array.isArray(workers)&&workers.length===coverage.length,'Invalid GPU worker list');
  const legacy=workers.slice(1).every(w=>w?.backend==='unreported');
  for(const {index,site,device} of coverage) {
    const w=workers[index];
    const announced=site==='linux'&&legacy?undefined:[{...w,id:device}];
    const [{id,...identity}]=peerWorkers(announced,[device],profile);
    check(same(w,{index,site,device:id,...identity}),'GPU worker does not match route or schema');
    if(w.experts) check(w.experts==='nvfp4'?w.backend==='cuda'&&w.path==='fp4':
      ['matrix','dot','baseline'].includes(w.path),'Inconsistent GPU worker path and expert format');
  }
}

function route(report,label) {
  const r=report;
  check(Object.hasOwn(modes,label)&&same(modes[label],[r.draftPolicy,r.returnMode??'full']),
    'Trial label disagrees with recorded drafting or return mode');
  const profile=gpuProfiles.find(id=>nativeExperts(id)&&gpuModel(id).sha256===r.modelSha256);
  check(profile&&gpuModel(profile).head.sha256===r.headSha256&&(r.profile===undefined||r.profile===profile),
    'Expected matching MXFP4 profile, model and head');
  check(r.kind==='moenet-strict-gpu-v2'&&r.strictGpu===true&&r.context===32768&&r.promptTokens===16384&&r.outputTokens===4096&&
    r.generatedTokens===4096&&r.stop==='cap'&&r.pipeline===12&&r.prefillRows===16&&
    r.maxDraft===7&&r.rollbackWindow===7,'Expected a complete 16384+4096 MXFP4 pipeline-12 trial');
  check(r.residency?.reused===true&&r.warmup===true&&r.warmupPrefix===r.promptTokens&&
    r.timings?.warmupMs===0&&r.timings.startupBatches===0&&!(r.transfer?.transferredBytes>0),
    'Expected a warm resident trial without startup or transfer');
  validatePrefixes(r,r.promptTokens);
  const prefill=r.promptTokens/r.prefillRows;
  check(Array.isArray(r.coverage)&&r.coverage.length===3&&same(r.coverage.flatMap(c=>c?.blocks),routed)&&
    r.coverage.every((c,i)=>c.index===i&&c.site===(i?'linux':'windows')&&/^Vulkan(0|[1-9]\d*)$/.test(c.device)&&
      Array.isArray(c.blocks)&&c.blocks.length>0&&c.blocks.length===r.placement?.layerCounts?.[i]&&c.calls===prefill+r.steps.length)&&
    r.coverage[1].device!==r.coverage[2].device,
    'Expected all routed layers on three GPUs for every exchange');
  validateWorkers(r,profile);
  return r.coverage.map(({site,device,blocks})=>({site,device,blocks}));
}

// Tokens and prefix choices are only comparable between runs of the same
// weights and kernels. Older reports do not name their workers.
const arithmetic=r=>({model:r.modelSha256,head:r.headSha256,workers:r.workers??null});

// Independent check of the saved prefix, first mismatch, target bonus and
// rollback records. Never use the final answer as a lookup dictionary.
function proposals(r) {
  const lookup=r.draftPolicy==='history';
  const counts={},tokens=r.tokens;
  let offset=1;
  for(const [i,s] of r.steps.entries()) {
    const {accepted,committed,proposals:p}=s;
    check(s.position===r.promptTokens+offset-1&&Array.isArray(p)&&
      p.length<=Math.min(r.maxDraft,r.outputTokens-offset-1)&&p.every(t=>Number.isInteger(t)&&t>=0&&t<262144)&&
      Number.isInteger(accepted)&&accepted>=0&&accepted<=p.length&&committed===accepted+1&&
      p.slice(0,accepted).every((t,j)=>t===tokens[offset+j])&&
      (accepted===p.length||p[accepted]!==tokens[offset+accepted])&&
      s.trimmed===(i===r.steps.length-1?0:p.length-accepted)&&ms(s.ms)&&s.ms>0,
      'Invalid verification or rollback evidence at sweep '+i);
    const candidate=lookup?lookupProposal(tokens.slice(0,offset),r.outputTokens):[];
    const source=candidate.length?'history':'mtp';
    check(s.source===(lookup?source:undefined)&&(source!=='history'||same(candidate,p)),
      'History and committed prefix disagree at sweep '+i);
    const c=counts[source]??={rounds:0,drafted:0,accepted:0,corrections:0,committed:0,totalMs:0};
    c.rounds++;c.drafted+=p.length;c.accepted+=accepted;c.committed+=committed;
    c.totalMs+=s.ms;
    if(accepted<p.length) c.corrections++;
    offset+=committed;
  }
  for(const c of Object.values(counts)) c.acceptedFraction=ratio(c.accepted,c.drafted);
  check(offset===r.generatedTokens&&r.rates.drafted===sum(r.steps,s=>s.proposals.length)&&
    r.rates.accepted===sum(r.steps,s=>s.accepted)&&r.decodeSweeps===r.steps.length,'Inconsistent draft totals');
  return counts;
}

function exchanges(r,log) {
  const frames=[],sessions=[];
  for(const line of log.split(/\r?\n/)) {
    if(line.startsWith('MOENET_GPU_TIMING_ID ')) sessions.push(line.split(' ')[1]);
    if(line.startsWith('MOENET_GPU_EXCHANGE ')) frames.push(JSON.parse(line.slice('MOENET_GPU_EXCHANGE '.length)));
  }
  const prefill=r.promptTokens/r.prefillRows;
  check(sessions.length===1&&/^[a-f0-9]{32}$/.test(sessions[0])&&frames.length===prefill+r.steps.length,
    'Supply the timing log for exactly one measured request');
  const first=frames[0].seq;
  for(const [i,f] of frames.entries()) {
    const s=r.steps[i-prefill],rows=s?s.proposals.length+1:r.prefillRows;
    check(Number.isSafeInteger(first)&&first>0&&f.seq===first+i&&f.depth===r.pipeline&&
      f.pos===(s?s.position:i*r.prefillRows)&&f.rows===rows&&f.bytes===16+rows*segmentRowBytes&&
      f.replyBytes===replySize(rows,r.returnMode==='head'),'Unexpected frame order, size or position at exchange '+i);
    if(s) {
      check(f.inFlight===1&&[f.workerMs,f.writeMs,f.replyMs,f.tailMs].every(ms)&&
        f.tailMs<=f.replyMs&&f.workerMs+f.writeMs+f.replyMs<=s.ms+.01,
        'Invalid generation timing at exchange '+i);
      f.beforeReplyMs=f.writeMs+f.replyMs-f.tailMs;
    }
  }
  const decode=frames.slice(prefill);
  const byWidth=group=>({
    count:group.length,beforeReplyMs:stats(group.map(x=>x.beforeReplyMs)),
    returnTailMs:stats(group.map(x=>x.tailMs))
  });
  // Compare like-sized requests. Report drift over equal token ranges,
  // since the number of verification sweeps depends on acceptance.
  const four=decode.filter(x=>x.rows===4);
  return {session:sessions[0],sequence:[first,frames.at(-1).seq],
    prefillBytes:bytes(frames.slice(0,prefill)),decodeBytes:bytes(decode),
    byRequestRows:Object.fromEntries([...new Set(decode.map(f=>f.rows))].map(n=>
      [n,byWidth(decode.filter(f=>f.rows===n))])),
    fourRowQuarters:Array.from({length:4},(_,i)=>
      byWidth(four.filter(x=>Math.floor((x.pos-r.promptTokens)/1024)===i))),
    phaseMs:{windowsWorker:sum(decode,x=>x.workerMs),beforeReply:sum(decode,x=>x.beforeReplyMs),
      returnTail:sum(decode,x=>x.tailMs)}};
}

async function measurement({label,directory,report:r,log},index) {
  const placement=route(r,label);
  const quality=await scoreSavedHandover(r);
  const bySource=proposals(r);
  const network=exchanges(r,log);
  const {nativeMs,firstTokenMs,requestMs}=r.timings;
  const rates=gpuRates({...r,wallMs:nativeMs,firstTokenMs});
  check([firstTokenMs,nativeMs,requestMs].every(ms)&&firstTokenMs>0&&nativeMs>firstTokenMs&&
    Math.abs(rates.decodeTokensPerSecond-r.rates.decodeTokensPerSecond)<.0001&&
    Math.abs(rates.decodeMs-r.rates.decodeMs)<.01,'Inconsistent elapsed time');
  const {phaseMs}=network;
  phaseMs.otherLocal=rates.decodeMs-phaseMs.windowsWorker-phaseMs.beforeReply-phaseMs.returnTail;
  const {sent,received}=network.decodeBytes;
  return {index,label,directory,placement,decoderPid:r.residency.decoderPid,...network,
    requestMs,firstTokenMs,promptTokensPerSecond:rates.promptTokensPerSecond,decodeMs:rates.decodeMs,
    decodeTokensPerSecond:rates.decodeTokensPerSecond,sustained:rates.sustained.tokensPerSecond,
    decodeMbps:{sent:sent*.008/rates.decodeMs,received:received*.008/rates.decodeMs},
    sweeps:r.steps.length,committedPerSweep:rates.committedPerSweep,bySource,
    recovery:quality.recovery.exact,fullyCorrect:quality.coverage.fullyCorrect,
    readbacks:quality.gates.checks.instructionCompliance.readbacks,gates:quality.gates};
}

function comparison(run,control,entries) {
  const r=entries[run.index].report,c=entries[control.index].report;
  const first=r.tokens.findIndex((token,i)=>token!==c.tokens[i]);
  const speed=run.decodeTokensPerSecond/control.decodeTokensPerSecond;
  return {control:control.index,sameSession:run.session===control.session,
    prefixChoicesMatched:r.prefixes.filter((p,i)=>p[1]===c.prefixes[i][1]).length,
    commonOutputTokens:first<0?r.generatedTokens:first,
    gainPercent:round(100*(speed-1)),sweepsSaved:control.sweeps-run.sweeps,
    bytesSaved:{sent:control.decodeBytes.sent-run.decodeBytes.sent,received:control.decodeBytes.received-run.decodeBytes.received},
    decodeMsSaved:round(control.decodeMs-run.decodeMs),
    phaseMsSaved:Object.fromEntries(Object.keys(control.phaseMs).map(k=>[k,round(control.phaseMs[k]-run.phaseMs[k])])),
    newGateFailures:run.gates.failed.filter(g=>!control.gates.failed.includes(g)),
    readbackDelta:run.readbacks-control.readbacks,fullyCorrectDelta:run.fullyCorrect-control.fullyCorrect};
}

export async function compareGpuReturns(entries) {
  check(entries.some(e=>e.label==='marginal'),'Supply a marginal control');
  const {modelSha256,headSha256,workers}=entries[0].report;
  const runs=[],lastBySession=new Map();
  for(const [i,entry] of entries.entries()) {
    check(entry.report.modelSha256===modelSha256&&entry.report.headSha256===headSha256,
      'Model or head changed between trials');
    check(same(entry.report.workers,workers),'GPU worker configuration changed between trials');
    const run=await measurement(entry,i);
    check(!i||same(run.placement,runs[0].placement),'GPU placement changed between trials');
    check(!i||same(arithmetic(entry.report),arithmetic(entries[0].report)),
      'Profile, backend, kernel path or expert format changed between trials');
    check((lastBySession.get(run.session)??0)<run.sequence[0],'Duplicate or out-of-order trial');
    lastBySession.set(run.session,run.sequence[1]);
    runs.push(run);
  }
  const controls=runs.filter(r=>r.label==='marginal');
  for(const run of runs) {
    const before=controls.findLast(c=>c.index<run.index),after=controls.find(c=>c.index>run.index);
    run.bracketed=Boolean(before&&after);
    run.versusMarginal=[before,after].filter(Boolean).map(c=>comparison(run,c,entries));
  }
  return {kind:'moenet-gpu-return-comparison-v1',modelSha256,headSha256,workers,
    method:'Sequential warm trials in acquisition order. Each contrast uses the nearest marginal control on either side. Positive savings favor the candidate. Generation excludes the first token.',
    caveat:'Frame bytes include headers and exclude TCP/TLS. Before-reply includes outbound transfer, Linux processing and the first reply chunk. Return tail is first chunk to completion. Neither measures pure link latency. Check row and quarter distributions for drift. Matching configuration alone cannot guarantee equal WAN conditions.',
    controlSpeed:stats(controls.map(c=>c.decodeTokensPerSecond)),runs};
}

if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url) {
  const trials=[];
  for(const arg of process.argv.slice(2)) {
    const split=arg.indexOf('='),label=arg.slice(0,split),directory=arg.slice(split+1);
    check(split>0&&Object.hasOwn(modes,label)&&directory,'Expected marginal=DIR, history=DIR, reduced=DIR or combined=DIR');
    const read=name=>readFile(join(directory,name),'utf8');
    trials.push({label,directory,report:JSON.parse(await read('gpu-16384-4096.json')),log:await read('stderr-4096.txt')});
  }
  console.log(JSON.stringify(await compareGpuReturns(trials),null,2));
}
