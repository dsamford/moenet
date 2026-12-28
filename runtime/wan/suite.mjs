import {readFile,writeFile,mkdir,lstat} from 'node:fs/promises';
import {readFileSync} from 'node:fs';
import {dirname} from 'node:path';
import {parseArgs} from 'node:util';
import {contextSize} from './context.mjs';
import {cpuProfile} from './native-profile.mjs';
import {pathToFileURL} from 'node:url';
import {openDecoder,prompts,general,publicPrompts,mtp,maxDepth,validateRecovery,usesCost} from './decoder.mjs';
import {calibration,responsivePolicy} from './online-cost.mjs';
import {profiles,residential} from './network.mjs';
import {defaults,networkCost,validateCost} from './net-cost.mjs';

const usage=`node runtime/wan/suite.mjs (--model FULL.gguf | --dir LAYOUT --control LOCAL.json) --out FILE.json
  [--workloads copy,rejection,prose] [--widths 0,8] [--tokens 18] [--threads 4] [--runs 1]
  [--mtp HEAD.gguf]  Use the learned Nano head. Defaults to general workloads and --widths 0,3.
  [--widths 0,3,auto] [--probe-recovery]  Adaptive MTP and separate forced acceptance/rollback check.
  [--widths 3,auto,net,online,responsive]  Five MTP controllers. Local controls also require 0.
  [--base-us 400000 --extra-us 110000] [--net-paths FILE.json]  For net on real peers supply unshaped path estimates.
  [--public-prompts FILE.json]  Map of name to single-line prompt. Reports include inputs and generated text.
  [--links cable,fiber,gig8,residential,surge] [--up 25,100,1000,8000 --rtt 30 --down 300] [--paths FILE.json]
  [--context 4096]  Power of two, 4096 through 1048576 tokens including completion.
  [--codec raw|exp-zstd|adaptive]  Adaptive compression requires compact v3 or v4 segments.
  [--devices auto|mixed|CPU|CPU,Vulkan0] [--peers PEERS.json] [--budget-gib 16] [--bank-nodes 1,1]
Each --dir layout runs with its own remote bank set. Only --model opens the full GGUF.
Segment layouts require --mtp and retain per-session state on each worker.
V4 chains accept raw or adaptive. For external chains use --peers with --net-paths and a cost-aware width.
Without --peers the experiment uses separate local workers with mutual TLS and WAN pacing.
With --peers the actual connections replace delay simulation.`;
export const pinned='72a642e0b534291b6af359d08813d31d674d33cd0c5312ee035c0dc081b55839';
const read=async f=>JSON.parse(await readFile(f,'utf8'));
function int(x,a,b) {
  if(!/^(0|[1-9]\d*)$/.test(x)||Number(x)<a||Number(x)>b) throw Error('Invalid integer: '+x);
  return Number(x);
}
function distinct(value) {
  const v=value.split(',');
  if(new Set(v).size!==v.length || v.includes('')) throw Error('Expected unique nonempty options');
  return v;
}
export function config(args) {
  const specs=Object.fromEntries(['model','mtp','dir','out','workloads','public-prompts','widths','tokens','threads','runs','links',
    'up','down','rtt','devices','control','peers','paths','budget-gib','bank-nodes',
    'net-paths','base-us','extra-us','codec','context'].map(k=>[k,{type:'string'}]));
  const {values:v}=parseArgs({args,options:{...specs,help:{type:'boolean'},'probe-recovery':{type:'boolean'}}});
  if(v.help) return null;
  if(v.codec!==undefined&&(!v.dir||!['raw','exp-zstd','adaptive'].includes(v.codec)))
    throw Error('Expected segment --dir and raw, exp-zstd or adaptive codec');
  if(v.codec==='adaptive'&&v.peers&&!v['net-paths']) throw Error('Adaptive peers require v4 and --net-paths');
  if(!!v.model===!!v.dir || !v.out?.endsWith('.json') || (!!v.dir!==!!v.control)) throw Error(usage);
  if(v.model&&(v.peers||v.devices||v.links||v.up||v['bank-nodes'])) throw Error('Local baseline takes no peers or links');
  if(v.peers&&v['bank-nodes']) throw Error('Remote placement uses peer hosts');
  if([v.model,v.links,v.up,v.peers,v.paths].filter(Boolean).length>1||((v.rtt||v.down)&&!v.up)) throw Error('Choose one link source');
  v.context=contextSize(int(v.context??4096,4096,1048576));
  const file=v['public-prompts'];
  const inputs=file?publicPrompts(JSON.parse(readFileSync(file,'utf8'))):prompts;
  const workloads=distinct(v.workloads??(file?Object.keys(inputs).join(','):v.mtp?general.join(','):'copy'));
  if(workloads.some(w=>!Object.hasOwn(inputs,w))) throw Error('Unknown workload');
  const widths=distinct(v.widths??(v.mtp?'0,3':'0,8')).map(n=>(n==='auto'||usesCost(n))&&v.mtp?n:int(n,0,v.mtp?mtp.width:16));
  let policy;
  if(widths.some(usesCost)) {
    if(!!v.peers!==!!v['net-paths']) throw Error('For net with real peers supply --net-paths, separate from shaping');
    policy={...defaults,baseUs:int(v['base-us']??defaults.baseUs,1,100000000),
      extraUs:int(v['extra-us']??defaults.extraUs,1,100000000)};
    if(widths.includes('online')) policy.calibration=calibration;
    if(widths.includes('responsive')) policy.responsive=responsivePolicy;
    if(v.peers) policy.estimate=residential(JSON.parse(readFileSync(v['net-paths'],'utf8')));
  } else if(['base-us','extra-us','net-paths'].some(key=>v[key]!==undefined)) throw Error('Cost options require net');
  if(v['probe-recovery']&&(!v.mtp||int(v.tokens??18,2,256)<14)) throw Error('Recovery probe requires MTP and 14+ tokens');
  if(v.model&&!widths.includes(0)) throw Error('Local control must include greedy');
  const links={};
  if(v.model) links.local=profiles.loopback;
  else if(v.peers) links.internet=profiles.loopback;
  else if(v.paths) links.residential=residential(JSON.parse(readFileSync(v.paths,'utf8')));
  else if(v.up) for(const s of distinct(v.up)) links['up'+s]={rttMs:int(v.rtt??30,0,1000),
    upMbps:int(s,1,8000),downMbps:int(v.down??300,1,8000)};
  else for(const s of distinct(v.links??'cable,fiber,gig8')){
    if(s==='residential') {
      links[s]=residential(JSON.parse(readFileSync(new URL('../../tools/residential.json',import.meta.url),'utf8')));
      continue;
    }
    if(!Object.hasOwn(profiles,s)) throw Error('Unknown link: '+s);
    links[s]=profiles[s];
  }
  const bankNodes=v['bank-nodes']?.split(',').map(x=>int(x,1,28));
  return {...v,inputs,workloads,widths,links,bankNodes,policy,cap:int(v.tokens??18,2,256),threads:int(v.threads??4,1,128),
    runs:int(v.runs??1,1,20),budget:int(v['budget-gib']??16,1,4096)*2**30};
}

export function sequence(c) {
  const result=[];
  for(let repeat=1;repeat<=c.runs;repeat++) {
    for(const [j,task] of c.workloads.entries()) {
      for(const [i,link] of Object.keys(c.links).entries()) {
        const widths=c.widths.slice();
        if((i+repeat)%2===0) widths.reverse();
        if(c.policy) widths.push(...widths.splice(0,(j+i+repeat-1)%widths.length));
        for(const k of widths) result.push({repeat,task,link,k});
      }
    }
  }
  return result;
}

function progress(line) {console.error(new Date().toISOString(),line);}
export function compare(rows,control) {
  for(const row of rows) {
    const refs=control.filter(r=>r.workload===row.workload && r.k===0 && r.cap===row.cap);
    if(!refs.length || refs.some(r=>r.promptTokens!==row.promptTokens)) throw Error('Missing matched greedy reference');
    row.matchesGreedy=refs.every(r=>r.tokenHash===row.tokenHash && r.generatedTokens===row.generatedTokens);
    if(row.logitHashes) {
      const first=row.logitHashes.findIndex((h,i)=>refs.some(r=>r.logitHashes?.[i]!==h));
      row.matchesLogits=first===-1&&refs.every(r=>r.logitHashes?.length===row.logitHashes.length);
      row.firstLogitDifference=row.matchesLogits?null:first===-1?row.logitHashes.length:first;
    }
    const ms=refs.map(r=>r.wallMs).sort((a,b)=>a-b);
    const median=(ms[Math.floor(ms.length/2)]+ms[Math.floor((ms.length-1)/2)])/2;
    row.speedupVsLocalGreedy=row.matchesGreedy&&row.matchesLogits!==false?median/row.wallMs:null;
  }
}

export function recoveryReference(rows,workloads,cap) {
  for(const w of workloads) {
    const ref=rows.find(r=>r.k===0&&r.workload===w&&r.cap===cap&&r.tokens.length>=14&&
      r.logitHashes?.length===r.tokens.length&&r.eog?.length&&
      r.tokens.slice(0,14).every(t=>!r.eog.includes(t)));
    if(ref) return ref;
  }
  throw Error('Probe requires a greedy reference with at least 14 non-terminal tokens and logit hashes');
}

export async function run(c,{schedule=(_,fn)=>fn(),deployment}={}) {
  if(await lstat(c.out).catch(e=>{if(e.code!=='ENOENT') throw e;})) throw Error('Choose a new report file');
  await mkdir(dirname(c.out),{recursive:true});
  const start=performance.now(),started=new Date().toISOString();
  const control=c.control?await read(c.control):null;
  if(control && ((control.context??4096)!==(c.context??4096)||control.drafter?.sha256!==(c.mtp?mtp.sha256:undefined) ||
      (c.mtp && control.drafter?.cpuMath!=='reference')))
    throw Error('Use the same drafter for local and distributed runs');
  if(control && (control.kind!=='moenet-spec-v1'||control.placement!=='local'||control.modelSha256!==pinned||
      control.threads!==c.threads || c.workloads.some(w=>control.inputs[w]!==c.inputs[w] ||
      !control.rows.some(r=>r.workload===w && !r.k && r.cap===c.cap)))) throw Error('Incompatible local control');
  if(control&&c.mtp) {
    if(control.cpuProfile!==cpuProfile) throw Error('Regenerate local control with the matched CPU backend');
    for(const ref of control.rows.filter(r=>c.workloads.includes(r.workload)&&r.cap===c.cap&&r.k===0))
      if(!ref.logitHashes||!ref.matchesLogits) throw Error('Regenerate local control with target logit evidence');
    if(c['probe-recovery']) recoveryReference(control.rows,c.workloads,c.cap);
  }
  let layout,decoder;
  try {
    const {digest,prepare}=await import('./layout.mjs');
    if(c.mtp && await digest(c.mtp)!==mtp.sha256) throw Error('Wrong MTP checkpoint');
    if(c.dir) {
      layout=await prepare(c,pinned,c.mtp?mtp.bytes:0);
    } else {
      if(await digest(c.model)!==pinned) throw Error('Wrong baseline checkpoint');
    }
    const cluster=layout?.cluster;
    const prices={};
    if(c.policy) {
      const {baseUs,extraUs,estimate}=c.policy;
      for(const [name,path] of Object.entries(c.links))
        prices[name]=validateCost({...networkCost(estimate??path,layout?.summary.banks??[]),baseUs,extraUs});
    }
    decoder=await openDecoder(layout?.file??c.model,c.threads,cluster,c.mtp,c.inputs,c.context);
    const prepareMs=performance.now()-start;
    const count=layout?.count??0;
    progress('Ready with '+count+' offloaded blocks. Priming the same prompt with cleared state.');
    const rows=[],warmups=[],prefillGroups=new Map();
    for(const task of c.workloads) {
      const w=await schedule('warmup',()=>decoder.run(task,c.cap,Math.max(...c.widths.map(maxDepth)),profiles.loopback));
      prefillGroups.set(task,Math.ceil(w.promptTokens/64));
      warmups.push({task,wallMs:w.wallMs,tokenHash:w.tokenHash,profile:c.peers?'internet':'unshaped'});
    }
    for(const {repeat,task,link,k} of sequence(c)) {
      const path=c.links[link],groups=prefillGroups.get(task);
      const profile=path.surge&&groups>1?{...path,prefillGroups:groups}:path;
      const row=await schedule(repeat,()=>decoder.run(task,c.cap,k,profile,undefined,usesCost(k)?prices[link]:undefined));
      if(control) compare([row],control.rows);
      rows.push({repeat,link,...row});
      progress([task,link,'K='+k,row.accepted+'/'+row.drafted+' accepted',row.passes+' passes',
        Math.round(row.wallMs)+' ms',...(control&&row.logitHashes?[
          row.matchesGreedy&&row.matchesLogits?'tokens and logits matched':'DIVERGENCE at '+row.firstLogitDifference
        ]:[])].join(' '));
    }
    if(!control) compare(rows,rows);
    let recovery,recoveryError;
    if(c['probe-recovery']) {
      try {
        const ref=recoveryReference(control?.rows??rows,c.workloads,c.cap);
        recovery=await schedule('probe',()=>decoder.run(ref.workload,14,'probe',profiles.loopback,ref.tokens.slice(0,14)));
        validateRecovery(ref,recovery);
        progress('Forced recovery check matched greedy tokens and target logits.');
      } catch(e) { recoveryError=e.message; }
    }
    const report={kind:'moenet-spec-v1',modelSha256:pinned,started,finished:new Date().toISOString(),
      placement:c.model?'local':c.peers?'internet':'simulated',links:c.links,threads:c.threads,
      count,context:c.context,inputs:Object.fromEntries(c.workloads.map(w=>[w,c.inputs[w]])),prepareMs,warmups,
      drafter:c.mtp?{...mtp,type:'nano-mtp',cpuMath:'reference',tensorBytes:decoder.headBytes}:undefined,
      cpuProfile:decoder.cpuProfile,cacheBytes:decoder.cacheBytes,headCacheBytes:decoder.headCacheBytes,
      decoderTensorBytes:decoder.weightBytes,layout:layout?.summary,workerPeaks:await layout?.workerPeaks(),
      policy:c.policy,deployment,recovery,recoveryError,rows};
    await writeFile(c.out,JSON.stringify(report,null,2)+'\n',{flag:'wx'});
    if(recoveryError) throw Error('Probe failed. Report retained. '+recoveryError);
    return report;
  } finally {
    try{await decoder?.close();}finally{await layout?.close();}
  }
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href) {
  try{
    const c=config(process.argv.slice(2));
    if(!c) console.log(usage);
    else {
      const report=await run(c);
      if(report.rows.some(r=>!r.matchesGreedy||r.matchesLogits===false)) {
        console.error('Token or target logit mismatch. Report retained, affected comparisons excluded.');process.exitCode=2;
      }
    }
  }catch(e) {console.error(e.stack);process.exitCode=1;}
}
