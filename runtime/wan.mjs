import {parseArgs} from 'node:util';
import {createHash} from 'node:crypto';
import {mkdir,open,lstat,writeFile} from 'node:fs/promises';
import {dirname} from 'node:path';
import {pathToFileURL} from 'node:url';
import {benchmark,list,options,summarizeWarm} from './text.mjs';
import {startCluster,engine} from './wan/transport.mjs';
import {assign,profiles,routed,cost} from './wan/network.mjs';
import {compareText} from '../tools/compare-text.mjs';

const help=`Node 22, Windows x64, after runtime/wan/build.ps1
node runtime/wan.mjs --model PATH --out FILE.json
  [--workers auto|mixed|CPU,CPU|CPU,Vulkan0] [--blocks 3,4,...] [--profiles loopback,fiber,cable]
  [--link 30,25,300] [--repeat 2] [--predict 16] [--prompt-tokens 512]
  [--lesson] [--threads 8] [--worker-threads 8] [--show-text] [--match-devices] [--repeat-local]
Worker IDs are CPU or VulkanN as listed by runtime/text.mjs --list-devices.
Auto prefers an enabled AMD/NVIDIA pair, otherwise two CPU processes.
Mixed requires both vendors. Ensure sufficient free VRAM before using GPUs.
Blocks default to all 28 routed sites. --link adds RTT ms, upload Mbps, download Mbps.
Other profiles: latency, bandwidth, slow. All data stays on this host.`;

export function chooseWorkers(spec,devices) {
  if(spec==='auto'||spec==='mixed') {
    const pair=['amd','nvidia'].map(v=>devices.find(d=>d.vendor===v));
    if(pair.every(Boolean)) return pair.map(d=>d.id);
    if(spec==='mixed') throw Error('Mixed expert execution requires enabled AMD and NVIDIA Vulkan devices');
    return ['CPU','CPU'];
  }
  const ids=spec.split(',');
  for(const id of ids) {
    if(id!=='CPU' && !devices.some(d=>d.id===id)) throw Error('Unavailable expert device: '+id);
  }
  if(new Set(ids.filter(d=>d!=='CPU')).size!==ids.filter(d=>d!=='CPU').length)
    throw Error('Do not duplicate a Vulkan adapter');
  return ids;
}

export function config(args,probe=()=>list(engine)) {
  const flags=Object.fromEntries(['model','out','workers','blocks','profiles','repeat','link','threads',
    'worker-threads','predict','prompt-tokens','ctx','timeout-ms'].map(k=>[k,{type:'string'}]));
  for(const k of ['show-text','lesson','help','match-devices','repeat-local']) flags[k]={type:'boolean'};
  const {values:v}=parseArgs({args,options:flags});
  if(v.help) return null;
  if(!v.out?.endsWith('.json')) throw Error('Provide --out with a new .json name');
  const repeat=Number(v.repeat??2),threads=Number(v['worker-threads']??v.threads??8);
  if(!Number.isInteger(repeat)||repeat<1||repeat>16||!Number.isInteger(threads)||threads<1||threads>128)
    throw Error('Invalid repeat or worker threads');
  const list=(v.profiles??'loopback,fiber,cable').split(',');
  if(!list.every(k=>Object.hasOwn(profiles,k))||new Set(list).size!==list.length||!list.includes('loopback'))
    throw Error('Select unique profiles and include loopback');
  const links=Object.fromEntries(list.map(k=>[k,profiles[k]]));
  if(v.link!==undefined) {
    const parts=v.link.split(',');
    if(parts.length!==3 || parts.some(p=>!p.trim())) throw Error('Expected --link RTT,up,down');
    const [rttMs,upMbps,downMbps]=parts.map(Number);
    links.custom={rttMs,upMbps,downMbps};
    cost(links.custom,{upBytes:1,downBytes:1});
    list.push('custom');
  }
  const blocks=v.blocks===undefined?routed:v.blocks.split(',').map(Number);
  const workerMode=v.workers??'auto';
  const inventory=/^CPU(,CPU)*$/.test(workerMode)?[]:probe();
  const devices=chooseWorkers(workerMode,inventory);
  const owners=assign(devices,blocks);
  const reference=v['match-devices']?owners.filter(w=>w.device!=='CPU'):[];
  const cli=['--mode','cpu','--server',engine,'--predict',v.predict??'16','--show-text',
    '--reasoning-budget','0','--threads',v.threads??'8','--runs',String(repeat+1)];
  for (const k of ['model','ctx','prompt-tokens','timeout-ms']) if(v[k]) cli.push('--'+k,v[k]);
  if(v.lesson) cli.push('--lesson');
  const o=options(cli);
  const order=['loopback']; // fresh process control. Rotate the warm order across passes.
  for(let i=0;i<repeat;i++) order.push(...list.slice(i%list.length),...list.slice(0,i%list.length));
  return {o,owners,threads,order,links,workerMode,inventory,reference,repeatLocal:v['repeat-local'],
    show:v['show-text'],out:v.out};
}

function progress(msg) {console.error(new Date().toISOString(),msg);}
function summary(report) {
  return {n:report.warm.n,generatedTPS:report.warm.totalGeneratedTPS,
    p50FirstVisibleMs:report.warm.firstVisibleTextMs?.p50,p50WallMs:report.warm.wallMs.p50};
}
export function analyze(local,distributed,links) {
  const results={};
  for(const name of Object.keys(links)) {
    const runs=distributed.runs.filter(r=>r.profileName===name&&r.phase==='warm-server');
    if(!runs.length) throw Error('Missing profile: '+name);
    const sample={...distributed,runs,warm:summarizeWarm(runs)};
    const mean=key=>runs.reduce((n,r)=>n+r.network[key],0)/runs.length;
    let comparison;
    try {comparison=compareText(local,sample);}
    catch(e) {comparison={excluded:e.message};}
    results[name]={...summary(sample),meanCalls:mean('calls'),meanUpBytes:mean('upBytes'),
      meanDownBytes:mean('downBytes'),meanPropagationMs:mean('propagationMs'),
      meanSerializationMs:mean('serializationMs'),meanShapedMs:mean('shapedMs'),
      meanWorkerRoundTripMs:mean('serviceMs'),comparison};
  }
  return results;
}

export async function run(c) {
  const {o,owners,order,links,threads}=c;
  if(await lstat(c.out).catch(e=>{if(e.code!=='ENOENT')throw e;})) throw Error('Choose a new output file');
  await mkdir(dirname(c.out),{recursive:true});
  const file=await open(o.model,'r');
  try {
    if((await file.stat()).size!==26760020512) throw Error('Expected the Phase 0 IQ2_XXS Nano GGUF');
  } finally {await file.close();}
  const started=new Date().toISOString();
  progress('Local baseline on the patched engine with the bridge disabled');
  const local=await benchmark(o,{passive:true,reference:c.reference});
  progress('Local complete. Preparing expert banks');
  const t0=performance.now();
  const cluster=await startCluster(owners,o.model,threads);
  const prepareMs=performance.now()-t0;
  let distributed;
  try {
    distributed=await benchmark({...o,runs:order.length},{
      bridge:cluster.bridge,passive:true,
      begin(i){cluster.begin(links[order[i]]); progress((i?'Warm ':'Cold ')+order[i]);},
      end(i,row) {
        const network=cluster.end(row);
        progress(network.calls+' site calls, '+row.generatedTokens+' generated, '+Math.round(row.wallMs)+' ms');
        return {profileName:order[i],network};
      }
    });
  } catch(e) {throw cluster.error??e;}
  finally {await cluster.close();}
  // Aggregating link profiles together would mask the WAN effect.
  delete distributed.warm;
  let localAfter;
  if(c.repeatLocal) {
    progress('Repeating local control after closing both transport and workers');
    localAfter=await benchmark(o,{passive:true,reference:c.reference});
  }
  const controls=local.runs.concat(localAfter?.runs??[]);
  const pooled={...local,runs:controls,warm:summarizeWarm(controls)};
  const groups=analyze(pooled,distributed,links);
  for (const row of [...controls,...distributed.runs]) {
    row.visibleSHA256=createHash('sha256').update(row.text).digest('hex');
    if(!c.show) delete row.text;
  }
  const report={kind:'moenet-full-nano-wan-v1',started,finished:new Date().toISOString(),
    node:process.version,build:'b13735 + Moenet native GGUF bank',threads,owners,links,order,
    workerMode:c.workerMode,inventory:c.inventory,openMPWait:'passive',reference:c.reference,
    prepareMs,startupSiteCalls:cluster.startupCalls,local,localAfter,pooledLocal:summary(pooled),distributed,groups};
  await writeFile(c.out,JSON.stringify(report,null,2)+'\n',{flag:'wx'});
  return report;
}

if(process.argv[1] && import.meta.url===pathToFileURL(process.argv[1]).href) {
  try {
    const c=config(process.argv.slice(2));
    if(!c) console.log(help);
    else {
      const r=await run(c);
      console.log(JSON.stringify({local:r.pooledLocal,groups:r.groups},null,2));
      if(Object.values(r.groups).some(g=>g.comparison.excluded || !g.comparison.sameVisibleText))
        process.exitCode=2;
    }
  } catch(e) {console.error(e.stack);process.exitCode=1;}
}
