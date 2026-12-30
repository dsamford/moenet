// Windows coordinator only. No enrollment changes, file sync or layer overrides.
// The default invocation reads the two historical reports and does no live work.
import assert from 'node:assert/strict';
import {execFile} from 'node:child_process';
import {createHash} from 'node:crypto';
import {lstat,mkdir,mkdtemp,readFile,writeFile} from 'node:fs/promises';
import {cpus} from 'node:os';
import {join} from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';
import {pathToFileURL} from 'node:url';
import {parseArgs,promisify} from 'node:util';
import {control,defaultState} from '../gpu-registration.mjs';
import {loadReport,reportFiles} from '../gpu-report.mjs';
import {placementDevices} from '../gpu-sites.mjs';
import {stageFixture} from '../native-long.mjs';
import {decoderDirectory} from '../../runtime/wan/cuda-coordinator.mjs';
import {installRoot} from '../../runtime/wan/gpu-bin.mjs';
import {experiment} from '../../runtime/wan/gpu-experiment.mjs';
import {gpuModel} from '../../runtime/wan/gpu-model.mjs';
import {nativeFiles} from '../../runtime/wan/gpu-native.mjs';
import {routed} from '../../runtime/wan/network.mjs';
import {compare,loadVocabulary,summarize,validateTrial} from './compare.mjs';

const exec=promisify(execFile);
const local=join(installRoot,'results','local');
const baseline=join(local,'alpha12','fixed34-abba');
const reports=join(defaultState,'reports');
const json=async file=>JSON.parse(await readFile(file,'utf8'));
const save=(file,data)=>writeFile(file,JSON.stringify(data,null,2)+'\n',{flag:'wx',mode:0o600});
const now=()=>new Date().toISOString();
const log=(event,values)=>console.log(JSON.stringify({at:now(),event,...values}));
const admin=msg=>control(defaultState,msg);
const cpuTimes=()=>cpus().reduce((acc,{times})=>({
  total:acc.total+Object.values(times).reduce((sum,value)=>sum+value,0),
  idle:acc.idle+times.idle
}),{total:0,idle:0});

export function request(id,out,prime) {
  return {command:'run',id,out,tokens:16384,outputTokens:prime?256:4096,extendedHandover:true,
    pipeline:12,rows:16,returnMode:'head',warmup:true,...experiment('fixed-4')};
}

// Never send a request to the old Vulkan server, a partial enrollment, an
// occupied worker, or an existing resident session with unrelated settings.
export function checkSession(status,id,base,completed) {
  assert.equal(status.profile,'mxfp4','Expected the MXFP4 model');
  assert.equal(status.coordinator,'cuda','Start the source-built CUDA coordinator first');
  assert.equal(status.draftKernels,'native-q8','Expected native Q8 draft kernels');
  const worker=status.workers.find(w=>w.id===id);
  assert.ok(worker,'Worker is not enrolled');
  assert.equal(worker.status,completed?'resident':'ready','Worker must be idle in the expected session');
  assert.equal(worker.requests,completed,'Unexpected request count');
  assert.ok(worker.allowInference&&worker.cacheOnly&&worker.tail&&worker.resident,
    'Join with --allow-inference --cache-only --resident --tail');
  assert.equal(worker.transfer?.mode,'cache-only');
  assert.equal(worker.transfer.transferredBytes,0,'Unexpected weight transfer');
  assert.ok(worker.limits?.rows>=16&&worker.limits.depth>=12&&worker.limits.drafts>=7,'Insufficient worker limits');
  assert.deepEqual(worker.devices,base.workers.slice(1).map(w=>w.device));
  const expected=base.workers.map(({site,index,device,...fields})=>({id:device,...fields}));
  assert.deepEqual([...status.gpuWorkers,...worker.gpuWorkers],expected,'Worker backend, driver or binary differs from controls');
  if(completed) {
    const s=worker.session;
    assert.ok(s?.tokens===16384&&s.capacity===4096&&s.rows===16&&s.pipeline===12&&s.warmup&&
      s.returnMode==='head'&&s.draftPolicy==='fixed-4'&&s.draftMode==='adaptive','Resident settings changed');
  }
  return worker;
}

async function probe(status) {
  const [card]=status.gpuWorkers;
  const [gpu]=await placementDevices({site:'windows',windowsDevice:card.id,vramLimitBytes:status.vramLimitBytes});
  assert.ok(gpu.freeBytes>0,'No GPU memory available');
  const sha256=await nativeFiles('cuda');
  assert.deepEqual(sha256,card.sha256,'Native worker files changed since the server started');
  const bin=decoderDirectory(true),files={};
  for(const name of ['moenet-decode.exe','llama.dll','ggml-cuda.dll']) {
    files[name]=createHash('sha256').update(await readFile(join(bin,name))).digest('hex');
  }
  // The remote free counters arrive only at actual placement. Let the same
  // planner evaluate the full cache on every request including the primer.
  return {gpu,sha256,files};
}

// A development build may include new local CUDA sources that git diff
// omits. Save those alongside the tracked edits in the private trial folder.
async function recordBuild(dir,inventory,workers) {
  const git=async(...args)=>(await exec('git',args,{cwd:installRoot,windowsHide:true})).stdout;
  const revision=(await git('rev-parse','HEAD')).trim();
  const paths=['runtime/wan','runtime/backend/cuda','tools/gpu-*.mjs','tools/cuda-lab'];
  const changes=await git('diff','--binary','HEAD','--',...paths);
  const extra=await git('ls-files','--others','--exclude-standard','-z','--',...paths);
  const sources={};
  for(const name of extra.split('\0')) {
    if(!/^(?:runtime\/(?:wan|backend\/cuda\/draft)|tools\/cuda-lab)\/[\w.-]+\.(?:cpp|cu|cuh|hpp|mjs|ps1)$/.test(name)) continue;
    const path=join(installRoot,name);
    if((await lstat(path)).isFile()) sources[name]=await readFile(path,'utf8');
  }
  await writeFile(join(dir,'tracked.patch'),changes,{flag:'wx',mode:0o600});
  await save(join(dir,'new-source.json'),sources);
  await save(join(dir,'build.json'),{revision,node:process.version,inventory,workers});
  return revision;
}

export function checkResult(row,base,index,worker,previous) {
  const cap=index===1?256:4096;
  assert.equal(row.coordinator?.backend,'cuda');
  assert.equal(row.coordinator.draftKernels,'native-q8');
  assert.equal(row.coordinator.overlap,true);
  assert.ok(row.cudaDraftStats?.inputRows>0&&row.cudaDraftStats.outputRows>0,'Missing native draft kernel execution');
  for(const key of ['kind','modelSha256','headSha256','promptSha256','context','workers','warmupPrefix',
    'strictGpu','workload','promptTokens','prefillRows','pipeline','returnMode','draftPolicy','rollbackWindow','warmup'])
    assert.deepEqual(row[key],base[key],'Unexpected '+key);
  assert.equal(row.generatedTokens,cap,'Partial generation, inspect the raw report');
  assert.equal(row.stop,'cap');
  assert.equal(row.tokens.length,cap);
  assert.equal(row.residency?.request,index);
  assert.ok(row.residency.enabled&&row.residency.capacity===4096);
  assert.equal(row.coverage.length,3);
  assert.deepEqual(row.coverage.flatMap(g=>g.blocks),routed);
  for(const [i,g] of row.coverage.entries()) {
    assert.ok(g.blocks.length>0&&g.index===i&&g.device===base.workers[i].device&&g.site===base.workers[i].site);
    assert.equal(g.calls,1024+row.steps.length,'Incomplete worker coverage');
  }
  const counts=row.coverage.map(g=>g.blocks.length);
  assert.deepEqual(counts,worker.layerCounts);
  assert.deepEqual(counts,row.placement.layerCounts);
  if(index===1) {
    assert.equal(row.transfer?.mode,'cache-only');
    assert.equal(row.transfer.transferredBytes,0);
    assert.equal(row.residency.reused,false);
  } else {
    assert.equal(row.transfer,null);
    if(row.residency.reused) {
      assert.equal(row.residency.decoderPid,previous.residency.decoderPid);
      assert.deepEqual(counts,previous.placement.layerCounts);
      assert.equal(row.timings.warmupMs,0);
      assert.equal(row.timings.startupBatches,0);
    } else assert.equal(row.rebalance?.reload,true,'Unexpected resident reload');
  }
}

// Report exchange is optional with alpha.12 workers. Keep coordinator-only
// telemetry when available, and never attribute an older report to this run.
async function telemetry(before,row,file) {
  const added=(await reportFiles(reports)).filter(f=>!before.has(f));
  if(added.length!==1) return {available:false,newReports:added.length};
  const report=await loadReport(added[0]);
  const main=report.sites.find(s=>s.site===0);
  assert.equal(main?.options?.request,row.residency.request);
  assert.equal(main?.result?.outputTokens,row.generatedTokens);
  assert.equal(main.software.modelSha256,row.modelSha256);
  assert.ok(Math.abs(main.result.wallMs-row.timings.nativeMs)<.01);
  await save(file,report);
  return {available:true,complete:report.complete,missing:report.missing,
    cards:report.sites.flatMap(s=>s.gpus),cpu:report.sites.map(s=>s.machine?.cpuPercent??null)};
}

// A timed-out submission may already be running. Never resubmit blindly.
export async function waitForReport(id,index,out,{send=admin,sleep=delay,progress=log}={}) {
  const deadline=performance.now()+20*60_000;
  let next=0;
  while(performance.now()<deadline) {
    const status=await send({command:'list'});
    const w=status.workers.find(x=>x.id===id);
    if(w?.status==='resident') {
      assert.equal(w.requests,index);
      assert.equal(w.last,'Report written to '+out,'A different request completed');
      return status;
    }
    if(!['starting','running','rebalancing'].includes(w?.status)||w.requests!==index-1)
      throw Error('Worker session changed. Inspect list and the server log before retrying.');
    if(performance.now()>=next) {
      progress('waiting',{index,status:w.status,layerCounts:w.layerCounts});
      next=performance.now()+30_000;
    }
    await sleep(2000);
  }
  throw Error('Request exceeded 20 minutes. Inspect list before retrying. No cancellation was sent.');
}

async function run(id,base,fixture,inventory,historical,decode) {
  const root=join(local,'cuda-native');
  await mkdir(root,{recursive:true});
  const dir=await mkdtemp(join(root,'trial-'));
  const revision=await recordBuild(dir,inventory,base.workers);
  log('start',{dir,revision});
  const measured=[];
  let previous;
  // Prime once, measure twice. A real move may reload the chain. Keep its
  // evidence but exclude that cold request and allow one replacement only.
  for(let index=1;index<=4&&measured.length<2;index++) {
    const name=index===1?'prime':'request-'+index;
    const out=join(dir,name+'.json');
    const before=new Set(await reportFiles(reports));
    checkSession(await admin({command:'list'}),id,base,index-1);
    const start=now();
    await writeFile(join(dir,name+'.start'),start,{flag:'wx'});
    const a=cpuTimes();
    await admin(request(id,out,index===1));
    const status=await waitForReport(id,index,out);
    const b=cpuTimes(),cpuPercent=b.total>a.total?100*(1-(b.idle-a.idle)/(b.total-a.total)):null;
    const worker=checkSession(status,id,base,index);
    const row=await json(out);
    checkResult(row,base,index,worker,previous);
    if(row.residency.reused) {
      validateTrial(row,fixture,base,decode);
      measured.push(row);
    }
    const sensors=await telemetry(before,row,join(dir,name+'.timing.json'));
    const summary={index,start,end:now(),cpuPercent,warm:row.residency.reused,placement:row.placement,rebalance:row.rebalance,
      coordinator:row.coordinator,cudaDraftStats:row.cudaDraftStats,rates:row.rates,sensors};
    await save(join(dir,name+'.summary.json'),summary);
    log('completed',{index,warm:summary.warm,layerCounts:row.placement.layerCounts,generated:row.generatedTokens,
      decodeTokensPerSecond:row.rates.decodeTokensPerSecond,rounds:row.steps.length,telemetry:sensors.available});
    previous=row;
  }
  assert.equal(measured.length,2,'Repeated rebalancing left too few warm trials');
  const result=compare(historical,summarize(measured,fixture,base,decode));
  await save(join(dir,'comparison.json'),result);
  log('comparison',{dir,bySplit:result.candidate.bySplit,placementMatched:result.placementMatched,
    qualityRegressed:result.qualityRegressed,regressions:result.regressions});
  if(result.qualityRegressed) process.exitCode=2;
}

async function main() {
  const {values}=parseArgs({options:{run:{type:'string'},check:{type:'string'},help:{type:'boolean'}}});
  if(values.help) return console.log('node tools/cuda-lab/trial.mjs [--check CODE | --run CODE]\n'+
    'Default checks saved controls only. --check reads a ready server and probes the local GPU.\n'+
    '--run submits one primer and two warm fixed-4 requests, plus at most one replacement after a reload.');
  const id=values.run??values.check;
  if(values.run!==undefined&&values.check!==undefined) throw Error('Choose --check or --run');
  if(id!==undefined&&!/^[a-f0-9]{16}$/.test(id)) throw Error('Expected the two-GPU enrollment code');
  const fixture=await stageFixture(16384,4096,true);
  const rows=await Promise.all(['four-a','four-b'].map(name=>json(join(baseline,name+'.json'))));
  const base=rows[0];
  if(id!==undefined) assert.equal(process.platform,'win32','Run on the Windows coordinator');
  const decode=id===undefined?undefined:await loadVocabulary(join(process.env.LOCALAPPDATA,'Moenet','models',gpuModel('mxfp4').head.file));
  const historical=summarize(rows,fixture,base,decode);
  log('historical-controls',{prefill:historical.prefillTokensPerSecond,decode:historical.decodeTokensPerSecond,
    repeatTokens:historical.repeatTokens,repeatHashes:historical.repeatHashes,mode:id===undefined?'offline':'preflight'});
  if(id===undefined) return;
  const server=await admin({command:'list'});
  const worker=checkSession(server,id,base,0);
  const inventory=await probe(server);
  log('preflight',{freeBytes:inventory.gpu.freeBytes,fullCache:worker.transfer.fullCache,
    placement:'automatic',workers:base.workers.map(w=>w.backend)});
  if(values.run!==undefined) await run(id,base,fixture,inventory,historical,decode);
}

if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href)
  main().catch(e=>{console.error(e.message);process.exitCode=1;});
