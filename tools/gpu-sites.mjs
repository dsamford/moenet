// Two-site correctness trial. No shaping or published timing data.
import assert from 'node:assert/strict';
import {createHash,createPrivateKey,X509Certificate} from 'node:crypto';
import {execFile} from 'node:child_process';
import {promisify,parseArgs} from 'node:util';
import {readFile,writeFile,stat,lstat} from 'node:fs/promises';
import {join} from 'node:path';
import {gpuBin} from '../runtime/wan/gpu-bin.mjs';
import {checkLayout} from '../runtime/wan/gpu-transfer.mjs';
export {checkLayout};
import {pathToFileURL} from 'node:url';
import {gpuPlan,siteConfig} from './gpu-plan.mjs';
import {stageFixture,validatePrefixes,controlIdentity,validateControl,firstPrefixDifference} from './native-long.mjs';
import {parity} from './native-parity.mjs';
import {validateGroups} from '../runtime/wan/chain-protocol.mjs';
import {startGpuListener,connectGpuSite} from '../runtime/wan/gpu-site.mjs';
import {startCluster} from '../runtime/wan/transport.mjs';
import {openDecoder,mtp} from '../runtime/wan/decoder.mjs';
import {digest} from '../runtime/wan/layout.mjs';
import {pinned} from '../runtime/wan/suite.mjs';
import {profiles} from '../runtime/wan/network.mjs';
import {pipelineDepth} from '../runtime/wan/lanes.mjs';

const json=async path=>JSON.parse(await readFile(path,'utf8'));
const sha=text=>createHash('sha256').update(text).digest('hex');

export function checkInventory(inventory,config,plan) {
  const win=config.site==='windows';
  const devices=win?[config.windowsDevice]:config.linuxDevices;
  const pattern=win?/RTX 5090(?!\d)/:/R9700(?!\d)/;
  const budgets=plan.sites[config.site].gpus;
  if(inventory.kind!=='moenet-vulkan-info-v1'||!Array.isArray(inventory.devices)||
     devices.length!==budgets.length||new Set(devices).size!==devices.length)
    throw Error('GPU inventory or device count does not match the site plan');
  const physical=new Set();
  return devices.map((device,i)=>{
    const matches=inventory.devices.filter(d=>d.id===device);
    const gpu=matches[0];
    if(matches.length!==1||gpu.type!=='GPU'||!pattern.test(gpu.name)||/Laptop/.test(gpu.name))
      throw Error('Expected the correct discrete GPU at '+device);
    if(devices.length>1) {
      const id=gpu.deviceId?.trim().toLowerCase();
      if(!id||physical.has(id)) throw Error('Two Linux GPUs require distinct physical device IDs');
      physical.add(id);
    }
    const budget=budgets[i];
    const minimum=budget.estimatedWeightAndStateBytes+budget.oneScoreMatrixPerGraphBytes;
    if(!Number.isSafeInteger(gpu.freeBytes)||!Number.isSafeInteger(gpu.totalBytes)||
       gpu.totalBytes<gpu.freeBytes||gpu.freeBytes<minimum)
      throw Error('Insufficient reported free GPU memory on '+device+' for weights, state and score buffers');
    return {worker:budget.index,id:device,name:gpu.name,deviceId:gpu.deviceId,
      freeBytes:gpu.freeBytes,totalBytes:gpu.totalBytes,remainingAfterEstimate:gpu.freeBytes-minimum};
  });
}

// Validate routing without loading weights, reading credentials, resolving
// DNS, probing hardware or opening listeners.
export function describeSite(config,tokens) {
  const {owners,context}=siteConfig(config,tokens);
  validateGroups(owners);
  const plan=gpuPlan(tokens,config.linuxDevices.length);
  const roles=owners.map(({index,device,segments,blocks})=>{
    const site=index===0?'windows':'linux';
    const budget=plan.sites[site].gpus.find(g=>g.index===index);
    return {worker:'w'+index,site,device,segments,blocks,
      estimatedWeightAndStateBytes:budget.estimatedWeightAndStateBytes,
      oneScoreMatrixPerGraphBytes:budget.oneScoreMatrixPerGraphBytes};
  });
  return {site:config.site,promptTokens:tokens,context,roles,network:config.network};
}

async function checkFile(path,bytes,hash) {
  const info=await stat(path);
  if(!info.isFile()||info.size!==bytes||await digest(path)!==hash) throw Error('Wrong model artifact '+path);
}

async function checkCert(paths,role) {
  const ca=new X509Certificate(await readFile(paths.ca));
  const leaf=new X509Certificate(await readFile(paths.cert));
  const key=createPrivateKey(await readFile(paths.key));
  const name=role+'.moenet.test';
  const now=Date.now();
  if(!ca.ca||leaf.ca||!leaf.checkPrivateKey(key)||!leaf.verify(ca.publicKey)||
     leaf.checkHost(name,{subject:'never',wildcards:false})!==name||
     [ca,leaf].some(x=>Date.parse(x.validFrom)>now||Date.parse(x.validTo)<now))
    throw Error('Invalid site certificate for '+role);
}

export async function preflight(config,tokens,checkingOnly) {
  const site=siteConfig(config,tokens),plan=gpuPlan(tokens,config.linuxDevices.length);
  validateGroups(site.owners);
  const windows=config.site==='windows';
  if(process.platform!==(windows?'win32':'linux')||process.arch!=='x64')
    throw Error('Run each config on the matching x64 site');
  const bin=gpuBin();
  const ext=windows?'.exe':'';
  const info=await promisify(execFile)(join(bin,'moenet-vulkan-info'+ext),[],{windowsHide:true,timeout:60000});
  const gpu=checkInventory(JSON.parse(info.stdout),config,plan);
  const manifest=await json(join(config.dir,'manifest.json'));
  checkLayout(manifest);
  await stat(join(bin,'moenet-segment'+ext));
  await checkCert(site.endpoint,windows?'coordinator':'linux');
  // The live supervisor verifies all local shards before opening the session.
  if(checkingOnly) for(const worker of site.workers) {
    for(const part of worker.segments) {
      const bank=manifest.banks[part];
      await checkFile(join(config.dir,bank.file),bank.bytes,bank.sha256);
    }
  }
  if(windows) {
    await stat(join(bin,'moenet-decode.exe'));
    await checkFile(join(config.dir,manifest.spine),manifest.spineBytes,manifest.spineSha256);
    await checkFile(config.head,mtp.bytes,mtp.sha256);
  }
  return {plan,site,gpu,manifest};
}

export function referenceFor(report,fixture) {
  if(![1,2].includes(report.threads)||report.context!==fixture.context||report.stage!==fixture.promptTokens||
     report.inputs?.check!==fixture.inputs.check||report.device!=='CPU')
    throw Error('Expected a saved local CPU reference for the same fixture');
  const identity=controlIdentity(report.threads,fixture.context,report.identity.engine,fixture);
  return validateControl(report,identity);
}

// The decoder independently validates every speculative prefix and rollback.
// Require every scheduled position, including the full final prefill tile,
// before recording a completed run. Do not infer parity from a successful run.
export function evidence(row,fixture,plan,owners,reference) {
  validatePrefixes(row,plan.promptTokens);
  const {tokens,logitHashes,text,stop,promptTokens,k,network,steps,prefixes}=row;
  assert.equal(promptTokens,fixture.promptTokens);
  assert.equal(tokens.length,plan.outputCap);
  assert.equal(stop,'cap');
  assert.equal(k,mtp.width);
  assert.equal(logitHashes.length,tokens.length);
  const {groupPositions,groupRows,workers}=network;
  assert.equal(groupPositions.length,plan.prefillBatches+steps.length);
  assert.equal(groupRows.length,groupPositions.length);
  let i=0;
  for(let p=0;p<promptTokens;p+=plan.prefillRows,i++) {
    assert.equal(groupPositions[i],p);
    assert.equal(groupRows[i],Math.min(plan.prefillRows,promptTokens-p));
  }
  let p=promptTokens;
  for(const step of steps) {
    assert.equal(groupPositions[i],p);
    assert.equal(groupRows[i++],step.draft+1);
    assert.equal(step.replay,0);
    p+=step.committed;
  }
  assert.equal(p,promptTokens+tokens.length-1);
  validateGroups(owners);
  assert.equal(owners[0].promptTokens,plan.promptTokens);
  assert.equal(owners[0].context,plan.context);
  assert.equal(workers.length,owners.length);
  assert.equal(owners.length,1+plan.sites.linux.gpus.length);
  const coverage=workers.map(({blocks,device,calls},i)=>{
    assert.equal(calls,groupRows.length);
    assert.equal(device,owners[i].device);
    assert.deepEqual(blocks,owners[i].blocks);
    return {site:i===0?'windows':'linux',index:i,segments:owners[i].segments,blocks,device,calls};
  });
  const comparison=reference?{...parity(reference,row),firstPrefixDifference:
    firstPrefixDifference(reference,row,promptTokens)}:null;
  return {kind:'moenet-strict-gpu-v2',context:plan.context,strictGpu:true,modelSha256:pinned,
    headSha256:mtp.sha256,promptSha256:sha(fixture.inputs.check),promptTokens,
    prefillRows:plan.prefillRows,coverage,prefixes,tokens,logitHashes,text,stop,
    steps:steps.map(({proposals,accepted,committed,trimmed},i)=>({
      position:groupPositions[i+plan.prefillBatches],proposals,accepted,committed,trimmed})),
    localParity:comparison?comparison.equal&&comparison.firstPrefixDifference===null:null,comparison};
}

export async function runSite(values,channel) {
  const {config:path,check,describe,execute,reference,out}=values;
  if(!path||!values.tokens||[check,describe,execute].filter(Boolean).length!==1)
    throw Error('Supply --config FILE --tokens N and one of --describe, --check or --execute');
  const config=await json(path);
  if(execute&&Boolean(config.network?.server)!==Boolean(channel)) throw Error('Registered trials execute through the server run command');
  const tokens=Number(values.tokens);
  const windows=config.site==='windows';
  const pipeline=pipelineDepth(Number(values.pipeline??1));
  if((values.pipeline!==undefined||values['warm-up'])&&(!execute||!windows))
    throw Error('Only Windows execution accepts --pipeline or --warm-up');
  if(((!execute||!windows)&&(out||reference))||(execute&&windows&&!out))
    throw Error('Only Windows execution requires --out and accepts --reference');
  if(describe) {
    console.log(JSON.stringify(describeSite(config,tokens),null,2));
    return;
  }
  if(out&&await lstat(out).catch(e=>{if(e.code!=='ENOENT') throw e;})) throw Error('Choose a new report filename');
  const fixture=await stageFixture(tokens);
  const ref=reference?referenceFor(await json(reference),fixture):null;
  const {plan,site,gpu,manifest}=await preflight(config,tokens,check);
  console.error(JSON.stringify({site:config.site,gpu,promptTokens:tokens,context:site.context,preflight:'passed'}));
  if(check) return;

  let listener,route,hub,decoder;
  const interrupt=()=>{
    process.exitCode=130;
    void listener?.close();
    void route?.close();
  };
  for(const signal of ['SIGINT','SIGTERM']) process.once(signal,interrupt);
  try {
    if(!windows) {
      listener=await startGpuListener(manifest,site,config.dir,undefined,channel);
      if(!channel) console.error('Linux site listening. Start the Windows site.');
      if(process.exitCode===130) return;
      await listener.done;
      return;
    }
    const {owners}=site;
    route=await connectGpuSite(manifest,site,config.dir,undefined,channel,pipeline);
    if(process.exitCode===130) return;
    hub=await startCluster(owners,null,null,null,null,route);
    decoder=await openDecoder(join(config.dir,manifest.spine),2,hub,config.head,fixture.inputs,site.context,
      {demand:true,longCheck:true,prefixCheck:tokens,strictDevice:config.windowsDevice,pipeline,warmup:Boolean(values['warm-up'])});
    const row=await decoder.run('check',fixture.cap,mtp.width,profiles.loopback);
    const report={...evidence(row,fixture,plan,owners,ref),pipeline:decoder.pipeline,warmup:decoder.warmup};
    await decoder.close();
    decoder=null;
    await hub.close();
    hub=null;
    await route.close();
    await writeFile(out,JSON.stringify(report)+'\n',{flag:'wx'});
    console.log({pipeline:report.pipeline,warmup:report.warmup,promptTokens:tokens,generated:report.tokens.length,checkpoints:report.prefixes.length,
      localParity:report.localParity,comparison:report.comparison});
    if(report.localParity===false) process.exitCode=2;
  } finally {
    for(const signal of ['SIGINT','SIGTERM']) process.removeListener(signal,interrupt);
    await decoder?.close();
    await hub?.close();
    await route?.close();
    await listener?.close();
  }
}

if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url) {
  const {values}=parseArgs({options:{config:{type:'string'},tokens:{type:'string'},out:{type:'string'},
    reference:{type:'string'},describe:{type:'boolean'},check:{type:'boolean'},execute:{type:'boolean'},pipeline:{type:'string'},'warm-up':{type:'boolean'}}});
  await runSite(values);
}
