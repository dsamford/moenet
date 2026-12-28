// Two-site correctness trial. No shaping, warmups or published timing data.
import assert from 'node:assert/strict';
import {createHash,createPrivateKey,X509Certificate} from 'node:crypto';
import {execFile} from 'node:child_process';
import {promisify,parseArgs} from 'node:util';
import {readFile,writeFile,stat,lstat} from 'node:fs/promises';
import {join,resolve} from 'node:path';
import {homedir} from 'node:os';
import {pathToFileURL} from 'node:url';
import {gpuPlan,siteConfig} from './gpu-plan.mjs';
import {stageFixture,validatePrefixes,controlIdentity,validateControl,firstPrefixDifference} from './native-long.mjs';
import {chainFiles,parity} from './native-parity.mjs';
import {startChainWorker} from '../runtime/wan/chain-worker.mjs';
import {remoteCluster} from '../runtime/wan/remote-route.mjs';
import {openDecoder,mtp} from '../runtime/wan/decoder.mjs';
import {digest,validateLayout} from '../runtime/wan/layout.mjs';
import {pinned} from '../runtime/wan/suite.mjs';
import {profiles} from '../runtime/wan/network.mjs';

const json=async path=>JSON.parse(await readFile(path,'utf8'));
const sha=text=>createHash('sha256').update(text).digest('hex');

export function checkInventory(inventory,config,plan) {
  const win=config.site==='windows';
  const device=win?config.windowsDevice:config.linuxDevice;
  const pattern=win?/RTX 5090(?!\d)/:/R9700(?!\d)/;
  const gpu=inventory.devices?.find(d=>d.id===device);
  if(inventory.kind!=='moenet-vulkan-info-v1'||gpu?.type!=='GPU'||!pattern.test(gpu.name)||/Laptop/.test(gpu.name))
    throw Error('Expected the correct discrete GPU at '+device);
  const budget=plan.sites[config.site];
  const minimum=budget.estimatedWeightAndStateBytes+budget.oneScoreMatrixPerGraphBytes;
  if(!Number.isSafeInteger(gpu.freeBytes)||!Number.isSafeInteger(gpu.totalBytes)||
     gpu.totalBytes<gpu.freeBytes||gpu.freeBytes<minimum)
    throw Error('Insufficient reported free GPU memory for weights, state and one score buffer per attention graph');
  return {id:gpu.id,name:gpu.name,freeBytes:gpu.freeBytes,totalBytes:gpu.totalBytes,
    remainingAfterEstimate:gpu.freeBytes-minimum};
}

export function checkLayout(manifest) {
  assert.equal(validateLayout(manifest,Number.MAX_SAFE_INTEGER,pinned),28);
  assert.equal(manifest.version,4);
  assert.deepEqual([[manifest.spineBytes,manifest.spineSha256],
    ...manifest.banks.map(b=>[b.bytes,b.sha256])],chainFiles,'Unexpected V4 shard identities');
  if(manifest.banks.some(b=>b.codec!==undefined)||manifest.devices!==undefined)
    throw Error('Use a pristine direct V4 split manifest');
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
  const plan=gpuPlan(tokens),site=siteConfig(config,tokens);
  const windows=config.site==='windows';
  if(process.platform!==(windows?'win32':'linux')||process.arch!=='x64')
    throw Error('Run each config on the matching x64 site');
  const bin=windows?resolve('.cache/wan-engine'):join(homedir(),'.cache','moenet-phase0-vulkan','build','bin');
  const ext=windows?'.exe':'';
  const info=await promisify(execFile)(join(bin,'moenet-vulkan-info'+ext),[],{windowsHide:true,timeout:60000});
  const gpu=checkInventory(JSON.parse(info.stdout),config,plan);
  const manifest=await json(join(config.dir,'manifest.json'));
  checkLayout(manifest);
  await stat(join(bin,'moenet-segment'+ext));
  for(const worker of site.workers) {
    await checkCert(worker,'w'+worker.index);
    // Live worker startup already verifies its shard before listening.
    if(checkingOnly) {
      const bank=manifest.banks[worker.index];
      await checkFile(join(config.dir,bank.file),bank.bytes,bank.sha256);
    }
  }
  if(windows) {
    await stat(join(bin,'moenet-decode.exe'));
    await checkCert(site.peers[0],'coordinator');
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
  assert.equal(workers.length,4);
  const coverage=workers.map(({blocks,device,calls},i)=>{
    assert.equal(calls,groupRows.length);
    assert.equal(device,owners[i].device);
    assert.deepEqual(blocks,owners[i].blocks);
    return {site:i<2?'windows':'linux',index:i,blocks,device,calls};
  });
  const comparison=reference?{...parity(reference,row),firstPrefixDifference:
    firstPrefixDifference(reference,row,promptTokens)}:null;
  return {kind:'moenet-strict-gpu-v1',context:plan.context,strictGpu:true,modelSha256:pinned,
    headSha256:mtp.sha256,promptSha256:sha(fixture.inputs.check),promptTokens,
    prefillRows:plan.prefillRows,coverage,prefixes,tokens,logitHashes,text,stop,
    steps:steps.map(({proposals,accepted,committed,trimmed},i)=>({
      position:groupPositions[i+plan.prefillBatches],proposals,accepted,committed,trimmed})),
    localParity:comparison?comparison.equal&&comparison.firstPrefixDifference===null:null,comparison};
}

async function run(values) {
  const {config:path,check,reference,out}=values;
  if(!path||!values.tokens) throw Error('Supply --config FILE --tokens N and --check or --execute');
  const config=await json(path);
  const tokens=Number(values.tokens);
  const windows=config.site==='windows';
  if(Boolean(check)===Boolean(values.execute)||((check||!windows)&&(out||reference))||
     (!check&&windows&&!out)) throw Error('Choose --check or --execute. Only Windows execution requires --out and accepts --reference');
  if(out&&await lstat(out).catch(e=>{if(e.code!=='ENOENT') throw e;})) throw Error('Choose a new report filename');
  const fixture=await stageFixture(tokens);
  const ref=reference?referenceFor(await json(reference),fixture):null;
  const {plan,site,gpu,manifest}=await preflight(config,tokens,check);
  console.error(JSON.stringify({site:config.site,gpu,promptTokens:tokens,context:site.context,preflight:'passed'}));
  if(check) return;

  const workers=[];
  let hub,decoder;
  const stop=async()=>{await Promise.allSettled(workers.map(w=>w.close()));};
  const interrupt=()=>{process.exitCode=130;void stop();};
  for(const signal of ['SIGINT','SIGTERM']) process.once(signal,interrupt);
  try {
    for(const worker of site.workers) workers.push(await startChainWorker(worker));
    const done=Promise.all(workers.map(w=>w.done));
    done.catch(()=>void stop());
    if(!windows) {
      console.error('Linux workers listening. Start the Windows site.');
      await done;
      return;
    }
    const owners=manifest.banks.map((b,i)=>({device:site.devices[i],blocks:b.blocks,strictGpu:true,
      segment:true,chain:true,compact:true,context:site.context}));
    // Protocol requires a finite rate hint. Raw mode never uses it to
    // compress or pace a frame. Only the live private path is exercised.
    hub=await remoteCluster(manifest,owners,site.peers,{rttMs:0,upMbps:1000,downMbps:1000});
    decoder=await openDecoder(join(config.dir,manifest.spine),2,hub,config.head,fixture.inputs,site.context,
      {demand:true,longCheck:true,prefixCheck:tokens,strictDevice:config.windowsDevice});
    const row=await decoder.run('check',fixture.cap,mtp.width,profiles.loopback);
    const report=evidence(row,fixture,plan,owners,ref);
    await decoder.close();
    decoder=null;
    await hub.close();
    hub=null;
    await done;
    await writeFile(out,JSON.stringify(report)+'\n',{flag:'wx'});
    console.log({promptTokens:tokens,generated:report.tokens.length,checkpoints:report.prefixes.length,
      localParity:report.localParity,comparison:report.comparison});
    if(report.localParity===false) process.exitCode=2;
  } finally {
    for(const signal of ['SIGINT','SIGTERM']) process.removeListener(signal,interrupt);
    await decoder?.close();
    await hub?.close();
    await stop();
    for(const result of await Promise.allSettled(workers.map(w=>w.done))) {
      if(result.status==='rejected') console.error(result.reason.message);
    }
  }
}

if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url) {
  const {values}=parseArgs({options:{config:{type:'string'},tokens:{type:'string'},out:{type:'string'},
    reference:{type:'string'},check:{type:'boolean'},execute:{type:'boolean'}}});
  await run(values);
}
