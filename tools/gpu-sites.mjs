// Two-site correctness trial. No shaping or published timing data.
import assert from 'node:assert/strict';
import {createHash,createPrivateKey,X509Certificate} from 'node:crypto';
import {parseArgs,isDeepStrictEqual} from 'node:util';
import {readFile,writeFile,stat,lstat} from 'node:fs/promises';
import {dirname,join} from 'node:path';
import {gpuMemory,listGpus} from '../runtime/wan/gpu-list.mjs';
import {gpuBin} from '../runtime/wan/gpu-bin.mjs';
import {admitCard,runtimeReserve} from '../runtime/wan/gpu-cards.mjs';
import {coordinatorFor,coordinatorRows,decoderDirectory,decoderProgram,extraProjectionBytes} from '../runtime/wan/cuda-coordinator.mjs';
import {checkLayout} from '../runtime/wan/gpu-transfer.mjs';
export {checkLayout};
import {pathToFileURL} from 'node:url';
import {gpuPlan,gpuRows,gpuDraftSelection,localNatives,localVramLimits,nanoDecoderReserve,nanoSegmentLimit,remoteCards,siteConfig,siteLayers} from './gpu-plan.mjs';
import {isLayerIndex,layerIndex,partFiles} from '../runtime/wan/layer-files.mjs';
import {decoderChoice,checkReplay} from '../runtime/wan/gpu-experiment.mjs';
import {phaseFormats} from '../runtime/wan/link-format.mjs';
import {summarizeWanCosts} from '../runtime/wan/wan-marginal.mjs';
import {gpuRates} from './gpu-benchmark.mjs';
import {qualityFixture,scoreQualityCase} from './quality-cases.mjs';
import {scoreHandover} from './gpu-quality.mjs';
import {stageCap,stageContext,stageFixture,validatePrefixes,controlIdentity,validateControl,firstPrefixDifference} from './native-long.mjs';
import {parity} from './native-parity.mjs';
import {coordinatorDevices,isNative,peerWorkers,resolveWorkers,siteChoice,workerSummary} from '../runtime/wan/gpu-native.mjs';
import {testCards,testVulkan,vulkanBinding} from '../runtime/wan/gpu-selftest.mjs';
import {boxOwners,lastBox,layerSession,validateGroups} from '../runtime/wan/chain-protocol.mjs';
import {startGpuListener,connectGpuSite,shareFailure} from '../runtime/wan/gpu-site.mjs';
import {startCluster} from '../runtime/wan/transport.mjs';
import {openDecoder,mtp} from '../runtime/wan/decoder.mjs';
import {digest} from '../runtime/wan/layout.mjs';
import {gpuModel,headByModel} from '../runtime/wan/gpu-model.mjs';
import {profiles} from '../runtime/wan/network.mjs';
import {gpuPipeline} from '../runtime/wan/lanes.mjs';
import {defaultRows,gpuWarmReserve} from '../runtime/wan/context.mjs';
import {RunReporter} from './gpu-report.mjs';
import {RunSampler,sampledCards} from '../runtime/wan/run-sampler.mjs';
import {reportRounds} from '../runtime/wan/run-report.mjs';
import {gpuTimingEnabled} from '../runtime/wan/gpu-env.mjs';
import {bindNanoSplits,nanoMargin,nanoReportSplits,publicNanoPlacement} from '../runtime/wan/nano-split.mjs';
import {pciAddress} from '../runtime/wan/gpu-memory.mjs';
import {routed} from '../runtime/wan/network.mjs';

const json=async path=>JSON.parse(await readFile(path,'utf8'));

// Capability checks and launch must select the same executable, including
// a Vulkan tape played from a CUDA server with the replay lab enabled.
export async function nanoDecoderTarget(cuda,replay,lab=process.env.MOENET_REPLAY_LAB) {
  const backend=cuda&&lab==='1'&&replay?(await json(replay)).labBackend:undefined;
  if(backend==='vulkan'&&cuda?.prefillRows>16) throw Error('A Vulkan replay cannot use wide CUDA prefill');
  return {cuda:!!cuda&&backend!=='vulkan',replayLab:backend!==undefined};
}
const sha=text=>createHash('sha256').update(text).digest('hex');

function inspectDevices(inventory,config,plan,workers) {
  const win=config.site==='windows';
  const devices=win?coordinatorDevices(config):config.linuxDevices;
  const choice=siteChoice(config);
  const budgets=plan?.sites[config.site].gpus;
  const limits=localVramLimits(config);
  if(inventory.kind!=='moenet-vulkan-info-v1'||!Array.isArray(inventory.devices)||
     (budgets&&devices.length!==budgets.length)||new Set(devices).size!==devices.length)
    throw Error('GPU inventory or device count does not match the site plan');
  const physical=new Set();
  return devices.map((device,i)=>{
    const matches=inventory.devices.filter(d=>d.id===device);
    const gpu=matches[0];
    if(matches.length!==1) throw Error('Expected the correct discrete GPU at '+device);
    const {card}=admitCard(gpu,device);
    if(devices.length>1) {
      const id=gpu.deviceId?.trim().toLowerCase();
      if(!id||physical.has(id)) throw Error('Two Linux GPUs require distinct physical device IDs');
      physical.add(id);
    }
    if(!Number.isSafeInteger(gpu.freeBytes)||!Number.isSafeInteger(gpu.totalBytes)||
       gpu.totalBytes<=0||gpu.totalBytes<gpu.freeBytes||gpu.freeBytes<0)
      throw Error('Invalid reported GPU memory on '+device);
    // With unified memory the total is Metal's own limit, which can be free entirely.
    const memoryWarning=gpu.freeBytes===gpu.totalBytes&&!gpu.memorySource?.startsWith('metal')?
      'Reported free VRAM equals total VRAM. The driver may be reporting capacity instead of available memory.':null;
    const vramLimitBytes=limits[device]??null;
    const budgetBytes=Math.min(gpu.freeBytes,vramLimitBytes??gpu.freeBytes);
    // Fixed rosters must still match on a resident review. Check on the host
    // that owns the GPU so the budget probe never needs to send a PCI address.
    const worker=workers?.find(w=>w.id===device);
    if(worker?.expectedVulkan&&!isDeepStrictEqual(worker.expectedVulkan,vulkanBinding(gpu)))
      throw Error('Vulkan GPU binding changed on '+device);
    if(worker?.pci&&(worker.pci!==pciAddress(gpu.deviceId)||worker.pciId!==gpu.pciId||worker.driverVersion!==gpu.driverVersion))
      throw Error('Native GPU binding changed on '+device);
    if(!budgets) return {id:device,card,freeBytes:gpu.freeBytes,totalBytes:gpu.totalBytes,...(vramLimitBytes!==null&&{vramLimitBytes})};
    // Now the chip is known, so its own reserve replaces the general one.
    const {index,runtimeBytes}=budgets[i],estimatedVramBytes=budgets[i].estimatedVramBytes+(runtimeBytes===undefined||!worker?0:runtimeReserve(worker)+(budgets[i].draftScratchBytes??0)-runtimeBytes);
    if(!Number.isSafeInteger(estimatedVramBytes)||estimatedVramBytes<1)
      throw Error('Invalid VRAM estimate on '+device);
    const slackBytes=budgetBytes-estimatedVramBytes-(budgets[i].expertIpcBytes?nanoMargin:0);
    if(slackBytes<0) throw Error(`Insufficient GPU memory on ${device} for weights, state and score buffers. `+
      `Need ${estimatedVramBytes} bytes, budget ${budgetBytes} bytes, short by ${-slackBytes} byte${slackBytes===-1?'':'s'} `+
      `(free ${gpu.freeBytes}, vramLimitBytes ${vramLimitBytes??'unset'}).`+(memoryWarning?' '+memoryWarning:''));
    return {worker:index,id:device,card,name:gpu.name,deviceId:gpu.deviceId,
      ...(gpu.memorySource&&{memorySource:gpu.memorySource,vulkanFreeBytes:gpu.vulkanFreeBytes,driverFreeBytes:gpu.driverFreeBytes}),
      freeBytes:gpu.freeBytes,totalBytes:gpu.totalBytes,vramLimitBytes,budgetBytes,estimatedVramBytes,slackBytes,
      remainingAfterEstimate:slackBytes,...(memoryWarning&&{memoryWarning})};
  });
}

// Preserve physical identity through discovery, placement, preflight and
// the final pre-launch probe, even if identical adapters swap ordinals.
export function bindPoolCards(site,gpu,ids,expected) {
  if(!Array.isArray(expected)||expected.length!==ids.length||gpu.length!==ids.length||
     ids.some((id,i)=>!expected[i]||gpu[i].id!==id||pciAddress(gpu[i].deviceId)!==expected[i]||
       pciAddress(site.natives?.[id]?.pci)!==expected[i]))
    throw Error('GPU PCI assignment changed after placement');
}

export function checkInventory(inventory,config,plan,workers) {
  if(!plan) throw Error('Expected a GPU site plan');
  return inspectDevices(inventory,config,plan,workers);
}

// Validate routing without loading weights, reading credentials, resolving
// DNS, probing hardware or opening listeners.
export function describeSite(config,tokens,outputCap=stageCap,limits={}) {
  const {owners,context}=siteConfig(config,tokens,outputCap,limits);
  validateGroups(owners,config.profile);
  const plan=gpuPlan(tokens,remoteCards(config),config.profile,config.layerCounts,outputCap,limits.rows,limits.draftMode,limits.returnHead,localNatives(config),limits.policy,siteLayers(config));
  const choice=siteChoice(config);
  const windowsIndexes=new Set(boxOwners(owners,0).map(o=>o.index));
  const roles=owners.map(({index,device,segments,blocks})=>{
    const site=windowsIndexes.has(index)?'windows':'linux';
    const budget=plan.sites[site].gpus.find(g=>g.index===index);
    const limit=site===config.site?config.vramLimitBytes?.[device]:undefined;
    const local=site===config.site?choice.find(w=>w.id===device):undefined;
    return {worker:'w'+index,site,device,segments,blocks,...(local&&isNative(local)&&{backend:local.backend,experts:local.experts}),
      estimatedWeightAndStateBytes:budget.estimatedWeightAndStateBytes,
      oneScoreMatrixPerGraphBytes:budget.oneScoreMatrixPerGraphBytes,
      estimatedVramBytes:budget.estimatedVramBytes,
      // Only live preflight can determine free memory and effective slack.
      ...(limit!==undefined?{vramLimitBytes:limit,remainingUnderLimitBytes:limit-budget.estimatedVramBytes}:{})};
  });
  return {site:config.site,profile:plan.profile,promptTokens:tokens,context,
    prefillRows:plan.prefillRows,prefillBatches:plan.prefillBatches,pipeline:gpuPipeline(limits.depth,limits.depth,plan.prefillRows),
    draftMode:plan.draftPolicy?.startsWith('fixed-')?'fixed':plan.draftMode,maxDraft:plan.proposalLimit,
    draftPolicy:plan.draftPolicy??(plan.draftMode==='adaptive'?'wan-v1':plan.draftMode),rollbackWindow:plan.maxDraft,roles,network:config.network};
}

async function checkFile(path,bytes,hash) {
  const info=await stat(path);
  if(!info.isFile()||info.size!==bytes||await digest(path)!==hash) throw Error('Wrong model artifact '+path);
  return true;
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

const readGpus=async()=>gpuMemory(await listGpus());

async function probeInventory(config,plan,workers) {
  return inspectDevices(await readGpus(),config,plan,workers);
}

// Resolve the chosen worker of every local GPU before any weights load. A
// missing library, card or kernel path is an error, never another worker.
export function localWorkers(config) {
  return resolveWorkers(config,async()=>(await readGpus()).devices);
}

// Marks that show whether two connected sites use the same card, without saying
// which one. Containers of one host share its boot number. Other systems have no
// such number here and get no marks.
export async function cardMarks(config,salt) {
  const boot=await readFile('/proc/sys/kernel/random/boot_id','utf8').catch(()=>null);
  if(!boot) return undefined;
  // Flash and elastic pools already have a PCI-bound roster. The Vulkan
  // ordinals in their older Nano enrollment can describe different cards.
  let buses;
  if(config.boundCards) buses=config.boundCards.map(d=>pciAddress(d.pci));
  else {
    const {devices}=await listGpus(),own=config.site==='windows'?coordinatorDevices(config):config.linuxDevices;
    buses=own.map(id=>pciAddress(devices.find(d=>d.id===id)?.deviceId??''));
  }
  return buses.every(Boolean)?buses.map(bus=>sha([salt,boot.trim(),bus].join('|')).slice(0,32)):undefined;
}

// Keep the physical bindings local. The public worker summary cannot distinguish
// two cards of the same model or an OS driver change. Re-resolve the native
// ordinals after the peer handshake and shard checks, without running a test.
export function nativeLaunchGuard(registered,file,resolve=localWorkers,check=testCards) {
  const snapshot=list=>list.filter(isNative).map(({tested,...w})=>w);
  const expected=registered&&snapshot(registered);
  return async(config,natives)=>{
    const planned=snapshot(Object.values(natives??{}));
    if(expected&&!isDeepStrictEqual(expected,planned)) throw Error('Native GPU binding changed since this site connected');
    if(!planned.length) return;
    const current=snapshot(await resolve(config));
    if(!isDeepStrictEqual(planned,current)) throw Error('Native GPU binding changed since preflight');
    await check(current,file,{mayTest:false});
  };
}

// Probe before deciding the partition. A valid split may exist even if the
// legacy 7/7/14 assignment exceeds one card's current budget.
export async function placementDevices(config,workers,read=readGpus) {
  return inspectDevices(await read(),config,undefined,workers);
}

// The workers of this request must be those that the site announced. Native cards
// were tested before that, Vulkan cards only in this preflight.
export function sameWorkers(announced,checked) {
  const plain=list=>list.map(({tested,...w})=>w);
  if(!isDeepStrictEqual(plain(announced),plain(checked))) throw Error('Native GPU workers changed since this site connected');
  return announced.map((w,i)=>({...checked[i],...w}));
}

export async function preflight(config,tokens,checkingOnly,cache,outputCap=stageCap,limits={}) {
  const site=siteConfig(config,tokens,outputCap,limits),plan=gpuPlan(tokens,remoteCards(config),config.profile,config.layerCounts,outputCap,limits.rows,limits.draftMode,limits.returnHead,localNatives(config),limits.policy,siteLayers(config));
  validateGroups(site.owners,config.profile);
  const windows=config.site==='windows';
  // 'windows' is the coordinator's role and 'linux' the worker's. Both run on either system.
  if(process.platform==='darwin'&&windows) throw Error('A Mac can only be a worker, not the coordinator');
  if(!['linux x64','win32 x64','darwin arm64'].includes(process.platform+' '+process.arch))
    throw Error('Moenet needs Windows x64, Linux x64 or a Mac with Apple Silicon and an arm64 Node');
  const bin=gpuBin();
  const ext=process.platform==='win32'?'.exe':'';
  const manifest=config.layerFiles?layerIndex(plan.profile):await json(join(config.dir,'manifest.json'));
  if(!config.layerFiles) checkLayout(manifest,undefined,plan.profile);
  // A registered site tested its cards before it connected.
  const local=await localWorkers(config),workers=config.network.server?local:await testCards(local,join(config.tls,'self-test.local.json'),{log:console.error});
  if(workers.some(w=>!isNative(w))) await stat(join(bin,'moenet-segment'+ext));
  site.natives=Object.fromEntries(workers.filter(isNative).map(w=>[w.id,w]));
  if(limits.nanoSplit!==undefined)
    site.nanoSplits=bindNanoSplits(plan,site,config.site,limits.nanoSplit);
  await checkCert(site.endpoint,windows?'coordinator':'linux');
  if(cache) site.verifyShard=(_part,path,bank)=>cache.verify(path,bank.bytes,bank.sha256);
  // The live supervisor verifies all local shards before opening the session.
  if(checkingOnly) for(const part of new Set(site.workers.flatMap(w=>w.segments))) {
    const bank=partFiles(manifest)[part];
    await checkFile(join(config.dir,bank.file),bank.bytes,bank.sha256);
  }
  if(windows) {
    await stat(join(bin,decoderProgram()));
    const verify=cache?.verify??checkFile;
    await verify(join(config.dir,manifest.spine),manifest.spineBytes,manifest.spineSha256);
    const {head}=gpuModel(plan.profile);
    await verify(config.head,head.bytes,head.sha256);
  }
  const inventory=await readGpus(),gpu=inspectDevices(inventory,config,plan,workers);
  site.cards=Object.fromEntries(gpu.map(g=>[g.id,{...g,pciId:inventory.devices.find(d=>d.id===g.id)?.pciId}]));
  // Only the private, locally resolved worker objects carry the physical CUDA index.
  const cuda=config.site==='windows'?coordinatorFor(config.windowsDevice,workers,gpu):undefined;
  if(cuda) {
    coordinatorRows(cuda,plan.prefillRows,limits.depth);
    decoderDirectory(cuda);
  }
  // The first coordinator card also runs the Vulkan decoder, whatever its worker is.
  const llama=workers.filter(w=>!isNative(w)||(windows&&!cuda&&w.id===config.windowsDevice)).map(w=>w.id);
  const cards=inventory.devices.filter(g=>llama.includes(g.id));
  site.vulkan=Object.fromEntries(cards.map(card=>[card.id,vulkanBinding(card)]));
  // If the worker itself runs native kernels, this block qualifies only
  // the Vulkan coordinator. Match its driver policy without changing workers.
  const coordinator=windows&&!cuda&&site.natives[config.windowsDevice]?config.windowsDevice:undefined;
  const tested=await testVulkan(cards,{dir:config.dir,profile:plan.profile,coordinator,
    part:site.workers[0].segments[0],layered:isLayerIndex(manifest),verify:cache?.verify??checkFile,
    file:join(config.network.server?dirname(config.tls):config.tls,'self-test.local.json')},{log:console.error});
  for(const w of workers) if(!isNative(w)) w.tested=tested[w.id];
  return {plan,site,gpu,manifest,workers:workers.map(workerSummary),cuda};
}

// Only the wider decoder must provide compute allocation evidence. A native
// MTP projection can be absent from llama_model_size when TENSOR_SKIP moves
// it into CUDA. Charge the pinned file once, including BF16 embeddings.
export function nanoDecoderAllocation(decoder,plan,returnHead,launch,worker,segment) {
  const g=plan.sites.windows.gpus[0],model=gpuModel(plan.profile);
  const entries=[decoder.weightBytes,decoder.headBytes,decoder.cacheBytes,decoder.headCacheBytes,decoder.computeBytes];
  if(!entries.every(n=>Number.isSafeInteger(n)&&n>0)||!g.wideScratchBytes||!Number.isSafeInteger(launch?.budgetBytes))
    throw Error('Missing wide CUDA decoder memory evidence');
  if(decoder.nativeDraft) entries[1]=Math.max(entries[1],model.head.bytes);
  const allocated=entries.reduce((s,n)=>s+n,0);
  // Keep the original CUDA graph reserve and additional native projection
  // storage outside llama.cpp's compute buffers. Never spend potential
  // worker slack when its physical allocation isn't available.
  const projection=decoder.nativeDraft?extraProjectionBytes(3072,decoder.coordinatorRows):0;
  const measured=[segment?.weightBytes,segment?.stateBytes,segment?.scratchBytes];
  const limit=measured.every(n=>Number.isSafeInteger(n)&&n>=0)&&measured[0]>0?
    launch.budgetBytes-runtimeReserve(worker)-(g.draftScratchBytes-g.wideScratchBytes)-
      measured.reduce((s,n)=>s+n,0)-(g.expertIpcBytes?nanoMargin:0):
    nanoDecoderReserve(plan,g,returnHead)+g.wideScratchBytes;
  if(!Number.isSafeInteger(allocated+projection)||!Number.isSafeInteger(limit)||allocated+projection>limit)
    throw Error('Reported Nano CUDA decoder allocations exceed available memory');
  return allocated+projection;
}

export function referenceFor(report,fixture,profile) {
  if(![1,2].includes(report.threads)||report.context!==fixture.context||report.stage!==fixture.promptTokens||
     report.inputs?.check!==fixture.inputs.check||report.device!=='CPU')
    throw Error('Expected a saved local CPU reference for the same fixture');
  const identity=controlIdentity(report.threads,fixture.context,report.identity.engine,fixture,gpuModel(profile).sha256);
  return validateControl(report,identity);
}

// What the decoder's cost table assumes. A longer chain counts as its widest link.
function decodeFormat(formats) {
  const used=[formats].flat().map(f=>phaseFormats(f).decode);
  return ['float32','bf16'].find(f=>used.includes(f))??used[0];
}

// The decoder independently validates every speculative prefix and rollback.
// Require every scheduled position, including the full final prefill tile,
// before recording a completed run. Do not infer parity from a successful run.
// A longer chain has a link format per machine. A single name stands for all of
// them if they are equal.
export function evidence(row,fixture,plan,owners,reference,policy=plan.draftPolicy,formats='float32') {
  const linkFormats=Array.isArray(formats)?formats:undefined;
  const linkFormat=linkFormats?linkFormats.find(f=>f!=='float32')??'float32':formats;
  // An own prompt has no checkpoints and nothing to compare with. It can be
  // shorter than the size that the session reserved.
  const own=fixture.prompt;
  if(own) assert.ok(row.prefixes===undefined&&!reference&&policy!=='prefix-replay'&&fixture.promptTokens<=plan.promptTokens);
  else validatePrefixes(row,plan.promptTokens);
  const prefillBatches=own?Math.ceil(fixture.promptTokens/plan.prefillRows):plan.prefillBatches;
  const {tokens,logitHashes,text,stop,promptTokens,k,network,steps,prefixes}=row;
  const {prefill:prefillFormat,decode:decodeFormat}=phaseFormats(linkFormat);
  const names={linkFormat,...(linkFormats?{linkFormats}:prefillFormat!==decodeFormat&&{prefillFormat,decodeFormat})};
  assert.equal(promptTokens,fixture.promptTokens);
  assert.equal(fixture.cap,plan.outputCap);
  if(policy==='prefix-replay') {
    assert.equal(tokens.length,plan.outputCap);
    assert.ok(row.diagnostic);
  } else if(stop==='eog'&&(own||plan.outputCap>stageCap||fixture.qualityCase)) {
    assert.ok(tokens.length>0&&tokens.length<=plan.outputCap&&row.eog.includes(tokens.at(-1)));
  } else {
    assert.equal(tokens.length,plan.outputCap);
    assert.equal(stop,'cap');
  }
  const adaptive=plan.draftMode!=='fixed',ahead=row.sendAhead!==undefined;
  assert.equal(k,decoderChoice(plan.draftMode,policy));
  assert.equal(owners[0].maxDraft??mtp.width,plan.maxDraft,'GPU owners and plan disagree on rollback');
  assert.equal(logitHashes.length,tokens.length);
  const {groupPositions,groupRows,workers}=network;
  assert.equal(groupPositions.length,prefillBatches+steps.length+(ahead?row.sendAhead.discarded:0));
  assert.equal(groupRows.length,groupPositions.length);
  let i=0;
  for(let p=0;p<promptTokens;p+=plan.prefillRows,i++) {
    assert.equal(groupPositions[i],p);
    assert.equal(groupRows[i],Math.min(plan.prefillRows,promptTokens-p));
  }
  let p=promptTokens;
  for(const step of steps) {
    if(ahead) i=step.batch-1; // the ledger has checked the batches in between
    assert.equal(groupPositions[i],p);
    assert.equal(groupRows[i++],ahead?step.rows:step.draft+1);
    assert.equal(step.replay,0);
    p+=step.committed;
  }
  assert.equal(p,promptTokens+tokens.length-1);
  validateGroups(owners,plan.profile);
  assert.equal(owners[0].promptTokens,plan.promptTokens);
  assert.equal(owners[0].context,plan.context);
  assert.equal(owners[0].rows??defaultRows,plan.prefillRows,'GPU owners and plan disagree on batch size');
  assert.equal(workers.length,owners.length);
  const {windows:{gpus:local},linux:{gpus:remote}}=plan.sites;
  assert.equal(owners.length,local.length+remote.length);
  assert.equal(boxOwners(owners,0).length,local.length);
  assert.equal(layerSession(owners),plan.layout==='layer-files');
  const coverage=workers.map(({blocks,device,calls},i)=>{
    assert.equal(calls,groupRows.length);
    const gpu=[...local,...remote].find(g=>g.index===i);
    assert.deepEqual(owners[i].segments,gpu.segments);
    assert.equal(device,owners[i].device);
    assert.deepEqual(blocks,owners[i].blocks);
    return {site:i<local.length?'windows':'linux',index:i,segments:owners[i].segments,blocks,device,calls,...(owners[i].box>0&&lastBox(owners)>1&&{box:owners[i].box})};
  });
  if(policy==='prefix-replay') return {
    kind:'moenet-prefix-replay-v1',strictGpu:true,context:plan.context,modelSha256:plan.modelSha256,
    ...(row.cudaDraftStats&&{cudaDraftStats:row.cudaDraftStats}),
    returnMode:owners[0].returnHead?'head':'full',...names,
    headSha256:headByModel(plan.modelSha256).sha256,promptSha256:sha(fixture.inputs.check),promptTokens,coverage,prefixes,
    prefillRows:plan.prefillRows,logitHashes,predictions:tokens,diagnostic:row.diagnostic
  };
  const kindOfPrompt=own?{kind:'moenet-own-prompt-v1',promptSha256:own.sha256,promptSource:own.source,...(own.reasoning&&{reasoning:own.reasoning}),sessionTokens:plan.promptTokens}:
    {kind:'moenet-strict-gpu-v2',promptSha256:sha(fixture.inputs.check)};
  // References use the arithmetic of 8-row batches. Another batch size rounds
  // differently, so compare its tokens only and claim no parity either way.
  // So does a link format that rounds.
  const comparable=!adaptive&&plan.prefillRows===defaultRows&&linkFormat==='float32';
  let comparison=null;
  if(reference) {
    const result=parity(reference,row);
    if(comparable) comparison={...result,firstPrefixDifference:firstPrefixDifference(reference,row,promptTokens)};
    else {
      const firstPrefixTokenDifference=reference.prefixes.find(([,token],i)=>token!==prefixes[i][1])?.[0]??null;
      comparison={equal:null,hashesComparable:false,...(linkFormat!=='float32'&&{reason:'different link format, hashes not comparable'}),firstTokenDifference:result.firstTokenDifference,
        firstPrefixTokenDifference,tokensMatch:result.firstTokenDifference===null&&firstPrefixTokenDifference===null};
    }
  }
  return {...kindOfPrompt,context:plan.context,strictGpu:true,modelSha256:plan.modelSha256,
    ...(row.cudaDraftStats&&{cudaDraftStats:row.cudaDraftStats}),
    headSha256:headByModel(plan.modelSha256).sha256,promptTokens,
    ...(row.extendPolicyVersion&&{extendPolicyVersion:row.extendPolicyVersion}),
    ...(row.instructionTemplateVersion&&{instructionTemplateVersion:row.instructionTemplateVersion}),
    ...(fixture.qualityCase&&{workload:'quality-suite',qualityCase:fixture.qualityCase}),
    ...(fixture.extended&&!fixture.qualityCase&&{workload:'extended-handover'}),prefillRows:plan.prefillRows,coverage,...(!own&&{prefixes,tokens,text}),logitHashes,stop,
    outputTokens:plan.outputCap,generatedTokens:tokens.length,draftMode:typeof k==='number'?'fixed':plan.draftMode,maxDraft:typeof k==='number'?k:plan.maxDraft,
    ...(policy&&{rollbackWindow:plan.maxDraft}),
    ...(adaptive&&{draftPolicy:policy??(ahead?k:'wan-v1')}),
    returnMode:owners[0].returnHead?'head':'full',...names,
    ...(ahead&&{sendAhead:{...row.sendAhead,discardedRows:network.discardedRows}}),
    ...(policy&&!ahead&&!linkFormats&&{costByDepth:summarizeWanCosts(steps,[],owners[0].returnHead,decodeFormat)}),
    decodeSweeps:steps.length,
    draftHistogram:Array.from({length:(typeof k==='number'?k:plan.maxDraft)+1},(_,d)=>steps.filter(s=>s.draft===d).length),
    steps:steps.map(({proposals,accepted,committed,trimmed,ms,targetMs,draftMs,commitMs,gaps,elapsedUs,draftUs,source,lookupUs,extendProposed,extendAccepted,batch,ahead:sent,discarded,rows,mtpDrafted},i)=>({
      position:groupPositions[ahead?batch-1:i+prefillBatches],...(ahead&&{batch,ahead:sent,discarded,rows,mtpDrafted}),...(own?{drafted:proposals.length}:{proposals}),accepted,committed,trimmed,
      ...(adaptive&&!ahead&&{gaps,elapsedUs,draftUs}),...(policy==='history'&&{source,lookupUs}),
      ...(policy==='extend'&&{extendProposed,extendAccepted}),
      ms,targetMs,draftMs,commitMs})),
    localParity:comparison&&comparable?comparison.equal&&comparison.firstPrefixDifference===null:null,comparison};
}

// Which worker computed which stage, in route order. A direct Linux site or
// an older one does not say what it runs.
export function sessionWorkers(windows,linux) {
  return [...windows.map(({id,...w},i)=>({index:i,site:'windows',device:id,...w})),
    ...linux.map(({id,...w},i)=>({index:windows.length+i,site:'linux',device:id,...w}))];
}

// The answer to an own prompt goes only where the operator asked for it.
async function saveAnswer(file,{tokens,text,stop,answer}) {
  await writeFile(file,/\.json$/i.test(file)?JSON.stringify({tokens,text,stop})+'\n':answer,{flag:'wx',mode:0o600});
}
const ownFixture=(prompt,tokens,cap)=>({prompt,promptTokens:prompt.ids.length,context:stageContext(tokens,cap),cap});
// The built-in text, one case of the quality suite or the operator's own prompt.
const fixtureFor=(values,tokens,cap)=>values.prompt?ownFixture(values.prompt,tokens,cap):
  values.qualityCase===undefined?stageFixture(tokens,cap,values.extendedHandover):qualityFixture(values.qualityCase,tokens,cap);

export function warmupEnabled(values) {
  if(values['warm-up']&&values['no-warm-up']) throw Error('Choose one warm-up setting');
  return !values['no-warm-up'];
}

// Name this site's cards, layers and kernels in its run report.
export function describeCards(recorder,{gpu,workers,owners}) {
  for(const [i,card] of gpu.entries()) {
    const {backend,path,experts,arch,driver,sha256,tested}=workers[i]??{},{blocks}=owners.find(o=>o.index===card.worker);
    const firstLayer=routed.indexOf(blocks[0])+1;
    recorder.gpu(card.worker,{device:card.id,name:card.name,backend,path,experts,arch,driver,librarySha256:sha256?.library,workerSha256:sha256?.worker,tested,
      firstLayer,lastLayer:firstLayer+blocks.length-1,layers:blocks.length,totalBytes:card.totalBytes});
  }
  recorder.attach(new RunSampler({cards:sampledCards(gpu.map(({worker:index,deviceId,name})=>({index,deviceId,name})))}));
}

// Tests replace the parts that need a GPU.
const parts={check:preflight,inventory:probeInventory,worker:undefined,decoder:openDecoder};
export async function runSite(values,channel,replaced) {
  const use={...parts,...replaced};
  if(!values.execute||!channel?.report) return siteRun(values,channel,undefined,use);
  const coordinator=!channel.report.join;
  const {chain}=channel;
  const recorder=channel.recorder=new RunReporter({...(chain&&{sites:chain.boxes.length+1}),dir:channel.report.dir,version:channel.report.version,peer:channel.report.peer,
    joinedBatches:channel.report.joinedBatches===true,onPhaseSample:coordinator?channel.report.onPhaseSample:undefined,
    slots:channel.report.slots,site:coordinator?0:chain?.box??1,role:coordinator?'coordinator':'worker'});
  recorder.timing=gpuTimingEnabled();
  recorder.begin('setup');
  try {return await siteRun(values,channel,recorder,use);}
  catch(error) {
    // Only a failure before the route exists is still open here.
    if(recorder.open) await shareFailure(recorder,await recorder.conclude('failed',{error}),channel);
    throw error;
  } finally {await recorder.close();}
}

async function siteRun(values,channel,recorder,use) {
  const started=performance.now();
  const {config:path,check,describe,execute,reference,out}=values;
  if(!path||!values.tokens||[check,describe,execute].filter(Boolean).length!==1)
    throw Error('Supply --config FILE --tokens N and one of --describe, --check or --execute');
  const config=await json(path);
  if(channel?.layerCounts) config.layerCounts=channel.layerCounts;
  if(channel?.layerFiles) {
    config.layerFiles=true;
    if(channel.windowsWorkers) config.windowsWorkers=channel.windowsWorkers;
    if(channel.chain) config.chain=channel.chain;
  }
  // A registered site chooses its workers at every start. They are not saved.
  Object.assign(config,channel?.choice);
  if(execute&&Boolean(config.network?.server)!==Boolean(channel)) throw Error('Registered trials execute through the server run command');
  const tokens=Number(values.tokens);
  const windows=config.site==='windows';
  const pipeline=channel?.pipeline!==undefined?gpuPipeline(channel.pipeline,channel.pipeline,channel.rows):gpuPipeline(values.pipeline);
  const outputCap=Number(values['output-tokens']??channel?.capacity??stageCap);
  const capacity=channel?.capacity??outputCap;
  if((values['warm-up']||(values['no-warm-up']&&outputCap<=stageCap))&&(!execute||!windows))
    throw Error('Only Windows execution accepts --warm-up');
  const rows=channel?.rows??gpuRows(values.rows,stageContext(tokens,capacity));
  const {draftMode,policy}=gpuDraftSelection(channel?.draftMode??values.draftMode??values.draft,{policy:values.policy});
  const returnHead=channel?.returnMode==='head';
  // A machine before the last one never opens the tail.
  const last=windows||!config.chain||config.chain.box===config.chain.boxes.length;
  if(returnHead&&((last&&!channel.cache)||pipeline<=1)) throw Error('Head return requires verified cache and pipelining');
  const limits={rows,depth:pipeline,draftMode,policy,returnHead,...(channel?.nanoSplit!==undefined&&{nanoSplit:channel.nanoSplit})};
  const warmup=warmupEnabled(values);
  recorder?.set({profile:config.profile??'iq2',promptTokens:values.prompt?.ids.length??tokens,sessionTokens:values.prompt&&tokens,capacity,rows,pipeline,draftMode,returnMode:returnHead?'head':'full',
    warmup:windows?warmup:undefined,warmPrefix:channel.warmPrefix,resident:Boolean(channel.resident)});
  if(((!execute||!windows)&&(out||reference))||(execute&&windows&&!out))
    throw Error('Only Windows execution requires --out and accepts --reference');
  if(describe) {
    console.log(JSON.stringify(describeSite(config,tokens,outputCap,limits),null,2));
    return;
  }
  if(out&&await lstat(out).catch(e=>{if(e.code!=='ENOENT') throw e;})) throw Error('Choose a new report filename');
  const fixture=await fixtureFor(values,tokens,outputCap);
  const ref=reference?referenceFor(await json(reference),fixture,config.profile):null;
  const checked=await use.check(config,tokens,check,channel?.cache,capacity,limits),{plan,site,gpu,manifest,cuda}=checked;
  const workers=channel?.workers?sameWorkers(channel.workers,checked.workers):checked.workers;
  const warmPrefix=channel?.warmPrefix??(warmup&&outputCap>stageCap&&tokens>2048?
    Math.min(tokens,site.context-gpuWarmReserve(plan.maxDraft)):0);
  if(warmPrefix) for(const owner of site.owners) owner.warmPrefix=warmPrefix;
  if(recorder) {
    recorder.set({context:site.context,maxDraft:plan.maxDraft,layerCounts:plan.layerCounts??config.layerCounts});
    recorder.software={modelSha256:plan.modelSha256,headSha256:headByModel(plan.modelSha256).sha256};
    describeCards(recorder,{gpu,workers,owners:site.owners});
    recorder.phase='load';
  }
  if(channel?.localPci) bindPoolCards(site,gpu,config.linuxDevices,channel.localPci);
  if(channel?.cache) site.afterLaunch=()=>channel.cache.recheck();
  console.error(JSON.stringify({site:config.site,gpu,workers,promptTokens:tokens,context:site.context,prefillRows:rows,pipeline,preflight:'passed'}));
  if(check) return;

  let localGpuAtLaunch;
  site.beforeLaunch=async()=>{
    await channel?.cache?.recheck();
    const verify=channel?.verifyLocal??nativeLaunchGuard(undefined,join(config.tls,'self-test.local.json'));
    await verify(config,site.natives);
    localGpuAtLaunch=await use.inventory(config,plan,workers.map(w=>({
      ...(site.natives?.[w.id]??w),expectedVulkan:site.vulkan?.[w.id]
    })));
    if(channel?.localPci) bindPoolCards(site,localGpuAtLaunch,config.linuxDevices,channel.localPci);
    if(site.nanoSplits) site.nanoBudgets=new Map(localGpuAtLaunch.filter(g=>site.nanoSplits.has(g.id)).map(g=>{
      const budget=plan.sites[config.site].gpus.find(b=>b.index===g.worker);
      return [g.worker,nanoSegmentLimit(plan,budget,site.natives[g.id],returnHead,g.budgetBytes)];
    }));
    for(const g of localGpuAtLaunch) recorder?.gpu(g.worker,{freeAtLaunchBytes:g.freeBytes,
      ...(site.nanoSplits?.has(g.id)&&{splits:nanoReportSplits(channel.nanoSplit,site.nanoSplits,g.id)})});
    console.error(JSON.stringify({site:config.site,gpu:localGpuAtLaunch,preLaunch:'passed'}));
    return localGpuAtLaunch;
  };
  let listener,route,hub,decoder,ending;
  // Write this site's part at once, then exchange parts if the link allows it.
  async function share(status,details,ms) {
    await recorder.conclude(status,details);
    const reason=await route.report(recorder,ms);
    if(reason) await recorder.lacking(reason);
  }
  const wrapUp=(status,error)=>ending??=share(status,{error},5000);
  const halt=()=>{
    const cut=()=>{
      channel?.socket.destroy();
      void listener?.close();
      void route?.close();
    };
    if(!recorder?.open||!(listener||route)) return cut();
    (listener??route).halt();
    if(listener) setTimeout(cut,6000).unref();
    else void wrapUp('stopped',Error('Stopped by the operator')).finally(cut);
  };
  const interrupt=()=>{
    process.exitCode=130;
    halt();
  };
  if(recorder) channel.stop=halt;
  for(const signal of ['SIGINT','SIGTERM']) process.once(signal,interrupt);
  try {
    if(!windows) {
      listener=await startGpuListener(manifest,site,config.dir,use.worker,channel);
      if(!channel) console.error('Linux site listening. Start the Windows site.');
      if(process.exitCode===130) return;
      return await listener.done;
    }
    const {owners}=site;
    const preflightDone=performance.now();
    route=await connectGpuSite(manifest,site,config.dir,use.worker,channel,pipeline);
    if(recorder) recorder.phase='warm-up';
    if(process.exitCode===130) return;
    // Only a locally opted-in source build may alternate decoder probes.
    // Keep the worker chain alive, and open a new authenticated pipe for
    // each decoder. Its first real batch at position zero resets the chain.
    const {replayLab:lab}=await nanoDecoderTarget(cuda,policy==='prefix-replay'?values.replay:undefined);
    const attach=lab?(await import('../runtime/wan/replay-lab.mjs')).replayRoute(route):()=>route;
    const inputs={check:fixture.inputs?.check??''};
    let connected,ready,activeCuda=cuda;
    let number=0,review=channel?.review,task={out,answer:values.answer,fixture,ref,policy,replay:values.replay,linkFormat:values.linkFormat,requestedAt:channel?.requestedAt??started};
    while(task) {
      const reused=number>0;
      const stage=task.fixture;
      const effective=gpuPlan(tokens,remoteCards(config),config.profile,config.layerCounts,stage.cap,rows,draftMode,returnHead,localNatives(config),task.policy,siteLayers(config));
      if(effective.context!==plan.context||stage.cap>capacity) throw Error('Incompatible resident context');
      const own=stage.prompt;
      if(!own) inputs.check=stage.inputs.check;
      const k=decoderChoice(draftMode,task.policy);
      const tape=k==='prefix-replay'?await json(task.replay):undefined;
      if(k==='prefix-replay') checkReplay(tape,stage,effective,headByModel(effective.modelSha256).sha256);
      if(tape?.labBackend!==undefined&&!lab) throw Error('Replay backend selection requires the local CUDA replay lab');
      if(lab) {
        if(!tape||!['ggml','native-q8','vulkan'].includes(tape.labBackend)) throw Error('Expected a replay lab tape');
        activeCuda=tape.labBackend==='vulkan'?undefined:{...cuda,draftKernels:tape.labBackend};
      }
      if(!decoder||lab) {
        await decoder?.close();
        await hub?.close();
        hub=await startCluster(owners,null,null,null,null,attach());
        connected=performance.now();
        decoder=await use.decoder(join(config.dir,manifest.spine),2,hub,config.head,inputs,site.context,
          {demand:true,longCheck:true,prefixCheck:tokens,strictDevice:config.windowsDevice,card:site.cards?.[config.windowsDevice],cuda:activeCuda,pipeline,returnHead,
            warmup:!reused&&warmup,warmPrefix:reused?0:warmPrefix,rows,maxDraft:plan.maxDraft,sendAhead:draftMode==='ahead',headLimit:gpuModel(plan.profile).head.bytes,
            ...(lab&&{replayLab:true}),
            ...(recorder&&{observe:line=>{if(/^MOENET_GPU_(SHADERS|GRAPH) /.test(line)) recorder.line(0,line);}})});
        recorder?.process(decoder.pid);
        if(activeCuda?.prefillRows>16) {
          const decoderBytes=nanoDecoderAllocation(decoder,plan,returnHead,localGpuAtLaunch?.find(g=>g.worker===0),
            site.natives[config.windowsDevice],recorder?.gpus?.get(0));
          recorder?.gpu(0,{decoderBytes});
        }
        ready=performance.now();
        if(decoder.warmupBatches!==undefined&&decoder.warmupBatches!==hub.startupCalls)
          throw Error('Incomplete native GPU warm-up');
      }
      recorder?.set({promptTokens:stage.promptTokens,sessionTokens:own?tokens:undefined,outputCap:stage.cap,policy:task.policy,request:(channel.completed??0)+number+1,reused});
      if(recorder) recorder.software.decoderSha256=decoder.sha256;
      route.useFormat(task.linkFormat);
      const row=await decoder.run('check',stage.cap,k,profiles.loopback,tape,undefined,decodeFormat(task.linkFormat),own?.ids);
      const timings={placementMs:reused?0:channel?.placementMs??null,preflightMs:reused?0:preflightDone-started,
        routeStartupMs:reused?0:connected-preflightDone,decoderReadyMs:reused&&!lab?0:ready-connected,
        warmupMs:reused?0:decoder.warmupMs,startupBatches:reused?0:hub.startupCalls,
        inferenceMs:row.hostMs,nativeMs:row.wallMs,firstTokenMs:row.firstTokenMs,
        requestMs:performance.now()-task.requestedAt};
      const report={...evidence(row,stage,effective,owners,task.ref,task.policy,task.linkFormat),localGpuAtLaunch,workers:sessionWorkers(workers,channel?.peerWorkers??peerWorkers(undefined,config.linuxDevices)),
        coordinator:{...(activeCuda?{backend:'cuda',...activeCuda,overlap:activeCuda.overlap&&pipeline>1}:{backend:'vulkan',device:config.windowsDevice}),
          ...(decoder.coordinatorRows>16&&{rows:decoder.coordinatorRows,targetMicroRows:decoder.targetMicroRows,mtpRows:decoder.mtpRows})},
        ...(lab&&{replayDecoderSha256:decoder.sha256}),
        pipeline:decoder.pipeline,warmup:decoder.warmup,warmupPrefix:decoder.warmupPrefix,
        residency:{enabled:Boolean(channel?.resident),request:(channel?.completed??0)+(++number),reused,decoderPid:decoder.pid,capacity,
          ...(lab&&{decoderReused:false})},
        ...(review&&{rebalance:review}),
        placement:publicNanoPlacement(channel?.placement)??null,transfer:reused?null:channel?.transfer??null,timings,rates:tape?null:gpuRates(row),
        quality:own?null:stage.qualityCase?scoreQualityCase(stage,row):!tape&&stage.cap>stageCap?scoreHandover(stage,row):null};
      if(task.answer) await saveAnswer(task.answer,row);
      await writeFile(task.out,JSON.stringify(report)+'\n',{flag:'wx'});
      console.log({timings,workers:report.workers,residency:report.residency,rates:report.rates,placement:report.placement?.layerCounts,
        prefillRows:report.prefillRows,pipeline:report.pipeline,draftMode:report.draftMode,decodeSweeps:report.decodeSweeps,
        draftHistogram:report.draftHistogram,warmup:report.warmup,promptTokens:stage.promptTokens,generated:row.tokens.length,policy:task.policy,
        stop:row.stop,checkpoints:report.prefixes?.length??null,localParity:report.localParity,
        comparison:report.comparison,recovery:report.quality?.recovery,coverage:report.quality?.coverage?.mentioned});
      if(!channel&&(report.localParity===false||report.comparison?.tokensMatch===false)) process.exitCode=2;
      if(recorder) await share('ok',{rounds:reportRounds(row.steps),result:{...(report.sendAhead&&{ahead:{pattern:report.sendAhead.pattern.join('-'),batches:row.network.targetPasses,rows:row.network.decodeRows,
        discardedBatches:report.sendAhead.discarded,discardedRows:report.sendAhead.discardedRows}}),promptTokens:row.promptTokens,outputTokens:row.tokens.length,stop:row.stop,
        firstTokenMs:row.firstTokenMs,wallMs:row.wallMs,hashMs:row.hashMs,requestMs:timings.requestMs,preflightMs:timings.preflightMs,routeStartupMs:timings.routeStartupMs,
        decoderReadyMs:timings.decoderReadyMs,warmupMs:timings.warmupMs,checkpoints:report.prefixes?.length,
        localParity:report.localParity,tokensMatch:report.comparison?.tokensMatch??report.comparison?.equal,upBytes:row.network?.upBytes,downBytes:row.network?.downBytes}});
      // Keep the validated route, model weights, compiled kernels and contexts.
      // Each decoder command clears its own KV, MTP and recurrent state. The
      // first frame at position zero clears the remote workers' state too.
      const next=await channel?.nextRequest?.(task.out);
      if(!next) break;
      // Only the gap between two complete, independent prompts can change
      // the cut. A fresh native route must restart all layer state together.
      if(channel.rebalance) {
        if(await route.rebalance()) return {reload:true,next};
        review=channel.review;
      }
      const nextStage=await fixtureFor(next,tokens,next['output-tokens']);
      const nextRef=next.reference?referenceFor(await json(next.reference),nextStage,config.profile):null;
      task={out:next.out,answer:next.answer,fixture:nextStage,policy:next.policy,replay:next.replay,linkFormat:next.linkFormat,ref:nextRef,requestedAt:next.requestedAt};
    }
  } catch(error) {
    // The other site can still answer if only this one failed.
    if(recorder&&route&&(recorder.open||ending)) await wrapUp('failed',error);
    throw error;
  } finally {
    if(channel) delete channel.stop;
    for(const signal of ['SIGINT','SIGTERM']) process.removeListener(signal,interrupt);
    await decoder?.close();
    await hub?.close();
    await route?.close();
    await listener?.close();
  }
}

if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url) {
  const {values}=parseArgs({options:{config:{type:'string'},tokens:{type:'string'},'output-tokens':{type:'string'},out:{type:'string'},
    reference:{type:'string'},describe:{type:'boolean'},check:{type:'boolean'},execute:{type:'boolean'},pipeline:{type:'string'},rows:{type:'string'},draft:{type:'string'},'warm-up':{type:'boolean'},'no-warm-up':{type:'boolean'}}});
  await runSite(values);
}
