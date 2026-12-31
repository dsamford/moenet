// Experimental Flash data plane. Each operator supplies local, trusted
// binary paths, inventory and a pinned model digest. Never accept a command,
// model path or TLS policy from another site.
import {createHash,randomBytes,timingSafeEqual} from 'node:crypto';
import {spawn} from 'node:child_process';
import {readFile} from 'node:fs/promises';
import {createServer} from 'node:net';
import {once} from 'node:events';
import {createInterface} from 'node:readline';
import {join} from 'node:path';
import {flashId,flashRouted,flashMaxRemote,flashFiles} from './flash-model.mjs';
import {checkFlashManifest,flashMoveEnv} from './flash-experts.mjs';
import {expertMatrixBytes} from './flash-expert-pins.mjs';
import {admitExpertList,exactPoolEnv,expertRouteRevision,parsePoolMemory,readExpertList} from './flash-pools.mjs';
import {localBorders,localMoves} from './private-experts.mjs';
import {flashCodec} from './flash-codec.mjs';
import {flashSession,flashLinkSession,flashHandshake,serveFlashHop,flashPipeReader} from './flash-chain.mjs';
import {flashWaitMs} from './flash-enrolled.mjs';
import {checkFlashQualification} from './flash-qualification.mjs';
import {planFlashDistributed} from './flash-placement.mjs';
import {planPrivateFlash} from './flash-private-plan.mjs';
import {checkFiles,hashThreads} from './flash-hash.mjs';
import {clock,hopTracing} from './flash-hops.mjs';
import {echo,handoffMode,handoffStdio,Neighbours,receives,sends,startFrame} from './handoff.mjs';
import {reader} from './transport.mjs';
import {orderedReader,orderedWriter} from './lanes.mjs';
import {nativeWindow} from './prefill-capacity.mjs';
import {closeSegment,expertConfirmation,expertEnvironment,gpuTimingEnabled,nativeEnvironment} from './gpu-env.mjs';
import {hipHelpers,hipView,ownCards} from './hip-view.mjs';
import {poolSource,poolWorker} from './expert-pool.mjs';
import {gpuInventory,gpuMemory} from './gpu-list.mjs';
import {parseVramLimit,pciAddress} from './gpu-memory.mjs';
import {knownCard} from './gpu-cards.mjs';
import {backends,nativeVariables,nativeWorker,matchNative,confirmNative} from './gpu-native.mjs';
import {openDecoder,validatePrefixes} from './decoder.mjs';
import {coordinatorFor,coordinatorScratchBytes,extraProjectionBytes,localCoordinatorRows} from './cuda-coordinator.mjs';
import {gpuWarmReserve} from './context.mjs';
import {flashReservationKey} from './flash-resident.mjs';
import {limit,send} from './peer.mjs';
import {borderFlags,borderLine,borderMemory,borderTiming,cardBorders,checkBorderLinks,isBorderLine,siteBorders,takeFromWorker,toWorker} from './border.mjs';
import {listenChain,dialChain} from './chain-tls.mjs';
import {blame} from './run-report.mjs';
import {answerFlash,beginReport,describeDecoder,describeFlash,failedAlone,incomingFlashMemory,probeFlashPaths,reportFailure,shareFailure,shareReport} from './flash-report.mjs';

const deadline=600000;
const splitReserve=d=>d.ipcBytes?512*2**20:0;
const hash=b=>createHash('sha256').update(b).digest('hex');

// FLE1 acknowledges only the local frame count. An enrolled relay worker
// waits for FLC2 after *all* sites drain and the decoder checks the report.
function relayCompletion(frames) {
  const frame=Buffer.alloc(16);
  frame.write('FLC2');
  frame.writeUInt32LE(frames,4);
  return frame;
}

export function flashRoute(snapshot,options) {
  const plan=(snapshot.privateExperts===undefined?planFlashDistributed:planPrivateFlash)(snapshot,options);
  if(!plan.fits) throw Error('No Flash route within budget. Check per-device shortages with flash-plan.');
  const session=flashSession(plan,options);
  return {plan,session};
}

// Check a completed local split before distributing its manifest digest.
// This establishes consistency with the manifest. Source authenticity comes
// from the splitter checking all input payloads against the pinned revision.
export async function flashLayout(dir) {
  const bytes=await readFile(join(dir,'flash-layout.json'));
  const m=checkFlashManifest(JSON.parse(bytes));
  return {manifestSha256:hash(bytes),manifest:m};
}

export async function auditFlashSplit(dir,threads) {
  const {manifestSha256,manifest:m}=await flashLayout(dir);
  const files=[m.license,m.mtp,m.spine,...m.layers,m.tail];
  await checkFiles(dir,files,{threads});
  return {manifestSha256,revision:m.revision,verifiedFiles:files.length,
    outputBytes:m.outputBytes,routedGroups:m.layers.length,mtpSha256:m.mtp.sha256};
}

export function flashFilesForSite(m,session,index) {
  const {cards}=session.sites[index],{first}=siteBorders(session,index);
  // The first machine of a border layer runs experts of the next machine's first layer.
  return [m.license,...m.layers.slice(cards[0].first-1,cards.at(-1).last+(first?1:0)),
    ...(!index?[m.spine,m.mtp]:[]),...(index===session.sites.length-1?[m.tail]:[])];
}

// The separately shared SHA pins partition digests, not just source headers.
export async function verifyFlashSite(dir,session,index,signal,threads) {
  const bytes=await readFile(join(dir,'flash-layout.json'),{signal});
  if(hash(bytes)!==session.manifestSha256) throw Error('Flash manifest does not match the trusted hash');
  const m=checkFlashManifest(JSON.parse(bytes));
  await checkFiles(dir,flashFilesForSite(m,session,index),{signal,threads});
  return m;
}

// Reserve only the local coordinator's extra workspace before the search.
// Encode the remaining room as ordinary free memory, so all workers replay
// the same layout without learning or enabling the CUDA launch setting.
export function flashCoordinatorProbe(probe,config,{rows,pipeline,context},env=process.env) {
  const tile=localCoordinatorRows(config.coordinatorBackend,rows,pipeline,env);
  if(!(tile>16)) return probe;
  const d=probe.devices[0];
  if(d?.worker?.backend!=='cuda') throw Error('Wide CUDA prefill requires a CUDA worker on the coordinator');
  const freeBytes=Math.min(d.freeBytes,d.vramLimitBytes??Infinity)-coordinatorScratchBytes('flash',context,tile);
  if(!Number.isSafeInteger(freeBytes)||freeBytes<=0) throw Error('Insufficient Flash memory for CUDA coordinator prefill');
  return {...probe,devices:[{...d,freeBytes},...probe.devices.slice(1)]};
}

export function checkFlashBudget(cards,workers,gpus,inventory,caps={},workspace=0,planned=false) {
  const seen=new Set(),budgets=new Map();
  for(const d of cards) {
    const w=workers.find(w=>w.id===d.deviceId);
    const gpu=gpus.find(g=>g.id===d.deviceId);
    const bus=pciAddress(d.pci);
    if(!bus||!gpu||!w||bus!==pciAddress(gpu.deviceId)||w.pci!==bus||seen.has(bus)||
       d.worker?.arch!==w.arch||d.worker.backend!==w.backend||!backends.includes(w.backend))
      throw Error('Missing or changed Flash GPU binding for '+d.id);
    seen.add(bus);
    const native=inventory.backends.filter(b=>b.backend===w.backend&&!b.error)
      .flatMap(b=>b.devices).filter(x=>x.index===w.index&&pciAddress(x.deviceId)===bus);
    if(native.length!==1) throw Error('Ambiguous native Flash GPU');
    if(d.ipcBytes&&d.worker.expertPoolV1&&(!poolWorker(w)||w.path!==d.worker.path||
       native[0].expertPoolV1!==true||!native[0].paths?.includes(w.path)))
      throw Error('Changed Flash expert pool capability on '+d.id);
    const free=native[0].freeBytes;
    // For an automatic route only, undo the earlier subtraction once.
    // Neither the newly measured memory nor either operator cap can grow.
    const extra=d.coordinator?workspace:0;
    const available=Math.min(gpu.freeBytes,gpu.totalBytes,d.budgetBytes+(planned?extra:0),
      d.vramLimitBytes??Infinity,caps[d.deviceId]??Infinity,
      free===0&&w.backend==='sycl'?Infinity:free);
    if(!Number.isSafeInteger(available)||!Number.isSafeInteger(d.estimatedVramBytes)||
       d.estimatedVramBytes<1||available<d.estimatedVramBytes+splitReserve(d)+extra)
      throw Error('Replan Flash for changed memory on '+d.id);
    budgets.set(d.id,available);
  }
  return budgets;
}

// Bind local physical PCI addresses a second time after model hashing.
export async function flashProbe({bin,site,vramLimit,devices,excludeDevices},coordinator,signal) {
  if(coordinator&&process.platform==='darwin') throw Error('A Mac can only be a Flash worker, not the coordinator');
  const table=await gpuInventory({bin,signal});
  if(table?.kind!=='moenet-vulkan-info-v1') throw Error('Bad Flash Vulkan probe');
  return flashInventory({site,vramLimit,devices,excludeDevices},coordinator,(await gpuMemory(table)).devices,table.native);
}

// Keep the Flash roster restricted to its supported shapes. The general
// Nano self-test does not test Flash shapes.
// Only match the B60 by its PCI ID. It shares the B50's G21 SYCL target.
function flashCard(g,role,platform) {
  if(g?.type!=='GPU'||/Laptop/.test(g.name)) return;
  if(role==='linux'&&platform==='linux'&&g.pciId==='8086:e211')
    return {backend:'sycl',arch:'intel_gpu_bmg_g21'};
  if(platform==='darwin') return role==='linux'?{backend:'metal'}:undefined;
  const known=knownCard(g);
  if(!known||(role==='windows')!==(known.card==='RTX 5090')) return;
  if(role==='linux'&&platform!=='linux'&&!(platform==='win32'&&known.card==='RTX 5080')) return;
  return known;
}

export function flashInventory({site,vramLimit,devices,excludeDevices=[]},coordinator,gpus,inventory,platform=process.platform) {
  const caps=parseVramLimit(vramLimit??'auto');
  const role=coordinator?'windows':'linux';
  // An excluded card can be fully occupied or lack a loaded native plugin.
  // Do not require a binding or a memory reading for it at discovery.
  if(!Array.isArray(excludeDevices)||(Array.isArray(devices)&&devices.some(id=>excludeDevices.includes(id))))
    throw Error('Conflicting Flash device selection');
  const ids=devices??gpus.filter(g=>!excludeDevices.includes(g.id)&&flashCard(g,role,platform)).map(g=>g.id);
  if(!Array.isArray(ids)||!ids.length||!ids.every(id=>typeof id==='string'&&/^Vulkan(0|[1-9]\d*)$/.test(id))||
     new Set(ids).size!==ids.length||ids.length>(coordinator?1:flashMaxRemote)) throw Error('Invalid local Flash device list');
  const workers=matchNative(ids.map(id=>({id,backend:'native',experts:'int8'})),gpus,inventory);
  const cards=workers.map(w=>{
    const g=gpus.find(v=>v.id===w.id);
    const device=flashCard(g,role,platform);
    if(!device||device.backend!==w.backend||!w.arch?.trim()||(device.arch??w.arch)!==w.arch)
      throw Error('Unsupported Flash GPU or mismatched native architecture for '+w.id);
    const dev=inventory.backends.find(b=>b.backend===w.backend&&!b.error).devices.find(d=>d.index===w.index);
    const freeBytes=Math.min(g.freeBytes,dev.freeBytes===0&&w.backend==='sycl'?Infinity:dev.freeBytes);
    if(!Number.isSafeInteger(freeBytes)||freeBytes<=0) throw Error('Missing native VRAM on '+w.id);
    const pool=!coordinator&&poolWorker(w);
    return {id:w.id,pci:w.pci,freeBytes,totalBytes:g.totalBytes,vramLimitBytes:caps[w.id],
      worker:{backend:w.backend,arch:w.arch,expertIpc:w.backend==='hip'||pool,
        ...(pool&&{expertPoolV1:true,path:w.path,experts:w.experts})}};
  });
  return {snapshot:{id:site,devices:cards},gpus,inventory,workers,caps};
}

export function flashStageSpec(plan,session,d,workers,manifest,dir,threads=2,available) {
  const w=workers.find(w=>w.id===d.deviceId);
  if(!w||!Number.isSafeInteger(threads)||threads<1||threads>64) throw Error('Bad native Flash stage configuration');
  const layers=manifest.layers.slice(d.firstLayer-1,d.lastLayer);
  const blocks=layers.map(l=>l.routed);
  if(!blocks.length||!blocks.every((b,i)=>b===flashRouted[d.firstLayer-1+i]))
    throw Error('Missing Flash layer files');
  const paths=layers.map(l=>join(dir,l.file));
  // A site-wide overlap setting applies only to its HIP/CUDA mixers.
  // SYCL executes pool jobs independently, without the mixer switch.
  const mixed=plan.expertMoves?.some(m=>m.site===d.site)||
    workers.some(v=>poolWorker(v)&&['cuda','hip'].includes(v.backend));
  // Only this copy holds the numbers of a private set. It ends in this machine's worker.
  const exact=exactPoolEnv({plan:localMoves(plan,d.site,'flash',session.manifestSha256),session,device:d.id,workers});
  // Admission re-probes free memory and local caps after hashing. Keep the
  // planned state, decoder, runtime and IPC margin intact even on a cold GPU.
  const sides=cardBorders(session,d.id);
  const slackBytes=Number.isSafeInteger(available)&&Number.isSafeInteger(d.estimatedVramBytes)&&d.estimatedVramBytes>0?
    Math.min(available,d.budgetBytes)-d.estimatedVramBytes-splitReserve(d):0;
  const env={...nativeEnvironment(w.id),...nativeVariables(w),...expertEnvironment(w,poolSource(w,mixed),undefined,session.manifestSha256),
    MNB_MODEL:flashId,MOENET_CONTEXT:String(session.context),
    MOENET_LAYER_FILES:'1',MOENET_CHAIN:'1',MOENET_COMPACT:'1',MOENET_GPU_ROWS:String(session.rows),
    ...nativeWindow({rows:session.rows,depth:session.pipeline,prefill:session.prefill,slackBytes,
      worker:w,split:!!(sides.first||sides.second||d.ipcBytes||process.env.MOENET_EXPERT_PLACEMENT||
        plan.expertMoves?.some(m=>m.from===d.id||m.to===d.id)),rowBytes:flashCodec.wireSize(1,false,'float32')-16}),
    ...(exact?.env??flashMoveEnv(plan,d.id,workers))};
  // Experiment: a list may choose which experts this machine's approved moves carry.
  // It changes neither the block, their number nor the card.
  let placed;
  if(process.env.MOENET_EXPERT_PLACEMENT) {
    if(plan.expertMoves?.some(m=>(m.ids||m.set!==undefined)&&m.site===d.site))
      throw Error('Choose either a resident Flash expert map or a local expert list');
    const {path,text}=readExpertList(process.env.MOENET_EXPERT_PLACEMENT);
    placed=admitExpertList(text,{plan,session,device:d.id,workers});
    if(placed) {
      // v1 file overrides select IDs for a homogeneous HIP suffix only.
      // Preserve them when a priced pair upgrades to pool staging. Mixed
      // pairs must use the path-bound approval produced by exact.fixed.
      const move=plan.expertMoves.find(m=>m.from===d.id);
      if(w.backend!=='hip'||move?.inexact||!(env.MNB_HIP_EXPERT_MOVE||env.MNB_EXPERT_POOL_MOVE))
        throw Error('Expert list: '+d.id+' requires compatible HIP kernels. Use exact.fixed for other pairs.');
      Object.assign(env,{MOENET_EXPERT_PLACEMENT:path,MOENET_EXPERT_ADMISSION:placed.admission});
      delete env.MNB_HIP_EXPERT_MOVE;
      delete env.MNB_EXPERT_POOL_MOVE;
      if(process.env.MOENET_EXPERT_TIMES==='1') env.MOENET_EXPERT_TIMES='1';
    }
  }
  if(sides.first||sides.second) {
    delete env.MOENET_GPU_JOIN_ROWS;
    if(w.borderV1!==true||!w.path) throw Error(d.id+' cannot share a border layer. Update its native worker or leave the border out');
    const ids=localBorders(plan,d.site,'flash',session.manifestSha256);
    env.MNB_MODEL_SHA256=session.manifestSha256;
    for(const [side,b] of Object.entries(sides)) env['MNB_BORDER_'+side.toUpperCase()]=borderLine(session,b,flashRouted[b.layer-1],ids.get(b.layer));
    if(sides.first) env.MNB_BORDER_GGUF=join(dir,manifest.layers[sides.first.layer-1].file);
  }
  // One line per batch, for the run report.
  if(gpuTimingEnabled()) env.MOENET_GPU_TIMING='1';
  if(hopTracing()) env.MOENET_HOP_TRACE='1';
  if(session.rollback===7) env.MOENET_GPU_DRAFTS='7';
  if(d.tail) Object.assign(env,{MOENET_TAIL_GGUF:join(dir,manifest.tail.file),MOENET_RETURN_HEAD:'1'});
  const listed=[exact?.placements??placed??[]].flat().map(p=>({...p,index:workers.find(v=>v.backend===p.backend&&v.pci===p.pci)?.index}));
  return {w,env,blocks,helpers:hipHelpers(env,listed),placed:exact?.placements??placed,args:[paths[0],w.id,String(threads),blocks.join(','),...paths.slice(1)]};
}

// Shows the worker only its own HIP cards. `index` is then its card's number among them.
export async function confineStage(spec,options) {
  return {...spec,...ownCards(spec.env,spec.w,await hipView(spec.w,spec.helpers,options))};
}

// `offered` are the hand-offs that the worker may accept. Returns the ones it does.
export function checkFlashStage(buffer,session,d,offered=0) {
  const flags=(session.rows===16?4096:0)|(session.rollback===7?7<<16:0)|(d.tail?2:0)|borderFlags(session.borders?cardBorders(session,d.id):{});
  if(buffer.length!==24||buffer.toString('latin1',0,4)!=='RDG4'||
     buffer.readUInt32LE(4)!==d.lastLayer-d.firstLayer+1||buffer.readUInt32LE(8)!==session.context||
     (buffer.readUInt32LE(12)&~offered)!==flags||buffer.readBigUInt64LE(16)<=0n||
     buffer.readBigUInt64LE(16)>BigInt(d.budgetBytes))
    throw Error('Unconfirmed Flash native worker, layer count, context, state or rollback');
  return buffer.readUInt32LE(12)&offered;
}

// Validate actual allocations before accepting any frames. Account for
// peer buffers on the receiving card even though the owner allocated them.
export function flashMemory(lines,state,move,placed) {
  const memory=/^MOENET_GPU_MEMORY WEIGHTS (\d+) STATE (\d+) SCRATCH (\d+) HOST (\d+)$/;
  const peer=/^MOENET_GPU_EXPERT_MOVE BLOCK (\d+) FIRST (\d+) WEIGHTS (\d+) SCRATCH (\d+) HOST (\d+)$/;
  function fields(re,line) {
    const values=re.exec(line)?.slice(1).map(Number);
    if(!values||!values.every(Number.isSafeInteger)) throw Error('Bad Flash allocation report');
    return values;
  }
  const chosen=/^MOENET_EXPERT_PLACED BLOCK (\d+) TO (hip|cuda|sycl) (\S+) EXPERTS (\d+)$/;
  const pooled=/^MOENET_EXPERT_HELPER_MEMORY (hip|cuda|sycl) (\S+) PAYLOAD (\d+) WEIGHTS (\d+) SCRATCH (\d+) HOST (\d+)$/;
  if(!Array.isArray(placed)&&lines.length!==(move?placed?3:2:1)) throw Error('Unexpected Flash allocation count');
  const [weights,cache,scratch,host]=fields(memory,lines.at(-1));
  if(!weights||!cache||BigInt(cache)!==state) throw Error('Incorrect Flash worker allocation');
  const result={weights,cache,scratch,host};
  if(Array.isArray(placed)) {
    if(Boolean(move)!==Boolean(placed.length)) throw Error('Missing exact Flash expert allocation');
    result.peers=parsePoolMemory(lines.slice(0,-1),placed);
  } else if(move&&placed) {
    // The worker checked the list itself before it opened the helper. Its own account of
    // what it did must still name the approved block, card and number.
    const [,block,backend,pci,experts]=chosen.exec(lines[0])??[];
    const [,kind,at,...rest]=pooled.exec(lines[1])??[];
    const [payload,bytes,work,pinned]=rest.map(Number);
    // The experts must be exactly those approved. What the helper adds to them, such as the
    // address tables of an Arc card, counts against its budget in flashAllocations.
    if(Number(block)!==flashRouted[move.layer-1]||placed.block!==Number(block)||Number(experts)!==move.experts||
       [backend,kind].some(b=>b!==placed.backend)||[pci,at].some(p=>!placed.pci||p!==placed.pci)||
       ![payload,bytes,work,pinned].every(Number.isSafeInteger)||payload!==move.bytes||bytes<payload)
      throw Error('The worker placed other experts than approved: '+lines[0]+' '+lines[1]);
    result.peer={device:move.to,weights:bytes,scratch:work,host:pinned};
  } else if(move) {
    const [block,first,bytes,work,pinned]=fields(peer,lines[0]);
    if(block!==flashRouted[move.layer-1]||first!==move.firstExpert||bytes!==move.bytes||
       (move.pool===1&&(!work||work>16*2**20)))
      throw Error('Wrong Flash expert allocation');
    result.peer={device:move.to,weights:bytes,scratch:work,host:pinned};
  }
  return result;
}

export function flashAllocations(cards,stages,budgets,decoder) {
  if(cards.length!==stages.length||cards.some((d,i)=>stages[i].id!==d.id||!stages[i].memory))
    throw Error('Incomplete Flash memory evidence');
  for(const {memory} of stages) for(const peer of memory.peers??[])
    if(!cards.some(d=>d.id===peer.device)) throw Error('Missing Flash expert helper');
  return cards.map((d,i)=>{
    const {memory}=stages[i];
    const incoming=incomingFlashMemory(stages,d.id);
    const native=memory.weights+memory.cache+memory.scratch+incoming.weights+incoming.scratch+
      (memory.border?memory.border.weights+memory.border.scratch:0);
    let coordinator=0;
    if(d.coordinator&&decoder) {
      const entries=[decoder.weightBytes,decoder.headBytes,decoder.cacheBytes,decoder.headCacheBytes,decoder.computeBytes];
      if(!entries.every(n=>Number.isSafeInteger(n)&&n>0)) throw Error('Missing Flash decoder memory evidence');
      // TENSOR_SKIP moves projections out of llama.cpp's model counter.
      // The CUDA kernels still own them. Count the full MTP payload once.
      if(decoder.nativeDraft) entries[1]=Math.max(entries[1],flashFiles[3].bytes-flashFiles[3].headerBytes);
      coordinator=entries.reduce((sum,n)=>sum+n,0);
      if(decoder.nativeDraft) coordinator+=extraProjectionBytes(5632,decoder.coordinatorRows);
    }
    const allocated=native+coordinator;
    const limit=budgets.get(d.id);
    const reserve=d.runtimeBytes+splitReserve(d);
    if(!Number.isSafeInteger(allocated)||!Number.isSafeInteger(limit)||allocated+reserve>limit)
      throw Error('Reported Flash allocations exceed available memory on '+d.id);
    return {id:d.id,allocated,coordinator,limit,reserve,...memory};
  });
}

// `handoff` holds the descriptors that the worker shares with its neighbours.
export async function openStage(bin,spec,session,d,move,signal,onExit,handoff) {
  const {args,env,w,index=w.index,blocks}=spec;
  signal?.throwIfAborted();
  const child=spawn(join(bin,nativeWorker()),args,{env:{...env,...(handoff?.receive&&{MOENET_HANDOFF_IN:'1'}),
    ...(handoff?.send&&{MOENET_HANDOFF_OUT:'1'})},windowsHide:true,stdio:handoffStdio(handoff)});
  // This side's copy of the bell. It belongs to the next worker.
  const bell=handoff?.send?child.stdio[6]:undefined;
  bell?.on('error',()=>{});
  const read=reader(child.stdout,true),queued=orderedReader(read);
  const deliver=([head,body])=>{
    if(body===undefined) return send(child.stdin,head); // EXS1 has no body or reply.
    child.stdin.cork();
    const sent=Promise.all([send(child.stdin,head),send(child.stdin,body)]);
    child.stdin.uncork();
    return sent;
  };
  const submit=orderedWriter(deliver);
  const opened=Promise.withResolvers();
  const expert=expertConfirmation(env,child.stdin,frame=>joining&&submit([frame]));
  const exited=new Promise(resolve=>child.once('close',resolve));
  child.on('error',e=>{diag+=e.message;});
  child.stdin.on('error',()=>{});
  const sides=session.borders?cardBorders(session,d.id):{},confirmed=[];
  const evidence=[],allocated=Promise.withResolvers();
  let diag='',memory,can=0,joining=false;
  // Every session counts its frames from 1, but the native worker wants numbers that
  // rise as long as it runs. It resets its state at position 0, where each one starts.
  let base=0,last=0,observe,source,hops,timing;
  // With a hand-off the worker before starts this one, so its replies are read in order
  // from the moment that the first worker of the row gets a batch.
  // That goes on after a lost session, so the next one never gets an old reply.
  let taking=false,next,check=false,line=Promise.resolve();
  const due=new Map();
  const full=rows=>flashCodec.wireSize(rows,d.tail,'float32');
  const replySize=rows=>next&&!check?16:full(rows);
  // The message of a border layer follows the reply. The frame doesn't wait for it, the next batch does.
  const answer=async(number,info)=>{
    const out=await read(replySize(info.rows));
    const message=sides.first&&takeFromWorker(read,sides.first,'flash',number,info);
    message?.catch(()=>{});
    return {out,message};
  };
  createInterface({input:child.stderr,crlfDelay:Infinity}).on('line',line=>{
    expert?.observe(line);
    const timed=/^(MOENET_GPU_(?:SEGMENT|BATCH|JOIN)) (\d+)( .*)$/.exec(line);
    if(timed) {
      // A line can arrive after the session it belongs to.
      if(Number(timed[2])>base) observe?.(timed[1]+' '+(Number(timed[2])-base)+timed[3]);
      return;
    }
    if(!sides.first&&!sides.second&&env.MOENET_GPU_JOIN_ROWS&&/^MOENET_GPU_JOIN_ROWS (32|64|128|256|512|1024)$/.test(line))
      joining=Number(line.split(' ')[1])<=Number(env.MOENET_GPU_JOIN_ROWS);
    if(line.startsWith('MOENET_GPU_HOP ')) {hops?.line(d.id,line);return;}
    if(line.startsWith('MOENET_GPU_BORDER ')) {timing?.line(line,last);return;}
    if(isBorderLine(line)) confirmed.push(line);
    if(/^MOENET_GPU_(SHADERS|GRAPH) /.test(line)) observe?.(line);
    if(line.startsWith('MOENET_GPU_DEVICE ')) opened.resolve(line);
    if(/^MOENET_(GPU_(EXPERT_WARNING|KERNELS)|EXPERT_PLACED|EXPERT_HELPER|EXPERT_HELPER_MEMORY|EXPERT_EXCHANGE) /.test(line)) console.error(w.id,line);
    if(/^MOENET_(GPU_(EXPERT_MOVE|MEMORY)|EXPERT_PLACED|EXPERT_HELPER_MEMORY) /.test(line)) {
      evidence.push(line);
      if(line.startsWith('MOENET_GPU_MEMORY ')) allocated.resolve();
    }
    diag=(diag+line+'\n').slice(-2048);
  });
  async function close(){
    if(onExit) child.off('exit',onExit);
    expert?.finish();
    // After a failure a neighbour can still finish batches that nobody reads.
    // Unread output would keep the process from closing.
    if(taking||next) child.stdout.destroy();
    return closeSegment(child,exited,4000,Boolean(memory&&env.MNB_EXPERT_FILE),expert?.lastMarker);
  }
  // Kill only a child that is still starting. Once loaded it must finish
  // the normal drain before its stdin closes, even if the peer leaves first.
  const cancel=()=>child.kill();
  signal?.addEventListener('abort',cancel,{once:true});
  try {
    const header=await limit(read(24),deadline);
    can=checkFlashStage(header,session,d,(handoff?.receive?receives:0)|(handoff?.send?sends:0));
    confirmNative(await limit(opened.promise,10000),w.id,{...w,index});
    await limit(allocated.promise,10000);
    if(expert) await expert.check(limit);
    memory=flashMemory(evidence,header.readBigUInt64LE(16),move,spec.placed);
    const border=borderMemory(confirmed,sides,2*expertMatrixBytes,layer=>flashRouted[layer-1]);
    if(border) memory.border=border;
    if(child.exitCode!==null||child.signalCode!==null) throw Error('Native worker exited while loading');
    if(onExit) child.once('exit',onExit);
  } catch(e) {
    await close();
    // The card isn't at fault when the link was lost.
    signal?.throwIfAborted();
    throw Error('Flash startup failed on '+d.id+' '+e.message+' '+diag);
  }
  finally {signal?.removeEventListener('abort',cancel);}
  const stage={id:d.id,pid:child.pid,memory,bell,close,
    diagnostics:()=>diag,
    canMark:expert?.framesEnabled===true,
    canReceive:Boolean(can&receives),canSend:Boolean(can&sends),
    // The reply is only a header: the batch itself went to the next worker.
    get joining() {return joining&&!taking;},
    get handsOn() {return next!==undefined&&!check;},
    // Once, before the first batch.
    async join(receive,to,compare) {
      taking=receive;next=to;check=compare;
      const flags=(taking?receives:0)|(next?sends:0);
      if(flags) await limit(send(child.stdin,startFrame(flags|(check?echo:0))),10000);
    },
    // Workers that hand on share one number for a batch: they count the same ones.
    begin(report,profile) {
      base=last;observe=report;source=profile;due.clear();
      if(sides.first||sides.second) timing=borderTiming(base);
    },
    borderTiming:side=>timing?.shared(side),
    // The first batch of a request follows. A worker that gets its batches from the one
    // before gets the mark of the stream from there as well, so only the first writes it.
    stream(passed) {
      const marked=expert?.begin(source?.recorder,source?.index,source?.promptTokens,passed);
      // A worker that records nothing still hands the mark on.
      if(passed||marked) next?.stream(true);
    },
    // The worker before got batch `number`.
    expect(number,info) {
      last=number;
      const {rows}=info,job=line.then(async()=>({got:check?await read(flashCodec.wireSize(rows,false,'float32')):undefined,
        ...await answer(number,info)}));
      line=job.then(r=>r.message);
      line.catch(()=>{});
      job.catch(()=>{});
      due.set(number,job);
      next?.expect(number,info);
    },
    async forward(frame,info) {
      const {seq,rows,trace}=info;
      const times=trace&&{id:d.id,start:clock(),shared:taking};
      if(times) hops=trace.hops;
      const head=Buffer.from(frame.subarray(0,16)),number=base+seq;
      head.writeUInt32LE(number,4);
      head.writeUInt32LE(blocks[0],8);
      let out,message;
      // begin() can be called for load-only or while the links are still
      // opening. Only a real first frame belongs to a started report.
      if(seq===1&&!taking) stage.stream(false);
      if(taking) {
        const job=due.get(number);
        due.delete(number);
        if(!job) throw Error('Flash batch without a hand-off');
        const reply=await job;
        ({out,message}=reply);
        if(check&&!(reply.got.subarray(0,16).equals(head)&&reply.got.subarray(16).equals(frame.subarray(16))))
          throw Error('Hand-off changed a Flash batch');
      } else {
        last=number;
        next?.expect(number,info);
        // Joining excludes border messages. Enqueue before yielding so an
        // immediate stream end cannot overtake this batch.
        if(!joining) await line;
        // The body goes out as it is. Only the header differs for this worker.
        const sent=(joining?submit:deliver)([head,frame.subarray(16)]);
        if(joining) out=await queued(sent,replySize(rows));
        else {
          await sent;
          if(sides.second) await send(child.stdin,toWorker((await info.border).message,number));
          ({out,message}=await answer(number,info));
          line=Promise.resolve(message);
        }
      }
      if(times) {
        Object.assign(times,{seq:number,reply:clock()});
        trace.stages.push(times);
      }
      // serveFlashHop checks every value of the reply before anything uses it.
      if(!out.subarray(0,16).equals(head)) throw Error('Wrong Flash reply or sequence');
      frame.copy(out,0,0,16);
      if(message) info.borderOut=message;
      return out;
    }
  };
  return stage;
}

// Only the first worker of each shared chain reads stream marks from its parent.
// If that worker cannot start marks, the first recorder needs its own pipe.
// Once started, marks pass through intermediate workers even without a recorder.
export async function joinStages(stages,mode) {
  let marked=false;
  const shared=stages.map((s,i)=>{
    const use=mode!=='pipe'&&i>0&&stages[i-1].canSend===true&&s.canReceive===true&&(!s.canMark||marked);
    if(!use) marked=s.canMark===true;
    return use;
  });
  for(const [i,s] of stages.entries()) if(shared[i]||shared[i+1])
    await s.join(shared[i],shared[i+1]?stages[i+1]:undefined,mode==='check');
  if(mode!=='pipe') for(const [i,s] of stages.entries()) if(i&&!shared[i])
    console.error('No shared memory between '+stages[i-1].id+' and '+s.id+'. Their batches go through the pipes');
  return shared.map((v,i)=>i?v?'shared':'pipe':undefined);
}

// Use the local probe that matched the native worker. A route snapshot
// never supplies the Vulkan name used by the strict llama.cpp device guard.
export function flashDecoderBinding(device,gpus) {
  const matches=gpus.filter(g=>g.id===device.deviceId);
  const [card]=matches;
  if(!device.coordinator||matches.length!==1||card.type!=='GPU'||!card.name||
    !pciAddress(device.pci)||pciAddress(card.deviceId)!==pciAddress(device.pci))
    throw Error('Invalid Flash coordinator GPU binding');
  return {strictDevice:card.id,card:{name:card.name,deviceId:card.deviceId}};
}

// Only opt-in capacity trials take a token prefix. Normal requests retain
// their complete input and stop at the model's natural end of generation.
export function flashPrefix({outputTokens,fillContextFromPrefix=false},context) {
  if(typeof fillContextFromPrefix!=='boolean'||!Number.isInteger(outputTokens)||
     outputTokens<(fillContextFromPrefix?5:2)||outputTokens>4096||outputTokens>=context)
    throw Error('Invalid Flash output budget or prefix setting');
  return fillContextFromPrefix?context-outputTokens:undefined;
}

export function flashCoverage(report,session,prefixCheck) {
  const {promptTokens,generatedTokens}=report;
  const used=promptTokens+generatedTokens;
  if(report.k!==session.mtpDepth||report.method!=='mtp'||!Number.isSafeInteger(used)||used>session.context)
    throw Error('Invalid Flash MTP coverage');
  if(prefixCheck!==undefined) validatePrefixes(report,prefixCheck);
  return {context:session.context,promptTokens,generatedTokens,used,evaluatedPositions:used-1,
    filled:used===session.context,mtpDepth:session.mtpDepth,drafted:report.drafted,accepted:report.accepted,
    mtpExercised:report.drafted>0,checkpoints:report.prefixes?.length??0};
}

// The private decoder pipe lives as long as the process. Only a native
// boundary can end a resident request. A closed pipe is an error, even if
// the peer has acknowledged all the frames so far.
const boundary=Buffer.alloc(16);
boundary.write('FLE1');
export function flashRequestReader(read) {
  return async (bytes,header=false)=>{
    const data=await read(bytes,header);
    if(!data) throw Error('Resident Flash pipe closed before request boundary');
    return header&&data.equals(boundary)?null:data;
  };
}

// beginReport reads the traffic counters through this exact links object.
// The decoder supplies only the private pipe reader for the current request.
export function forwardFlashDecoder(session,links,stages,{socket,readUp}) {
  links.readUp=readUp;
  return serveFlashHop(session,0,links,stages,{pipe:socket});
}

// The draft model uses other shaders past 2,048 positions. Without this prefix
// their first use stops a request, on some drivers for more than half a minute.
export function automaticWarmPrefix(config,{context,rollback,rows=8}) {
  // The native prefill starts at prefix - rows. Put the entire tile on
  // the long-context side, including the 16-row configuration.
  const longWarmPrefix=2048+rows;
  if(config.warmPrefix!==undefined||config.warmup===false||config.fillContextFromPrefix||
     context-gpuWarmReserve(rollback)<longWarmPrefix) return config;
  return {...config,warmPrefix:longWarmPrefix};
}

export function flashCoordinatorOptions(config,session,binding,workers,gpus) {
  const {warmup=true,warmPrefix=0,coordinatorBackend='vulkan',draftKernels='ggml'}=config;
  if(typeof warmup!=='boolean'||!Number.isSafeInteger(warmPrefix)||warmPrefix<0||
     (warmPrefix&&(!warmup||warmPrefix<=2048||warmPrefix>session.context-gpuWarmReserve(session.rollback))))
    throw Error('Invalid Flash warm-up configuration');
  if(coordinatorBackend!=='cuda'&&draftKernels!=='ggml')
    throw Error('Native draft kernels require a CUDA coordinator');
  const cuda=coordinatorFor(binding.strictDevice,workers,gpus,{...process.env,
    MOENET_COORDINATOR:coordinatorBackend,MOENET_CUDA_DRAFT:draftKernels});
  localCoordinatorRows(coordinatorBackend,session.rows,session.pipeline);
  return {...binding,cuda,warmup,warmPrefix};
}

async function openFlashDecoder({decoderBin,modelDir,threads=2},session,manifest,binding,prefixCheck,loadOnly,resident,signal) {
  const key=randomBytes(16).toString('hex'),pipe='\\\\.\\pipe\\moenet-'+randomBytes(16).toString('hex');
  const bridge={key,pipe,segments:true,compact:true,chain:true};
  const cluster={bridge,depth:session.pipeline,begin(){},end(){}};
  const inputs={flash:''},joined=Promise.withResolvers();
  joined.promise.catch(()=>{});
  // The process can outlive a request. `live.observe` belongs to the current one.
  const live={};
  let decoder,connection;
  const server=createServer({allowHalfOpen:true},async socket=>{
    if(connection) return socket.destroy();
    connection=socket;
    socket.on('error',()=>{});
    try {
      const read=flashPipeReader(socket);
      if(!timingSafeEqual(await limit(read(32),30000),Buffer.from(key))) throw Error('Bad Flash pipe identity');
      server.close();
      joined.resolve({socket,readUp:resident?flashRequestReader(read):read});
    } catch(e) {socket.destroy();joined.reject(e);}
  });
  server.on('error',e=>joined.reject(e));
  async function close() {
    joined.reject(Error('Flash decoder closed'));
    connection?.destroy();
    if(server.listening) server.close();
    await decoder?.close();
  }
  // A worker disconnect after success must not kill the decoder. Only
  // subscribe to this request's cancellation while the process starts.
  const startup=new AbortController(),cancel=()=>startup.abort();
  signal?.throwIfAborted();
  signal?.addEventListener('abort',cancel,{once:true});
  try {
    if(!loadOnly) {server.listen(pipe);await once(server,'listening');}
    decoder=await openDecoder(join(modelDir,manifest.spine.file),threads,cluster,
      join(modelDir,manifest.mtp.file),inputs,session.context,{
        ...binding,pipeline:session.pipeline,returnHead:true,prefixCheck,signal:startup.signal,
        maxDraft:session.rollback,rows:session.rows,flashBin:decoderBin,flashResident:!!resident,observe:line=>live.observe?.(line),
        headLimit:manifest.mtp.bytes,longCheck:true});
    if(resident) decoder.closed.then(resident.fail);
    return {decoder,live,close,async request(prompt,cap,connect,stages) {
      const {links,active}=await connect();
      inputs.flash=prompt;
      try {
        // The first batch can be what opens the pipe. Start forwarding and
        // decoding together and require both the report and the TLS drain.
        const forwarding=joined.promise.then(pipe=>forwardFlashDecoder(active,links,stages,pipe));
        const inference=decoder.run('flash',cap,session.mtpDepth,{}).then(async report=>{
          if(!resident) await decoder.close();
          return report;
        }).catch(e=>{throw Object.assign(e,{part:'decoder'});});
        const [report,route]=await Promise.all([inference,forwarding]);
        if(route.frames!==Math.ceil(report.promptTokens/session.rows)+report.steps.length)
          throw Error('Incomplete Flash prefill or generation frame count');
        return {report,route,coverage:flashCoverage(report,session,prefixCheck)};
      } finally {inputs.flash='';}
    }};
  } catch(e) {await close();throw e;}
  finally {signal?.removeEventListener('abort',cancel);}
}

async function decode(config,session,manifest,connect,stages,local,budgets,binding,signal,resident,recorder) {
  const {prompt,outputTokens,decoderBin}=config;
  const loadOnly=connect===null;
  const prefixCheck=loadOnly?undefined:flashPrefix(config,session.context);
  if(process.platform!=='win32'||!decoderBin||(!loadOnly&&(typeof prompt!=='string'||!prompt.trim()||
     /[\r\n\0]/.test(prompt)||Buffer.byteLength(prompt)>16*2**20||
     prompt!==Buffer.from(prompt).toString('utf8'))))
    throw Error('Expected a single-line Windows Flash prompt and 2 to 4096 output positions');
  const loading=performance.now();
  const opened=resident?.engine??await openFlashDecoder(config,session,manifest,binding,prefixCheck,loadOnly,resident,signal);
  if(resident&&!resident.engine) {
    resident.engine=opened;
    resident.cleanup.push(opened.close);
  }
  const {decoder,live}=opened;
  // The decoder says how long the prompt is when it has read it.
  live.observe=recorder&&(line=>{
    const read=/^MOENET_PREFILL (\d+)\/(\d+)$/.exec(line);
    if(read) {if(read[1]===read[2]) recorder.set({promptTokens:Number(read[2])});}
    else if(/^MOENET_GPU_(SHADERS|GRAPH) /.test(line)) recorder.line(0,line);
  });
  try {
    const allocations=flashAllocations(local,stages,budgets,decoder);
    allocations[0].computeBytes=decoder.computeBytes;
    allocations[0].mtpRows=decoder.mtpRows;
    if(recorder) describeDecoder(recorder,decoder,allocations[0]);
    const decoderReadyMs=Math.round(performance.now()-loading);
    const coordinator={backend:binding.cuda?'cuda':'vulkan',device:binding.cuda?.device??binding.strictDevice,
      ...(decoder.coordinatorRows>16&&{coordinatorRows:decoder.coordinatorRows,targetMicroRows:decoder.targetMicroRows,mtpRows:decoder.mtpRows}),
      draftKernels:binding.cuda?.draftKernels??'ggml',overlap:!!binding.cuda?.overlap,sha256:decoder.sha256,
      warmup:decoder.warmup,warmupBatches:decoder.warmupBatches,warmPrefix:decoder.warmupPrefix,
      warmupMs:resident?.requests?0:decoder.warmupMs};
    return {allocations,coordinator,...(recorder&&{decoderReadyMs}),...(!loadOnly&&await opened.request(prompt,outputTokens,connect,stages))};
  } finally {
    live.observe=undefined;
    if(!resident) await opened.close();
  }
}

// A capacity run that ended early. Its report is still worth reading.
export const flashShort=(config,{coverage})=>config.coordinator&&config.fillContextFromPrefix&&(!coverage.filled||!coverage.mtpExercised)?
  'Flash did not exercise MTP across the requested capacity. The partial report is diagnostic only.':undefined;

// `observed` is the recorder of the session and the number of the site's first card.
function observeStages(stages,observed) {
  for(const [i,s] of stages.entries()) s.begin?.(observed&&(line=>observed.recorder.line(observed.first+i,line)),
    observed&&{recorder:observed.recorder,index:observed.first+i,get promptTokens(){return observed.promptTokens;}});
}

// The stages of one session. They can outlive it: a frame that is still being computed
// finishes first, because the native worker can't drop one. A stage that failed once
// is never used again.
export function turn(stages,broken,observed) {
  const busy=new Set();
  let over=false;
  observeStages(stages,observed);
  return {
    stages:stages.map(s=>({id:s.id,handsOn:s.handsOn,joining:s.joining,async forward(frame,info) {
      if(over) throw Error('The Flash session is over');
      broken.signal.throwIfAborted();
      const job=s.forward(frame,info);
      busy.add(job);
      try {return await job;} catch(e) {broken.abort(e);throw e;} finally {busy.delete(job);}
    },invalidate(error) {broken.abort(error);}})),
    async settle() {
      over=true;
      await limit(Promise.all(busy),deadline).catch(e=>broken.abort(e));
    }
  };
}

// `path` is the connection of an enrolled worker. Without it the site dials and
// listens as its own settings say. With `again` such a worker keeps its loaded stages
// after a session. It gets the outcome and returns the next connection, or nothing.
export async function runFlashSite(config,snapshot,options,dependencies={}) {
  const recorder=dependencies.path?.recorder;
  try {return await admitted(config,snapshot,options,dependencies);} catch(e) {
    // Only a request that ended before the handshake is still open here.
    if(recorder?.open) await failedAlone(recorder,e);
    throw e;
  }
}
async function admitted(config,snapshot,options,dependencies) {
  const {pool,owner}=dependencies;
  if(!pool) return runSite(config,snapshot,options,dependencies);
  const {session}=flashRoute(snapshot,options);
  const {resident=true}=config;
  if(!owner||!dependencies.path||config.site!==session.sites[0].id||typeof resident!=='boolean')
    throw Error('Invalid Flash coordinator reservation');
  // Route identity binds layer ownership, but two snapshots with the same
  // ownership can impose different local memory ceilings.
  const tile=localCoordinatorRows(config.coordinatorBackend,session.rows,session.pipeline);
  const key=flashReservationKey(owner,session,tile>16?{...config,coordinatorRows:tile}:config,snapshot.sites[0]);
  return pool.use(owner,key,resident,
    slot=>runSite(config,snapshot,options,dependencies,resident?slot:undefined),
    session.relay?Object.values(config.workers):undefined);
}

async function runSite(config,snapshot,options,{path,paths,preparePeers,qualification,again,loadOnly=false,verify=verifyFlashSite,probe=flashProbe,open=openStage,confine=open===openStage?confineStage:async s=>s,drive=decode},resident) {
  const {plan,session}=flashRoute(snapshot,options);
  const index=session.sites.findIndex(s=>s.id===config.site);
  if(index<0) throw Error('This site has no assigned Flash stages');
  const tile=index===0?localCoordinatorRows(config.coordinatorBackend,session.rows,session.pipeline):session.rows;
  const workspace=coordinatorScratchBytes('flash',session.context,tile);
  const promptTokens=!loadOnly&&index===0?flashPrefix(config,session.context):undefined;
  const local=plan.devices.filter(d=>d.site===config.site);
  hashThreads(config.hashThreads);
  if(path) {
    if((!session.relay&&session.sites.length!==2)||config.listen||config.next)
      throw Error('An enrolled Flash route has two sites or an approved relay and no TLS endpoints of its own');
    if(session.relay&&!index&&(!Array.isArray(paths)||paths.length!==session.sites.length-1||paths[0]!==path||
       new Set(paths.map(p=>p.socket)).size!==paths.length)) throw Error('Missing or duplicate enrolled Flash connections');
  } else if(session.relay&&!loadOnly) {
    throw Error('A Flash relay requires enrolled workers and the registration server');
  } else if(!loadOnly&&(Boolean(config.listen)!==(index>0)||Boolean(config.next)!==(index+1<session.sites.length)))
    throw Error('Incorrect TLS endpoints for this position');
  for(const peer of loadOnly?[]:[config.listen,config.next]) {
    if(/^(linux|coordinator)\.moenet\.test$/i.test(peer?.clientName??peer?.servername)&&!peer.peerSha256)
      throw Error('Pin the exact Flash peer certificate for a shared name');
  }
  const signal=paths?AbortSignal.any(paths.map(p=>p.signal)):path?.signal,recorder=path?.recorder;
  const times={preflightMs:performance.now()};
  if(recorder) recorder.joinedBatches=session.prefill===1;
  if(index===0) recorder?.begin('setup');
  const checkLink=()=>{
    for(const p of paths??(path?[path]:[])) {
      p.signal?.throwIfAborted();
      if(p.socket.destroyed) throw Error('GPU site connection closed');
    }
  };
  checkLink();
  // Reuse only the already checked, loaded allocation. Its VRAM is no
  // longer free. Every changed binding or budget requires fresh admission.
  const stages=resident?.loaded?.stages??[],broken=new AbortController(),observed=recorder&&{
    recorder,first:plan.devices.indexOf(local[0]),
    // Each resident request has a fresh enrolled path. Its hint arrives
    // during connect(), after the stages are attached but before frame 1.
    get promptTokens(){return index?path?.expertTokens:promptTokens;}
  };
  const reused=!!resident?.loaded;
  let {manifest,budgets,binding,workers,gpus,loadMs=[]}=resident?.loaded??{};
  let specs=[];
  if(!reused) {
    manifest=await verify(config.modelDir,session,index,signal,config.hashThreads);
    checkLink();
    let inventory,caps;
    ({workers,gpus,inventory,caps}=await probe({...config,devices:local.map(d=>d.deviceId)},index===0,signal));
    budgets=checkFlashBudget(local,workers,gpus,inventory,caps,workspace,config.plannedCudaRows===tile);
    await checkFlashQualification({config,workers,gpus,signal,qualification});
    if(index===0) binding=flashCoordinatorOptions(config,session,flashDecoderBinding(local[0],gpus),workers,gpus);
    // For MOENET_EXPERT_PLACEMENT, which a private route does not take.
    if(plan.expertMoves.some(m=>m.site===config.site&&m.set===undefined))
      console.error('Expert route on '+config.site+' '+expertRouteRevision(plan,session,config.site,workers));
    specs=local.map(d=>flashStageSpec(plan,session,d,workers,manifest,config.modelDir,config.threads,
      budgets.get(d.id)-(d.coordinator?workspace:0)));
    specs=await Promise.all(specs.map(s=>confine(s,{bin:config.bin,signal})));
  }
  const mode=handoffMode();
  const neighbours=new Neighbours(mode,flashCodec.wireSize(session.rows,false,'float32')-16,specs.map(s=>s.blocks[0]));
  let listener,up,down,active,result,problem,peerHops;
  times.routeStartupMs=performance.now();
  times.preflightMs=times.routeStartupMs-times.preflightMs;
  if(recorder) recorder.phase='load';
  try {
    // Start from the tail. Only open a listener after all local GPUs are ready.
    for(const [i,spec] of specs.entries()) {
      checkLink();
      const move=plan.expertMoves.find(m=>m.from===local[i].id);
      // Losing a loaded worker while another card starts or waits must also
      // withdraw the site's reservation and wake the handshake reader.
      const onExit=path&&index?()=>{
        const error=blame(Error('The Flash stage on '+local[i].id+' stopped'),observed?.first+i);
        broken.abort(error);
        // During a request the other site is told first.
        if(path.shared&&path.abort) path.abort(error);
        // The report has its own time limit, and `broken` unloads the cards after it.
        else if(!path.reporting) path.socket.destroy();
      }:resident?.fail;
      const start=performance.now();
      const stage=await neighbours.open(i,handoff=>open(config.bin,spec,session,local[i],move,signal,onExit,handoff));
      stages.push(stage);
      resident?.cleanup.push(async()=>{
        if(await stage.close()!==0) throw Error('Flash stage exit failed');
      });
      loadMs.push(Math.round(performance.now()-start));
    }
    // A reused site is a coordinator with its one card, so it has no neighbours here.
    const handovers=await joinStages(stages,mode);
    times.routeStartupMs=performance.now()-times.routeStartupMs;
    if(recorder&&resident) recorder.set({resident:true,request:resident.requests+1,reused});
    if(recorder) describeFlash(recorder,{config,plan,session,manifest,local,workers,gpus,stages,loadMs,handovers});
    checkLink();
    const allocations=flashAllocations(local,stages,budgets);
    if(resident) {
      resident.loaded={manifest,budgets,binding,stages,workers,gpus,loadMs};
      for(const stage of stages) stage.begin?.();
    }
    if(loadOnly) {
      // Exercise the real startup and memory checks without contacting a
      // neighbour, registering a listener or passing any token to the model.
      result=index===0?await drive(config,session,manifest,null,stages,local,budgets,binding):{allocations};
      return {...result,loadOnly:true,context:session.context,mtpDepth:session.mtpDepth,
        fingerprint:session.fingerprint,transferredBytes:0};
    }
    if(config.listen) {
      // The port can be open to the internet for up to an hour with the model
      // loaded, so a stranger's connection must not end the wait.
      let refused=0;
      listener=await listenChain(config.listen,{onRefused(error) {
        if(++refused<=10) console.error('Refused a connection before the predecessor: '+(error.code??error.message)+(refused===10?'. Further ones are not shown':''));
      }});
      console.error('Flash site listening for its authenticated predecessor');
      up=await limit(listener.accept(),3600000);
    }
    // When all handshakes are over, before the first frame.
    const observe=async links=>{
      if(!recorder) return;
      const all=paths??[path];
      if(!index) {
        observeStages(stages,observed);
        let told;
        // Every worker's connection waits for the same exchange before it closes.
        const before=error=>told??=(path.abort?.(error),shareFailure(all,recorder,error));
        for(const [i,p] of all.entries()) Object.assign(p,{site:i+1,before});
      }
      await beginReport(all,recorder,links,{index,sites:session.sites.length,rows:session.rows,formats:all.map(p=>flashLinkSession(session,p.kind).format)});
    };
    const connect=async()=>{
      if(path) {
        checkLink();
        await path.ready?.();
        if(paths) {
          for(const p of paths) p.used=true;
          // The workers have loaded. Complete every introduction before
          // switching any enrolled stream to the binary Flash handshake.
          peerHops=preparePeers?await preparePeers(session):session.sites.slice(2).map((s,i)=>({
            from:session.sites[i+1].id,to:s.id,mode:'relay',reason:'not-enabled'}));
          checkBorderLinks(session,peerHops);
          await probeFlashPaths(paths,session,peerHops,p=>flashLinkSession(session,p.kind).format,promptTokens);
          const relays=await Promise.all(paths.map(async(p,i)=>{
            await flashHandshake(session,0,null,p.socket,deadline,()=>p.read,i+1);
            p.begun=true;
            const hop=peerHops[i];
            return {socket:p.socket,read:p.read,format:flashLinkSession(session,p.kind).format,
              ...(hop?.mode==='direct'&&{direct:true,directFormat:hop.format})};
          }));
          active=flashLinkSession(session,path.kind);
          const links={relays,leave:error=>Promise.all(paths.map(p=>p.leave(error.part,error)))};
          await observe(links);
          return {active,links};
        }
        path.used=true;
        if(!index) await probeFlashPaths([path],session,[],p=>flashLinkSession(session,p.kind).format,promptTokens);
        if(index) up=path.socket;else down=path.socket;
      } else if(config.next) down=await dialChain(config.next);
      const links=await flashHandshake(session,index,up,down,...(path?[index?path.waitMs??flashWaitMs:undefined,()=>path.read,index]:[]));
      if(path?.peers) Object.assign(links,path.peers);
      if(index&&session.borders) {
        Object.defineProperty(links,'promptTokens',{get:()=>path?.expertTokens});
        links.borderTiming=side=>stages.at(side==='first'?-1:0).borderTiming?.(side);
      }
      if(path) path.begun=true;
      // Nobody measures a private link, so both ends keep the exact values there.
      active=path?flashLinkSession(session,path.kind):typeof session.format==='string'?session:{...session,format:'float32'};
      if(!path&&active!==session) console.error('Private link without a fixed format. Using float32');
      if(path&&!index) links.leave=error=>path.leave(error.part,error);
      await observe(links);
      return {links,active};
    };
    const linked=r=>{
      if(!path) return r;
      const links=(paths??[path]).map(p=>{
        const {class:kind,reason,rttMs}=p.link;
        return {class:kind,reason,rttMs,format:flashLinkSession(session,p.kind).format};
      });
      return {...r,link:links[0],...(paths&&{links,peerHops})};
    };
    if(!index) {
      const {decoderReadyMs,...done}=await drive(config,session,manifest,connect,stages,local,budgets,binding,signal,resident,recorder);
      result=linked(done);
      const short=flashShort(config,result);
      if(paths) {
        checkLink();
        if(short) await Promise.all(paths.map(p=>p.leave('decoder',Error(short))));
        else {
          const ok=relayCompletion(result.route.frames);
          await Promise.all(paths.map(p=>limit(send(p.socket,ok),deadline)));
        }
      }
      // A relay has already shared a failure when it withheld FLC2 above.
      // A two-site worker drained normally and still awaits the verdict.
      if(recorder&&!(paths&&short)) await shareReport(paths??[path],recorder,{...done,short,times:{...times,decoderReadyMs}});
    } else do {
      const {stages:own,settle}=turn(stages,broken,observed);
      let failure;
      result=undefined;
      try {
        const {links}=await connect();
        const route=await serveFlashHop(active,index,links,own);
        if(session.relay&&!(await limit(path.read(16),deadline)).equals(relayCompletion(route.frames)))
          throw Error('Missing Flash relay completion');
        result=linked({allocations,route});
        if(recorder) await answerFlash(path,recorder,links.finishEdges);
        await path?.drain();
      } catch(e) {failure=recorder?await reportFailure(path,recorder,e):e;}
      path?.closePeers?.();
      up?.destroy();
      if(again) await settle();
      if(broken.signal.aborted) throw broken.signal.reason;
      if(failure&&!again) throw failure;
      path=await again?.({failure,result:result&&{...result,fingerprint:session.fingerprint}},broken.signal);
      if(broken.signal.aborted) throw broken.signal.reason;
    } while(path);
  } catch(e) {problem=e;throw e;} finally {
    neighbours.close();
    up?.destroy();
    // Before its handshake a worker keeps waiting, so it needs no reason.
    const closePath=p=>problem?p.leave(problem.part,problem):p.shared&&recorder?p.finish():p.socket.destroy();
    const left=down&&path?closePath(path):down?.destroy();
    if(paths) await Promise.all(paths.filter(p=>p.used).map(closePath));
    await listener?.close();
    const exits=resident?[]:await Promise.all(stages.map(s=>s.close()));
    await left;
    if(result&&exits.some(code=>code!==0)) throw Error('A Flash stage did not exit cleanly');
  }
  return {...result,fingerprint:session.fingerprint};
}
