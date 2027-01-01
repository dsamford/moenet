// One Windows or Linux server accepts pinned enrollment and authenticated
// worker sessions. The control interface uses only a local IPC endpoint.
import {createServer as createTls,connect as tlsConnect} from 'node:tls';
import {connect as tcpConnect,createServer as createPipe,createConnection,isIP} from 'node:net';
import {createHash,randomBytes,X509Certificate} from 'node:crypto';
import {open,readFile,writeFile,mkdir,readdir,lstat,rename,unlink} from 'node:fs/promises';
import {existsSync} from 'node:fs';
import {execFileSync} from 'node:child_process';
import {once} from 'node:events';
import {setTimeout as pause} from 'node:timers/promises';
import {homedir,hostname,tmpdir} from 'node:os';
import {join,relative,resolve} from 'node:path';
import {createAuthority,createWorkerRequest,verifyWorkerRequest,approveWorker,installWorker} from './gpu-setup.mjs';
import {siteConfig,gpuPlan,gpuRows,gpuDraftMode,gpuDraftSelection,nanoCalibration,nanoVerifyRows,localVramLimits,chooseGpuLayout} from './gpu-plan.mjs';
import {qualitySuiteVersion,validateQualityCase} from './quality-cases.mjs';
import {runSite,nanoDecoderTarget,placementDevices,localWorkers,cardMarks,nativeLaunchGuard} from './gpu-sites.mjs';
import {chooseChain as rankChain,describeChain} from './gpu-chain-plan.mjs';
import {nanoAdmission,nanoOwner,nextNanoMessage,privateMode} from './private-nano.mjs';
import {loadResidentPricing,priceRoster} from './resident-planner.mjs';
import {nanoAssignment,offersNanoExact,offersNanoSplit,publicNanoPlacement} from '../runtime/wan/nano-split.mjs';
import {loadPrivateNano,planPrivateNano} from '../runtime/wan/nano-private-plan.mjs';
import {chainParts,machineOf,runChain} from './gpu-chain-session.mjs';
import {PeerSite,introduceMachines} from './gpu-peer-links.mjs';
import {introduceFlash,primeFlash,waitFlashPeers} from './flash-peer-links.mjs';
import {placementHistory} from '../runtime/wan/placement-topology.mjs';
import {confirmNanoRoute} from './gpu-chain-plan.mjs';
import {automaticProbe,flashDiscovery,receiveFlashAssignment} from './flash-discovery.mjs';
import {registrationFrames} from '../runtime/wan/flash-assignment.mjs';
import {chosenWorkers,isNative,layerTime,measuredLayers,peerWorkers,siteChoice,workerLabel,workerSummary} from '../runtime/wan/gpu-native.mjs';
import {requireTimings} from '../runtime/wan/gpu-cards.mjs';
import {testCards} from '../runtime/wan/gpu-selftest.mjs';
import {parseVramLimit} from '../runtime/wan/gpu-memory.mjs';
import {discoverLinuxGpus} from '../runtime/wan/gpu-discovery.mjs';
import {inventory,validateInventory,selectInventory,planInventory} from '../runtime/wan/elastic-pool.mjs';
import {ResidentMemory} from '../runtime/wan/resident-memory.mjs';
import {coordinatorRows as configuredRows} from '../runtime/wan/context.mjs';
import {draftKernels,decoderDirectory,cudaPrefillRows,localCoordinatorRows} from '../runtime/wan/cuda-coordinator.mjs';
import {reader} from '../runtime/wan/transport.mjs';
import {residentSettings,checkReuse,reviewResident,chooseAfterUnload,BalanceCooldown,reviewInventory} from './gpu-benchmark.mjs';
import {stageCap,stageContext,stages,maxStageOutput} from './native-long.mjs';
import {loadPrompt,reserveFor} from '../runtime/wan/own-prompt.mjs';
import {gpuPipeline,legacyPipeline,maxPipeline} from '../runtime/wan/lanes.mjs';
import {checkWindow,prefillOffer,prefillWindow,readOffer} from '../runtime/wan/prefill-capacity.mjs';
import {defaultRows,maxRows,maxGpuDraft,gpuWarmReserve} from '../runtime/wan/context.mjs';
import {send,limit} from '../runtime/wan/peer.mjs';
import {decoderPipelineLimit,mtp} from '../runtime/wan/decoder.mjs';
import {sendLayers,receiveLayers,prepareCache,sendLayerFiles,receiveLayerFiles,prepareLayerCache,heldLayers} from '../runtime/wan/gpu-transfer.mjs';
import {heldRange,layerFile,layerIndex,maxBoxes,maxCards,maxOffers,parseLayers} from '../runtime/wan/layer-files.mjs';
import {gpuModel,gpuProfiles,nativeExperts} from '../runtime/wan/gpu-model.mjs';
import {installRoot} from '../runtime/wan/gpu-bin.mjs';
import {agree,describeLink,ownView,peerLists,readView,siteBindings} from '../runtime/wan/link-class.mjs';
import {phaseFormats,packedFormats,peerFormats,negotiatedFormat} from '../runtime/wan/link-format.mjs';
import {frames,maxWorkerSlots,nanoReportSlots,reportFrame,spread} from '../runtime/wan/run-report.mjs';
import {RunReporter} from './gpu-report.mjs';
import {logHelperPressure} from '../runtime/wan/phase-costs.mjs';
import {automaticHistory} from '../runtime/wan/automatic-costs.mjs';
import {heartbeat} from '../runtime/wan/heartbeat.mjs';
import {lockWorker} from '../runtime/wan/worker-lock.mjs';
import {flashAlpn,flashDesk,flashWaitMs,enrolledLink} from '../runtime/wan/flash-enrolled.mjs';
import {requiresDirectBorder} from '../runtime/wan/border.mjs';
import {automaticWarmPrefix,flashProbe,flashRoute,flashShort,runFlashSite} from '../runtime/wan/flash-runtime.mjs';
import {qualifyFlashSite} from '../runtime/wan/flash-qualification.mjs';
import {flashResident} from '../runtime/wan/flash-resident.mjs';
import {enrolledFlashConfig,savedFlashLimits} from '../runtime/wan/flash-budget.mjs';
import {shareProtocol} from '../runtime/wan/model-share.mjs';
import {fetchDesk,shareModel} from './gpu-share.mjs';

const enroll='moenet-enroll/1',work='moenet-worker/1',cachedWork='moenet-cache/1',observed='moenet-observe/1';
const fresh=()=>randomBytes(16).toString('hex');
const sha=buf=>createHash('sha256').update(buf).digest('hex');
const workerId=r=>sha(Buffer.from(r.publicKey,'base64')).slice(0,16);
const json=async file=>JSON.parse(await readFile(file,'utf8'));
const pkg=await json(join(installRoot,'package.json'));
const windows=process.platform==='win32';
const home=windows?join(process.env.LOCALAPPDATA??homedir(),'Moenet'):join(homedir(),'.local','share','moenet');
export const defaultState=join(home,'trial');
export const defaultPort=pkg.moenet.registrationPort;
const serverName='coordinator.moenet.test',clientName='linux.moenet.test';
const pipeName=()=>join(windows?'\\\\.\\pipe':tmpdir(),'moenet-admin-'+fresh());
const tlsSettings={minVersion:'TLSv1.3',maxVersion:'TLSv1.3'};
const ttl=300000,residentIdleMs=300000;
// Both sites must offer it. Reports stay in the private state directory.
const runReports=(opts,state,peer,join=false,slots,onPhaseSample,prefill)=>opts['no-report']?undefined:
  {dir:resolve(state,'reports'),peer,join,version:pkg.version,...(prefill===1&&{joinedBatches:true}),slots:peer?slots:maxWorkerSlots,onPhaseSample};

async function privateDir(dir) {
  if(!existsSync(dir)) {
    await mkdir(dir,{recursive:true,mode:0o700});
    if(windows) {
      const sys=join(process.env.SystemRoot,'System32');
      const opts={encoding:'utf8',windowsHide:true};
      const sid=execFileSync(join(sys,'whoami.exe'),['/user','/fo','csv','/nh'],opts).match(/S-1-[0-9-]+/)?.[0];
      if(!sid) throw Error('Cannot identify private directory owner');
      execFileSync(join(sys,'icacls.exe'),[dir,'/inheritance:r','/grant:r','*'+sid+':(OI)(CI)F'],opts);
    }
  }
  const stat=await lstat(dir);
  if(!stat.isDirectory()||(!windows&&(stat.uid!==process.getuid()||(stat.mode&0o077))))
    throw Error('Use a private, user-owned state directory (0700)');
}

async function save(file,value) {
  const temp=file+'.'+fresh()+'.tmp';
  await writeFile(temp,JSON.stringify(value,null,2)+'\n',{mode:0o600,flag:'wx'});
  await rename(temp,file);
}

// Limits belong to the local operator, never to the remote enrollment.
export {parseVramLimit} from '../runtime/wan/gpu-memory.mjs';

async function operatorBudget(state,value,devices) {
  const file=join(state,'vram.local.json');
  const vramLimitBytes=value!==undefined?parseVramLimit(value):existsSync(file)?await json(file):{};
  localVramLimits({...devices,vramLimitBytes});
  if(value!==undefined) await save(file,vramLimitBytes);
  return Object.keys(vramLimitBytes).length?{vramLimitBytes}:{};
}

// Which peers are on a local network is this operator's own choice, saved here.
async function operatorPeers(state,opts) {
  const file=join(state,'links.local.json');
  const asked={local:opts['local-peer'],internet:opts['internet-peer']};
  const lists=peerLists(existsSync(file)?await json(file):{},asked);
  if(asked.local!==undefined||asked.internet!==undefined) await save(file,lists);
  return lists;
}

// A timing is the loaded cost per routed layer, per eight-row prefill batch,
// with an optional second one for 16 rows after a colon. Without it, a 16-row
// session places layers as if no timing was given.
// Require a complete local vector so unequal cards never mix units or guesses.
export function layerCosts(value,devices,rows=defaultRows) {
  if(value===undefined) return {};
  const costs={},larger={};
  for(const item of String(value).split(',')) {
    const m=/^(Vulkan\d+)=(\d+(?:\.\d+)?)(?::(\d+(?:\.\d+)?))?$/.exec(item);
    if(!m||!devices.includes(m[1])||Object.hasOwn(costs,m[1])||m.slice(2).some(x=>x!==undefined&&!(Number.isFinite(+x)&&+x>0)))
      throw Error('Invalid --layer-ms. Use Vulkan0=1.38,Vulkan1=1.38 or add 16-row costs, Vulkan0=1.38:1.8');
    costs[m[1]]=+m[2];
    if(m[3]!==undefined) larger[m[1]]=+m[3];
  }
  if(devices.some(d=>!Object.hasOwn(costs,d))) throw Error('Supply --layer-ms for all enrolled GPUs');
  if(rows===defaultRows) return costs;
  return devices.every(d=>Object.hasOwn(larger,d))?larger:{};
}

// Run before listening or connecting. Keep PCI identities and timing cache
// local. Only the costs selected for the request's row count cross the link.
async function siteTimes(state,workers,override,time,log) {
  if(override!==undefined||!workers?.length||!workers.every(isNative)) return override;
  const file=join(state,'layer-ms.local.json');
  const saved=existsSync(file)?await json(file):{};
  const measured=await measuredLayers(workers,saved,w=>{
    log('Measuring '+w.id+' ('+w.backend+' '+w.path+') once for 8 and 16 rows.');
    return time(w);
  });
  await save(file,{...saved,...measured.times});
  log('Automatic ms per routed layer for 8:16 rows '+measured.value);
  return measured.value;
}

// The linked reporter retains only this request's sample. Restrict it to
// the exact, ordered native route.
function measuredPrompt(placement,sample,rows) {
  if(sample?.rows!==rows||!Array.isArray(sample?.devices)||
     sample.devices.length!==placement.devices.length) return;
  for(const [i,d] of placement.devices.entries()) {
    const m=sample.devices[i];
    if(!isNative(d.worker)||!m||d.id!==m.id||
       placement.layerCounts[i]!==m.layers||!Number.isFinite(m.layerMs)||m.layerMs<=0) return;
  }
  return sample.devices.map(d=>d.layerMs);
}

export function residentCosts(placement,sample,rows,local) {
  if(placement?.policy!=='equal-stage-speed'||placement.devices.slice(local).some(d=>d.layerMs!==undefined)) return;
  return measuredPrompt(placement,sample,rows);
}

// Synthetic startup blocks can miss steady-state service costs, including
// the final card's tail. Require two complete, consecutive reports of the
// same placement. A noisy card cannot change the price of its neighbours.
export function confirmPromptCosts(placement,sample,rows,pending) {
  if(placement?.policy!=='all-layer-ms'||placement.expertMoves?.length) return {};
  const measured=measuredPrompt(placement,sample,rows);
  if(!measured) return {};
  const prior=pending?.placement===placement&&pending.rows===rows?pending.measured:undefined;
  let changed=false;
  const costs=placement.devices.map(({layerMs},i)=>{
    const a=prior?.[i],b=measured[i];
    if(!Number.isFinite(layerMs)||layerMs<=0||!a||
       Math.max(a,b)>1.10*Math.min(a,b)||
       !(Math.min(a,b)>1.10*layerMs||Math.max(a,b)<0.90*layerMs)) return layerMs;
    changed=true;
    return (a+b)/2;
  });
  return changed?{costs}:{pending:{placement,rows,measured}};
}

// Each target keeps its own split. The names of the first two are older.
const dirKey={mxfp4:'mxfp4Dir','mxfp4-q8':'mxfp4Q8Dir'};
const cacheDir=(saved,profile)=>profile==='iq2'?saved.dir:saved[dirKey[profile]]??saved.dir+'-'+profile;
// The head shared by the public files sits above their splits.
const defaultHead=({head},dir)=>head===gpuModel().head?join(home,'models',head.file):join(dir,head.file);


// Alpha.8 omitted batch limits. Alpha.9 added rows/depth but only supports
// fixed drafts. Never infer rollback support from the prefill width.
function peerLimits(batch) {
  if(batch===undefined) return {rows:defaultRows,depth:legacyPipeline,drafts:mtp.width,ahead:false};
  if(!Number.isSafeInteger(batch?.rows)||batch.rows<defaultRows||!Number.isSafeInteger(batch.depth)||batch.depth<1||
     (batch.drafts!==undefined&&(!Number.isSafeInteger(batch.drafts)||batch.drafts<mtp.width)))
    throw Error('Invalid worker batch limits');
  return {rows:batch.rows<maxRows?defaultRows:maxRows,depth:Math.min(batch.depth,maxPipeline),
    drafts:batch.drafts>=maxGpuDraft?maxGpuDraft:mtp.width,
    // Rollback over several batches, for a coordinator that doesn't wait for replies.
    ahead:batch.ahead===1};
}

const everyLayer=Array.from({length:28},(_,i)=>i);
const segmentSet=dir=>existsSync(join(dir,'manifest.json'));
const layerRange=parts=>parts.length?(parts[0]+1)+'-'+(parts.at(-1)+1):'none';
// The prompt and output that the first assignment of layers is planned for. A
// later run may choose any split that the files on both sites allow.
const assignmentRun={tokens:16384,outputCap:4096};

const beat=reportFrame(frames.beat);
const {put,get,flashWorker,flashServer}=registrationFrames(beat);
// Both ends classify the connection and tell each other the result. The
// coordinator measures the round trip for both.
const linkPings=5;
async function classifyLink(socket,read,site,codes,coordinator,saveTiming=false) {
  const times=[];
  let rttMs;
  if(coordinator) {
    for(let i=0;i<linkPings;i++) {
      const start=performance.now();
      await put(socket,{ping:i});
      if((await get(read)).pong!==i) throw Error('Wrong link answer');
      times.push(performance.now()-start);
    }
    rttMs=spread(times).p50;
  } else {
    for(let i=0;i<linkPings;i++) {
      if((await get(read)).ping!==i) throw Error('Wrong link question');
      await put(socket,{pong:i});
    }
  }
  const look=()=>ownView({...site,codes,localAddress:socket.localAddress,remoteAddress:socket.remoteAddress,rttMs});
  if(coordinator) {
    const own=look();
    await put(socket,{link:own,rttMs});
    return {...agree(own,readView((await get(read)).link)),rttMs,...(saveTiming&&{setupRtt:spread(times)})};
  }
  const theirs=await get(read);
  if(!Number.isFinite(theirs.rttMs)||theirs.rttMs<0) throw Error('Invalid link round trip');
  ({rttMs}=theirs);
  const own=look();
  await put(socket,{link:own});
  return {...agree(own,readView(theirs.link)),rttMs};
}
// How fast this connection is in each direction. TCP opens its window during the
// first transfers, so the best of a few counts, and the link can still be faster.
const probeBytes=2**20,probeRounds=3;
async function linkSpeed(socket,read,rttMs,coordinator) {
  const up=[],down=[],block=Buffer.alloc(probeBytes);
  for(let i=0;i<probeRounds;i++) {
    if(!coordinator) {
      const {speed}=await get(read);
      if(speed!==probeBytes) throw Error('Unexpected link speed test');
      await limit(read(speed),120000);
      await put(socket,{speed});
      await limit(send(socket,block),120000);
      continue;
    }
    const start=performance.now();
    await put(socket,{speed:probeBytes});
    await limit(send(socket,block),120000);
    if((await get(read,120000)).speed!==probeBytes) throw Error('Wrong link speed answer');
    const half=performance.now();
    await limit(read(probeBytes),120000);
    up.push(half-start-rttMs);
    down.push(performance.now()-half);
  }
  const rate=ms=>Math.round(probeBytes*8/1000/Math.max(Math.min(...ms),.1)*10)/10;
  return coordinator?{upMbps:rate(up),downMbps:rate(down)}:undefined;
}
function socketOptions(socket) {
  socket.on('error',()=>{});
  socket.setNoDelay(true);
  socket.setKeepAlive(true,20000);
}
function describe(r) {
  return {id:workerId(r),hostname:r.hostname,devices:r.linuxDevices};
}
const format=e=>String(e.message??e).replace(/[\x00-\x1f\x7f-\x9f]/g,' ').slice(0,300);
async function credentials(dir,role) {
  const [key,cert,ca]=await Promise.all([role+'.key',role+'.crt','ca.crt'].map(f=>readFile(join(dir,f))));
  return {key,cert,ca};
}

export async function control(state,message) {
  const {pipe,token}=await json(join(state,'control.json')).catch(()=>{throw Error('No running server in '+state);});
  const socket=createConnection(pipe);
  socket.on('error',()=>{});
  try {
    await limit(once(socket,'connect'),4000);
    await put(socket,{...message,token});
    const result=await get(reader(socket),45000);
    if(result.error) throw Error(result.error);
    return result.value;
  } finally {socket.destroy();}
}

// PowerShell may write a byte order mark.
const localJson=async file=>JSON.parse((await readFile(file,'utf8')).replace(/^\uFEFF/,''));
export function approveFlash(session,config,coordinator) {
  const index=session.sites.findIndex(s=>s.id===config.site);
  if(index<0||config.coordinator!==coordinator||coordinator!==(index===0)) throw Error('Incorrect site or coordinator role');
  if(config.approvedFingerprint!==session.fingerprint) throw Error('The site has not approved this route fingerprint');
}

const flashReporter=(state,site,sites,peer,log)=>{
  const {dir,version}=runReports({},state,peer);
  return new RunReporter({dir,version,peer,site,sites,role:site?'worker':'coordinator',slots:maxWorkerSlots,print:true,log});
};

// Each follow-up is a new request with fresh connections. One successful
// relay run normally resets a failed direct link. A shared border may never
// travel on the relay, so its participants always negotiate peers again.
export function flashWorkerLinks(session,index,peerLinks,profile=process.env.MOENET_EXPERT_PROFILE) {
  const required=requiresDirectBorder(session,index,peerLinks);
  let forceRelay=false;
  return {
    required,promptHint:required||Boolean(profile),
    get offer(){return peerLinks===true&&!forceRelay;},
    finish({result,failure},peers) {
      if(failure&&peers&&!required) forceRelay=true;
      if(result) forceRelay=false;
    }
  };
}

// The worker's side of a Flash session. It needs an enrollment and nothing else:
// same coordinator, port and certificate as for Nano. Loading takes minutes, so with
// `keep` the cards stay loaded when a request ends or the connection is lost. The
// worker then registers again with the same route, until `signal`, a failed stage or
// an hour without a request ends it. `onResult` gets the outcome of each request.
export async function joinFlash({state=defaultState,config,snapshot,options,keep=false,signal,onResult,reports=true},{run=runFlashSite,beating,lock,marks=cardMarks,log=console.error,waitMs=flashWaitMs,retryMs=1000,peerOptions}={}) {
  const {session,plan}=flashRoute(snapshot,options);
  approveFlash(session,config,false);
  if((!session.relay&&session.sites.length!==2)||config.listen||config.next)
    throw Error('The registration port serves a Flash route of two sites or an approved relay, without private endpoints');
  const site=session.sites.find(s=>s.id===config.site),version=session.relay?2:1;
  if(config.peerLinks!==undefined&&typeof config.peerLinks!=='boolean') throw Error('Expected boolean peerLinks');
  const links=flashWorkerLinks(session,session.sites.indexOf(site),config.peerLinks);
  if(config.peerLinks&&(!session.relay||session.sites.length<3)) throw Error('Flash peer links need two or more enrolled remote sites');
  if(!config.peerLinks&&(config.peerAddress!==undefined||config.peerListen!==undefined)) throw Error('Flash peer addresses need --peer-links');
  const {request,host,port,pin}=await json(join(state,'enrollment.json')).catch(cause=>{throw Error('Enroll this machine first, as for Nano',{cause});});
  let notified=false;
  const unlock=await lockWorker(state,'Flash',{log,...lock});
  const ended=()=>signal?.aborted;
  let path,ownMarks,requests=0,finished=0,closed=0,idleFrom,released=false;
  // During a request the coordinator is told first, and both sites save a report.
  const stop=()=>path?.shared&&path.abort?path.abort(Error('GPU run stopped')):path?.socket.destroy();
  signal?.addEventListener('abort',stop);
  const recorder=reports?flashReporter(resolve(state),session.sites.indexOf(site),session.sites.length,true,log):undefined;
  async function register(until=signal) {
    const id=workerId(request),operator={bindings:{},peers:await operatorPeers(state,{})};
    const peerConfig=config.peerLinks&&{id,site:operator,mesh:true,address:config.peerAddress,listen:config.peerListen,
      observe:async localPort=>observePort({host,port},pin,await credentials(join(state,'worker-tls'),'linux'),localPort),...peerOptions};
    if(peerConfig&&!notified) {log(new PeerSite(peerConfig).notice());notified=true;}
    // While reconnecting, path still names the previous connection. Cancel the
    // new socket even in TLS setup, before the first registration reply arrives.
    const keys=await credentials(join(state,'worker-tls'),'linux');
    until?.throwIfAborted();
    const pending=new AbortController(),cancel=()=>pending.abort();
    until?.addEventListener('abort',cancel,{once:true});
    let socket,read;
    try {
      ({socket,read}=await dial({host,port,signal:pending.signal},pin,keys,false,undefined,undefined,flashAlpn).catch(cause=>{
        throw /application.protocol/i.test(cause.message+cause.code)?Error('The coordinator does not support Flash on its registration port',{cause}):cause;
      }));
      ownMarks??=await marks({boundCards:site.cards},pin);
      closed++;
      await put(socket,{id,site:config.site,fingerprint:session.fingerprint,version,marks:ownMarks,
        ...(recorder&&{report:1,startupProbe:1,...(links.promptHint&&{expertFrames:1,expertPrompt:1})}),...(links.offer&&{peerLinks:1,mesh:1})});
      const {accepted,reason,version:agreed,peerLinks,report,startupProbe}=await get(read);
      closed=0;
      if(accepted!==true) throw Error('Refused by the coordinator. '+String(reason??'').slice(0,300));
      if(agreed!==version) throw Error('Incompatible Flash enrollment protocol');
      if(peerLinks!==undefined&&(!links.offer||peerLinks!==1)) throw Error('Unrequested Flash peer negotiation');
      if(links.required&&peerLinks!==1) throw Error('A border layer requires --peer-links on the Flash coordinator');
      const shared=Boolean(recorder)&&report===1;
      if(startupProbe!==undefined&&(!shared||startupProbe!==1)) throw Error('Unrequested Flash startup probe');
      const link=await classifyLink(socket,read,operator,[pin,pin.slice(0,16)],false);
      until?.throwIfAborted();
      log('Link to the coordinator: '+describeLink(link)+'.'+(idleFrom===undefined?' Loading the cards.':''));
      path=enrolledLink({socket,read,link,beat,beating,shared,startupProbe:startupProbe===1,ready:async()=>{
        await put(socket,{ready:true});
        idleFrom??=performance.now();
        path.waitMs=Math.max(1,idleFrom+waitMs-performance.now());
        log('Ready. Waiting for the coordinator to start.');
        if(peerLinks===1) await waitFlashPeers(path,session,session.sites.indexOf(site),peerConfig,log);
      }});
      if(shared&&links.promptHint) path.expertContext=session.context;
      path.recorder=recorder;
      return path;
    } catch(e) {socket?.destroy();throw e;}
    finally {until?.removeEventListener('abort',cancel);}
  }
  async function again({result,failure},broken) {
    path.closePeers?.();
    links.finish({failure,result},path.peers);
    if(path.begun||idleFrom===undefined) idleFrom=performance.now();
    if(path.begun) recorder?.set({request:++requests+1,reused:true});
    if(result) {
      finished++;
      // A full disk is no reason to unload the cards.
      try {await onResult?.(result,finished);}
      catch(e) {log('No report for request '+finished+'. '+format(e));}
    }
    if(ended()) return;
    if(failure?.final) {
      log(failure.message+'. Unloading the cards.');
      if(failure.farewell==='revoked') throw failure;
      released=true;
      return;
    }
    const left=Math.max(0,Math.ceil(idleFrom+waitMs-performance.now()));
    if(left) log((result?'Finished request '+finished+'.':'The connection to the coordinator ended. '+format(failure)+'.')+' The cards stay loaded. Registering again.');
    const timeout=AbortSignal.timeout(left),until=AbortSignal.any([broken,timeout,...(signal?[signal]:[])]);
    let said;
    for(let wait=result?0:retryMs;;wait=Math.min(Math.max(retryMs,2*wait),15*retryMs)) {
      await pause(wait,undefined,{signal:until}).catch(()=>{});
      if(ended()||broken.aborted) return;
      if(timeout.aborted||performance.now()-idleFrom>=waitMs) {
        log('No request for '+Math.round(waitMs/60000)+' minutes. Unloading the cards.');
        return;
      }
      try {return await register(until);} catch(e) {
        if(until.aborted) continue;
        // Connected and closed without an answer: this enrollment is no longer valid.
        if(closed>=5) throw Error('The coordinator no longer accepts this worker',{cause:e});
        const now=format(e);
        if(now!==said) log('Not registered yet. '+now+'. Trying again.');
        said=now;
      }
    }
  }
  try {
    config=enrolledFlashConfig(config,plan,await savedFlashLimits(state));
    const qualification=await qualifyFlashSite({config,plan,state,signal,probe:flashProbe,log});
    await register();
    const result=await run(config,snapshot,options,{path,qualification,...(keep&&{again})});
    if(!keep) return result;
    if(!finished&&!released&&!ended()) throw Error('No Flash request was finished');
    return {finished};
  } catch(e) {
    // Ctrl+C in a terminal reaches the native workers too.
    if(keep&&ended()) return {finished};
    throw e;
  } finally {
    signal?.removeEventListener('abort',stop);
    path?.closePeers?.();
    path?.socket.destroy();
    await recorder?.close();
    await unlock();
  }
}

// Offering capacity authorizes just this enrolled coordinator to choose the
// subset that fits. Local trust settings and the worker lock stay on this host.
export async function connectFlash({state=defaultState,config,signal,keep=true,reports=true,onResult},hooks={}) {
  const {probe=flashProbe,log=console.error,beating}=hooks;
  if(!config||config.coordinator!==false||!config.site||config.listen||config.next||config.approvedFingerprint)
    throw Error('Automatic Flash requires local worker settings without a fixed route');
  const {request,host,port,pin}=await json(join(state,'enrollment.json')).catch(()=>{throw Error('Enroll this worker first');});
  const unlock=await lockWorker(state,'Flash capacity',{log,...hooks.lock});
  let socket,assignment;
  try {
    const inventory=await automaticProbe(config,state,probe,signal);
    // Qualify the real card before advertising it. Cache hits are tied to
    // this device, bin directory, driver and the exact tested binaries.
    const plan={devices:inventory.devices.map(d=>({...d,site:config.site,deviceId:d.id}))};
    await qualifyFlashSite({config,plan,state,signal,probe,log});
    signal?.throwIfAborted();
    const keys=await credentials(join(state,'worker-tls'),'linux');
    const link=await dial({host,port,signal},pin,keys,false,undefined,undefined,flashAlpn);
    socket=link.socket;
    assignment=await receiveFlashAssignment({config,state,id:workerId(request),...link,inventory,probe,signal,log,
      ...flashWorker(link),beat,beating});
  } finally {socket?.destroy();await unlock();}
  const {snapshot,options,fingerprint}=assignment;
  const assigned={...config,approvedFingerprint:fingerprint};
  if(snapshot.sites.length===2) assigned.peerLinks=false;
  return joinFlash({state,config:assigned,snapshot,options,keep,signal,onResult,reports},hooks);
}

export async function startServer(opts,{offerWindow=prefillOffer,pipelineLimit=decoderPipelineLimit,modelRoot=join(home,'models','phase0'),sendFiles=sendLayers,sendLayer=sendLayerFiles,run=runSite,probe:probeHook,prepare=prepareCache,prepareLayers=prepareLayerCache,resolveLocal=localWorkers,marks=cardMarks,testLocal=testCards,readPrompt=loadPrompt,beating,runFlash=runFlashSite,flashProbe:probeFlash=flashProbe,time=layerTime,log=console.log}={}) {
  const model=gpuModel(opts.profile),{id:profile}=model;
  const pricing=await loadResidentPricing(opts['resident-experts']);
  const nanoHistory=placementHistory(),flashHistory=placementHistory();
  const nanoPhases=automaticHistory();
  const splitPricing=!!pricing.nano?.plan.splits.length;
  // A finished layout with digests replaces the planner for Nano. There is no fallback.
  const privateNano=loadPrivateNano(opts['private-experts'],model);
  if(privateNano&&pricing.nano) throw Error('Use --private-experts or the Nano part of --resident-experts, not both');
  if(privateNano&&!nativeExperts(profile)) throw Error('--private-experts requires --profile mxfp4 or mxfp4-q8');
  const autoPrivate=privateMode(opts['private-placement'],profile,privateNano,pricing.nano);
  const exactPricing=pricing.nano?.plan.exact??privateNano??autoPrivate;
  if(pricing.nano&&(!model.tail||pricing.nano.plan.modelSha256!==model.sha256))
    throw Error('Resident Nano calibration requires the same MXFP4 model digest as --profile');
  function calibratedNano(sites,{rows,draftMode,policy,tokens,prefill,depth},options) {
    if(privateNano||autoPrivate||pricing.nano&&!options.expertPlan||
       !nativeExperts(profile)||opts['layer-ms']!==undefined||opts['no-report']) return {};
    // Remote summaries omit PCI. Use the existing ordered card marks
    // locally, or restrict observations to this connection without them.
    const bound=sites.map(s=>{
      if(s.id==='coordinator') return {...s,binding:[s.id,resolved.map(d=>d.pci)]};
      const current=live.get(s.id);
      const marks=current.marks?.length===s.devices.length?current.marks:(current.phaseBinding??=fresh());
      return {...s,binding:[s.id,marks]};
    });
    return nanoCalibration(nanoPhases,bound,{profile,digest:model.sha256,rows,tokens,draftMode,policy,prefill,depth},{...options,partial:true});
  }
  function chainPricing(local,machines,rows,draftMode,policy) {
    if(!pricing.nano) return {};
    const sites=[local,...machines].map(m=>({id:m.id,devices:m.cards}));
    return {expertPlan:priceRoster(pricing.nano,model.sha256,sites,{log,rows,
      phaseCosts:!!draftMode,verifyRows:draftMode&&nanoVerifyRows(draftMode,policy)})};
  }
  function singlePricing(options,id,policy) {
    if(!pricing.nano) return options;
    if(!pricing.nano.bindings.some(c=>c.site===id)&&[...live.keys()].some(other=>other!==id)) {
      if(exactPricing?.fixed?.length) throw Error('Fixed Nano placement requires the named worker when several hosts are connected');
      log('Use a named Nano pricing entry when several workers are connected. Using standard placement.');
      return options;
    }
    const boundary=options.layers?.localCards??1;
    const sites=[{id:'coordinator',devices:options.devices.slice(0,boundary)},
      {id,devices:options.devices.slice(boundary)}];
    options.expertPlan=priceRoster(pricing.nano,model.sha256,sites,{single:id,log,rows:options.rows,
      phaseCosts:!!options.draftMode,verifyRows:options.draftMode&&nanoVerifyRows(options.draftMode,policy)});
    return options;
  }
  const state=resolve(opts.state??defaultState);
  await privateDir(state);
  const bindings=siteBindings(opts),named=Object.values(bindings);
  if(named.length&&opts.bind!==undefined) throw Error('Use --bind, or --bind-internal and --bind-external');
  // One listener per named address. A plain --bind leaves the class to the peer.
  const binds=(named.length?named:[opts.bind??'127.0.0.1']).map(host=>({host,port:Number(opts.port??defaultPort)})),[bind]=binds;
  if(!isIP(bind.host)||!Number.isInteger(bind.port)||bind.port<1||bind.port>65535) throw Error('Invalid bind IP or port');
  // The first GPU also runs the decoder. More of them require layer files.
  const [windowsDevice,...windowsWorkers]=(opts['windows-device']??'Vulkan0').split(',');
  const cards=[windowsDevice,...windowsWorkers];
  if(cards.some(d=>!/^Vulkan(0|[1-9]\d*)$/.test(d))||new Set(cards).size!==cards.length||cards.length>maxCards) throw Error('Invalid coordinator GPU');
  const several=windowsWorkers.length?{layerFiles:true,windowsWorkers}:{};
  const choice=chosenWorkers(opts),local={site:'windows',profile,windowsDevice,...several,...choice};
  siteChoice(local);
  layerCosts(opts['layer-ms'],cards);
  const dir=resolve(opts['model-dir']??join(modelRoot,profile==='iq2'?'chain4':'chain4-'+profile));
  const head=resolve(opts.head??defaultHead(model,dir));
  const tls=join(state,'authority');
  const store=join(state,'workers');
  const ctl=join(state,'control.json');
  if(existsSync(ctl)&&await control(state,{command:'list'}).catch(()=>null))
    throw Error('This server state is already in use');
  const budget=await operatorBudget(state,opts['vram-limit'],{site:'windows',windowsDevice,windowsWorkers});
  const links={bindings,peers:await operatorPeers(state,opts)};
  // One format for each class of link. A run can choose others.
  const defaultFormats={wan:opts['wan-format'],lan:opts['lan-format']};
  for(const f of Object.values(defaultFormats)) phaseFormats(f);
  const resolved=await testLocal(await resolveLocal(local),join(state,'self-test.local.json'),{log}),workers=resolved.map(workerSummary);
  const probe=probeHook??(config=>placementDevices(config,resolved));
  const cuda=process.env.MOENET_COORDINATOR==='cuda';
  const prefillRows=cudaPrefillRows();
  if(cuda) {
    if(!nativeExperts(profile)||workers[0]?.backend!=='cuda') throw Error('CUDA coordinator requires a native CUDA worker and mxfp4 or mxfp4-q8');
    decoderDirectory(true);
    draftKernels();
  }
  const verifyLocal=nativeLaunchGuard(resolved,join(state,'self-test.local.json'),resolveLocal,testLocal);
  const layerMs=await siteTimes(state,resolved,opts['layer-ms'],time,log);
  function admission() {
    if(!autoPrivate) return;
    return nanoAdmission({mode:autoPrivate,profile,live,put,get,log,local:cards.map((id,i)=>({
      id,worker:resolved[i],layerMs:Object.fromEntries([8,16].map(n=>[n,layerCosts(layerMs,cards,n)[id]]))}))});
  }
  if(!existsSync(tls)) await createAuthority(tls);
  const keys=await credentials(tls,'coordinator');
  const pin=sha(new X509Certificate(keys.cert).raw);
  const ownMarks=await marks(local,pin).catch(()=>undefined);
  await mkdir(store,{recursive:true,mode:0o700});
  const members=new Map(),pending=new Map(),live=new Map(),clients=new Set(),last=new Map();
  // The worker code of a session with one other machine, or a longer chain.
  let running,stopped=false,chain,flashTask,flashRun;
  const flashResults=new Map();
  const pool=flashResident({log});
  for(const file of await readdir(store)) {
    if(!/^[0-9a-f]{16}\.json$/.test(file)) continue;
    const m=await json(join(store,file));
    const id=workerId(m.request);
    if(file!==id+'.json') throw Error('Wrong registration record');
    if(!m.revoked) members.set(id,m);
  }
  const config=(r,layers=r.linuxDevices.length>2)=>({site:'windows',...budget,profile,dir,head,tls,windowsDevice,...(layers&&{layerFiles:true,...several}),linuxDevices:r.linuxDevices,
    network:{server:{bind,advertise:r.linux.advertise}}});
  // A session that computes or loads has the link to itself. An idle loaded one doesn't need it.
  const computing=()=>{
    if(!running) return false;
    const current=running==='chain'?chain?.members[0].current:live.get(running);
    return current?.status!=='resident';
  };
  const desk=await fetchDesk({state,save,put,get,busy:computing,enrolled:id=>members.has(id),log});
  function status() {
    return {bind,elasticPool:1,historyTrial:2,qualitySuite:qualitySuiteVersion,...(named.length&&{bindings}),localPeers:links.peers.local,internetPeers:links.peers.internet,pin,dir,profile,...budget,...(cuda&&{coordinator:'cuda',draftKernels:draftKernels(),...(prefillRows>16&&{coordinatorRows:prefillRows})}),
      gpuWorkers:workers,...(layerMs!==undefined&&{layerTiming:{source:opts['layer-ms']===undefined?'auto':'override',value:layerMs}}),pending:Array.from(pending.values(),p=>({...describe(p.request),ip:p.ip,expires:p.expires})),
      workers:Array.from(members,([id,m])=>({...describe(m.request),
        ...(live.get(id)?.elastic&&{elastic:true,activeDevices:live.get(id).activeDevices,available:live.get(id).available,omitted:live.get(id).omitted}),status:live.get(id)?.status??'offline',
        allowInference:live.get(id)?.allowInference??false,cacheOnly:live.get(id)?.cacheOnly,
        resident:live.get(id)?.resident,tail:live.get(id)?.tail,gpuWorkers:live.get(id)?.workers,limits:live.get(id)?.limits,link:live.get(id)?.link,linkFormats:live.get(id)?.formats,rebalance:live.get(id)?.review,session:live.get(id)?.session,requests:live.get(id)?.requests,
        idleUntil:live.get(id)?.idleUntil,transfer:live.get(id)?.transfer,layerCounts:live.get(id)?.layerCounts,progress:live.get(id)?.progress,last:last.get(id),
        ...(live.get(id)?.chain&&{moreMachines:true,speed:live.get(id).speed}),...(live.get(id)?.peerLinks&&{peerLinks:true})})),
      ...(flash.status().length&&{flash:flash.status()}),
      ...(discovery.status().length&&{flashOffers:discovery.status()}),
      ...(flashRun&&{flashRun:{...flashRun}}),
      ...(pool.status()&&{flashResident:pool.status()}),
      ...(desk.shares().length&&{shares:desk.shares()}),...(desk.describe()&&{fetch:desk.describe()}),
      ...(chain&&{chain:{machines:chain.ids,layerCounts:chain.plan.layerCounts,unused:chain.plan.unused}})};
  }

  // Everything that a run asks for, checked against what the machines can do.
  async function settle(connected,{tokens,out,qualityCase,reference,pipeline,rows:askedRows,draftMode:askedDraft,policy:askedPolicy,replay,warmup,wanFormat,lanFormat,extendedHandover=false,outputTokens=stageCap}) {
    const [{session,resident}]=connected;
    validateQualityCase({qualityCase,tokens,outputTokens,extendedHandover,reference,replay});
    if(typeof extendedHandover!=='boolean'||(extendedHandover&&outputTokens<=stageCap))
      throw Error('Extended handover needs more than 16 output tokens');
    if(connected.some(c=>!c.extended)&&outputTokens!==stageCap) throw Error('Upgrade both sites to alpha.6 for long output');
    // Every site states its limits. The smallest one applies.
    const least=key=>Math.min(...connected.map(c=>c.limits[key]));
    const rows=gpuRows(askedRows??session?.rows,stageContext(tokens,outputTokens),least('rows'));
    const {draftMode,policy}=gpuDraftSelection(askedDraft,{policy:askedPolicy,
      resident:session?.draftMode,supported:least('drafts')===maxGpuDraft,ahead:connected.every(c=>c.limits.ahead)});
    if(policy==='prefix-replay'?(typeof replay!=='string'||!existsSync(replay)||reference||outputTokens>4096):replay!==undefined)
      throw Error('Invalid replay input');
    const offers=connected.map(c=>c.prefillOffer);
    const {depth,prefill,maxDepth}=session?{
      depth:pipeline===undefined||pipeline==='auto'?session.pipeline:
        gpuPipeline(pipeline,session.maxDepth??least('depth'),session.prefill?rows:undefined),
      prefill:session.prefill,maxDepth:session.maxDepth}:
      prefillWindow({model:'nano',rows,requested:pipeline,offers,legacy:least('depth'),
        local:offerWindow('nano',{cards:workers.length||1,relays:connected.length-1}),
        decoder:offers.every(Boolean)?await pipelineLimit(rows,await nanoDecoderTarget(cuda,replay)):maxPipeline});
    if(prefillRows>16) configuredRows(rows,depth);
    if(draftMode==='ahead'&&depth<=1) throw Error('Sending ahead needs --pipeline 2 or more');
    [wanFormat,lanFormat].forEach(f=>phaseFormats(f));
    const linkFormatOf=(network,ends)=>{
      const kind=network==='local'?'lan':'wan';
      const requested={wan:wanFormat,lan:lanFormat}[kind]??defaultFormats[kind];
      return negotiatedFormat(kind,profile,ends.map(c=>c.formats),requested);
    };
    const formats=connected.map(c=>linkFormatOf(c.link?.class,[c]));
    const prime=warmup??session?.warmup??true;
    if(typeof prime!=='boolean') throw Error('Invalid warm-up setting');
    if(!out||existsSync(out)) throw Error('Specify a new report path with --out');
    return {rows,draftMode,policy,depth,prefill,maxDepth,formats,linkFormatOf,prime,
      task:{tokens,out,reference,...(prefill&&{prefill}),...(qualityCase&&{qualityCase}),...(policy&&{policy,replay}),extendedHandover,pipeline:depth,rows,draftMode,'output-tokens':outputTokens,
        ...(prime?{'warm-up':true}:{'no-warm-up':true})}};
  }
  const overLink=(current,format)=>format+' over the '+(current.link?.class==='local'?'local network':'internet');

  // Free memory of a waiting or loaded machine, and of this one.
  async function measure(current) {
    if(current.status==='ready') await put(current.socket,{probe:true,rows:current.askedRows??defaultRows});
    const {devices,timingSource}=await get(current.read,60000);
    current.timingSource=timingSource;
    if(!Array.isArray(devices)||devices.length!==current.enrolled.length||devices.some((d,i)=>d?.id!==current.enrolled[i]))
      throw Error('Wrong enrolled GPU order');
    return current.devices=splitCards(devices,current);
  }
  // The split capability is separate from the ordinary worker summary.
  // Do not let a legacy probe opt a machine into the new placement message.
  function splitCards(devices,current) {
    return devices.map(({nanoSplit,nanoExact,...d})=>{
      const accepted=exactPricing?current.nanoExact&&nanoExact===true:current.nanoSplit&&nanoSplit===true;
      return accepted?{...d,nanoSplit:true}:d;
    });
  }
  const localSplit=i=>(exactPricing?offersNanoExact(resolved[i]):splitPricing&&offersNanoSplit(resolved[i]))?{nanoSplit:true}:{};
  const base=()=>config({linuxDevices:['Vulkan0'],linux:{advertise:bind}},true);
  const coordinator=async rows=>{
    const costs=layerCosts(layerMs,cards,rows);
    return {id:'coordinator',held:await heldLayers(dir,profile),
      cards:(await probe({...base(),...choice})).map((d,i)=>({...d,layerMs:costs[d.id],worker:workers[i],...localSplit(i)}))};
  };
  // The placement, then the files that this machine still needs for it.
  async function deliver(current,placed,parts) {
    const fetch=current.chain?parts.filter(p=>!current.held.includes(p)):[];
    if(fetch.length&&(current.cacheOnly||current.fixedLayers)) throw Error('Worker cannot fetch layers '+layerRange(fetch)+' with --cache-only or --layers');
    await put(current.socket,{...placed,...(current.chain&&{fetch})});
    if(!fetch.length) return;
    log('Sending layers '+layerRange(fetch)+' to '+current.id);
    const {transferredBytes,reusedBytes}=await sendLayer(current.socket,current.read,dir,{profile,parts:fetch,tail:false},p=>{current.progress=p;});
    delete current.progress;
    current.held=[...new Set([...current.held,...fetch])].sort((a,b)=>a-b);
    current.transfer={...current.transfer,mode:'sync',transferredBytes:(current.transfer.transferredBytes??0)+transferredBytes,reusedBytes:(current.transfer.reusedBytes??0)+reusedBytes};
  }

  const enrolledRequest=id=>members.get(id).request;

  // A run without a worker code. The planner decides which of the ready machines
  // take part and in which order.
  async function runMachines(message) {
    const {tokens,outputTokens=stageCap,returnMode,with:include=[],without:exclude=[],pipeline}=message;
    for(const list of [include,exclude]) if(!Array.isArray(list)||list.some(id=>!/^[a-f0-9]{16}$/.test(id))) throw Error('Use the complete 16-character worker code');
    if(include.some(id=>exclude.includes(id))) throw Error('A machine cannot be both included and excluded');
    if(returnMode!==undefined&&!['full','head'].includes(returnMode)) throw Error('Choose --return full or head');
    if(privateNano&&!running) {
      // One machine is named in the route. The planner must not choose another.
      const {worker}=privateNano;
      if(include.some(id=>id!==worker)||exclude.includes(worker)) throw Error('The private expert route is for machine '+worker);
      return command({...message,command:'run',id:worker,with:undefined,without:undefined});
    }
    if(running==='chain') {
      // Without a chain, another command is still planning.
      if(!chain) throw Error('Need an idle coordinator');
      const {members}=chain;
      if(members[0].current.status!=='resident') throw Error('Need an idle coordinator');
      if(include.some(id=>!chain.ids.includes(id))||exclude.some(id=>chain.ids.includes(id))) throw Error('Release the loaded session to change its machines');
      const {session}=members[0].current;
      const {rows,draftMode,policy,depth,formats,linkFormatOf,prime,task}=await settle(members.map(m=>m.current),message);
      checkReuse(session,tokens,outputTokens,depth,prime,rows,draftMode);
      if(returnMode==='head'&&(!members.at(-1).current.tail||depth<=1)) throw Error('Head return requires --tail on the last machine and pipeline depth > 1');
      if(returnMode!==undefined) session.returnMode=returnMode;
      members[0].current.start({...task,linkFormat:formats,hopFormats:chain.hopFormats?.(linkFormatOf)});
      return 'Starting the loaded session with '+chain.ids.join(', ')+', '+tokens+' input tokens, '+(policy??draftMode)+' drafting';
    }
    if(running) {
      if(include.some(id=>id!==running)||exclude.includes(running)) throw Error('Release the loaded session to change its machines');
      return command({...message,command:'run',id:running,with:undefined,without:undefined});
    }
    const ready=[...live].filter(([,c])=>c.status==='ready'&&c.allowInference).map(([id,current])=>({id,current}));
    if(!ready.length) throw Error('Need an idle worker started with --allow-inference and an idle coordinator');
    for(const id of [...include,...exclude]) if(!ready.some(m=>m.id===id)) throw Error('Machine '+id+' is not ready');
    // Excluded machines must not be probed, constrain the session or receive its files.
    const left=ready.filter(({id,current})=>{
      if(exclude.includes(id)) return false;
      if(!current.prefillOffer) return true;
      const rows=gpuRows(message.rows,stageContext(tokens,outputTokens),current.limits.rows);
      const frames=returnMode==='head'||message.draftMode==='ahead'?2:1;
      if(current.prefillOffer.rows>=frames*rows) return true;
      if(include.includes(id)) throw Error('Insufficient prefill queue memory at required Nano worker '+id);
      log('Skipping '+id+' with insufficient Nano prefill queue memory.');
      return false;
    });
    if(!left.length) throw Error('No machine is left for this session');
    const able=left.filter(m=>m.current.chain),notes=left.filter(m=>!m.current.chain).map(m=>'Machine '+m.id+' unused: it can only be the single other machine of a session. '+(m.current.elastic?'Its GPU list is automatic. Start it without --auto-gpus to join others.':'It needs this version and one file per layer.')+' Name it alone in run '+m.id);
    const single=id=>command({...message,command:'run',id,with:undefined,without:undefined});
    if(left.length===1) return single(left[0].id);
    const older=include.find(id=>!able.some(m=>m.id===id));
    if(older) throw Error('Machine '+older+' needs this version and one file per layer to join a session with other machines');
    if(able.length>maxOffers) throw Error('Choose at most '+maxOffers+' candidates with --without before planning');
    if(!able.length) throw Error('These machines cannot share a session without this version and one file per layer. Name one: run '+left[0].id);
    running='chain';
    const release=()=>{if(running==='chain') running=undefined;chain=undefined;};
    let peers;
    try {
      const asked=await settle(able.map(m=>m.current),message);
      if(returnMode==='head'&&asked.depth<=1) throw Error('Head return requires pipeline depth > 1');
      const formatOf=new Map(able.map((m,i)=>[m.id,asked.formats[i]]));
      // Drain every outstanding probe before another command can reuse a connection.
      const answered=(await Promise.all(able.map(async({id,current})=>{
        current.askedRows=asked.rows;
        try {return machineOf(id,current,await limit(measure(current),30000),formatOf.get(id));}
        catch(e) {
          // Its answer may still come, so this connection has lost its place.
          current.socket.destroy();
          notes.push('Machine '+id+' did not answer. '+(include.includes(id)?'':'Planning without it'));
        }
      }))).filter(Boolean);
      const missing=include.find(id=>!answered.some(m=>m.id===id));
      if(missing) throw Error('Machine '+missing+' did not answer');
      // A machine with unequal cards refuses a session without their layer times.
      const machines=answered.filter(m=>{
        try {requireTimings(m.cards,asked.rows);return true;}
        catch(e) {
          if(include.includes(m.id)) throw Error('Machine '+m.id+': '+e.message);
          notes.push('Machine '+m.id+' unused: '+e.message);
        }
      });
      if(!machines.length) throw Error(answered.length?notes.join('\n'):'No machine answered');
      // Between machines a missing time only makes the plan less exact.
      const untimed=machines.filter(m=>m.cards.some(c=>c.layerMs===undefined));
      if(untimed.length&&new Set(machines.flatMap(m=>m.cards.map(c=>c.card))).size>1)
        notes.push('Planned with a general layer time for '+untimed.map(m=>m.id).join(', ')+'. --layer-ms on that worker makes the plan more exact');
      const options={tokens,profile,outputCap:outputTokens,rows:asked.rows,draftMode:asked.draftMode,policy:asked.policy,depth:asked.depth,prefill:asked.prefill,returnMode};
      const local=await coordinator(asked.rows);
      const {expertPlan}=chainPricing(local,machines,asked.rows,asked.draftMode,asked.policy);
      const capture=ms=>ms.every(m=>live.get(m.id)?.timingSource==='auto'||expertPlan&&live.get(m.id)?.timingSource!=='override')?
        calibratedNano([local,...ms].map(m=>({id:m.id,devices:m.cards,tail:m.tail===true})),
          options,{expertPlan,head:asked.depth>1&&returnMode!=='full'}):{};
      const measured=capture(machines).expertPlan;
      if(measured||expertPlan) options.expertPlan=measured??expertPlan;
      if(measured&&measured!==expertPlan) {
        log('Nano Automatic using confirmed prefill and generation measurements.');
      }
      const privatePlacement=admission();
      const chooseChain=privatePlacement?await privatePlacement.rank({...options,coordinator:local,machines,include,spare:true}):rankChain;
      // Decide which machines will handle the request before exchanging any
      // addresses. Only neighbours of that chain need to meet each other.
      const placement={...options,coordinator:local,machines,include,spare:true};
      // Preserve the best independent relay roster, even if the last
      // session used a different set of machines and a different order.
      const hints=nanoHistory.samples(machines.filter(m=>live.get(m.id)?.peerLinks))
        .map(l=>({...l,format:asked.linkFormatOf(l.link,l.ids.map(id=>live.get(id)))}));
      const relay=chooseChain(placement);
      const ranked=hints.length?chooseChain({...placement,links:hints}):relay;
      peers=opts['peer-links']&&ranked.ids.length>1?await introduceMachines(ranked.ids.map(id=>{
        const current=live.get(id);
        return {id,enabled:current?.peerLinks===true,host:current?.socket.remoteAddress,
          up:current?.speed?.upMbps,down:current?.speed?.downMbps,rttMs:current?.link?.rttMs,
          async talk(peer) {
            // A worker may report only IPv4 endpoints we observed on its
            // authenticated connection for this specific preparation.
            const seen=peer.prepare?.some(p=>p.family===4)?current.observed=new Set():undefined;
            try {
              await put(current.socket,{peer});
              const answer=await get(current.read,30000);
              if(seen&&Array.isArray(answer?.ports)) answer.ports=answer.ports.filter(p=>seen.delete(JSON.stringify([p?.seen?.host,p?.seen?.port])));
              return answer;
            } catch(e) {current.socket.destroy();throw e;}
            finally {delete current.observed;}
          }};
      }),{formatOf:(kind,ids)=>asked.linkFormatOf(kind,ids.map(id=>live.get(id)))}):undefined;
      const plan=await confirmNanoRoute(relay,peers,links=>({
        ...chooseChain({...placement,order:ranked.ids,links}),unused:ranked.unused}));
      nanoHistory.record(peers?.links??[]);
      const text=[...describeChain(plan),...notes].join('\n');
      logHelperPressure(plan,log);
      for(const line of text.split('\n')) log(line);
      if(plan.ids.length===1) {
        release();
        const value=await single(plan.ids[0]);
        return text+'\n'+value;
      }
      const chosen=plan.ids.map(id=>({id,current:live.get(id),format:formatOf.get(id)}));
      if(chosen.some(m=>!m.current||m.current.disconnected||m.current.status!=='ready')) throw Error('A machine left while the session was planned');
      const resident=chosen.every(m=>m.current.resident);
      const memory=gpuPlan(tokens,plan.boxes.flat().length,profile,plan.layerCounts,outputTokens,asked.rows,asked.draftMode,false,[],undefined,{localCards:cards.length,boxes:plan.boxes.map(b=>b.length)});
      const settings=residentSettings(memory,asked.depth,asked.prime,resident);
      if(asked.prefill) Object.assign(settings,{prefill:asked.prefill,maxDepth:asked.maxDepth});
      settings.draftPolicy=asked.policy??(asked.draftMode==='adaptive'?'wan-v1':asked.draftMode);
      settings.returnMode=returnMode;
      const file=join(store,'chain.local.json');
      const cfg=config(enrolledRequest(plan.ids[0]),true);
      await save(file,cfg);
      const direct=plan.hops.map((way,i)=>way==='direct'?peers.links.find(l=>l.ids.includes(plan.ids[i])&&l.ids.includes(plan.ids[i+1])):undefined);
      const hopFormats=direct.some(Boolean)?formatFor=>direct.map((l,i)=>l&&formatFor(l.link,[chosen[i].current,chosen[i+1].current])):undefined;
      chain={ids:plan.ids,plan,members:chosen,hopFormats};
      // The connections now belong to this session. Each one's own function waits
      // for it and then closes.
      const joined=Promise.withResolvers();
      joined.promise.catch(()=>{});
      for(const {current} of chosen) {current.session=settings;current.start({joined:joined.promise});}
      const done=runChain({members:chosen,settings,privatePlacement,options:{...options,outputCap:settings.capacity,links:peers?.links,hops:plan.hops},relayed:plan.relayed,coordinator,measure,deliver,
        run:(task,channel)=>{chain.plan={...chain.plan,layerCounts:channel.layerCounts};return run({...task,config:file,execute:true},channel);},
        beating,base:{choice,verifyLocal,...(windowsWorkers.length&&{windowsWorkers}),workers,report:runReports(opts,state,
          chosen.some(m=>m.current.shareReports),false,nanoReportSlots(chosen.map(m=>m.current)),
          capture(plan.ids.map(id=>machines.find(m=>m.id===id))).onPhaseSample,asked.prefill)},
        first:{...asked.task,linkFormat:chosen.map(m=>m.format),hopFormats:hopFormats?.(asked.linkFormatOf)},io:{put},log,idleMs:residentIdleMs,
        finished(ids,out) {for(const id of ids) last.set(id,'Report written to '+out);log('Finished '+ids.join(', ')+' report '+out);}});
      done.then(()=>{release();joined.resolve();},e=>{
        for(const {id} of chosen) last.set(id,format(e));
        release();
        joined.reject(e);
      });
      return text+'\nStarting '+tokens+' input tokens, '+asked.rows+' rows per batch and up to '+asked.depth+' batches in flight, '+
        chosen.map(m=>m.id+' '+overLink(m.current,m.format)).join(', ')+', '+(asked.policy??asked.draftMode)+' drafting';
    } catch(e) {
      // A late planning error can follow successful warm-up. The session does
      // not own those sockets yet, so close them before allowing another run.
      try {if(!chain) await peers?.keep();}
      finally {release();}
      throw e;
    }
  }

  // Different enrollments and containers may share a physical GPU. Check both
  // rosters synchronously before either side can acknowledge the worker.
  function gpuConflict(list,self) {
    if(list===undefined) return;
    if(!Array.isArray(list)||list.some(m=>typeof m!=='string'||!/^[a-f0-9]{32}$/.test(m)))
      throw Error('Invalid GPU marks');
    if(ownMarks?.some(m=>list.includes(m))) return 'A GPU of this worker is already in use by the coordinator on the same computer';
    for(const [id,c] of live) if(id!==self&&c.marks?.some(m=>list.includes(m)))
      return 'A GPU of this worker is already in use by machine '+id+' on the same computer';
    if(flash.uses(list)) return 'A GPU of this worker is already in use by a Flash route on the same computer';
  }

  // Flash uses this port and the enrollment of the workers. Its cards must be free,
  // so a loaded Nano session has to be released first, and Nano waits for Flash.
  const assignment=flashServer();
  const discovery=flashDiscovery({put:assignment.put,get,beat,beating,log,pricing:pricing.flash,busy:id=>stopped||live.has(id)||flash.has(id)});
  const flash=flashDesk({put,get,beat,beating,log,offer:assignment.offer(discovery.offer),introduce:opts['peer-links']?introduceFlash:undefined,
    requireStartupProbe:process.env.MOENET_FLASH_REQUIRE_PROBES==='1',
    prime:opts['peer-links']?(group,session,log)=>primeFlash(group,session,log,flashHistory.record):undefined,
    run:(config,snapshot,options,dependencies)=>runFlash(config,snapshot,options,{...dependencies,pool,owner:config.worker}),
    // Asked once without a peer, for whether this site makes reports at all.
    reports:(peer,sites)=>opts['no-report']?undefined:peer===undefined||flashReporter(state,0,sites,peer,log),
    prove(socket,id) {
      const cert=socket.authorized&&socket.getPeerX509Certificate();
      if(!cert||!cert.checkHost(clientName,{subject:'never',wildcards:false})||members.get(id)?.fingerprint!==sha(cert.raw))
        throw Error('Unregistered worker');
    },
    busy:(id,list)=>live.has(id)?'Release the Nano session first and end the Nano worker on this machine':
      discovery.has(id)?'Release the earlier Flash offer first':gpuConflict(list),
    classify:(socket,read,id)=>classifyLink(socket,read,links,[id,members.get(id).fingerprint],true,true)});
  // Keep the previous assignment for resident requests. A change in the
  // placement policy or worker identities needs a new set of live offers.
  let residentRoute;
  async function startAutomatic({settings,trial,out,cwd}) {
    if(running) throw Error('Release the loaded session before a Flash session');
    const [local,policy]=await Promise.all([settings,trial].map(localJson));
    if(!opts['peer-links']&&policy?.privateExperts?.version===2)
      throw Error('A border layer requires --peer-links on the Flash coordinator');
    if(!local?.site||local.coordinator!==true||local.listen||local.next||local.worker||local.approvedFingerprint)
      throw Error('Automatic Flash requires coordinator settings without a fixed route');
    if(cwd) for(const key of ['bin','decoderBin','modelDir']) if(local[key]) local[key]=resolve(cwd,local[key]);
    // The default and an explicit auto request share the same resident window.
    // Keep numeric overrides distinct even if the first negotiation hit that depth.
    const keyPolicy={...policy};
    if(keyPolicy.pipeline==='auto') delete keyPolicy.pipeline;
    const key=JSON.stringify([keyPolicy,local.site,local.workers,local.devices,local.modelDir,local.vramLimit,local.manifestSha256,
      local.coordinatorBackend,cudaPrefillRows()]);
    const run={id:fresh(),status:'running',phase:'planning'};
    await trackFlash(run,out,async()=>{
      let assignment=residentRoute?.key===key?residentRoute.assignment:undefined;
      const matches=(a)=>flash.status().filter(w=>a.ids[w.site]===w.id&&w.fingerprint===a.session.fingerprint);
      if(!assignment||matches(assignment).length!==Object.keys(assignment.ids).length) {
        if(flash.status().length||pool.occupied) throw Error('Release the previous Flash session before replanning');
        const inventory=await automaticProbe(local,state,probeFlash,undefined,budget.vramLimitBytes);
        const history=flashHistory.samples(discovery.status());
        const trial=history.length&&!policy.peerCosts&&!policy.include?.length&&!policy.privateExperts?
          {...policy,peerCosts:history}:policy;
        assignment=await discovery.assign(trial,local,inventory,run);
        residentRoute={key,assignment};
        flash.preconnect(assignment);
      }
      const {route:{snapshot,options},ids,session}=assignment;
      const {plan}=flashRoute(snapshot,options);
      const config=enrolledFlashConfig({...automaticWarmPrefix(local,session),workers:ids,approvedFingerprint:session.fingerprint},plan,budget.vramLimitBytes,resolved);
      if(prefillRows>16) config.plannedCudaRows=prefillRows;
      run.fingerprint=session.fingerprint;
      run.workers=Object.values(ids);
      run.phase='loading';
      const start=Date.now(),seen=new Set();
      for(;;) {
        if(stopped) throw Error('The registration server is stopping');
        const current=matches(assignment);
        for(const w of current) seen.add(w.id);
        if(current.length<seen.size||current.some(w=>w.status==='leaving')) throw Error('Flash worker disconnected during loading');
        if(current.length===run.workers.length&&current.every(w=>w.status==='ready')) break;
        if(Date.now()-start>(current.length===run.workers.length?flashWaitMs:60000)) throw Error('Timed out waiting for Flash workers');
        await pause(100);
      }
      const entry=flash.pick(session,config);
      entry.onPhaseSample=assignment.onPhaseSample;
      config.worker=run.worker=entry.id;
      run.phase='inference';
      const result=await flash.start(entry,config,snapshot,options);
      return {config,result:{...result,automaticRoute:{snapshot,options}}};
    });
    return {...run};
  }
  async function startFlash({route,settings,out,track,cwd}) {
    if(running) throw Error('Release the loaded session before a Flash session');
    const [{snapshot,options},local]=await Promise.all([route,settings].map(localJson));
    const {session,plan}=flashRoute(snapshot,options);
    approveFlash(session,local,true);
    localCoordinatorRows(local.coordinatorBackend,session.rows,session.pipeline);
    if(session.borders?.length&&!opts['peer-links']) throw Error('A border layer requires --peer-links on the Flash coordinator');
    if(stopped) throw Error('The registration server is stopping');
    // The control client and server may have different working directories.
    if(cwd) for(const key of ['bin','decoderBin','modelDir']) if(local[key]) local[key]=resolve(cwd,local[key]);
    const config=enrolledFlashConfig(local,plan,budget.vramLimitBytes,resolved);
    const entry=flash.pick(session,config);
    config.worker=entry.id;
    if(entry.entries) config.workers=Object.fromEntries(entry.entries.map(e=>[e.site,e.id]));
    const run={id:fresh(),worker:entry.id,...(entry.entries&&{workers:entry.entries.map(e=>e.id)}),
      fingerprint:session.fingerprint,status:'running'};
    await trackFlash(run,out,async()=>{
      if(stopped||entry.socket.destroyed) throw Error('Flash worker connection closed');
      return {config,result:await flash.start(entry,config,snapshot,options)};
    });
    return track?{...run}:'Starting Flash with worker '+entry.id+', '+describeLink(entry.path.link)+'. The report goes to '+out;
  }
  async function trackFlash(run,out,execute) {
    if(stopped||running) throw Error('Release the loaded session before a Flash session');
    running='flash';
    const admitted=Promise.withResolvers();
    const task=(async()=>{
      const fd=await open(out,'wx',0o600);
      flashRun=run;
      flashResults.set(run.id,run);
      if(flashResults.size>16) flashResults.delete(flashResults.keys().next().value);
      admitted.resolve();
      let short;
      try {
        const {config,result}=await execute();
        short=flashShort(config,result);
        await fd.writeFile(JSON.stringify({...result,runId:run.id,completed:!short},null,2)+'\n');
      } finally {await fd.close();}
      run.status=short?'incomplete':'completed';
      if(run.phase) run.phase=run.status;
      log((short??'Finished Flash session')+', report '+out);
    })();
    // Signal admission only after exclusive report creation. The background
    // task owns the cards through stage teardown and report close.
    flashTask=task.catch(e=>{
      run.status='failed';
      log('Flash session failed. '+format(e));
    }).finally(()=>{running=undefined;flashTask=undefined;});
    await Promise.race([admitted.promise,task]);
  }

  async function command(message) {
    const {command,id,pipeline,returnMode:requestedReturn,promptIds,promptFile,reasoning,answer}=message;
    let {tokens,outputTokens}=message;
    const own=promptIds!==undefined||promptFile!==undefined;
    if(command==='list') return status();
    if(command==='stop') return 'Stopping registration server';
    if(stopped) throw Error('The registration server is stopping');
    if(command==='flash') return startFlash(message);
    if(command==='flash-auto') return startAutomatic(message);
    if(command==='flash-status') {
      if(!flashResults.has(id)) throw Error('Unknown Flash request');
      return {...flashResults.get(id)};
    }
    if(command==='run') {
      if(running==='flash') throw Error('A Flash session uses the cards');
      if(pool.occupied) throw Error('Release the resident Flash coordinator before starting Nano');
      const waits=[id,...[message.with??[]].flat()].find(w=>flash.has(w));
      if(waits) throw Error('Worker '+waits+' waits with a Flash route. End that first');
    }
    if(command==='run'&&(!id||message.with?.length||message.without?.length)) {
      if(own) throw Error('Your own prompt needs one worker code');
      if(id) throw Error('Name one worker code, or choose machines with --with and --without');
      return runMachines(message);
    }
    if(!/^[a-f0-9]{16}$/.test(id)) throw Error('Use the complete 16-character worker code');
    const file=join(store,id+'.json');
    if(command==='approve'||command==='deny') {
      const entry=pending.get(id);
      if(!entry||entry.expires<=Date.now()) throw Error('No pending request with that code');
      pending.delete(id);
      if(command==='deny') {
        entry.resolve(null);
        return 'Denied '+id;
      }
      try {
        const request=entry.request;
        const response=await approveWorker(tls,request);
        const member={request,response,fingerprint:sha(new X509Certificate(response.linux).raw)};
        await save(file,member);
        members.set(id,member);
        entry.resolve(member);
        log('Approved '+id+' '+request.hostname);
        return 'Approved '+id;
      } catch(error) {entry.resolve(null);throw error;}
    }
    const m=members.get(id);
    if(!m) throw Error('Unknown worker');
    if(command==='fetch') return desk.command(message);
    if(command==='revoke') {
      members.delete(id);
      discovery.drop(id);
      live.get(id)?.socket.destroy();
      sharing.get(id)?.destroy();
      await Promise.all([desk.revoke(id),flash.drop(id,'revoked'),save(file,{request:m.request,revoked:true})]);
      if(pool.owns(id)) {
        await flashTask;
        await pool.release(id);
      }
      return 'Revoked '+id;
    }
    if(command==='release') {
      if(discovery.has(id)){discovery.drop(id);return 'Releasing Flash offer '+id;}
      if(pool.owns(id)&&running==='flash') throw Error('Flash session is running');
      if(flash.has(id)) {
        if(flash.status().some(w=>w.id===id&&w.status==='running')) throw Error('Flash session is running');
        await Promise.all([flash.drop(id,'released'),pool.release(id)]);
        return 'Releasing Flash worker '+id;
      }
      if(await pool.release(id)) return 'Releasing Flash coordinator for '+id;
      const current=live.get(id);
      if(!current?.resident||current.status!=='resident') throw Error('Release requires an idle resident worker');
      current.status='releasing';
      current.start(null);
      return 'Releasing '+id;
    }
    if(command!=='run') throw Error('Unknown control command');
    let prompt;
    if(own) {
      if(message.reference||message.replay!==undefined||message.extendedHandover||message.qualityCase!==undefined)
        throw Error('--reference, --replay-prefix and --extended-handover need the built-in prompt');
      for(const path of [answer,message.out]) if(path!==undefined&&existsSync(path)) throw Error('Choose new names for --out and --answer');
      if(answer!==undefined&&answer===message.out) throw Error('--out and --answer need different files');
      const {spine}=segmentSet(dir)?await json(join(dir,'manifest.json')):layerIndex(profile);
      prompt=await readPrompt({idsFile:promptIds,textFile:promptFile,reasoning},join(dir,spine));
    } else if(reasoning!==undefined||answer!==undefined) throw Error('--reasoning and --answer need --prompt-file or --prompt-ids');
    const current=live.get(id);
    if(own) {
      const session=current?.session;
      outputTokens??=Math.min(maxStageOutput,session?.capacity??maxStageOutput);
      tokens=reserveFor(prompt.ids.length,outputTokens,stages,{asked:tokens,session:session?.tokens});
    }
    outputTokens??=stageCap;
    const reuse=current?.status==='resident'&&running===id;
    if(!current?.allowInference||(!reuse&&(current.status!=='ready'||running)))
      throw Error('Need an idle worker started with --allow-inference and an idle coordinator');
    const {rows,draftMode,policy,depth,maxDepth,formats:[format],prime,task}=await settle([current],{...message,tokens,outputTokens});
    const plan=gpuPlan(tokens,current.activeDevices?.length??m.request.linuxDevices.length,profile,current.layerCounts,outputTokens,rows,draftMode,false,[],undefined,current.layers);
    const returnMode=requestedReturn??current.session?.returnMode??'full';
    if(!['full','head'].includes(returnMode)) throw Error('Choose --return full or head');
    if(returnMode==='head'&&(!current.tail||depth<=1))
      throw Error('Head return requires a resident MXFP4 worker with --tail and pipeline depth > 1');
    if(reuse) checkReuse(current.session,tokens,outputTokens,depth,prime,rows,draftMode);
    running=id;
    current.session??=residentSettings(plan,depth,prime,current.resident);
    if(task.prefill) Object.assign(current.session,{prefill:task.prefill,maxDepth});
    current.session.draftPolicy=policy??(draftMode==='adaptive'?'wan-v1':draftMode);
    // A return-mode change forces a complete route reload at the next
    // request boundary, before any native frames use the new width.
    if(current.tail) current.session.returnMode=returnMode;
    current.status='starting';
    current.start({...task,...(prompt&&{prompt,answer}),linkFormat:format});
    return 'Starting '+id+' with '+(prompt?prompt.ids.length+' input tokens of your own in a session for up to '+tokens:tokens+' input tokens')+', '+rows+' rows per batch and up to '+depth+' batches in flight, '+overLink(current,format)+', '+(policy??draftMode)+' drafting';
  }

  // Plan with the free memory of both sites, as a run would.
  async function assign(cfg,layers,devices,enrolled,remoteWorkers,current) {
    if(!Array.isArray(devices)||devices.length!==enrolled.length||devices.some((d,i)=>d?.id!==enrolled[i]))
      throw Error('The worker could not measure its GPUs. Start it with --layers FIRST-28');
    // Other machines are waiting too: this one gets the layers of its place among
    // them, or none yet if a session would leave it out. A run sends the rest.
    const others=current.chain&&!privateNano?[...live].filter(([id,c])=>id!==current.id&&c.chain&&c.devices&&c.status==='ready'):[];
    if(others.length) {
      current.devices=devices;
      const machines=[...others,[current.id,current]].map(([id,c])=>machineOf(id,c,c.devices));
      try {
        const me=await coordinator(assignmentRun.rows);
        const plan=rankChain({...assignmentRun,profile,coordinator:me,machines,...chainPricing(me,machines,assignmentRun.rows),include:current.syncOnly?[current.id]:[],spare:true});
        for(const line of describeChain(plan)) log(line);
        return chainParts(plan)[plan.ids.indexOf(current.id)]??[];
      } catch(e) {log('No layers for '+current.id+' yet. '+format(e));return [];}
    }
    const local=(await probe({...cfg,...choice})).map((d,i)=>({...d,...localSplit(i)}));
    const choose=()=>chooseAfterUnload(singlePricing({...assignmentRun,profile,layers,returnHead:false,
      devices:[...local,...devices].map((d,i)=>({...d,worker:[...workers,...remoteWorkers][i]}))},current.id));
    let layerCounts;
    try {({layerCounts}=privateNano?.worker===current.id?{layerCounts:privateNano.route.layers.map(l=>l[1])}:choose());}
    catch(e) {
      if(!current.chain||!/^Insufficient GPU memory/.test(e.message)) throw e;
      log('Machine '+current.id+' cannot hold all remaining layers. It gets its part when another machine joins. '+format(e));
      return [];
    }
    return everyLayer.slice(layerCounts.slice(0,cards.length).reduce((a,b)=>a+b,0));
  }

  async function registration(socket,read) {
    const request=await get(read);
    verifyWorkerRequest(request);
    if(!request.hostname) throw Error('Expected signed worker hostname');
    const id=workerId(request);
    const existing=members.get(id);
    async function reply(member) {
      await put(socket,member?{response:member.response,windowsDevice,bind}:{denied:true});
    }
    if(existing&&existing.request.signature===request.signature) return reply(existing);
    if(existing||pending.has(id)||existsSync(join(store,id+'.json'))||pending.size>=16||members.size+pending.size>=maxOffers)
      return reply(null);
    const {promise,resolve}=Promise.withResolvers();
    const expires=Date.now()+ttl;
    pending.set(id,{request,resolve,ip:socket.remoteAddress,expires});
    log('PENDING '+id+' '+request.hostname+' from '+socket.remoteAddress+' '+request.linuxDevices.join(','));
    log('Compare the code on the worker. Use approve '+id+' or deny '+id+' within five minutes.');
    const timer=setTimeout(()=>resolve(null),ttl);
    socket.once('close',()=>resolve(null));
    socket.once('end',()=>resolve(null));
    try {await reply(await promise);}
    finally {clearTimeout(timer);pending.delete(id);}
  }

  // A connected worker asks from which address it is seen, for a direct link.
  async function look(socket) {
    const proof=socket.authorized&&sha(socket.getPeerX509Certificate().raw);
    const id=proof&&[...members.keys()].find(id=>members.get(id)?.fingerprint===proof);
    const current=live.get(id);
    const observations=current?.peerLinks&&current.allowInference?current.observed:flash.observations(id);
    if(!observations||observations.size>=maxBoxes) throw Error('Unknown worker');
    socket.on('error',()=>{});
    const host=socket.remoteAddress.replace(/^::ffff:/,''),port=socket.remotePort;
    if(isIP(host)!==4) throw Error('Expected an IPv4 observation');
    observations.add(JSON.stringify([host,port]));
    await put(socket,{host,port});
    await limit(once(socket,'close').catch(()=>{}),5000).catch(()=>{});
  }

  function workerProof(socket) {
    if(!socket.authorized) throw Error('Worker certificate required');
    const peer=socket.getPeerX509Certificate();
    if(!peer?.checkHost(clientName,{subject:'never',wildcards:false})) throw Error('Wrong worker role');
    return sha(peer.raw);
  }

  // An enrolled worker offers model files. Nothing moves until the operator of
  // this server asks for them with fetch.
  const sharing=new Map();
  async function sharer(socket,read) {
    const proof=workerProof(socket),hello=await get(read),{id}=hello;
    if(members.get(id)?.fingerprint!==proof) throw Error('Unregistered worker');
    if(!sharing.has(id)) {
      sharing.set(id,socket);
      socket.once('close',()=>sharing.delete(id));
    }
    await desk.session(id,socket,read,hello);
  }

  async function worker(socket,read) {
    const proof=workerProof(socket);
    // Older peers omit the profile. That only authorizes the original IQ2 model.
    const {id,allowInference,syncOnly,profile:requested='iq2',routing,sessionVersion,resident:keep,rebalance:canReview,fullSync=false,tail=false,batch,workers:announced,layerFiles,report:offers,expertFrames:expertOffer,link:linked,formats:offeredFormats,chain:canChain,elastic:poolVersion,peerLinks:canPeer,marks:theirMarks,nanoSplit:splitOffer,nanoExact:exactOffer,nanoPrivate:privateOffer,privatePlacement:privateVersion,privatePrices:quoteOffer}=await get(read);
    const limits=peerLimits(batch),formats=peerFormats(offeredFormats);
    const cacheOnly=socket.alpnProtocol===cachedWork,automatic=routing===1;
    const extended=automatic&&sessionVersion===2,resident=keep===true;
    if(!extended) limits.drafts=mtp.width;
    const reviewEnabled=resident&&extended&&canReview===1;
    const member=members.get(id);
    if(!member||member.fingerprint!==proof||live.has(id)) throw Error('Unregistered or already connected worker');
    if(typeof fullSync!=='boolean'||(fullSync&&(syncOnly!==true||cacheOnly||allowInference!==false||
       !nativeExperts(profile)||member.request.linuxDevices.length!==2||!extended)))
      throw Error('Full cache requires a separate MXFP4 sync for two enrolled Linux GPUs');
    const tailSync=tail===true&&syncOnly===true;
    if(typeof tail!=='boolean'||(tail&&(!nativeExperts(profile)||fullSync||!extended||
       (tailSync?(cacheOnly||allowInference!==false||resident):(!cacheOnly||!reviewEnabled||allowInference!==true)))))
      throw Error('Tail requires separate MXFP4 sync or a verified resident cache');
    // One file per layer if both sites can and this folder has the whole set, or
    // nothing else. Otherwise the four-file session of older releases, unchanged.
    const held=layerFiles===1&&extended?await heldLayers(dir,profile):[];
    const layers=held.length===everyLayer.length||(held.length>0&&!segmentSet(dir))?{localCards:cards.length}:undefined;
    if((privateNano||exactPricing?.fixed?.length)&&allowInference&&!syncOnly&&!layers)
      throw Error('Fixed Nano placement requires automatic layer files on both hosts');
    const reason=layers?undefined:windowsWorkers.length||member.request.linuxDevices.length>2?
      'More than one coordinator GPU or two worker GPUs need one file per layer on both sites. Run layers split':
      !segmentSet(dir)&&(await heldLayers(dir,profile)).length?
      'This worker uses the four segment files and the coordinator has only layer files. Upgrade the worker or keep the segment files':undefined;
    if(requested===profile&&reason) {
      last.set(id,reason);
      log('Refused '+id+'. '+reason);
      await put(socket,{accepted:false,profile,reason});
      return;
    }
    if(theirMarks!==undefined&&(!Array.isArray(theirMarks)||theirMarks.length>maxCards)) throw Error('Invalid GPU marks');
    const conflict=allowInference&&!flash.has(id)&&gpuConflict(theirMarks,id);
    if(requested===profile&&conflict) {
      const reason=conflict;
      last.set(id,reason);
      log('Refused '+id+'. '+reason);
      await put(socket,{accepted:false,profile,reason});
      return;
    }
    if(requested!==profile) {
      last.set(id,'Profile mismatch. Worker must specify --profile '+profile);
      await put(socket,{accepted:false,profile});
      return;
    }
    // The enrolled key identifies the host. Never widen the sync grant or
    // change its original signed enrollment. Only verified resident caches
    // can offer a temporary, request-scoped set of native GPUs.
    const elastic=poolVersion===1;
    if(poolVersion!==undefined&&(!elastic||!layers||layers.localCards!==1||!reviewEnabled||!cacheOnly||!tail||!nativeExperts(profile)||
      allowInference!==true||syncOnly||announced!==undefined)) throw Error('Invalid automatic GPU pool request');
    if(autoPrivate&&allowInference&&!syncOnly&&(!layers||elastic||!automatic||privateVersion!==1)) {
      const reason='Automatic private Nano placement requires a current worker with layer files and a fixed GPU roster';
      last.set(id,reason);
      await put(socket,{accepted:false,profile,reason});
      return;
    }
    // Its layout needs these exact cards, and this worker's own list if it owns a set.
    // Without them the session would quietly run another placement, so end it here.
    if(privateNano?.worker===id&&allowInference&&!syncOnly) {
      const owns=privateNano.route.moves.some(m=>m.site===id);
      if(elastic||!automatic||(owns&&(exactOffer!==1||privateOffer!==1))) {
        const reason=elastic?'A private expert route needs a fixed GPU list. Start the worker without --auto-gpus':
          'The private expert route needs a worker that knows private sets, with MOENET_EXPERT_OVERLAP=1 and native INT8 pools on two cards';
        last.set(id,reason);
        log('Refused '+id+'. '+reason);
        await put(socket,{accepted:false,profile,reason});
        return;
      }
    }
    let remoteWorkers=elastic?[]:peerWorkers(announced,member.request.linuxDevices,profile);
    const {promise,resolve:start}=Promise.withResolvers();
    if(cacheOnly&&(!automatic||syncOnly||allowInference!==true)) throw Error('Invalid cache-only session');
    if(resident&&(!extended||!cacheOnly)) throw Error('Resident worker needs a verified cache-only session');
    const shareReports=offers===1&&!opts['no-report'];
    const reportSlots=nanoReportSlots([{shareReports,reportSlots:batch?.reportSlots}]);
    const gone=Promise.withResolvers();
    // Reading the folder took a moment. Only this check, right before the entry, counts.
    if(live.has(id)) throw Error('Unregistered or already connected worker');
    if(flash.has(id)||discovery.has(id)) {
      const reason='This worker waits with a Flash route. End that first';
      last.set(id,reason);
      log('Refused '+id+'. '+reason);
      await put(socket,{accepted:false,profile,reason});
      return;
    }
    const current={elastic,gone:gone.promise,socket,limits,prefillOffer:readOffer(batch?.prefill),formats,workers:remoteWorkers,cacheOnly,extended,resident,tail,requests:0,status:cacheOnly?'verifying':'syncing',allowInference:allowInference===true&&!syncOnly,start,...(layers&&{layers}),
      id,read,enrolled:member.request.linuxDevices,shareReports,reportSlots,expertFrames:shareReports&&expertOffer===1,syncOnly:syncOnly===true,held:[],...(theirMarks&&allowInference===true&&{marks:theirMarks}),
      nanoSplit:Boolean(layers&&!exactPricing&&splitPricing&&allowInference&&!syncOnly&&splitOffer===1),
      nanoExact:Boolean(layers&&exactPricing&&allowInference&&!syncOnly&&exactOffer===1&&(!(privateNano||autoPrivate)||privateOffer===1)),
      ...(autoPrivate&&allowInference&&!syncOnly&&{privatePrices:quoteOffer===1,priceCache:{whole:new Map(),splits:new Map()}}),
      // It understands a session with other machines, probes and late layers.
      ...(canChain===1&&layers&&!elastic&&{chain:true}),...(canPeer===1&&canChain===1&&layers&&!elastic&&opts['peer-links']&&{peerLinks:true})};
    live.set(id,current);
    const disconnected=()=>{current.disconnected=true;current.start(null);};
    socket.once('close',disconnected);
    socket.once('end',disconnected);
    try {
      const cfg=config(member.request,Boolean(layers));
      siteConfig(cfg);
      const file=join(store,id+'.local.json');
      await save(file,cfg);
      await put(socket,{accepted:true,windowsDevice,profile,cacheOnly,routing:automatic?1:0,sessionVersion:extended?2:1,resident,rebalance:reviewEnabled?1:0,fullSync,tail,
        ...(layers&&{layerFiles:1,windowsWorkers}),...(current.nanoSplit&&{nanoSplit:1}),...(current.nanoExact&&{nanoExact:1,...((privateNano||autoPrivate)&&{nanoPrivate:1})}),
        ...(autoPrivate&&current.allowInference&&{privatePlacement:1}),
        ...(elastic&&{elastic:1}),...(shareReports&&{report:1}),...(linked===1&&{link:1}),...(current.chain&&{chain:1}),...(current.peerLinks&&{peerLinks:1})});
      if(!syncOnly) {
        // An older worker has no say. Only a setting made here counts then.
        const code=[id,member.fingerprint];
        current.link=linked===1?await classifyLink(socket,read,links,code,true):
          agree(ownView({...links,codes:code,localAddress:socket.localAddress,remoteAddress:socket.remoteAddress}));
        if(current.chain&&Number.isFinite(current.link.rttMs)) current.speed=await linkSpeed(socket,read,current.link.rttMs,true);
        log('Link to '+id+': '+describeLink(current.link)+(current.speed?'. About '+Math.round(current.speed.upMbps)+' Mbit/s to it and '+Math.round(current.speed.downMbps)+' back':''));
      }
      const started=performance.now();
      let cache,fullCache=false;
      if(layers) {
        layers.localTo=heldRange(held,false);
        if(cacheOnly) {
          log('Cache-only session '+id+' with one file per layer.');
          const [local,remote]=await Promise.all([prepareLayers(cfg),get(read,600000)]);
          if((remote.tail??false)!==tail||remote.cached!==true||!Number.isFinite(remote.verifyMs)||remote.verifyMs<0) throw Error('Missing verified worker cache');
          layers.remoteFrom=heldRange(remote.held,true);
          if(elastic&&(layers.remoteFrom!==0||layers.localTo!==everyLayer.length)) throw Error('Automatic GPU pools require all 28 layer files on each site');
          current.held=remote.held;
          current.cache=cache=local;
          current.transfer={mode:'cache-only',transferredBytes:0,windowsVerifyMs:local.verifyMs,linuxVerifyMs:remote.verifyMs};
        } else {
          const {held:theirs,want,devices:probeDevices,late}=await get(read,600000);
          const devices=probeDevices&&splitCards(probeDevices,current);
          // A worker offering late transfer can wait for its actual cut. Older
          // workers and explicit sync requests keep the initial file exchange.
          const defer=late===1&&current.chain&&current.allowInference&&want===undefined;
          current.fixedLayers=want!==undefined;
          const parts=tailSync||defer?[]:want??await assign(cfg,layers,devices,member.request.linuxDevices,remoteWorkers,current);
          heldRange(theirs,true);
          if(heldRange(parts,true)!==everyLayer.length-parts.length&&!current.chain) throw Error('Expected layers up to 28');
          if(devices) current.devices=devices;
          const absent=parts.filter(p=>!held.includes(p)&&!theirs.includes(p));
          if(absent.length) throw Error('The coordinator lacks '+absent.map(layerFile).join(', '));
          // A file that only the worker has is already in place there.
          const send=parts.filter(p=>held.includes(p));
          log('Assigned layers '+layerRange(parts)+' to '+id);
          const skip=defer||(late===1&&current.chain&&!send.length&&!model.tail);
          await put(socket,{assigned:parts,...(skip&&{skip:true})});
          const {transferredBytes,reusedBytes}=skip?{transferredBytes:0,reusedBytes:0}:
            await sendLayer(socket,read,dir,{profile,parts:send,tail:Boolean(model.tail)},p=>{current.progress=p;});
          delete current.progress;
          current.held=[...new Set([...theirs,...parts])].sort((a,b)=>a-b);
          // A later run can send whatever is missing to a machine that knows how.
          layers.remoteFrom=heldRange(current.chain&&!current.fixedLayers?[...new Set([...current.held,...held])].sort((a,b)=>a-b):current.held,true);
          current.transfer={mode:tailSync?'tail':'sync',transferredBytes,reusedBytes};
        }
        Object.assign(current.transfer,{layerFiles:true,coordinatorLayers:'1-'+layers.localTo,workerLayers:current.chain?layerRange(current.held):layers.remoteFrom<everyLayer.length?(layers.remoteFrom+1)+'-28':'none'});
      } else if(cacheOnly) {
        log('Cache-only session '+id+'. Checking local files on both sites.');
        const [local,remote]=await Promise.all([prepare(cfg,model.head,extended),get(read,600000)]);
        fullCache=remote.fullCache===true;
        if(fullCache&&(!reviewEnabled||!nativeExperts(profile)||cfg.linuxDevices.length!==2))
          throw Error('Unexpected extended GPU cache');
        const expected=local.reusedBytes+(fullCache?model.files[1][0]:0);
        if((remote.tail??false)!==tail) throw Error('Tail cache mismatch');
        if(remote.cached!==true||remote.reusedBytes!==expected||
           !Number.isFinite(remote.verifyMs)||remote.verifyMs<0) throw Error('Missing verified worker cache');
        cache=local;
        current.transfer={mode:'cache-only',transferredBytes:0,reusedBytes:expected,fullCache,
          windowsVerifyMs:local.verifyMs,linuxVerifyMs:remote.verifyMs};
      } else {
        log('Sending assigned layers to '+id);
        const {transferredBytes,reusedBytes}=await sendFiles(socket,read,dir,undefined,p=>{current.progress=p;},
          {profile,linuxCount:cfg.linuxDevices.length,...(fullSync&&{fullCache:true}),...(tailSync&&{tailSync:true})});
        delete current.progress;
        current.transfer={mode:'sync',transferredBytes,reusedBytes,...(fullSync&&{fullCache:true}),...(tailSync&&{tailSync:true})};
      }
      current.transfer.prepareMs=performance.now()-started;
      await put(socket,{ready:true});
      last.set(id,cacheOnly?'Cache verified. Sent 0 model bytes':'Synchronized. Sent '+current.transfer.transferredBytes+' bytes');
      log('Ready '+id+' '+JSON.stringify(current.transfer));
      if(syncOnly) return;
      current.status='ready';
      let task=await promise;
      if(!task||socket.destroyed) return;
      if(task.joined) return await task.joined;
      current.status='running';
      let requestedAt=performance.now();
      const {capacity,context,warmup,rows,pipeline,draftMode}=current.session;
      const warmReserve=gpuWarmReserve(draftMode==='fixed'?mtp.width:maxGpuDraft);
      const warmPrefix=extended&&warmup&&task.tokens>2048?Math.min(task.tokens,context-warmReserve):0;
      await put(socket,{tokens:task.tokens,...(extended&&{capacity,warmPrefix}),...(shareReports&&{reportSlots}),
        ...(current.expertFrames&&{expertWarmup:!!warmup}),...(task.prefill&&{prefill:task.prefill}),
        ...(draftMode!=='fixed'&&{draftMode}),
        ...((task.prefill||rows!==defaultRows||pipeline>legacyPipeline)&&{rows,pipeline})});
      let placement,activeReturn,pool,learned,pendingCosts,automaticPeer=false,onPhaseSample,nextPolicy=task.policy;
      const privatePlacement=admission();
      const memory=new ResidentMemory(),cooldown=new BalanceCooldown();
      function calibrate(options,localCount,automatic) {
        const {devices}=options;
        const phase=automatic&&layers?calibratedNano([{id:'coordinator',devices:devices.slice(0,localCount)},
          {id,devices:devices.slice(localCount)}],{...options,policy:nextPolicy,prefill:task.prefill,depth:pipeline},
          {single:id,head:options.returnHead,expertPlan:options.expertPlan}):{};
        onPhaseSample=phase.onPhaseSample;
        if(phase.expertPlan&&phase.expertPlan!==options.expertPlan) {
          options.expertPlan=phase.expertPlan;
          log('Nano Automatic using confirmed prefill and generation measurements.');
        }
        return options;
      }
      async function resources(residentProbe=false,sample) {
        const [local,remote]=await Promise.all([probe({...cfg,...choice}),get(read,elastic?600000:120000)]);
        if(elastic){
          const host=splitCards(validateInventory(remote.devices,remote.workers,profile),current);
          if(remote.marks!==undefined) {
            if(!Array.isArray(remote.marks)||remote.marks.length!==host.length) throw Error('Wrong GPU mark count');
            const conflict=gpuConflict(remote.marks,id);
            if(conflict) throw Error(conflict);
            // Retain the previous roster until the old workers have unloaded.
            current.marks=residentProbe?[...new Set([...(current.marks??[]),...remote.marks])]:remote.marks;
          }
          current.available=host.map(d=>d.id);
          // Unused GPUs retain a provisional price from the timed offer.
          const options=singlePricing({tokens:task.tokens,profile,layers,devices:[{...local[0],worker:workers[0],...localSplit(0),
              layerMs:layerCosts(layerMs,cards,rows)[local[0].id]??local[0].layerMs},...host],
            outputCap:capacity,rows,draftMode,flexible:true,fullCache:true,returnHead:current.session.returnMode==='head'},id,nextPolicy);
          return calibrate(options,1,true);
        }
        if(!Array.isArray(remote.devices)||remote.devices.length!==cfg.linuxDevices.length||
           remote.devices.some((d,i)=>d?.id!==cfg.linuxDevices[i])) throw Error('Wrong enrolled GPU order');
        const costs=layerCosts(layerMs,cards,rows);
        const devices=[...local.map((d,i)=>({...d,layerMs:costs[d.id],...localSplit(i)})),...splitCards(remote.devices,current)]
          .map((d,i)=>({...d,worker:[...workers,...remoteWorkers][i]}));
        // A fresh memory probe after unloading must use the same calibration
        // that justified the move. It is scoped to this fixed connection.
        const auto=remote.timingSource==='auto'&&remote.devices.every(d=>Number.isFinite(d.layerMs)&&d.layerMs>0);
        const sameReturn=activeReturn===current.session.returnMode;
        if(!sameReturn||auto!==automaticPeer||(!auto&&remote.devices.some(d=>d.layerMs!==undefined))) learned=undefined;
        if(residentProbe&&sameReturn&&!learned&&!pricing.nano&&!exactPricing&&opts['layer-ms']===undefined) {
          if(auto&&automaticPeer) {
            const update=confirmPromptCosts(placement,sample,rows,pendingCosts);
            pendingCosts=update.pending;
            learned=update.costs;
          } else if(!auto&&!automaticPeer&&remote.timingSource===undefined&&remote.devices.every(d=>d.layerMs===undefined)) {
            learned=residentCosts(placement,sample,rows,workers.length);
          }
          if(learned) log('Automatic resident prompt ms per routed layer '+JSON.stringify(learned));
        }
        if(!auto||!automaticPeer||!sameReturn||!residentProbe) pendingCosts=undefined;
        automaticPeer=auto;
        if(learned) devices.forEach((d,i)=>{d.layerMs=learned[i];});
        const options=singlePricing({tokens:task.tokens,profile,devices,outputCap:capacity,rows,draftMode,flexible:extended,fullCache,...(layers&&{layers}),returnHead:current.session.returnMode==='head'},id,nextPolicy);
        return calibrate(options,local.length,auto||options.expertPlan&&remote.timingSource!=='override');
      }
      async function place(reload) {
        const options=await resources();
        if(elastic){
          pool=planInventory(options,pool,false);
          placement=pool.plan;
          current.activeDevices=pool.active.slice(1).map(d=>d.id);
          current.omitted=placement.omitted;
          current.workers=remoteWorkers=pool.active.slice(1).map(d=>d.worker);
        } else if(privateNano) placement=planPrivateNano(privateNano,id,options);
        else if(privatePlacement) placement=await privatePlacement.single({worker:id,options,pipeline,
          machine:{rttMs:current.link?.rttMs,link:current.link?.class,format:task.linkFormat,...current.speed}});
        else placement=reviewEnabled?chooseAfterUnload({...options,previous:placement}):chooseGpuLayout(options);
        if(learned&&!elastic) placement.timingSource='resident-prompt';
        current.layerCounts=placement.layerCounts;
        if(reload) current.review={...current.review,to:placement.layerCounts};
        log('Placement '+id+' '+JSON.stringify(publicNanoPlacement(placement)));
        logHelperPressure(placement,log);
        activeReturn=current.session.returnMode;
        await deliver(current,{layerCounts:placement.layerCounts,...nanoAssignment(placement,'remote',profile),
          ...(elastic&&{active:current.activeDevices}),...(tail&&{returnMode:activeReturn})},everyLayer.slice(placement.layerCounts.slice(0,cards.length).reduce((a,b)=>a+b,0)));
      }
      if(automatic) await place(false);
      // The native stream stays open across requests. Only the local admin
      // can enqueue work. The first request owns this coordinator until release.
      function finished(out) {
        current.requests++;
        last.set(id,'Report written to '+out);
        log('Finished '+id+' report '+out);
      }
      async function nextRequest(out) {
        finished(out);
        if(!resident||current.disconnected||socket.destroyed) return null;
        const wait=Promise.withResolvers();
        current.start=wait.resolve;
        current.idleUntil=Date.now()+residentIdleMs;
        current.status='resident';
        const timer=setTimeout(()=>{current.status='releasing';wait.resolve(null);},residentIdleMs);
        let next;
        try {next=await wait.promise;}
        finally {clearTimeout(timer);delete current.idleUntil;}
        if(!next||current.disconnected||socket.destroyed) return null;
        nextPolicy=next.policy;
        current.status='running';
        return {...next,requestedAt:performance.now()};
      }
      for(;;) {
        const channel={socket,read,cache,verifyLocal,placement,choice:elastic?{...choice,linuxDevices:current.activeDevices}:choice,
          ...(placement&&nanoAssignment(placement,'coordinator',profile)),
          ...(elastic&&{linuxDevices:current.activeDevices}),...(layers&&{layerFiles:true,windowsWorkers}),workers,peerWorkers:remoteWorkers,returnMode:activeReturn,layerCounts:placement?.layerCounts,
          transfer:current.requests?null:current.transfer,requestedAt,placementMs:performance.now()-requestedAt,
          capacity,warmPrefix,rows,pipeline,draftMode,resident,completed:current.requests,review:current.review,
          report:runReports(opts,state,shareReports,false,reportSlots,sample=>onPhaseSample?.(sample,pool?.active),task.prefill),prefill:task.prefill,expertFrames:current.expertFrames,link:current.link,linkFormat:task.linkFormat,
          nextRequest:resident?nextRequest:undefined};
        if(reviewEnabled) channel.rebalance=async()=>{
          const start=performance.now();
          await cache.recheck?.();
          // Calibrate only on this session's fixed roster and return mode.
          const snapshot=await resources(true,channel.recorder?.promptSample);
          let review;
          if(elastic){
            const trial=planInventory(snapshot,pool,true,memory);
            current.omitted=trial.plan.omitted;
            review=reviewInventory(snapshot,pool,trial);
          } else if(privateNano||autoPrivate) review={from:placement.layerCounts,to:placement.layerCounts,reload:false,reason:'keep',freeBytes:snapshot.devices.map(d=>d.freeBytes)};
          else review=reviewResident(snapshot,placement,memory);
          if(activeReturn!==current.session.returnMode) {
            review.reload=true;
            review.reason='return-mode';
          }
          review=cooldown.review(review);
          if(elastic&&review.reason==='balance-cooldown') current.omitted=pool.plan.omitted;
          await put(socket,{reload:review.reload});
          review.probeMs=performance.now()-start;
          current.review=channel.review=review;
          log('Rebalance '+id+' '+JSON.stringify(review));
          return review.reload;
        };
        current.channel=channel;
        const result=await run({...task,config:file,execute:true},channel);
        if(!resident) finished(task.out);
        if(!result?.reload) break;
        if(!reviewEnabled||!current.review?.reload||!result.next) throw Error('Unexpected placement restart');
        task=result.next;
        requestedAt=task.requestedAt;
        current.status='rebalancing';
        // Both pools close before measuring raw free bytes and choosing a
        // final assignment. No model files are requested during a restart.
        await place(true);
        current.status='running';
      }
    } catch(error) {
      last.set(id,format(error));
      throw error;
    } finally {
      if(running===id) running=undefined;
      live.delete(id);
      gone.resolve();
    }
  }

  // The enrollment protocol accepts no certificates as authority. It can
  // request approval only. All model bytes require a fresh authenticated
  // session AND an exact match in the locally approved certificate list.
  const listen=()=>createTls({...tlsSettings,...keys,requestCert:true,rejectUnauthorized:false,
    ALPNProtocols:[enroll,work,cachedWork,flashAlpn,shareProtocol,...(opts['peer-links']?[observed]:[])],handshakeTimeout:10000},socket=>{
    socketOptions(socket);
    if(stopped) return socket.destroy();
    const read=reader(socket,true);
    const session=socket.alpnProtocol===enroll?registration:[work,cachedWork].includes(socket.alpnProtocol)?worker:socket.alpnProtocol===flashAlpn?flash.worker:socket.alpnProtocol===shareProtocol?sharer:
      socket.alpnProtocol===observed&&opts['peer-links']?look:null;
    if(!session) return socket.destroy();
    session(socket,read).then(()=>socket.end(),e=>{
      log('Session closed '+socket.remoteAddress+' '+format(e));
      socket.destroy();
    });
  });
  const servers=binds.map(listen);
  for(const server of servers) {
    // Resident offers, bounded IPv4 observations (28 pairs) and controls.
    server.maxConnections=maxOffers+2*28+16;
    server.on('connection',s=>{
      clients.add(s);
      s.once('close',()=>clients.delete(s));
      s.on('error',()=>{});
    });
  }

  const pipe=pipeName(),token=fresh();
  const admin=createPipe(s=>{
    s.on('error',()=>{});
    (async()=>{
      const msg=await get(reader(s),5000);
      if(msg.token!==token) throw Error('Invalid local control token');
      const value=await command(msg);
      await put(s,{value});
      if(msg.command==='stop') void close();
    })().catch(e=>put(s,{error:format(e)}).catch(()=>{})).finally(()=>s.end());
  });
  async function close() {
    if(stopped) return;
    stopped=true;
    desk.close();
    for(const p of pending.values()) p.resolve(null);
    // Let a running request hand its report to the other site first.
    const busy=[...live.values()].filter(c=>c.channel?.stop);
    for(const c of busy) c.channel.stop();
    if(busy.length) await limit(Promise.all(busy.map(c=>c.gone)),8000).catch(()=>{});
    await flash.leave('stopping');
    for(const s of clients) s.destroy();
    // Keep the control endpoint reserved until the decoder and stages exit.
    await flashTask;
    await pool.release();
    for(const s of [...servers,admin]) if(s.listening) s.close();
    if((await json(ctl).catch(()=>null))?.token===token) await unlink(ctl);
  }
  try {
    for(const [i,server] of servers.entries()) {
      server.listen({...binds[i],exclusive:true});
      await once(server,'listening');
    }
    admin.listen(pipe);
    await once(admin,'listening');
    await save(ctl,{pipe,token});
  } catch(e) {await close();throw e;}
  for(const {host,port} of binds) log('Moenet listening on '+host+':'+port+' using '+dir+
    (host===bindings.internal?'. Internal address, connections count as local network':host===bindings.external?'. External address, connections count as internet':''));
  log('Server certificate SHA-256 pin '+pin);
  for(const w of workers) log(workerLabel(w));
  return {pin,close,status};
}

async function dial(target,pin,keys,cacheOnly=false,localAddress=undefined,raw=undefined,own=undefined) {
  const protocol=own??(raw?observed:keys?(cacheOnly?cachedWork:work):enroll);
  // Bootstrap trust uses a mandatory out-of-band leaf fingerprint.
  // Before sending any request, check the pin, role, ALPN and lifetime.
  const socket=tlsConnect({...tlsSettings,...keys,...(raw?{socket:raw}:{...target,...(localAddress&&{localAddress})}),servername:serverName,
    ALPNProtocols:[protocol],rejectUnauthorized:Boolean(keys)});
  if(raw) socket.on('error',()=>{});
  else socketOptions(socket);
  try {
    await limit(once(socket,'secureConnect'),15000);
    const cert=socket.getPeerX509Certificate();
    if(socket.alpnProtocol!==protocol||!cert||sha(cert.raw)!==pin||
       !cert.checkHost(serverName,{subject:'never',wildcards:false})||
       Date.parse(cert.validFrom)>Date.now()||Date.parse(cert.validTo)<Date.now())
      throw Error('Server pin, certificate lifetime or role mismatch');
    return {socket,read:reader(socket,true)};
  } catch(e) {socket.destroy();throw e;}
}

// The public address of a local port, as the coordinator sees it. The port must be
// free again afterwards, because Node cannot share one on Windows. A reset does that at once.
async function observePort(target,pin,keys,localPort,localAddress) {
  const raw=tcpConnect({...target,localPort,...(localAddress&&{localAddress}),family:4,noDelay:true}),closed=new Promise(r=>raw.once('close',r));
  raw.on('error',()=>{});
  try {
    await limit(once(raw,'connect'),5000);
    const own=raw.localAddress,{read}=await dial(target,pin,keys,false,undefined,raw),seen=await get(read,5000);
    return {seen,own};
  } finally {
    raw.resetAndDestroy();
    await closed;
  }
}

// Offer the files of one folder to the coordinator of an existing enrollment.
export async function shareFolder(opts,{log=console.log,...rest}={}) {
  const state=resolve(opts.state??defaultState);
  await privateDir(state);
  if(!existsSync(join(state,'site.local.json'))) throw Error('--share-model needs an approved enrollment. Use --join first');
  const {request,host,port,pin}=await json(join(state,'enrollment.json'));
  const named=Object.values(siteBindings(opts)),keys=await credentials(join(state,'worker-tls'),'linux');
  return shareModel({dir:resolve(opts['share-model']),pin:opts['layout-sha256'],maxMbps:opts['max-mbps'],id:workerId(request),put,get,
    connect:()=>dial({host,port},pin,keys,false,named.length===1?named[0]:undefined,undefined,shareProtocol)},{log,...rest});
}

// A failed request is never replayed. Reconnect only an already enrolled
// pool after transient worker or connection loss. Configuration and trust
// failures are terminal, as is an explicit successful release.
export async function watchElastic(opts,{join=joinServer,sleep=pause,log=console.error}={}) {
  if(!opts['auto-gpus']||opts.join) throw Error('Reconnection requires --worker --auto-gpus');
  let delay=1000;
  for(;;) {
    try {return await join(opts);}
    catch(error) {
      const transient=['ECONNRESET','EPIPE','ETIMEDOUT','ECONNREFUSED','ENETUNREACH','EHOSTUNREACH'].includes(error.code)||
        ['Unexpected EOF in expert channel','The connection ended before the report','GPU site connection closed',
         'GPU PCI assignment changed after placement','No eligible workers or invalid host inventory'].includes(error.message)||
        error.cause?.message==='Unexpected EOF in expert channel';
      if(!transient||process.exitCode) throw error;
      log('Pool disconnected. '+error.message+'. Retrying discovery in '+delay+' ms. No request will be replayed.');
      await sleep(delay);
      delay=Math.min(15000,delay*2);
    }
  }
}

// A worker that may use the cards holds the lock of its state folder. Loading Nano
// and Flash side by side would fill them, and fail only after minutes.
export async function joinServer(opts,hooks={}) {
  if(!opts['allow-inference']) return joinWorker(opts,hooks);
  const state=resolve(opts.state??defaultState);
  await privateDir(state);
  const unlock=await lockWorker(state,'Nano',{log:hooks.log??console.log,...hooks.lock});
  try {return await joinWorker(opts,hooks);}
  finally {await unlock();}
}

async function joinWorker(opts,{offerWindow=prefillOffer,receiveFiles=receiveLayers,receiveLayer=receiveLayerFiles,run=runSite,probe:probeHook,prepare=prepareCache,prepareLayers=prepareLayerCache,resolveLocal=localWorkers,marks=cardMarks,testLocal=testCards,beating,time=layerTime,peerOptions,privateSource=process.env,privatePricer,discover=discoverLinuxGpus,log=console.log}={}) {
  const model=gpuModel(opts.profile),{id:profile}=model;
  const enrollOnly=opts['enroll-only']===true;
  if(enrollOnly&&(!opts.join||opts['allow-inference']||opts['sync-only']||opts.layers!==undefined||opts['peer-links']))
    throw Error('--enroll-only requires --join without transfers or inference');
  const modelDir=opts['model-dir']===undefined?undefined:resolve(opts['model-dir']);
  const state=resolve(opts.state??defaultState);
  await privateDir(state);
  const tls=join(state,'worker-tls'),enrollment=join(state,'enrollment.json');
  const file=join(state,'site.local.json');
  if(opts['allow-inference']&&opts['sync-only']) throw Error('Choose sync only or allow inference');
  const cacheOnly=Boolean(opts['cache-only']),resident=Boolean(opts.resident);
  const fullSync=Boolean(opts['full-cache']);
  const tail=Boolean(opts.tail),tailSync=tail&&Boolean(opts['sync-only']);
  if(tail&&(opts.join||fullSync||!nativeExperts(profile)||!existsSync(file)||
      (tailSync?(cacheOnly||resident):(!resident||!cacheOnly||!opts['allow-inference']))))
    throw Error('--tail needs an enrolled MXFP4 worker and either --sync-only or --cache-only --resident --allow-inference');
  if(fullSync&&(!opts['sync-only']||opts.join||!nativeExperts(profile)||cacheOnly||resident||opts['allow-inference']||!existsSync(file)))
    throw Error('--full-cache requires --worker --profile mxfp4 --sync-only and an existing enrollment');
  const want=opts.layers===undefined?fullSync?everyLayer:undefined:parseLayers(opts.layers);
  if(opts.layers!==undefined&&(fullSync||tail||cacheOnly)) throw Error('--layers FIRST-LAST names the layers to keep on this worker. It needs a session that may sync');
  if(resident&&!cacheOnly) throw Error('--resident needs --cache-only and --allow-inference');
  if(cacheOnly&&(!opts['allow-inference']||!existsSync(file)||opts.join))
    throw Error('--cache-only needs --worker --allow-inference and an existing enrollment');
  const elastic=opts['auto-gpus']===true;
  if(elastic&&(opts.join||!cacheOnly||!resident||!tail||!nativeExperts(profile)||
      opts['layer-ms']!==undefined||opts['linux-devices']!==undefined||
      (opts.backend!==undefined&&opts.backend!=='native')||(opts.experts!==undefined&&opts.experts!=='int8')))
    throw Error('--auto-gpus requires an enrolled native MXFP4 worker with --tail --resident --cache-only --allow-inference');
  const choice=elastic?{backend:'native',experts:'int8'}:chosenWorkers(opts),bindings=siteBindings(opts);
  let saved;
  if(existsSync(enrollment)) {
    saved=await json(enrollment);
    // A typo in the initial pin must be correctable before enrollment.
    // Once installed, changing trust requires a new private state directory.
    if(opts.pin&&!existsSync(file)&&/^[0-9a-f]{64}$/i.test(opts.pin)) saved.pin=opts.pin.toLowerCase();
    if((opts.join&&saved.host!==opts.join)||(opts.pin&&saved.pin!==opts.pin.toLowerCase())||
        (opts.port&&saved.port!==Number(opts.port))||
        (opts.hostname&&saved.request.hostname!==opts.hostname)||
        (profile==='iq2'&&modelDir&&modelDir!==saved.dir)||
        (opts['linux-devices']&&saved.request.linuxDevices.join(',')!==opts['linux-devices']))
      throw Error('Enrollment settings changed. Use a fresh --state directory to register again');
  } else {
    if(!opts.join||!/^[0-9a-f]{64}$/i.test(opts.pin??'')) throw Error('First join requires --join HOST --pin SHA256');
    const linuxDevices=(opts['linux-devices']??'Vulkan0').split(',');
    if(linuxDevices.length>maxCards) throw Error('Expected at most '+maxCards+' GPUs per box');
    siteChoice({site:'linux',profile,linuxDevices,...choice});
    if(opts['vram-limit']!==undefined) localVramLimits({site:'linux',linuxDevices,
      vramLimitBytes:parseVramLimit(opts['vram-limit'])});
    const advertise={host:opts.join,port:Number(opts.port??defaultPort)};
    const linux={bind:{host:'0.0.0.0',port:advertise.port},advertise};
    const request=await createWorkerRequest(tls,{hostname:opts.hostname??hostname(),
      linux,linuxDevices});
    // Keep the original IQ2 directory and credentials when changing profiles.
    saved={...advertise,pin:opts.pin.toLowerCase(),request,
      dir:profile==='iq2'&&modelDir?modelDir:join(state,'chain4')};
    if(profile!=='iq2'&&modelDir) saved[dirKey[profile]]=modelDir;
    await save(enrollment,saved);
  }
  const {request,host,port,pin}=saved;
  layerCosts(opts['layer-ms'],request.linuxDevices);
  // Resolve before connecting. A worker that only syncs needs no GPU.
  const local={site:'linux',profile,linuxDevices:request.linuxDevices,...choice};
  siteChoice(local);
  const resolved=opts['allow-inference']&&!elastic?await testLocal(await resolveLocal(local),join(state,'self-test.local.json'),{log}):undefined,workers=resolved?.map(workerSummary);
  const probe=probeHook??(config=>placementDevices(config,resolved));
  const verifyLocal=nativeLaunchGuard(resolved,join(state,'self-test.local.json'),resolveLocal,testLocal);
  const layerMs=await siteTimes(state,resolved,opts['layer-ms'],time,log);
  const capFile=join(state,'vram.local.json'),timesFile=join(state,'layer-ms.local.json');
  // A pool may include newly arrived or temporarily absent device IDs.
  // Limits remain local and are filtered again after subset selection.
  if(elastic&&opts['vram-limit']!==undefined) await save(capFile,parseVramLimit(opts['vram-limit']));
  const budget=elastic?{}:await operatorBudget(state,opts['vram-limit'],{site:'linux',linuxDevices:request.linuxDevices});
  const savedTimes=elastic&&existsSync(timesFile)?await json(timesFile):{};
  const refused=new Map(); // Until the next connection.
  async function scan(rows,residentProbe,connected=true) {
    const limits=existsSync(capFile)?await json(capFile):{};
    const prior=JSON.stringify(savedTimes);
    const cards=await inventory({discover,profile,limits,time,saved:savedTimes,refused,log,
      test:(worker,mayTest)=>testLocal([worker],join(state,'self-test.local.json'),{log,mayTest}),rows,connected,resident:residentProbe});
    if(JSON.stringify(savedTimes)!==prior) await save(timesFile,savedTimes);
    return cards;
  }
  const links={bindings,peers:await operatorPeers(state,opts)};
  // With both addresses named, the system's own route decides which one is used.
  const named=Object.values(bindings),source=named.length===1?named[0]:undefined;
  const dir=profile==='iq2'?saved.dir:modelDir??cacheDir(saved,profile);
  for(const other of gpuProfiles) if(other!==profile&&!relative(cacheDir(saved,other),dir))
    throw Error('Profile '+profile+' requires a separate --model-dir from '+other);
  const id=workerId(request),target={host,port},linuxCount=request.linuxDevices.length,many=linuxCount>2;
  // Offer layer files unless this folder has only the four segment files. An
  // older coordinator ignores the offer.
  const held=enrollOnly?[]:await heldLayers(dir,profile),offered=enrollOnly||held.length>0||(!cacheOnly&&!segmentSet(dir));
  if(!offered&&(many||opts.layers)) throw Error('This session needs one file per layer. Run layers split --profile '+profile+' --from '+dir);
  if(!existsSync(file)) {
    const {socket,read}=await dial(target,pin,undefined,false,source);
    try {
      log('Registration code '+id+' for '+request.hostname+'. Compare on the server before approval.');
      await put(socket,request);
      // A release without layer files closes the connection without a reason.
      const {response,denied,windowsDevice,bind}=await get(read,ttl+15000).catch(cause=>{
        throw many?Error('The coordinator closed the registration. More than two GPUs need a coordinator that supports one file per layer',{cause}):cause;
      });
      if(denied) throw Error('Registration denied or expired');
      const cfg={site:'linux',profile,tls,dir,windowsDevice,...(many&&{layerFiles:true}),linuxDevices:request.linuxDevices,
        network:{server:{bind,advertise:target}}};
      siteConfig(cfg);
      await save(enrollment,saved);
      await installWorker(tls,request,response);
      await save(file,cfg);
    } finally {socket.destroy();}
  }

  if(enrollOnly) {
    await credentials(tls,'linux');
    log('Enrollment installed. No worker started and no model files transferred.');
    return;
  }
  if(elastic&&opts['peer-links']) throw Error('--peer-links needs a fixed GPU list. Start without --auto-gpus');
  if(!opts['peer-links']&&(opts['peer-address']!==undefined||opts['peer-listen']!==undefined)) throw Error('--peer-address and --peer-listen need --peer-links');
  const peers=opts['peer-links']&&offered&&opts['allow-inference']?new PeerSite({id,address:opts['peer-address'],listen:opts['peer-listen'],site:links,
    observe:async port=>observePort(target,pin,await credentials(tls,'linux'),port,source),...peerOptions}):undefined;
  if(peers) log(peers.notice());
  // Measure cold cards before starting the connection timeout. At each
  // request we probe again, even if the worker sat idle for a long time.
  let marked=local;
  if(elastic) {
    if(held.length!==everyLayer.length) throw Error('Automatic GPU pools require all 28 cached MXFP4 layers');
    marked={boundCards:await scan(16,false,false)};
  }
  const ownMarks=opts['allow-inference']?await marks(marked,pin).catch(()=>undefined):undefined;
  const {socket,read}=await dial(target,pin,await credentials(tls,'linux'),cacheOnly,source);
  try {
    const allowInference=Boolean(opts['allow-inference']);
    const splitOffer=allowInference&&offered&&nativeExperts(profile)&&process.env.MOENET_EXPERT_OVERLAP==='1'&&
      (elastic||resolved.filter(w=>offersNanoSplit(w)).length>=2);
    const exactOffer=splitOffer&&(elastic||resolved.filter(w=>offersNanoExact(w)).length>=2);
    const privateReady=allowInference&&!opts['sync-only']&&offered&&!elastic&&nativeExperts(profile);
    const quotes=privateReady&&!!privateSource.MOENET_EXPERT_PRIVATE_PRICES;
    const windowOffer=allowInference?offerWindow('nano',{cards:elastic?marked.boundCards.length:linuxCount}):undefined;
    await put(socket,{id,allowInference,syncOnly:Boolean(opts['sync-only']),profile,routing:1,sessionVersion:2,resident,rebalance:resident?1:0,fullSync:fullSync&&linuxCount===2,tail,...(elastic&&{elastic:1}),...(workers&&{workers}),
      ...(splitOffer&&{nanoSplit:1}),...(exactOffer&&{nanoExact:1,nanoPrivate:1}),
      ...(privateReady&&{privatePlacement:1}),...(quotes&&{privatePrices:1}),
      ...(offered&&{layerFiles:1}),...(!opts['no-report']&&{report:1,...(process.env.MOENET_EXPERT_PROFILE&&{expertFrames:1})}),...(allowInference&&{link:1,formats:packedFormats}),
      // A session of three or more plans with fixed GPUs per machine.
      ...(offered&&!elastic&&{chain:1}),...(peers&&{peerLinks:1}),...(ownMarks&&{marks:ownMarks}),
      batch:{rows:maxRows,depth:maxPipeline,...(windowOffer&&{prefill:windowOffer}),drafts:maxGpuDraft,ahead:1,reportSlots:maxWorkerSlots}});
    const accepted=await get(read);
    if((accepted.profile??'iq2')!==profile)
      throw Error('Profile mismatch. Start both server and worker with the same --profile');
    if(accepted.reason) throw Error('Refused by the coordinator. '+String(accepted.reason).slice(0,300));
    const layers=offered&&accepted.layerFiles===1;
    if(!layers&&accepted.accepted) {
      if(many||opts.layers||(fullSync&&linuxCount!==2)) throw Error('The coordinator does not use one file per layer. Upgrade it and run layers split there');
      if(cacheOnly&&held.length&&!segmentSet(dir)) throw Error('The coordinator uses the four segment files and '+dir+' has only layer files. Upgrade the coordinator or run layers split there');
    }
    const windowsWorkers=layers?accepted.windowsWorkers:[],canChain=layers&&accepted.chain===1;
    const splitEnabled=splitOffer&&layers&&accepted.nanoSplit===1;
    const exactEnabled=exactOffer&&layers&&accepted.nanoExact===1;
    const offer=exactEnabled?offersNanoExact:offersNanoSplit;
    const announce=devices=>(splitEnabled||exactEnabled)&&!elastic?devices.map((d,i)=>({...d,
      ...(offer(resolved[i])&&{[exactEnabled?'nanoExact':'nanoSplit']:true})})):devices;
    if(want&&want.at(-1)!==27&&!canChain) throw Error('The coordinator accepts only --layers FIRST-28');
    if(!Array.isArray(windowsWorkers)) throw Error('Unexpected coordinator GPUs');
    if((accepted.elastic??0)!==Number(elastic)) throw Error('Automatic GPU pools need matching software on both sites');
    if((accepted.tail??false)!==tail) throw Error('Tail requires alpha.11 on both sites');
    if((accepted.fullSync??false)!==(fullSync&&linuxCount===2)) throw Error('Full-cache sync needs alpha.7 or newer at both sites');
    let cfg=await json(file);
    if(resident&&(!accepted.resident||accepted.sessionVersion!==2)) throw Error('Upgrade server to alpha.6 for residency');
    if(cacheOnly&&(!accepted.cacheOnly||accepted.routing!==1)) throw Error('Server requires an upgrade for cache-only');
    if(!accepted.accepted||accepted.windowsDevice!==cfg.windowsDevice)
      throw Error('Unexpected coordinator or GPU assignment');
    // Reapply only the worker's own policy when refreshing the generated site file.
    if(cfg.profile!==profile||cfg.dir!==dir||
       JSON.stringify(cfg.vramLimitBytes)!==JSON.stringify(budget.vramLimitBytes)) {
      const {vramLimitBytes:previous,...base}=cfg;
      const active={...base,...budget,profile,dir};
      siteConfig(active);
      await save(file,active);
      cfg=active;
    }
    const code=[pin,pin.slice(0,16)];
    const link=!allowInference?undefined:accepted.link===1?await classifyLink(socket,read,links,code,false):
      agree(ownView({...links,codes:code,localAddress:socket.localAddress,remoteAddress:socket.remoteAddress}));
    if(canChain&&link&&Number.isFinite(link.rttMs)) await linkSpeed(socket,read,link.rttMs,false);
    if(link) log('Link to the coordinator: '+describeLink(link));
    log('Approved worker '+id+'. Checking the local model files.');
    const progress=()=>{
      let last='';
      return ({file,received,total})=>{
        const pct=Math.floor(received*100/total);
        const step=file+' '+Math.floor(pct/5);
        if(step!==last) log(file+' '+pct+'%');
        last=step;
      };
    };
    const reviewEnabled=resident&&accepted.sessionVersion===2&&accepted.rebalance===1&&accepted.routing===1;
    let result,cache;
    if(layers&&cacheOnly) {
      cache=await prepareLayers(cfg,tail);
      await put(socket,{cached:true,held:cache.held,verifyMs:cache.verifyMs,tail});
      log('Found layer files '+layerRange(cache.held)+'. Files are hashed when a split first uses them.');
    } else if(layers) {
      const devices=want||tailSync?undefined:await probe({...cfg,...choice}).then(announce).catch(e=>{log('GPU probe failed. '+format(e));});
      await put(socket,{held,want,devices,...(canChain&&{late:1})});
      const {assigned,skip=false}=await get(read,600000);
      heldRange(assigned,true);
      const requested=tailSync?[]:want;
      if(requested&&(assigned.length!==requested.length||assigned.some((p,i)=>p!==requested[i])))
        throw Error('Coordinator changed the requested layer range');
      if(skip) {
        if(!canChain||tailSync||assigned.some(p=>!held.includes(p))||(model.tail&&(!allowInference||want!==undefined)))
          throw Error('Missing assigned layer transfer');
        result={parts:[],transferredBytes:0,reusedBytes:0};
      } else {
        log('Assigned layers '+layerRange(assigned)+'. Receiving the files that are missing here.');
        result=await receiveLayer(socket,read,dir,{profile,assigned,held},progress());
      }
      log('Synchronized '+id+'. Received '+result.transferredBytes+' bytes. Reused '+result.reusedBytes+'.');
    } else if(cacheOnly) {
      cache=await prepare(cfg,model.head,reviewEnabled,tail);
      const {reusedBytes,verifyMs}=cache;
      await put(socket,{cached:true,reusedBytes,verifyMs,fullCache:cache.fullCache===true,tail});
      log('Cache verified in '+Math.round(verifyMs)+' ms. Received 0 model bytes. Reused '+reusedBytes+'.');
    } else {
      result=await receiveFiles(socket,read,dir,undefined,progress(),{profile,linuxCount,...(fullSync&&{fullCache:true}),...(tailSync&&{tailSync:true})});
      log('Synchronized '+id+'. Received '+result.transferredBytes+' bytes. Reused '+result.reusedBytes+'.');
    }
    if(!(await get(read,600000)).ready) throw Error('Missing layer confirmation');
    if(opts['sync-only']) return result;
    for(const w of workers??[]) log(workerLabel(w));
    log(resident?'Ready for resident inference. Keep this connection open.':allowInference?'Ready for one inference trial':'Connected with GPU execution disabled');
    let task;
    // The coordinator can ask for the free memory before it decides which
    // machines take part.
    const privateAuto=privateReady&&layers&&accepted.privatePlacement===1;
    const owner=privateAuto&&quotes?nanoOwner(id,profile,request.linuxDevices.map((id,i)=>({
      id,worker:resolved[i],layerMs:Object.fromEntries([8,16].map(n=>[n,layerCosts(layerMs,request.linuxDevices,n)[id]]))})),{source:privateSource,pricer:privatePricer}):undefined;
    const nextPlacement=ms=>nextNanoMessage({socket,read,get,put,owner},ms);
    while((task=await nextPlacement(24*60*60*1000)).probe||task.peer) {
      if(!canChain||!allowInference) throw Error('Unexpected GPU memory request');
      if(task.peer) {
        if(!peers||accepted.peerLinks!==1) throw Error('Direct links are off here');
        await put(socket,await peers.handle(task.peer));
        continue;
      }
      const costs=layerCosts(layerMs,request.linuxDevices,task.rows);
      await put(socket,{devices:announce(await probe({...cfg,...choice})).map(d=>({...d,layerMs:costs[d.id]})),
        ...(layerMs!==undefined&&{timingSource:opts['layer-ms']===undefined?'auto':'override'})});
    }
    if(!allowInference) throw Error('Inference requires local --allow-inference');
    const extended=accepted.sessionVersion===2;
    const capacity=extended?task.capacity:stageCap,warmPrefix=extended?task.warmPrefix:0;
    if(!Number.isSafeInteger(capacity)) throw Error('Missing session capacity');
    // Coordinators through alpha.9 never sent draftMode.
    const {rows=defaultRows,pipeline=legacyPipeline,draftMode='fixed'}=task;
    gpuDraftMode(draftMode,extended);
    checkWindow(rows,pipeline,task.prefill,windowOffer);
    const {chain}=task;
    if(chain) {
      const {boxes,box}=chain;
      if(!canChain||!Number.isInteger(box)||!Array.isArray(boxes)||boxes.length<2||boxes.length>maxBoxes||
         boxes.some(b=>!Array.isArray(b)||!b.length||b.length>maxCards||new Set(b).size!==b.length||
           b.some(id=>typeof id!=='string'||!/^Vulkan(0|[1-9]\d*)$/.test(id)))||
         boxes[box-1]?.length!==linuxCount||boxes[box-1].some((id,i)=>id!==request.linuxDevices[i]))
        throw Error('Invalid place in a session with other machines');
    }
    const layerOptions=layers?{localCards:1+windowsWorkers.length,...(chain&&{box:chain.box,boxes:chain.boxes.map(b=>b.length)})}:undefined;
    const remoteCount=chain?chain.boxes.flat().length:linuxCount;
    const last=!chain||chain.box===chain.boxes.length;
    const plan=gpuPlan(task.tokens,remoteCount,profile,undefined,capacity,rows,draftMode,false,[],undefined,layerOptions);
    const costs=layerCosts(layerMs,request.linuxDevices,rows);
    if(layerMs!==undefined&&!Object.keys(costs).length) log('No '+rows+'-row --layer-ms. Placing layers without timings.');
    if(warmPrefix!==0&&(!Number.isSafeInteger(warmPrefix)||warmPrefix<=2048||
       warmPrefix!==Math.min(task.tokens,plan.context-gpuWarmReserve(plan.maxDraft)))) throw Error('Invalid coordinator warm-up prefix');
    let cards;
    async function reportDevices(residentProbe=false) {
      if(elastic) {
        cards=await scan(rows,residentProbe);
        const currentMarks=await marks({boundCards:cards},pin).catch(()=>undefined);
        return put(socket,{devices:cards.map(({worker,...d})=>d),workers:cards.map(d=>d.worker),marks:currentMarks});
      }
      const devices=announce(await probe({...cfg,...choice})).map(d=>({...d,layerMs:costs[d.id]}));
      requireTimings(devices,rows);
      await put(socket,{devices,...(layerMs!==undefined&&{timingSource:opts['layer-ms']===undefined?'auto':'override'})});
    }
    async function rebalance() {
      await cache.recheck?.();
      await reportDevices(true);
      const {reload,onward}=await get(read,120000);
      if(typeof reload!=='boolean') throw Error('Missing resident placement decision');
      channel.onward=onward;
      return reload;
    }
    const {hops,relayed}=chain??{};
    if(hops?.includes('direct')&&!peers) throw Error('Direct links are off here');
    const neighbours=hops?.includes('direct')?peers.neighbours(chain):undefined;
    let channel;
    for(;;) {
      let layerCounts,returnMode,fetch,onward,active,selection,nanoSplit;
      if(accepted.routing===1) {
        await reportDevices();
        ({layerCounts,returnMode,fetch=[],onward,active,nanoSplit}=await nextPlacement(120000));
        if(nanoSplit!==undefined&&!(nanoSplit?.version===3?exactEnabled&&accepted.nanoPrivate===1:nanoSplit?.version===2?exactEnabled:splitEnabled)) throw Error('Unnegotiated Nano expert placement');
        if(elastic) selection=selectInventory(cards,active);
        else if(active!==undefined) throw Error('Unexpected GPU selection');
        // Every machine of a chain learns the mode. Only the last one needs the tail.
        if(tail||chain?!['full','head'].includes(returnMode):returnMode!==undefined)
          throw Error('Unexpected GPU return mode');
        if(returnMode==='head'&&((last&&(!tail||!reviewEnabled))||pipeline<=1)) throw Error('Invalid head return session');
        if(!Array.isArray(layerCounts)) throw Error('Missing GPU placement');
        if(!layers&&nativeExperts(profile)&&layerCounts[0]<7&&(!reviewEnabled||!cache?.fullCache)) throw Error('GPU placement exceeds verified cache');
        const count=elastic?active.length:remoteCount;
        gpuPlan(task.tokens,count,profile,layerCounts,capacity,rows,draftMode,returnMode==='head',[],undefined,layerOptions);
        if(privateAuto&&nanoSplit!==undefined) {
          if(!owner) throw Error('No private Nano price offer for this assignment');
          owner.accept(nanoSplit);
        }
        heldRange(fetch,true);
        if(fetch.length) {
          if(!canChain||cacheOnly||want!==undefined) throw Error('Unexpected layer transfer');
          // Only layers of this machine's own place in the plan.
          const own=chainParts({layerCounts,boxes:chain?.boxes??[request.linuxDevices],devices:Array(1+windowsWorkers.length).fill({box:0})})[(chain?.box??1)-1];
          if(fetch.some(p=>!own.includes(p))) throw Error('Transfer does not match the assigned layers');
          log('Receiving layers '+layerRange(fetch)+' for this session.');
          await receiveLayer(socket,read,dir,{profile,assigned:fetch,tail:false},progress());
        }
        log('Routed layers '+layerCounts.join('/')+(chain?'. This is machine '+chain.box+' of '+chain.boxes.length:''));
      }
      // Checks before the start can take minutes, and the coordinator of a chain gives
      // up a machine that stays silent. This side waits as long as the others need.
      const waiting=chain?heartbeat(socket,beat,{...beating,silentMs:Infinity}):undefined;
      channel={socket,read,cache,verifyLocal,choice:selection?.choice??choice,workers:selection?.workers??workers,
          ...(nanoSplit!==undefined&&{nanoSplit}),
          ...(elastic&&{linuxDevices:active,localPci:selection.pci}),...(layers&&{layerFiles:true,windowsWorkers}),...(chain&&{chain:{boxes:chain.boxes,box:chain.box,...(hops&&{hops})},beat:true,beating,started:waiting.stop,relayed}),...(neighbours&&{neighbours,onward}),layerCounts,returnMode,capacity,warmPrefix,rows,pipeline,draftMode,resident,rebalance:reviewEnabled?rebalance:undefined,
          ...(typeof task.expertWarmup==='boolean'&&{warmup:task.expertWarmup}),
          report:runReports(opts,state,accepted.report===1,true,
            nanoReportSlots([{shareReports:true,reportSlots:task.reportSlots}]),undefined,task.prefill),prefill:task.prefill,link,legacyLinkReport:accepted.report===1&&accepted.link!==1};
      let result;
      try {result=await run({config:file,execute:true,tokens:task.tokens},channel);}
      finally {waiting?.stop();}
      if(!result?.reload) break;
      if(!reviewEnabled) throw Error('Unexpected placement restart');
    }
  } finally {
    peers?.close();
    socket.destroy();
  }
}
