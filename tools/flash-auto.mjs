// One route format for local files and enrolled workers. No network I/O,
// model access or device allocation belongs in this module.
import {isDeepStrictEqual} from 'node:util';
import {orderFlashSites} from '../runtime/wan/placement-topology.mjs';
import {planFlashDistributed} from '../runtime/wan/flash-placement.mjs';
import {flashRoute} from '../runtime/wan/flash-runtime.mjs';
import {assignmentBytes} from '../runtime/wan/flash-assignment.mjs';
import {flashMaxOffers,flashMaxRemote,flashGeometry,flashRouted} from '../runtime/wan/flash-model.mjs';
import {maxBoxes} from '../runtime/wan/layer-files.mjs';
import {parseVramLimit,pciAddress} from '../runtime/wan/gpu-memory.mjs';
import {linkFormat} from '../runtime/wan/link-format.mjs';
import {flashFormats} from '../runtime/wan/flash-codec.mjs';
import {batchRows,contextSize} from '../runtime/wan/context.mjs';
import {pipelineDepth} from '../runtime/wan/lanes.mjs';
import {validateExpertPlan,residentStages} from '../runtime/wan/resident-experts.mjs';
import {poolWorker} from '../runtime/wan/expert-pool.mjs';
import {localBorders,localMoves,validatePrivateRoute} from '../runtime/wan/private-experts.mjs';


const siteId=id=>typeof id==='string'&&/^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$/.test(id);
const digest=x=>typeof x==='string'&&/^[a-f0-9]{64}$/.test(x);
const bytes=n=>Number.isSafeInteger(n)&&n>0;
const record=v=>v!==null&&typeof v==='object'&&!Array.isArray(v);
const known=(v,keys)=>record(v)&&Object.keys(v).every(k=>keys.includes(k));
const architectures={
  cuda:['sm_120','sm_89'],hip:['gfx906','gfx1201'],sycl:['intel_gpu_bmg_g21','intel_gpu_bmg_g31']
};

// Every site replays the search. Version 4 prices shared helper load
// against the current pipeline peak and accepts phase-only tables.
export const exactPlanner=4;

// Never interpret a Nano sample or a measurement at another batch size
// as a Flash layer time.
export function flashTimes(value) {
  if(!record(value)||!Object.keys(value).length||
     Object.entries(value).some(([rows,ms])=>!['8','16'].includes(rows)||!Number.isFinite(ms)||ms<=0||ms>600000))
    throw Error('Expected flashLayerMs per device in milliseconds per layer for 8 or 16 rows');
  return {...value};
}

// Old files sometimes carry additional private fields. Whitelist the output
// in both cases, and refuse unexpected fields on the enrollment channel.
function projectProbe(probe,coordinator,strict) {
  if(!record(probe)||!siteId(probe.id)||!Array.isArray(probe.devices)||!probe.devices.length||
     probe.devices.length>(coordinator?1:flashMaxRemote)||
     (strict&&!known(probe,['id','devices','manifestSha256']))) throw Error('Invalid Flash site probe');
  const {id,manifestSha256}=probe;
  if(manifestSha256!==undefined&&!digest(manifestSha256)) throw Error('Invalid Flash manifest digest in probe');
  const ids=new Set(),slots=new Set();
  const devices=probe.devices.map(d=>{
    if(!record(d)||typeof d.id!=='string'||!/^Vulkan(0|[1-9]\d{0,4})$/.test(d.id)||ids.has(d.id))
      throw Error('Invalid or duplicate Flash GPU ID');
    ids.add(d.id);
    if(strict&&(!known(d,['id','pci','freeBytes','totalBytes','vramLimitBytes','worker','flashLayerMs','fetchBudget'])||
       !known(d.worker,['backend','arch','expertIpc','expertPoolV1','path','experts']))) throw Error('Unexpected Flash probe fields');
    const {freeBytes,totalBytes,vramLimitBytes,flashLayerMs}=d;
    const pci=typeof d.pci==='string'?pciAddress(d.pci):undefined;
    if(!pci||(!pci.startsWith('metal:')&&parseInt(pci.slice(8,10),16)>31)||slots.has(pci)) throw Error('Missing or duplicate Flash PCI binding');
    slots.add(pci);
    if(!bytes(freeBytes)||(totalBytes!==undefined&&(!bytes(totalBytes)||totalBytes<freeBytes))||
       (vramLimitBytes!==undefined&&!bytes(vramLimitBytes))) throw Error('Invalid Flash GPU memory budget');
    const {backend,arch,expertIpc}=d.worker??{};
    const valid=backend==='metal'?
      !coordinator&&probe.devices.length===1&&pci==='metal:0'&&d.id==='Vulkan0'&&expertIpc===false&&
        typeof arch==='string'&&/^[A-Za-z0-9][A-Za-z0-9 ()+.,_-]{0,63}$/.test(arch):
      !pci.startsWith('metal:')&&typeof backend==='string'&&Object.hasOwn(architectures,backend)&&
        architectures[backend].includes(arch)&&(!coordinator||arch==='sm_120');
    if(!valid||(expertIpc!==undefined&&typeof expertIpc!=='boolean'))
      throw Error('Invalid Flash GPU backend or architecture');
    const pool=d.worker.expertPoolV1===true;
    if(pool?(coordinator||!poolWorker(d.worker)||expertIpc!==true):
       d.worker.expertPoolV1!==undefined||strict&&(d.worker.path!==undefined||d.worker.experts!==undefined))
      throw Error('Invalid Flash worker expert pool capability');
    // One filesystem allowance belongs to one cache, never to each GPU
    // independently. Only single-card intermediate offers carry this hint.
    let fetchBudget;
    if(d.fetchBudget!==undefined) {
      const {groups,cached}=d.fetchBudget??{};
      if(coordinator||probe.devices.length!==1||!known(d.fetchBudget,['groups','cached'])||
         !Number.isInteger(groups)||groups<0||groups>flashRouted.length||
         !Array.isArray(cached)||cached.length>flashRouted.length||cached.some((x,i)=>
            !Number.isInteger(x)||x<2||x>=flashRouted.length||(i&&x<=cached[i-1]))||
         (!groups&&!cached.length)) throw Error('Invalid Flash layer cache budget');
      fetchBudget={groups,cached:[...cached]};
    }
    return {id:d.id,pci,freeBytes,...(totalBytes!==undefined&&{totalBytes}),
      ...(fetchBudget&&{fetchBudget}),
      ...(vramLimitBytes!==undefined&&{vramLimitBytes}),
      worker:{backend,arch,...(expertIpc!==undefined&&{expertIpc}),
        ...(pool&&{expertPoolV1:true,path:d.worker.path,experts:d.worker.experts})},
      ...(flashLayerMs!==undefined&&{flashLayerMs:flashTimes(flashLayerMs)})};
  });
  return {id,devices,...(manifestSha256!==undefined&&{manifestSha256})};
}

export function sanitizeFlashProbe(probe,{coordinator=false}={}) {
  if(typeof coordinator!=='boolean') throw Error('Invalid Flash probe role');
  return projectProbe(probe,coordinator,true);
}

export function assembleFlash(trial,probes) {
  if(trial.expertPools!==undefined)
    throw Error('Unsupported expertPools route. Supply exact.fixed in the resident expert settings.');
  if(trial.privateExperts!==undefined&&trial.expertPlan!==undefined)
    throw Error('A private expert route already names every card and layer. Remove the resident expert prices');
  const {context,epoch,manifestSha256,rows=8,pipeline=5,format,formats,include=[],relay=false,links}=trial;
  if(!Array.isArray(include)||typeof relay!=='boolean') throw Error('Expected include as a list of site IDs and relay as a boolean');
  if(!include.every(siteId)) throw Error('Expected a list of machine IDs');
  if(!Array.isArray(probes)||probes.length<2||probes.length>(relay?maxBoxes:flashMaxRemote)+1)
    throw Error('Expected a Flash coordinator followed by worker sites');
  if(!Number.isSafeInteger(context)) throw Error('Set a context for this trial');
  batchRows(rows,contextSize(context));
  if(!digest(manifestSha256)||!Number.isSafeInteger(epoch)||epoch<1||pipelineDepth(pipeline,rows)<2)
    throw Error('Invalid Flash manifest, epoch or pipeline');
  const required=[...new Set(include)];
  const sites=probes.map((raw,i)=>{
    const {id,devices,manifestSha256:localHash}=projectProbe(raw,i===0,false);
    if(localHash!==undefined&&localHash!==manifestSha256)
      throw Error('Site probe has a different Flash split. Compare flash-layout.json before assembling.');
    return {id,devices:devices.map(({flashLayerMs,...card})=>{
      const layerMs=flashLayerMs?.[rows];
      return layerMs===undefined?card:{...card,layerMs};
    })};
  });
  if(new Set(sites.map(s=>s.id)).size!==sites.length||sites.slice(1).reduce((n,s)=>n+s.devices.length,0)>flashMaxOffers)
    throw Error('Duplicate Flash site or too many remote GPUs');
  if(links!==undefined&&!relay) throw Error('Flash link estimates require --relay');
  if(links!==undefined&&(!record(links)||Object.entries(links).some(([id,sample])=>
      !sites.slice(1).some(s=>s.id===id)||!known(sample,['class','rttMs','upMbps','downMbps'])||
      Object.entries(sample).some(([k,v])=>k==='class'?!['local','internet'].includes(v):!Number.isFinite(v)))))
    throw Error('Invalid Flash link estimates');
  const snapshot={sites,context,rollback:7,returnHead:true,mtp:true,balancePeers:true,
    ...(required.length&&{include:required})};
  // Every participant reproduces the cuts from the same compact prices.
  // Keep private profiles, calibration paths and device budgets separate.
  if(trial.expertPlan!==undefined) {
    const plan=validateExpertPlan(trial.expertPlan,'flash',manifestSha256);
    const cards=sites.flatMap(s=>s.devices.map(c=>({...c,site:s.id})));
    if(cards.length!==plan.cards.length||!residentStages(plan,cards,'flash'))
      throw Error('Resident expert costs disagree with the Flash inventory');
    for(const {site,from,to} of plan.exact?.fixed??[]) {
      for(const id of [from,to]) if(!poolWorker(cards.find(c=>c.site===site&&c.id===id)?.worker))
        throw Error('Fixed Flash expert placement requires a qualified local pool at both endpoints');
    }
    snapshot.expertPlan=structuredClone(plan);
  }
  // The finished layout with keyed digests. Every site checks it against the same budgets,
  // and none has to plan it again.
  if(trial.privateExperts!==undefined)
    snapshot.privateExperts=structuredClone(validatePrivateRoute(trial.privateExperts,'flash',manifestSha256));
  if(format!==undefined&&formats!==undefined) throw Error('Remove "format" from the settings to choose one for each class of link');
  // Registration measures the links. Longer private chains stay exact.
  const directChain=sites.length>2&&!relay;
  if(directChain&&formats!==undefined) throw Error('--wan-format and --lan-format need a route of two sites or --relay. Set "format" in the settings for a longer private chain');
  if(formats!==undefined&&!known(formats,['wan','lan'])) throw Error('Invalid Flash link formats');
  const options={epoch,manifestSha256,rows,pipeline,...(trial.prefill===1&&{prefill:1}),...(relay&&{relay:true}),...(links!==undefined&&{links:structuredClone(links)}),
    ...(format!==undefined||directChain?{format:linkFormat(format)}:
      {formats:{wan:linkFormat(formats?.wan??flashFormats.wan),lan:linkFormat(formats?.lan??flashFormats.lan)}})};
  // Peer costs rank orders. A faster path may put a cache-only GPU at
  // the wrong layer. Keep the original feasible order in that case.
  const ordered=orderFlashSites(sites,trial);
  if(ordered!==sites) {
    try {
      if(planFlashDistributed({...snapshot,sites:ordered},options).fits) snapshot.sites=ordered;
    } catch(error) {
      // A cache with no legal interval can leave no candidate to score.
      // Only capacity failures are advisory here. A bad input still fails.
      if(!error.message.startsWith('Insufficient GPU memory')) throw error;
    }
  }
  const route={snapshot,options};
  // Registration still enforces 64 KiB for peers without negotiated support.
  if(relay&&Buffer.byteLength(JSON.stringify({op:'assign',route,fingerprint:'0'.repeat(64),pools:1,exact:exactPlanner,
    ...(trial.privatePlacement&&{privatePlacement:1})}))>assignmentBytes)
    throw Error('Flash assignment exceeds the registration frame. Narrow the inventory or pricing table.');
  return route;
}

// A remote assignment only supplies planner inputs. Reconstruct that input
// with our own probe in its original slot, then require an exact match before
// replanning. In particular, no scratch-memory override or TLS endpoint can
// come from a coordinator's JSON. Live PCI and VRAM are rechecked at launch.
export function validateFlashAssignment(config,probe,route,{source=process.env,fingerprint,saveSets}={}) {
  const local=sanitizeFlashProbe(probe);
  if(config?.coordinator!==false||config.site!==local.id||config.listen!==undefined||config.next!==undefined)
    throw Error('Expected the enrolled Flash worker site without private endpoints');
  if(!known(route,['snapshot','options','fingerprint'])||!record(route.snapshot)||route.options?.relay!==true)
    throw Error('Expected an enrolled Flash relay assignment');
  const {snapshot,options}=route;
  if(!digest(local.manifestSha256)||local.manifestSha256!==options.manifestSha256||
     (config.manifestSha256!==undefined&&config.manifestSha256!==local.manifestSha256))
    throw Error('Flash assignment does not match the locally pinned manifest');
  const {maxContext=32768}=config;
  if(!Number.isSafeInteger(maxContext)||maxContext<1||maxContext>flashGeometry.context||snapshot.context>maxContext)
    throw Error('Flash assignment exceeds the worker context limit');
  if(!Array.isArray(snapshot.sites)||snapshot.sites.length>maxBoxes+1||
     snapshot.sites.findIndex(s=>s?.id===local.id)<1) throw Error('Missing Flash worker or wrong coordinator role');
  const probes=snapshot.sites.map(s=>{
    if(s?.id===local.id) return local;
    if(!Array.isArray(s?.devices)||s.devices.length>flashMaxRemote) throw Error('Invalid Flash assignment inventory');
    return {id:s.id,devices:s.devices.map(({layerMs,...d})=>layerMs===undefined?d:
      {...d,flashLayerMs:{[options.rows]:layerMs}})};
  });
  const expected=assembleFlash({...options,context:snapshot.context,include:snapshot.include,expertPlan:snapshot.expertPlan,privateExperts:snapshot.privateExperts},probes);
  if(!isDeepStrictEqual(expected,{snapshot,options})) throw Error('Flash assignment differs from advertised inventory or includes unexpected fields');
  const {session,plan}=flashRoute(snapshot,options);
  for(const expectedHash of [fingerprint,route.fingerprint,config.approvedFingerprint])
    if(expectedHash!==undefined&&expectedHash!==session.fingerprint) throw Error('Flash assignment fingerprint mismatch');
  const assigned=plan.devices.filter(d=>d.site===local.id);
  if(!assigned.length) throw Error('No active Flash assignment for this worker');
  const caps=parseVramLimit(config.vramLimit??'auto');
  for(const d of assigned) {
    if((config.devices!==undefined&&(!Array.isArray(config.devices)||!config.devices.includes(d.deviceId)))||
       (config.excludeDevices!==undefined&&(!Array.isArray(config.excludeDevices)||config.excludeDevices.includes(d.deviceId))))
      throw Error('Flash assignment requests a disabled GPU');
    const need=d.estimatedVramBytes+(d.ipcBytes?512*2**20:0);
    if(need>Math.min(d.budgetBytes,caps[d.deviceId]??Infinity)) throw Error('Flash assignment exceeds the local VRAM limit');
  }
  // Only a checked automatic assignment may commit a price answer.
  // Fixed lists and ordinary replays are strictly read-only.
  if(snapshot.privateExperts) saveSets?.(snapshot.privateExperts.moves);
  localMoves(plan,local.id,'flash',local.manifestSha256,{source});
  localBorders(plan,local.id,'flash',local.manifestSha256,{source});
  return {session,plan};
}
