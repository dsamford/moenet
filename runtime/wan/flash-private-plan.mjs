// Checks a finished Flash layout with private expert sets. Every site runs this on the
// same inventory with its own limits in it. Nothing is searched, moved or replaced: a
// layout that does not fit is refused. The memory rules are those of flash-placement.mjs,
// and a test compares the two.
import {cardBudget} from './elastic-placement.mjs';
import {maxRows} from './context.mjs';
import {runtimeReserve} from './gpu-cards.mjs';
import {pciAddress} from './gpu-memory.mjs';
import {flashPair} from './flash-experts.mjs';
import {kernelPolicy,poolWorker} from './expert-pool.mjs';
import {validatePrivateRoute} from './private-experts.mjs';
import {flashMaxRemote,flashId,flashFiles,flashGeometry as g,flashRouted,flashSparse,flashBlocks,
  flashLayerBytes,flashSpineBytes,flashTailBytes} from './flash-model.mjs';

const GiB=2**30,n=flashRouted.length,sum=a=>a.reduce((s,v)=>s+v,0);
export const expertBytes=2*g.latent*g.expertWidth*17/32;
export const pairBytes=16*2**20,margin=512*2**20; // buffers per pair at both ends, and what stays free
// In addition to its expert pool, the sender loads border_tensors() into
// its own segment and keeps a copy of X. A route has no tensor type table,
// so reserve up to float32 for the router, input projection and vectors.
// The owner retains its original router and all attention state.
export const borderExtraBytes=4*(g.streams+g.width+g.width*g.experts+g.experts+g.width*g.latent+
  maxRows*g.width*g.streams);
const whole=v=>Number.isSafeInteger(v)&&v>=0;

export function inventory(sites) {
  if(!Array.isArray(sites)||sites.length<2||sites.length>flashMaxRemote+1) throw Error('Expected a coordinator followed by worker sites');
  const names=new Set();
  return sites.flatMap(({id:site,devices},i)=>{
    if(typeof site!=='string'||!site.trim()||site.includes('/')||names.has(site)) throw Error('Missing or duplicate site identity');
    names.add(site);
    if(!Array.isArray(devices)||!devices.length||devices.length>(i?flashMaxRemote:1)) throw Error('Expected one coordinator GPU and up to '+flashMaxRemote+' GPUs per worker site');
    const ids=new Set(),buses=new Set();
    return devices.map(d=>{
      if(typeof d?.id!=='string'||!d.id.trim()||d.id.includes('/')||ids.has(d.id)) throw Error('Missing or duplicate GPU identity');
      ids.add(d.id);
      if(!whole(d.freeBytes)||(d.totalBytes!==undefined&&(!whole(d.totalBytes)||d.totalBytes<d.freeBytes))||
         (d.vramLimitBytes!==undefined&&(!whole(d.vramLimitBytes)||d.vramLimitBytes<1))) throw Error('Invalid Flash GPU probe for '+site+'/'+d.id);
      const seen=[d.pci,d.worker?.pci].filter(v=>v!==undefined).map(pciAddress);
      if(seen.length&&(!seen[0]||seen.some(v=>v!==seen[0])||buses.has(seen[0]))) throw Error('Invalid or duplicate Flash PCI identity');
      if(seen.length) buses.add(seen[0]);
      return {...d,site,deviceId:d.id,id:site+'/'+d.id};
    });
  });
}

// Bytes for the layers `first`+1 to `last` on one card.
export function budget(card,first,last,{context,rollback,mtp,returnHead,scratchBytes},coordinator,sendsBorder=false) {
  const files=card.fetchBudget,tail=returnHead?last===n:coordinator,own=flashRouted.slice(first,last).map((_,i)=>flashBlocks(first+i));
  // A card that still has to download its layers never takes the first or the last one.
  // A sender also needs the next site's first file, even for one expert.
  // This can include layer 36, which is never advertised among cached layers.
  if(files&&(!first||last===n||own.filter((_,i)=>!files.cached.includes(first+i+1)).length+
      Number(sendsBorder&&!files.cached.includes(last+1))>files.groups))
    throw Error(card.id+' has no room to download these Flash layers');
  const blocks=own.flat(),attention=blocks.filter(b=>flashSparse.includes(b)).length;
  const attentionLayers=attention+(coordinator&&mtp?1:0),recurrentLayers=blocks.length-attention+(coordinator?3:0)+(tail?2:0);
  const draft=mtp?flashFiles[3].bytes-flashFiles[3].headerBytes:0;
  const weightBytes=sum(flashLayerBytes.slice(first,last))+(coordinator?flashSpineBytes+draft:0)+(tail?flashTailBytes:0);
  const stateBytes=attentionLayers*context*(2*g.kvHeads*g.headDim+g.indexDim)*2+
    recurrentLayers*4*((rollback+2)*g.gdpHeads*g.gdpKey*g.gdpValue+(rollback+maxRows+g.convKernel)*g.convWidth);
  const runtimeBytes=runtimeReserve(card.worker)||768*2**20;
  return {firstLayer:first+1,lastLayer:last,blocks,tail,coordinator,weightBytes,stateBytes,attentionLayers,recurrentLayers,
    scratchBytes,runtimeBytes,estimatedVramBytes:weightBytes+stateBytes+runtimeBytes+scratchBytes};
}

export function planPrivateFlash({privateExperts,expertPlan,sites,include=[],context=32768,rollback=7,mtp=true,returnHead=true,scratchBytes=GiB}={},trial={}) {
  if(expertPlan!==undefined) throw Error('A private expert route cannot use resident expert prices');
  if(!Number.isSafeInteger(context)||context<1||context>g.context||!whole(rollback)||rollback>7||
    !whole(scratchBytes)||scratchBytes>1024*GiB||typeof mtp!=='boolean'||typeof returnHead!=='boolean'||!Array.isArray(include))
    throw Error('Invalid Flash budget settings');
  validatePrivateRoute(privateExperts,'flash',trial.manifestSha256);
  const all=inventory(sites),at=privateExperts.layers.map(([id])=>all.findIndex(d=>d.id===id));
  if(at[0]!==0||at.some((v,i)=>i&&v<=at[i-1])) throw Error('A private expert route starts with the coordinator and names offered cards in route order');
  for(const site of new Set(include)) if(!at.some(i=>all[i].site===site)) throw Error('The private expert route leaves out '+site);
  const settings={context,rollback,mtp,returnHead,scratchBytes},layerCounts=privateExperts.layers.map(l=>l[1]);
  const senders=new Set(privateExperts.moves.filter(m=>m.toSite!==undefined).map(m=>m.toSite+'/'+m.to));
  let cursor=0;
  const devices=at.map((v,i)=>{
    const d=all[v],first=cursor,budgetBytes=cardBudget(d),b=budget(d,first,cursor+=layerCounts[i],settings,i===0,senders.has(d.id));
    return {...d,budgetBytes,...b,spareBytes:budgetBytes-b.estimatedVramBytes,stageMs:null};
  });
  const cards=new Map(devices.map(d=>[d.id,d])),pairs=new Set();
  const moves=privateExperts.moves.map(({site,from,to,toSite,padding,layer,experts,set})=>{
    const a=cards.get(site+'/'+from),b=cards.get((toSite??site)+'/'+to),bytes=experts*expertBytes,pair=a.id+' '+b.id;
    if(!poolWorker(a.worker)||!poolWorker(b.worker)) throw Error('A private expert set needs a native INT8 pool on '+a.id+' and '+b.id);
    const mixed=kernelPolicy(a.worker,b.worker,privateExperts.inexact);
    // Border support is negotiated separately from the stable probe format.
    // A live launch requires a positive confirmation from both endpoints.
    if(toSite!==undefined&&(a.worker.borderV1===false||b.worker.borderV1===false))
      throw Error(a.id+' and '+b.id+' cannot share a border layer');
    if(toSite===undefined&&flashPair(a,b,mixed.inexact)!=='pool') throw Error(a.id+' and '+b.id+' cannot share experts');
    for(const [d,delta] of [[a,-bytes],[b,bytes]]) {
      const ipc=pairs.has(pair)?0:pairBytes+(toSite!==undefined&&d===b?borderExtraBytes:0);
      d.weightBytes+=delta;
      d.ipcBytes=(d.ipcBytes??0)+ipc;
      d.estimatedVramBytes+=delta+ipc;
      d.spareBytes-=delta+ipc;
    }
    pairs.add(pair);
    return {site,from:a.id,to:b.id,...(toSite!==undefined&&{toSite}),...(padding!==undefined&&{padding}),layer,experts,bytes,pool:1,set,...mixed};
  });
  const expertMoves=moves.filter(m=>m.toSite===undefined),borders=moves.filter(m=>m.toSite!==undefined);
  const siteRanges=[];
  for(const d of devices) {
    const lack=(d.ipcBytes?margin:0)-d.spareBytes;
    if(lack>0) throw Error('Insufficient GPU memory for the private expert route. '+d.id+' lacks '+lack+' bytes');
    if(d.site!==siteRanges.at(-1)?.site) siteRanges.push({site:d.site,firstLayer:d.firstLayer,gpus:0,estimatedVramBytes:0,shortageBytes:0});
    const range=siteRanges.at(-1);
    range.lastLayer=d.lastLayer;
    range.gpus++;
    range.estimatedVramBytes+=d.estimatedVramBytes;
  }
  return {model:flashId,executionEnabled:false,...settings,fits:true,
    weightBytes:flashSpineBytes+sum(flashLayerBytes)+flashTailBytes+(mtp?flashFiles[3].bytes-flashFiles[3].headerBytes:0),
    availableBytes:sum(all.map(cardBudget)),devices,layerCounts,expertMoves,...(borders.length&&{borders}),siteRanges,
    omitted:all.filter((_d,i)=>!at.includes(i)).map(({id})=>({id,reason:'private expert route'})),
    // Not priced, and no estimate that would look as if it were.
    policy:'private-experts',bottleneckMs:null,linuxBottleneckMs:null};
}
