// Offline Flash admission planning. Native dispatch stays gated on an
// independently validated ABI, weights, device kernels and peer capability.
import {largePoolPairs} from './hierarchical-placement.mjs';
import {chooseLayers,gpuStageCosts} from '../../tools/gpu-plan.mjs';
import {chooseAfterUnload} from '../../tools/gpu-benchmark.mjs';
import {rankGpuSubsets,selectMachines,cardBudget,layoutScore} from './elastic-placement.mjs';
import {applyResidentSplit,residentPeak,residentPrices,residentStages,validateExpertPlan} from './resident-experts.mjs';
import {exactLayout} from './resident-exact.mjs';
import {kernelPolicy,poolWorker} from './expert-pool.mjs';
import {flashPair} from './flash-experts.mjs';
import {estimatePipeline} from './site-cost.mjs';
import {flashCodec} from './flash-codec.mjs';
import {maxBoxes} from './layer-files.mjs';
import {pipelineDepth} from './lanes.mjs';
import {maxRows} from './context.mjs';
import {runtimeReserve} from './gpu-cards.mjs';
import {pciAddress} from './gpu-memory.mjs';
import {flashMaxOffers,flashMaxRemote,flashId,flashFiles,flashGeometry as g,flashRouted,flashSparse,flashBlocks,
  flashLayerBytes,flashSpineBytes,flashTailBytes} from './flash-model.mjs';

const n=flashRouted.length,GiB=2**30;
const sum=a=>a.reduce((s,v)=>s+v,0);
const sparse=new Set(flashSparse);
const groups=flashRouted.map((_,i)=>flashBlocks(i));
const expertBytes=2*g.latent*g.expertWidth*17/32;

// Explicit assumptions, not a measured peak. A full-attention layer retains
// FP16 K,V and the index key. Native GDP allocates two extra FP32 matrix
// slots and a separate FP32 convolution ring. A plan precedes batch-size
// selection, so reserve all 16 rows even when a session will use eight.
function costs({context,rollback,mtp,returnHead,scratchBytes},cards) {
  const kvBytes=context*(2*g.kvHeads*g.headDim+g.indexDim)*2;
  const matrix=g.gdpHeads*g.gdpKey*g.gdpValue;
  const slots=rollback+2,columns=rollback+maxRows+g.convKernel;
  const recurrentBytes=4*(slots*matrix+columns*g.convWidth);
  const attn=groups.map(b=>b.filter(k=>sparse.has(k)).length);
  const recurrent=groups.map((b,i)=>b.length-attn[i]);
  const prefix=values=>values.reduce((a,v)=>{a.push(a.at(-1)+v);return a;},[0]);
  const weights=prefix(flashLayerBytes),attention=prefix(attn),states=prefix(recurrent);
  const downloads=cards.map(({fetchBudget:b})=>b&&prefix(groups.map((_,j)=>b.cached.includes(j+1)?0:1)));
  const reserves=cards.map(d=>runtimeReserve(d.worker)||768*2**20);
  // The subset search repeatedly prices the same intervals. Avoid materializing
  // block lists and detailed breakdowns inside the layer solver's inner loop.
  return (i,start,count,details=false)=>{
    const end=start+count,coordinator=i===0,tail=returnHead?end===n:coordinator;
    const files=downloads[i];
    if(files&&(!start||end===n||files[end]-files[start]>cards[i].fetchBudget.groups)) {
      if(details) throw Error('Insufficient GPU memory or Flash cache space for fixed placement');
      return Infinity;
    }
    const attentionLayers=attention[end]-attention[start]+(coordinator&&mtp?1:0);
    const recurrentLayers=states[end]-states[start]+(coordinator?3:0)+(tail?2:0);
    const weightBytes=weights[end]-weights[start]+
      (coordinator?flashSpineBytes+(mtp?flashFiles[3].bytes-flashFiles[3].headerBytes:0):0)+(tail?flashTailBytes:0);
    const stateBytes=attentionLayers*kvBytes+recurrentLayers*recurrentBytes;
    const runtimeBytes=reserves[i],estimatedVramBytes=weightBytes+stateBytes+runtimeBytes+scratchBytes;
    if(!details) return estimatedVramBytes;
    return {firstLayer:start+1,lastLayer:end,blocks:groups.slice(start,end).flat(),tail,coordinator,weightBytes,stateBytes,
      attentionLayers,recurrentLayers,scratchBytes,runtimeBytes,estimatedVramBytes};
  };
}

function assign(options,fixed) {
  const cards=options.devices.map(d=>({...d,budgetBytes:cardBudget(d)}));
  const stages=residentStages(options.expertPlan,cards,'flash');
  const rates=gpuStageCosts(cards,cards.map(()=>1),true);
  const requirements=costs(options,cards);
  const range=[1,n-cards.length+1];
  const phased=stages?.plan?.exact||stages?.wholePhases;
  const peak=phased?(i,s,k)=>residentPeak(stages,i,s,k):stages?.cost;
  const result=fixed?{counts:fixed}:chooseLayers(cards,
    (i,start)=>i!==1||(start>=range[0]&&start<=range[1]),i=>rates[i],requirements,n,
    peak,phased&&stages.cost);
  const layerCounts=result.counts??result.closest;
  if(!layerCounts) throw Error('Insufficient GPU memory or Flash cache space for this placement');
  let cursor=0;
  const devices=cards.map((d,i)=>{
    const k=layerCounts[i],budget=requirements(i,cursor,k,true);
    cursor+=k;
    return {...d,...budget,spareBytes:d.budgetBytes-budget.estimatedVramBytes,
      stageMs:d.layerMs===undefined?null:d.layerMs*k};
  });
  const shortage=sum(devices.map(d=>Math.max(0,-d.spareBytes)));
  if(shortage) {
    const error=Error('Insufficient GPU memory for Flash. Closest split for this roster needs '+shortage+' additional bytes.');
    error.closest={layerCounts,devices,shortageBytes:shortage};
    throw error;
  }
  const timed=devices.every(d=>d.stageMs!==null);
  return {devices,layerCounts,windowsRange:range,policy:timed?'all-layer-ms':'equal-stage-speed',
    ...residentPrices(stages,layerCounts),
    bottleneckMs:timed?Math.max(...devices.map(d=>d.stageMs)):null,
    linuxBottleneckMs:timed?Math.max(...devices.slice(1).map(d=>d.stageMs)):null};
}

function reprice(plan,options) {
  const prior=options.previous.layerCounts;
  if(plan.devices.some(d=>d.fetchBudget)) return;
  if(!Array.isArray(prior)||prior.length!==plan.devices.length||
     prior.some(c=>!Number.isSafeInteger(c)||c<1)||sum(prior)!==n) return;
  try {return assign({...options,devices:plan.devices},prior);}
  catch(e) {if(!e.closest) throw e;}
}

// Large inventories use a sizing witness that preserves host order. For
// each possible layer prefix, record whether the extra card has already
// been used and the smallest allocation it needed. A card may be omitted.
// This is an upper bound on what a different ordering might achieve.
function orderedExtra(cards,size,budget) {
  const added=cards.length-1,states=()=>Array(n+1);
  let without=states(),withExtra=states();
  for(let end=1;end<n&&size(0,0,end)<=budget[0];end++)
    without[end]={freeBytes:0,deviceIndex:0,count:end};
  function advance(input,output,i) {
    for(const [start,prior] of input.entries()) if(prior) {
      for(let end=start+1;end<=n;end++) {
        const count=end-start,bytes=size(i,start,count);
        if(i!==added&&bytes>budget[i]) break;
        const freeBytes=i===added?bytes:prior.freeBytes;
        if(freeBytes<(output[end]?.freeBytes??Infinity))
          output[end]={freeBytes,deviceIndex:i,count,prior};
      }
    }
  }
  for(let i=1;i<=added;i++) {
    advance(without,withExtra,added);
    if(i===added) break;
    const next=without.slice(),used=withExtra.slice();
    advance(without,next,i);
    advance(withExtra,used,i);
    without=next;withExtra=used;
  }
  return withExtra[n];
}

// Sizing diagnostic only. Each state is a subset of Linux cards and a
// prefix of whole layers. Keep the least free memory a single new card
// would need to serve that prefix. A suffix costs the same regardless of
// how the prefix was reached. Preserve Windows first and the Linux card
// limit. The witness may require a different Linux order on enrollment.
// This never silently reorders a live route or admits a new device.
function anyOrderExtra(cards,size,budget) {
  const added=cards.length-1,extraBit=1<<(added-1);
  const states=Array.from({length:1<<added},()=>new Map());
  for(let end=1;end<n;end++) {
    if(size(0,0,end)>budget[0]) break;
    states[0].set(end,{freeBytes:0,deviceIndex:0,count:end});
  }
  let best;
  for(const [mask,row] of states.entries()) for(const [start,prior] of row) {
    for(let i=1;i<=added;i++) {
      const bit=1<<(i-1);
      if(mask&bit) continue;
      const next=states[mask|bit];
      for(let end=start+1;end<=n;end++) {
        const count=end-start,bytes=size(i,start,count);
        if(i!==added&&bytes>budget[i]) break;
        const freeBytes=i===added?bytes:prior.freeBytes;
        if(freeBytes>=(best?.freeBytes??Infinity)||freeBytes>=(next.get(end)?.freeBytes??Infinity)) continue;
        const step={freeBytes,deviceIndex:i,count,prior};
        if(end<n) next.set(end,step);
        else if((mask|bit)&extraBit) best=step;
      }
    }
  }
  return best;
}

function extraCard(options) {
  const added=options.devices.length,cards=[...options.devices,{}];
  const size=costs(options,cards),budget=cards.map(cardBudget);
  const exact=added<=12;
  const best=(exact?anyOrderExtra:orderedExtra)(cards,size,budget);
  if(!best) return;
  const deviceIndices=[],layerCounts=[];
  for(let step=best;step;step=step.prior) {
    deviceIndices.unshift(step.deviceIndex);
    layerCounts.unshift(step.count);
  }
  return {freeBytes:best.freeBytes,runtimeBytes:768*2**20,addedIndex:added,deviceIndices,layerCounts,
    ...(!exact&&{preservesOrder:true})};
}

// The GPU limit applies to each host. Identical Vulkan ordinals across
// hosts are normal. Keep each host contiguous and in the supplied route
// order so that internal device cuts do not add WAN crossings.
function fromSites(sites) {
  if(!Array.isArray(sites)||sites.length<2||sites.length>flashMaxRemote+1)
    throw Error('Expected a coordinator followed by worker sites');
  const seen=new Set();
  return sites.flatMap(({id,devices},i)=>{
    if(typeof id!=='string'||!id.trim()||id.includes('/')||seen.has(id)) throw Error('Missing or duplicate site identity');
    seen.add(id);
    if(!Array.isArray(devices)||devices.length<1||devices.length>(i?flashMaxRemote:1))
      throw Error('Expected one coordinator GPU and up to '+flashMaxRemote+' GPUs per worker site');
    return devices.map(d=>{
      if(typeof d?.id!=='string'||!d.id.trim()||d.id.includes('/')) throw Error('Missing or invalid site GPU identity');
      return {...d,site:id,deviceId:d.id,id:id+'/'+d.id};
    });
  });
}

function siteRanges(devices) {
  const ranges=[];
  for(const {site,firstLayer,lastLayer,estimatedVramBytes,spareBytes} of devices) {
    if(site!==ranges.at(-1)?.site) ranges.push({site,firstLayer,gpus:0,estimatedVramBytes:0,shortageBytes:0});
    const range=ranges.at(-1);
    range.lastLayer=lastLayer;
    range.gpus++;
    range.estimatedVramBytes+=estimatedVramBytes;
    range.shortageBytes+=Math.max(0,-spareBytes);
  }
  return ranges;
}

// Estimate a future same-host escape hatch for a *single* crowded stage.
// Only the two MXFP4 projection tensors per routed expert can move. Keep
// router, shared expert, KV, snapshots and residuals on the original GPU.
// This is a byte estimate before IPC buffers, never an admissible split.
function expertMove(devices) {
  const overloaded=devices.filter(d=>d.spareBytes<0);
  if(overloaded.length!==1) return;
  const source=overloaded[0],margin=512*2**20;
  const bytesPerExpert=expertBytes;
  const experts=Math.ceil((margin-source.spareBytes)/(32*bytesPerExpert))*32;
  if(experts>=g.experts) return;
  const bytes=experts*bytesPerExpert;
  const target=devices.find(d=>d.site===source.site&&d.spareBytes>=bytes+margin&&
    source.worker?.backend&&source.worker.backend===d.worker?.backend&&source.worker.arch===d.worker.arch);
  if(!target) return;
  return {executionEnabled:false,from:source.id,to:target.id,layer:source.lastLayer,
    experts,bytes,sourceSpareBytes:source.spareBytes+bytes,targetSpareBytes:target.spareBytes-bytes};
}

// A relay incurs one round trip per participating machine, independent of
// its GPU count. Link samples affect placement only. Runtime link class
// always comes from the authenticated connection, never from a route file.
function relayCosts(sites,{links={},rows=8,pipeline=5,format='float32',formats}) {
  if(!sites||sites.length>maxBoxes+1||!links||typeof links!=='object'||Array.isArray(links)||
     Object.keys(links).some(id=>!sites.slice(1).some(s=>s.id===id))) throw Error('Invalid Flash relay machines or link estimates');
  const depth=pipelineDepth(pipeline,rows);
  const machines=sites.slice(1).map(({id})=>{
    const sample=Object.hasOwn(links,id)?links[id]:{};
    if(!sample||typeof sample!=='object'||Array.isArray(sample)||
       Object.entries(sample).some(([name,v])=>name==='class'?!['local','internet'].includes(v):
         !Number.isFinite(v)||(name==='rttMs'?v<0||v>60000:!['upMbps','downMbps'].includes(name)||v<0.001||v>1e6)))
      throw Error('Invalid Flash link estimate for '+id);
    const link=sample.class??'internet';
    return {id,link,rttMs:sample.rttMs,upMbps:sample.upMbps,downMbps:sample.downMbps,
      format:formats?.[link==='local'?'lan':'wan']??format};
  });
  return (cards,costs,{expertPrefillMs,expertServiceMs}={})=>{
    const selected=new Set(cards.slice(1).map(c=>c.site));
    return estimatePipeline(machines.filter(m=>selected.has(m.id)),costs,{
      rows,tile:g.mtpDepth+1,depth,head:true,wireSize:flashCodec.wireSize,expertPrefillMs,expertServiceMs});
  };
}

// Input uses the registered probe shape. Give a new snapshot on every
// membership or memory change. The plan cannot authorize loading a model.
export function planFlash({devices,sites,include=[],context=32768,rollback=7,mtp=true,returnHead=true,scratchBytes=GiB,previous,expertPlan}={},trial={}) {
  if(!Number.isSafeInteger(context)||context<1||context>g.context||
    !Number.isSafeInteger(rollback)||rollback<0||rollback>7||
    !Number.isSafeInteger(scratchBytes)||scratchBytes<0||scratchBytes>1024*GiB||
    typeof mtp!=='boolean'||typeof returnHead!=='boolean') throw Error('Invalid Flash budget settings');
  const multi=sites!==undefined;
  if(multi&&devices!==undefined) throw Error('Supply devices or sites, not both');
  if(multi) devices=fromSites(sites);
  if(!multi&&(!Array.isArray(include)||include.length)) throw Error('Include requires a named site inventory');
  const selection=multi&&selectMachines(sites.slice(1),include);
  const eligible=selection.required?.size?cards=>selection.admits(cards.slice(1).map(d=>d.site)):undefined;
  const estimateCost=trial.relay?relayCosts(sites,trial):undefined;
  const limit=flashMaxOffers;
  if(!Array.isArray(devices)||devices.length<2||devices.length>limit+1)
    throw Error('Expected one coordinator and 1 to '+limit+' remote GPUs');
  const ids=new Set();
  for(const [i,d] of devices.entries()) {
    if(typeof d?.id!=='string'||!d.id.trim()||ids.has(d.id)) throw Error('Missing or duplicate GPU identity');
    if(i) ids.add(d.id); // Vulkan ordinals are local to each host.
    if(!Number.isSafeInteger(d.freeBytes)||d.freeBytes<0||
       (d.totalBytes!==undefined&&(!Number.isSafeInteger(d.totalBytes)||d.totalBytes<d.freeBytes))||
       (d.vramLimitBytes!==undefined&&(!Number.isSafeInteger(d.vramLimitBytes)||d.vramLimitBytes<1))||
       (d.layerMs!==undefined&&(!Number.isFinite(d.layerMs)||d.layerMs<=0||d.layerMs>600000)))
      throw Error('Invalid Flash GPU probe for '+d.id);
  }
  // Never compare measured cuts for one subset with layer counts for another.
  if(expertPlan!==undefined) validateExpertPlan(expertPlan,'flash',trial.manifestSha256);
  const options={devices,context,rollback,mtp,returnHead,scratchBytes,
    ...(residentStages(expertPlan,devices,'flash')&&{expertPlan}),
    previous:previous?.model===flashId&&previous?.fits===true&&Array.isArray(previous.devices)&&
      previous.devices.every(d=>typeof d?.id==='string')?previous:undefined};
  const base={model:flashId,executionEnabled:false,context,rollback,mtp,returnHead,scratchBytes,
    weightBytes:flashSpineBytes+sum(flashLayerBytes)+flashTailBytes+(mtp?flashFiles[3].bytes-flashFiles[3].headerBytes:0),
    availableBytes:sum(devices.map(cardBudget))};
  let closest;
  try {
    const plan=rankGpuSubsets(options,n,o=>{
      try {return chooseAfterUnload(o,assign);}
      catch(e) {
        if(e.closest&&(!closest||e.closest.shortageBytes<closest.shortageBytes)) closest=e.closest;
        throw e;
      }
    },reprice,limit,{eligible,estimateCost,requiredSites:selection.required});
    return {...base,fits:true,...plan,...(multi&&{siteRanges:siteRanges(plan.devices)})};
  } catch(e) {
    if(!e.closest||!closest) throw e;
    if(multi) {
      closest.siteRanges=siteRanges(closest.devices);
      closest.expertMove=expertMove(closest.devices);
    }
    return {...base,fits:false,closest,...(!multi&&{extraCard:extraCard(options)})};
  }
}

// A single, synchronous peer exchange per GPU. One end transfers up to
// 16 x 10 x 1536 floats in each direction. Reserve 16 MiB on each GPU
// for staging, descriptors and alignment, plus 512 MiB of free space.
const expertUnit=32,unitBytes=expertBytes*expertUnit;
const ipcBytes=16*2**20,peerReserve=ipcBytes+512*2**20;
const maxUnits=g.experts/expertUnit-1; // the owner keeps at least one unit
const capacity=spare=>spare<0?-Math.ceil((peerReserve-spare)/unitBytes):
  Math.max(0,Math.min(maxUnits,Math.floor((spare-peerReserve)/unitBytes)));

function peerPools(cards,priced=false,directional=false) {
  const seen=new Set(),groups=new Map();
  return cards.map((d,i)=>{
    const {worker,site}=d;
    // PCI addresses, like Vulkan IDs, are only unique within a site.
    const probe=[d.pci,worker?.pci].filter(v=>v!==undefined).map(pciAddress);
    if(probe.length) {
      const bus=site+'/'+probe[0];
      if(!probe[0]||probe.some(v=>v!==probe[0])||seen.has(bus)) throw Error('Invalid or duplicate Flash PCI identity');
      seen.add(bus);
    }
    if(!i||d.expertIpc===false||worker?.expertIpc===false||
       !['hip','cuda','sycl'].includes(worker?.backend)||
       typeof worker.arch!=='string'||!worker.arch.trim()) return;
    // A new ABI alone must never turn on unpriced CUDA or SYCL moves.
    // Legacy offline ledgers without pool flags keep their original groups.
    if(!directional&&worker.expertPoolV1&&worker.backend!=='hip') return;
    if(priced&&!(directional&&poolWorker(worker))&&
       (worker.backend!=='hip'||(worker.experts!==undefined&&worker.experts!=='int8')||
        (worker.path!==undefined&&!['matrix','dot','baseline'].includes(worker.path)))) return;
    // Mixed devices compete for the same partners. Price and capability
    // checks are directional, so do them per edge before forming pairs.
    const id=JSON.stringify(directional?[site]:[site,worker.backend,worker.arch,priced?worker.path:null]);
    if(!groups.has(id)) groups.set(id,{index:groups.size,indices:[]});
    const pool=groups.get(id);
    pool.indices.push(i);
    return pool;
  });
}

// Match the largest deficit first to the smallest adequate free slot.
// Recipients are interchangeable within one pool. No GPU takes part in
// more than one transfer. A negative slot denotes units to offload.
function match(slots,balance=false) {
  const sources=slots.filter(s=>s.units<0).sort((a,b)=>a.units-b.units);
  const targets=slots.filter(s=>s.units>0).sort((a,b)=>a.units-b.units);
  // At final placement the largest recipient can afford any smaller
  // deficit still in the queue. Keep the generic feasibility pass cheap.
  if(balance) targets.sort((a,b)=>b.device.spareBytes-a.device.spareBytes);
  const pairs=[];
  for(const source of sources) {
    const k=targets.findIndex(t=>t.units>=-source.units);
    if(k<0) return;
    pairs.push([source,targets.splice(k,1)[0]]);
  }
  return pairs;
}

// The closest unsplit layout can be short on an isolated card even when
// another cut would fit with a local split. Search the same ordered GPU
// subsets and contiguous intervals using the original Flash prices. For
// legacy pool, equal multisets of peer capacities have the same possible
// suffixes. Directed pools also keep the physical endpoints and donor layer.
// Close each local pool as soon as its last GPU has been priced.
function pairedLayout(cards,pools,price,required,stages) {
  const rates=gpuStageCosts(cards,cards.map(()=>1),true);
  const priced=stages?.pricedSplits,phased=stages?.wholePhases;
  const bindLinks=phased&&stages.after;
  const directional=priced&&cards.some(d=>poolWorker(d.worker));
  const eligible=(i,j)=>i!==j&&flashPair(cards[i],cards[j],stages?.inexact);
  // Price an overloaded endpoint against its best possible local partner.
  // The prefix search still compresses equivalent capacity states. Actual
  // partners, contention and budgets are resolved on the chosen roster.
  const floors=new Map();
  function floor(i,end,minimum) {
    const key=(i*(n+1)+end)*(maxUnits+1)+minimum;
    if(!floors.has(key)) {
      let best=Infinity;
      for(const j of pools[i].indices) if(eligible(i,j)) for(let k=minimum;k<=maxUnits;k++) {
        const ms=stages.split(i,j,end,k*expertUnit,phased?'prefill':undefined);
        if(ms!==undefined&&ms<best) best=ms;
      }
      floors.set(key,best);
    }
    return floors.get(key);
  }
  // Directed links make equally large free slots non-interchangeable.
  // Check that every deficit can use a different approved helper before
  // merging states at this site's last card. Each vector covers all tiles.
  function covers(group) {
    const owners=new Map();
    function assign(source,seen) {
      const [i,short,end]=source;
      for(const [j,room] of group) {
        if(room< -short||seen.has(j)||!eligible(i,j)||stages.split(i,j,end,-short*expertUnit)===undefined) continue;
        seen.add(j);
        if(!owners.has(j)||assign(owners.get(j),seen)) {
          owners.set(j,source);
          return true;
        }
      }
      return false;
    }
    return group.every(slot=>slot[1]>0||assign(slot,new Set()));
  }
  // Restrict directional states to prefixes with a possible continuation,
  // even granting each remaining owner its best helper independently.
  const reachable=directional&&cards.map(()=>new Set());
  if(directional) {
    reachable.push(new Set([n]));
    for(let i=cards.length-1;i>=0;i--) for(let start=0;start<=n;start++) {
      for(const end of reachable[i+1]) {
        if(end<start||(!i&&(end===start||end===n))) continue;
        const units=end===start?0:capacity(cards[i].budgetBytes-price(i,start,end-start));
        if(units<0&&(!pools[i]||units< -maxUnits||!Number.isFinite(floor(i,end,-units)))) continue;
        reachable[i].add(start);
        break;
      }
    }
  }
  // Capacity-only splits still minimize transferred weights. Measured stage
  // costs break ties without making a new device or helper pair eligible.
  const compare=priced?(a,b)=>a.work-b.work||a.serial-b.serial||a.moved-b.moved:
    (a,b)=>a.moved-b.moved||a.work-b.work||a.serial-b.serial;
  let frontier=[{end:0,slots:[],parts:[],moved:0,work:0,serial:0}];
  for(const [i,card] of cards.entries()) {
    const next=new Map(),pool=pools[i],last=pool?.indices.at(-1)===i;
    const mustUse=required.has(card.site),lastAtSite=cards[i+1]?.site!==card.site;
    for(const prior of frontier) {
      const first=prior.end;
      for(let end=first+(i?0:1);end<=(i?n:n-1);end++) {
        if(directional&&!reachable[i+1].has(end)) continue;
        const count=end-first;
        // Sites are contiguous. Track whether this site has received a layer
        // until its final GPU, even if all its pools close earlier.
        const missing=mustUse&&!count&&cards[prior.parts.at(-1)?.i]?.site!==card.site;
        if(missing&&lastAtSite) continue;
        const spare=count?card.budgetBytes-price(i,first,count):0;
        const units=capacity(spare);
        if(units<0&&(!pool||pool.indices.length<2||units < -maxUnits)) break;
        let slots=prior.slots;
        if(pool) {
          slots=slots.slice();
          const group=[...(slots[pool.index]??[])];
          if(directional) {
            if(units) group.push(units<0?[i,units,end]:[i,units]);
            if(last&&!covers(group)) continue;
          } else {
            if(units) group.push(units);
            group.sort((a,b)=>a-b);
            if(last&&!match(group.map(units=>({units})))) continue;
          }
          slots[pool.index]=last?null:group;
        }
        const prev=prior.parts.at(-1)?.i;
        const endpoint=bindLinks&&!lastAtSite?'|'+(count?i:prev):'';
        const key=end+'|'+JSON.stringify(slots)+(missing?'|pending':'')+endpoint;
        const moved=prior.moved+Math.max(0,-units);
        const delta=priced&&units<0?floor(i,end,-units):0;
        if(!Number.isFinite(delta)) continue;
        const via=bindLinks&&count&&prev!==undefined?bindLinks(i,prev):undefined;
        const ms=via?stages.serviceCost(i,first,count)+via.prefillUs/1000:
          count&&stages?residentPeak(stages,i,first,count):count*rates[i];
        const work=prior.work+(ms+delta)**2;
        const serial=prior.serial+(via?stages.computeUs(i,first,count)+via.us:
          phased?Math.round(1000*stages.cost(i,first,count)):0);
        const current=next.get(key);
        if(current&&compare(current,{work,moved,serial})<=0) continue;
        const parts=count?[...prior.parts,{i,first,count}]:prior.parts;
        next.set(key,{end,slots,parts,moved,work,serial,missing});
      }
    }
    // A large site has a combinatorial number of possible helper states.
    // Preserve progress at every prefix, including coverage of a requested
    // site in progress. Discarding a state can miss a fit, never admit an
    // invalid one. Final matching, pricing and memory checks still apply.
    if(cards.length>13||next.size>12000) {
      const byEnd=new Map();
      for(const state of next.values()) {
        const key=state.end*2+Number(state.missing);
        if(!byEnd.has(key)) byEnd.set(key,[]);
        byEnd.get(key).push(state);
      }
      frontier=Array.from(byEnd.values()).flatMap(group=>group.sort(compare).slice(0,16));
    } else frontier=next.values();
  }
  for(const state of frontier) if(state.end===n) return state.parts;
}

// One disjoint matching per same-host pool. Fixing the layers also fixes
// the suffix eligible at every owner. Cache its best tile for each helper.
// Only small pools use the exact subset search of at most 2^12 masks.
// A deficit *must* be paired. A fully resident layer can stay unsplit for
// zero extra cost. Ties retain resident ranges, then prefer fewer tiles.
function pricedPairs(slots,stages,previous) {
  const old=previous?.model===flashId&&previous.fits&&Array.isArray(previous.expertMoves)?previous.expertMoves:[];
  const edges=slots.map(()=>[]);
  const better=(a,b)=>!b||a.us<b.us||(a.us===b.us&&(a.kept>b.kept||a.kept===b.kept&&a.units<b.units));
  for(const [i,source] of slots.entries()) for(const [j,target] of slots.entries()) {
    if(i===j||target.units<=0) continue;
    const a=source.device,b=target.device;
    if(!flashPair(a,b,stages.inexact)) continue;
    const before=old.find(m=>m?.from===a.id&&m.to===b.id&&m.layer===a.lastLayer);
    let best;
    const minimum=Math.max(1,Math.ceil((peerReserve-a.spareBytes)/unitBytes));
    for(let units=minimum;units<=target.units;units++) {
      const ms=stages.split(source.i,target.i,a.lastLayer,units*expertUnit);
      if(ms===undefined) continue;
      const choice={us:Math.round(ms*1000),kept:Number(before?.experts===units*expertUnit),units};
      if(better(choice,best)) best=choice;
    }
    if(!best) continue;
    const edge={...best,source,target,mask:slots.length<=12?(1<<i)|(1<<j):0};
    edges[i].push(edge);
    edges[j].push(edge);
  }
  if(slots.length>12) return largePoolPairs(slots,edges);
  const empty={us:0,units:0,kept:0,pairs:[]},memo=new Map([[0,empty]]);
  function solve(mask) {
    if(memo.has(mask)) return memo.get(mask);
    const i=31-Math.clz32(mask&-mask);
    let best=slots[i].units<0?undefined:solve(mask^(1<<i));
    for(const edge of edges[i]) if((mask&edge.mask)===edge.mask) {
      const rest=solve(mask^edge.mask);
      if(!rest) continue;
      const value={us:edge.us+rest.us,kept:edge.kept+rest.kept,units:edge.units+rest.units};
      if(better(value,best)) best={...value,pairs:[edge,...rest.pairs]};
    }
    memo.set(mask,best);
    return best;
  }
  return solve((1<<slots.length)-1)?.pairs;
}

function redistribute(cards,pools,base,balance,required,expertPlan,previous) {
  const price=costs(base,cards);
  const stages=residentStages(expertPlan,cards,'flash');
  const parts=base.fits?cards.map(({firstLayer,lastLayer},i)=>({i,first:firstLayer-1,count:lastLayer-firstLayer+1})):
    pairedLayout(cards,pools,price,required,stages);
  if(!parts) return;
  const devices=parts.map(({i,first,count})=>{
    const cost=price(i,first,count,true);
    const spareBytes=cards[i].budgetBytes-cost.estimatedVramBytes;
    return {...cards[i],...cost,ipcBytes:0,stageMs:null,spareBytes};
  });
  // Rebind local hand-off costs after pruning inactive GPUs. The original
  // inventory indices still address the directed suffix-cost records.
  const layerCounts=parts.map(p=>p.count);
  const active=stages&&residentStages(expertPlan,devices,'flash');
  const prices=residentPrices(active,layerCounts);
  const pricedPairsOnly=stages?.pricedSplits;
  const expertMoves=[];
  for(const pool of new Set(pools)) {
    if(!pool) continue;
    const slots=parts.flatMap(({i},j)=>{
      if(pools[i]!==pool) return [];
      const device=devices[j];
      return [{device,i,j,units:capacity(device.spareBytes)}];
    });
    const pairs=pricedPairsOnly?pricedPairs(slots,stages,previous):match(slots,balance)?.map(([source,target])=>({source,target}));
    if(!pairs) return;
    for(const {source,target,units:priced} of pairs) {
      const a=source.device,b=target.device;
      // Without directional prices the automatic policy maximizes the
      // smaller margin of the pair and keeps the smaller move on ties.
      let units=priced??-source.units;
      if(!pricedPairsOnly&&balance) {
        const margin=n=>Math.min(a.spareBytes+n*unitBytes,b.spareBytes-n*unitBytes);
        while(units<target.units&&margin(units+1)>margin(units)) units++;
      }
      const experts=units*expertUnit,bytes=experts*expertBytes;
      if(pricedPairsOnly) applyResidentSplit(prices,active,source.j,target.j,a.lastLayer,experts);
      expertMoves.push({site:a.site,from:a.id,to:b.id,layer:a.lastLayer,firstExpert:g.experts-experts,experts,bytes,
        ...(pricedPairsOnly&&flashPair(a,b,stages.inexact)==='pool'&&{pool:1,...kernelPolicy(a.worker,b.worker,stages.inexact)})});
      for(const [device,delta] of [[a,-bytes],[b,bytes]]) {
        device.weightBytes+=delta;
        device.ipcBytes=ipcBytes;
        device.estimatedVramBytes+=delta+ipcBytes;
        device.spareBytes=device.budgetBytes-device.estimatedVramBytes;
        if(device.spareBytes<peerReserve-ipcBytes) throw Error('Invalid Flash expert transfer budget');
      }
    }
  }
  if(base.fits&&!expertMoves.length) return;
  if(!expertMoves.length||sum(devices.map(d=>d.weightBytes))!==base.weightBytes||devices.some(d=>d.spareBytes<0))
    throw Error('Invalid Flash redistribution');
  const omitted=base.omitted??cards.filter(c=>!devices.some(d=>d.id===c.id)).map(c=>({id:c.id,reason:'redistribution'}));
  return {devices,layerCounts,expertMoves,omitted,siteRanges:siteRanges(devices),
    ...prices,
    policy:'same-host-experts',bottleneckMs:null,linuxBottleneckMs:null};
}

// Reuse the ordinary cut and its complete memory ledger. An exact plan can
// move IDs from several layers, and several owners may share a recipient.
// Charge the net weights once and IPC per distinct owner/helper channel.
function applyExact(devices,base,plan) {
  const stages=residentStages(plan,devices,'flash');
  if(!stages) return;
  const cards=devices.map(d=>({...d,id:d.deviceId}));
  const result=exactLayout({model:'flash',cards,plan,diagnostics:!plan.exact.fixed.length});
  if(!result?.fits) return;
  const {deltas,ipc,moves,hipDiagnostics}=result;
  const layerCounts=devices.map(d=>d.lastLayer-d.firstLayer+1);
  const expertMoves=moves.map(m=>({...m,from:m.site+'/'+m.from,to:m.site+'/'+m.to,pool:1}));
  devices=devices.map((d,i)=>{
    const weightBytes=d.weightBytes+deltas[i],estimatedVramBytes=d.estimatedVramBytes+deltas[i]+ipc[i];
    return {...d,weightBytes,estimatedVramBytes,ipcBytes:ipc[i],stageMs:null,
      spareBytes:d.budgetBytes-estimatedVramBytes};
  });
  if(sum(devices.map(d=>d.weightBytes))!==base.weightBytes||devices.some(d=>
     !Number.isSafeInteger(d.spareBytes)||d.spareBytes<(d.ipcBytes?peerReserve-ipcBytes:0)))
    throw Error('Invalid exact Flash expert budget');
  return {devices,layerCounts,...residentPrices(stages,layerCounts,result),expertMoves,siteRanges:siteRanges(devices),
    ...(hipDiagnostics?.blockedOwners&&{hipDiagnostics}),
    policy:'same-host-experts',bottleneckMs:null,linuxBottleneckMs:null};
}

// Constrain the ordinary ordered subset / contiguous layer solver. A fixed
// list binds both endpoints and the owner's interval. In automatic mode a
// smaller deficit on a GPU without an outgoing link cannot beat a larger
// one that an owner can cover using several recipients.
function constrainedLayout(inventory,base,plan,required,estimateCost,incumbent) {
  const {fixed,blocks,maxExperts,edges}=plan.exact;
  const constraints=new Map();
  if(fixed.length) {
    // The deltas for fixed IDs do not depend on layer boundaries. Price
    // them once for both endpoints, then constrain ownership and check
    // the actual budgets again when applying each proposed cut.
    const cards=inventory.map(d=>({...d,id:d.deviceId,firstLayer:1,lastLayer:n,spareBytes:2**40}));
    const priced=exactLayout({model:'flash',cards,plan});
    if(!priced?.fits) return;
    for(const [i,d] of inventory.entries()) if(priced.ipc[i]) {
      const layers=priced.moves.filter(m=>m.site===d.site&&m.from===d.deviceId).map(m=>m.layer);
      constraints.set(d.id,{first:Math.min(...layers),last:Math.max(...layers),
        bytes:priced.deltas[i]+priced.ipc[i]+peerReserve-ipcBytes,
        ms:priced.costUs[i]/1000,prefillMs:priced.prefillUs[i]/1000,serviceMs:priced.serviceDeltaUs[i]/1000});
    }
  }
  const keys=plan.cards.map(c=>c.site+'/'+c.id);
  const pairs=edges.map(([i,j])=>[keys[i],keys[j]]);
  const eligible=cards=>Array.from(constraints.keys()).every(id=>cards.some(d=>d.id===id))&&
    Array.from(required).every(site=>cards.some(d=>d.site===site))&&
    pairs.some(([a,b])=>cards.some(d=>d.id===a)&&cards.some(d=>d.id===b));
  if(!eligible(inventory)) return;
  const tiles=Math.floor(maxExperts/expertUnit);
  const capacityByLayer=Array(n+1).fill(0);
  for(const {layer} of blocks) capacityByLayer[layer]=tiles*unitBytes;
  for(let k=1;k<=n;k++) capacityByLayer[k]+=capacityByLayer[k-1];
  const place=({devices})=>{
    const price=costs(base,devices),limits=devices.map(d=>constraints.get(d.id));
    const canSend=devices.map(d=>poolWorker(d.worker)&&pairs.some(([a,b])=>a===d.id&&
      devices.some(o=>o.id===b&&poolWorker(o.worker)&&flashPair(d,o,plan.inexact))));
    const need=(i,start,count)=>{
      const bound=limits[i],original=price(i,start,count);
      if(!fixed.length&&original>devices[i].budgetBytes) {
        const relief=capacityByLayer[start+count]-capacityByLayer[start];
        if(!canSend[i]||original+peerReserve-relief>devices[i].budgetBytes) return Infinity;
      }
      if(!bound) return original;
      if(start>=bound.first||start+count<bound.last) return Infinity;
      return original+bound.bytes;
    };
    const stages=residentStages(plan,devices,'flash');
    const peak=(i,s,k)=>residentPeak(stages,i,s,k,limits[i]);
    const serial=(i,s,k)=>stages.cost(i,s,k)+(limits[i]?.ms??0);
    const cut=chooseLayers(devices,()=>true,()=>1,need,n,peak,serial);
    const counts=cut.counts??(!fixed.length&&cut.closest);
    let first=0;
    const candidate=counts&&applyExact(devices.map((d,i)=>{
      const raw=price(i,first,counts[i],true);
      first+=counts[i];
      return {...d,...raw,spareBytes:d.budgetBytes-raw.estimatedVramBytes};
    }),base,plan);
    if(!candidate) throw Error('Insufficient GPU memory for exact Flash expert placement');
    return candidate;
  };
  try {
    if(incumbent) {
      // Keep a feasible roster. Recut only if pricing shared recipients
      // improves the same objective used to select it, without losing
      // the allocator's physical free-memory cushion.
      const candidate=place({devices:inventory});
      const safe=p=>p.devices.every(d=>d.freeBytes-d.estimatedVramBytes>=peerReserve-ipcBytes);
      const score=p=>layoutScore(p,estimateCost?.(p.devices,p.expertCostMs,p));
      if(safe(candidate)!==safe(incumbent)) return safe(candidate)?candidate:incumbent;
      return score(candidate)<score(incumbent)-1e-10?candidate:incumbent;
    }
    return rankGpuSubsets({devices:inventory,expertPlan:plan},n,place,undefined,flashMaxOffers,
      {eligible,estimateCost,requiredSites:required,requiredIds:new Set(constraints.keys())});
  } catch(error) {
    if(!error.message.startsWith('Insufficient GPU memory')) throw error;
  }
}

function exactPlacement(input,trial,whole,inventory,required) {
  const plan=input.expertPlan;
  const estimate=trial.relay?relayCosts(input.sites,trial):undefined;
  const first=whole.fits?whole.devices:whole.closest.devices;
  let placed=applyExact(first,whole,plan);
  if(!placed) placed=constrainedLayout(inventory,whole,plan,required,estimate);
  else if(plan.exact.fixed.length)
    placed=constrainedLayout(first,whole,plan,required,estimate,placed)??placed;
  if(!placed&&plan.exact.fixed.length) throw Error('No feasible fixed Flash expert placement for this roster');
  if(!placed&&!whole.fits) {
    // A different cut may send the deficit to a GPU with spare local
    // helpers. Use the existing capacity search only to propose cuts.
    // Never substitute its unpriced suffix for the requested expert IDs.
    const price=costs(whole,inventory),pools=peerPools(inventory,true,true);
    const parts=pairedLayout(inventory,pools,price,required);
    if(parts) placed=applyExact(parts.map(({i,first,count})=>{
      const d=inventory[i],raw=price(i,first,count,true);
      return {...d,...raw,spareBytes:d.budgetBytes-raw.estimatedVramBytes};
    }),whole,plan);
  }
  if(!placed?.expertMoves.length) return {...whole,expertMoves:[]};
  const {closest,...base}=whole;
  const omitted=placed.omitted??whole.omitted??inventory.filter(c=>!placed.devices.some(d=>d.id===c.id))
    .map(c=>({id:c.id,reason:'redistribution'}));
  if(estimate) placed.networkEstimate=estimate(placed.devices,placed.expertCostMs,placed);
  return {...base,...placed,omitted,fits:true,...(closest&&{wholeLayerShortageBytes:closest.shortageBytes})};
}

// A viable whole-layer route keeps its roster and cuts. Only priced local
// pairs can improve it. When capacity requires a split, retain the original
// allocator as a fallback if a complete priced matching is unavailable.
export function planFlashDistributed(input={},trial={}) {
  if(input.expertPools!==undefined||trial.expertPools!==undefined)
    throw Error('Unsupported expertPools route. Supply exact.fixed in the resident expert settings.');
  const whole=planFlash(input,trial);
  if(input.sites===undefined) {
    if(input.expertPlan?.exact?.fixed?.length) throw Error('Fixed Flash expert maps require named sites');
    return {...whole,expertMoves:[]};
  }
  const inventory=fromSites(input.sites).map(d=>({...d,budgetBytes:cardBudget(d)}));
  const priced=residentStages(input.expertPlan,inventory,'flash');
  const legacy=peerPools(inventory,!!priced&&(!priced.wholePhases||priced.pricedSplits)); // phase timings never change split eligibility
  const required=new Set(input.include);
  if(input.expertPlan?.exact) {
    if(!priced) throw Error('Missing Flash exact placement prices');
    return exactPlacement(input,trial,whole,inventory,required);
  }
  let allocated;
  if(priced&&input.expertPlan.splits?.length) {
    const cards=whole.fits?whole.devices:inventory;
    // Old workers independently replay the old per-architecture search.
    const pools=peerPools(cards,true,cards.some(d=>poolWorker(d.worker)));
    if(pools.some(p=>p?.indices.length>1))
      allocated=redistribute(cards,pools,whole,false,required,input.expertPlan,input.previous);
  }
  if(!allocated&&!whole.fits&&legacy.some(p=>p?.indices.length>1)) {
    // A mixed-version chain must reproduce the original capacity search.
    // With complete measured phases, retain fixed and terminal costs even
    // if no suffix price is known for the pair that actually fits.
    const fallback=input.expertPlan?.splitCosts===1?{...input.expertPlan,splits:[]}:undefined;
    allocated=redistribute(inventory,legacy,whole,input.balancePeers===true,required,fallback);
  }
  if(!allocated) return {...whole,expertMoves:[]};
  if(allocated.expertCostMs&&trial.relay)
    allocated.networkEstimate=relayCosts(input.sites,trial)(allocated.devices,allocated.expertCostMs,allocated);
  const {closest,...base}=whole;
  return {...base,...allocated,fits:true,...(closest&&{wholeLayerShortageBytes:closest.shortageBytes})};
}
