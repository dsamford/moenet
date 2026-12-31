// A certificate authenticates the enrolled host. Runtime GPU membership can
// change only in a negotiated, cache-only session with full model custody.
import {isDeepStrictEqual} from 'node:util';
import {maxCards as maxLinuxGpus} from './layer-files.mjs';
import {pciAddress} from './gpu-memory.mjs';
import {isNative,peerWorkers,workerSummary,measuredLayers} from './gpu-native.mjs';
import {chooseElastic} from './elastic-placement.mjs';
import {offersNanoExact,offersNanoSplit} from './nano-split.mjs';
import {ResidentMemory} from './resident-memory.mjs';

export function validateInventory(devices,summaries,profile) {
  if(!Array.isArray(devices)||devices.length<1||devices.length>maxLinuxGpus||!Array.isArray(summaries))
    throw Error('No eligible workers or invalid host inventory');
  const ids=new Set(),addresses=new Set();
  const cards=devices.map(d=>{
    const id=d?.id,pci=pciAddress(d?.pci);
    if(typeof id!=='string'||!/^Vulkan(0|[1-9]\d{0,4})$/.test(id)||+id.slice(6)>=65535||
       ids.has(id)||!pci||addresses.has(pci)||!Number.isSafeInteger(d.totalBytes)||d.totalBytes<=0||
       !Number.isSafeInteger(d.freeBytes)||d.freeBytes<0||d.freeBytes>d.totalBytes||
       (d.vramLimitBytes!==undefined&&(!Number.isSafeInteger(d.vramLimitBytes)||d.vramLimitBytes<1))||
       !Number.isFinite(d.layerMs)||d.layerMs<=0||d.layerMs>600000)
      throw Error('Invalid host GPU inventory');
    ids.add(id); addresses.add(pci);
    return {id,pci,freeBytes:d.freeBytes,totalBytes:d.totalBytes,layerMs:d.layerMs,
      ...(d.nanoSplit===true&&{nanoSplit:true}),
      ...(d.nanoExact===true&&{nanoExact:true}),
      ...(d.vramLimitBytes!==undefined&&{vramLimitBytes:d.vramLimitBytes})};
  });
  const workers=peerWorkers(summaries,[...ids],profile);
  if(!workers.every(isNative)) throw Error('Automatic GPU membership requires native workers');
  return cards.map((d,i)=>({...d,worker:workers[i]}));
}

// A return message may only select an ordered subset of this exact snapshot.
// Never accept a peer-supplied PCI address, backend, memory limit or plugin path.
export function selectInventory(cards,ids) {
  if(!Array.isArray(ids)||!ids.length||ids.length>cards.length) throw Error('Invalid GPU selection');
  const selected=cards.filter(d=>ids.includes(d.id));
  if(!isDeepStrictEqual(selected.map(d=>d.id),ids)) throw Error('Unknown, duplicate or reordered GPU selection');
  return {pci:selected.map(d=>d.pci),workers:selected.map(d=>d.worker),choice:{linuxDevices:ids,backend:'native',experts:'int8',
    vramLimitBytes:Object.fromEntries(selected.filter(d=>d.vramLimitBytes!==undefined).map(d=>[d.id,d.vramLimitBytes]))}};
}

// An absent adapter or changed driver invalidates that worker, not its peers.
// Force timing for homogeneous groups, too. New devices never inherit another
// card's measurements. A card is used only after its kernels passed the self-test
// on this machine. That takes minutes, so it runs only before the site connects. A
// card that is new or fails removes only itself. `refused` keeps the reason of a
// failure so that it doesn't cost time again at every request.
export async function inventory({discover,profile,limits,test,time,saved,refused=new Map(),log,rows,resident,connected=true,now=()=>performance.now()}) {
  // Cold card profiling must not consume the entire resident handshake.
  const deadline=now()+(resident?90000:450000);
  const found=await discover({profile,vramLimitBytes:limits,minFreeBytes:resident?1:3*2**30});
  const devices=[],workers=[];
  for(const skip of found.skipped??[])log('Skipped '+skip.id+' '+skip.reason);
  for(const [i,d] of found.devices.entries()){
    const w=found.workers[i],pci=pciAddress(d.pci??d.deviceId);
    if(!w||d.id!==w.id||!pci||pci!==pciAddress(w.pci)) throw Error('Inventory PCI binding changed');
    const key=[pci,w.sha256?.library,w.driver,w.driverVersion].join(' ');
    let running=false;
    // Checked only when a card really has to be timed.
    const allowed=()=>{
      if(resident&&Math.min(d.freeBytes,d.vramLimitBytes??Infinity)<3*2**30)
        throw Error('Insufficient spare VRAM for a cold timing');
      const timeout=connected?Math.floor(Math.min(resident?15000:60000,deadline-now())):600000;
      if(timeout<1000) throw Error('Timing budget exhausted');
      running=true;
      return timeout;
    };
    try {
      if(refused.has(key)) throw Error(refused.get(key));
      running=!connected;
      const [checked]=await test(w,!connected);
      running=false;
      const result=await measuredLayers([w],saved,card=>time(card,{timeout:allowed()}));
      const {ms8,ms16}=Object.values(result.times)[0];
      if(![ms8,ms16].every(x=>Number.isFinite(x)&&x>0)) throw Error('Bad device timing');
      Object.assign(saved,result.times);
      devices.push({...d,pci,layerMs:rows===16?ms16:ms8,...(offersNanoSplit(checked)&&{nanoSplit:true}),
        ...(offersNanoExact(checked)&&{nanoExact:true})});
      workers.push(workerSummary(checked));
    } catch(error) {
      if(running) refused.set(key,error.message);
      log('Leaving out '+d.id+'. '+error.message);
    }
  }
  return validateInventory(devices,workers,profile);
}

const same=(a,b)=>a.id===b.id&&a.pci===b.pci&&isDeepStrictEqual(a.worker,b.worker);
export function planInventory(options,previous,resident=false,memory=new ResidentMemory()) {
  // Only add back memory owned by the same physical device. Never use
  // this value for loading. A changed route first drains both sites.
  let {devices}=options;
  if(resident&&previous) {
    const loaded=devices.map((d,i)=>previous.active.find((a,j)=>(i===0)===(j===0)&&same(a,d)));
    const available=memory.unloaded(previous.plan,devices,loaded,previous.active);
    devices=devices.map((d,i)=>loaded[i]?{...d,freeBytes:available[i]}:d);
  }
  let retainable=false;
  const plan=chooseElastic({...options,devices,previous:previous?.plan},safe=>{retainable=safe;});
  const active=plan.devices.map((p,i)=>{
    const d=i===0?devices[0]:devices.slice(1).find(d=>d.id===p.id);
    return {...d,estimatedVramBytes:p.estimatedVramBytes};
  });
  const changed=!previous||active.length!==previous.active.length||active.some((d,i)=>!same(d,previous.active[i]));
  const moved=changed||!isDeepStrictEqual(previous.plan.layerCounts,plan.layerCounts)||
    !isDeepStrictEqual(previous.plan.expertMoves,plan.expertMoves);
  // Distinguish a real change to the offer from the optimizer selecting
  // a different subset of the very same physical cards.
  const sameOffer=previous?.inventory?.length===devices.length&&devices.every((d,i)=>same(d,previous.inventory[i]));
  return {plan,active,moved,changed,inventory:devices,sameOffer,retainable};
}
