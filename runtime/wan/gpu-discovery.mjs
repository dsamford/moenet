// Local discovery reads the two device lists once per scan. It never enrolls a
// host, loads weights or reserves a GPU. A fresh scan can observe load changes.
import {execFile} from 'node:child_process';
import {join} from 'node:path';
import {promisify} from 'node:util';
import {gpuBin} from './gpu-bin.mjs';
import {admitCard} from './gpu-cards.mjs';
import {deviceMemory,parseVramLimit,pciAddress} from './gpu-memory.mjs';
import {nativeExperts} from './gpu-model.mjs';
import {nativeFiles,nativeInventory,peerWorkers,resolveWorkers,workerSummary} from './gpu-native.mjs';

import {maxCards as maxLinuxGpus} from './layer-files.mjs';
export const maxLinuxDevices=maxLinuxGpus;
const ordinal=id=>Number(id.slice(6));
const validId=id=>typeof id==='string'&&/^Vulkan(0|[1-9]\d*)$/.test(id)&&ordinal(id)<65535;
const positive=n=>Number.isSafeInteger(n)&&n>0;

async function linuxVulkanInventory() {
  if(process.platform!=='linux') throw Error('GPU discovery requires a Linux worker');
  const file=join(gpuBin(),'moenet-vulkan-info');
  try {
    const {stdout}=await promisify(execFile)(file,[],{timeout:60000});
    return JSON.parse(stdout);
  } catch(error) {
    // The inventory tool deliberately exits 2 if only integrated GPUs exist.
    if(error.code===2&&error.stdout) return JSON.parse(error.stdout);
    throw error;
  }
}

function limits(vramLimitBytes,value) {
  if(value!==undefined&&vramLimitBytes!==undefined) throw Error('Supply only one VRAM limit map');
  const map=value!==undefined?parseVramLimit(value):vramLimitBytes===undefined?{}:vramLimitBytes;
  if(!map||typeof map!=='object'||Array.isArray(map)||
     !Object.entries(map).every(([id,n])=>validId(id)&&positive(n))) throw Error('Invalid VRAM limit map');
  return map;
}

// The native driver may report less memory than Vulkan. HIP and CUDA
// report 0 when their query fails. Intel also returns 0 on drivers without
// the optional free-memory extension, where Vulkan is the only estimate.
function available(gpu,adapter,backend) {
  const {freeBytes:free,totalBytes:total}=adapter;
  if(free!==undefined&&(!Number.isSafeInteger(free)||free<0)) throw Error('Invalid native VRAM reading');
  if(total!==undefined&&(!positive(total)||free>total)) throw Error('Invalid native VRAM capacity');
  const nativeFree=backend==='sycl'&&free===0?undefined:free;
  return Math.min(gpu.freeBytes,nativeFree??gpu.freeBytes,total??gpu.totalBytes);
}

// Each accepted ID, worker and device at the same index describe the same
// physical GPU. PCI order is stable across Vulkan and native ordinal changes.
// minFreeBytes is an eligibility floor. The planner still checks the exact
// per-request weights, context, runtime reserve and operator limits.
export async function discoverLinuxGpus({
  profile='mxfp4',maxDevices=maxLinuxDevices,minFreeBytes=3*2**30,
  vramLimitBytes,vramLimit,experts='int8'
}={},{
  vulkan=linuxVulkanInventory,inventory=nativeInventory,memory=deviceMemory,files=nativeFiles
}={}) {
  if(!nativeExperts(profile)) throw Error('Native GPU discovery requires mxfp4 or mxfp4-q8');
  if(!positive(maxDevices)||maxDevices>maxLinuxDevices||!positive(minFreeBytes))
    throw Error('Invalid discovery device count or free VRAM minimum');
  if(!['int8','nvfp4'].includes(experts)) throw Error('Unknown discovery expert format');
  const caps=limits(vramLimitBytes,vramLimit);
  const table=await vulkan();
  if(table?.kind!=='moenet-vulkan-info-v1'||!Array.isArray(table.devices)) throw Error('Invalid Vulkan inventory');
  const skipped=[],devices=[],workers=[],linuxDevices=[];
  const skip=(id,reason)=>skipped.push({id,reason});
  const valid=table.devices.filter(g=>{
    if(!validId(g?.id)) {skip(null,'Invalid Vulkan device ID');return false;}
    return true;
  });
  const {devices:seen}=await memory({...table,devices:valid});
  const groups=new Map();
  for(const gpu of seen) {
    const {id}=gpu,pci=pciAddress(gpu.deviceId);
    if(seen.filter(g=>g.id===id).length!==1) {skip(id,'Duplicate Vulkan ID');continue;}
    if(!pci) {skip(id,'Missing physical PCI address');continue;}
    if(!groups.has(pci)) groups.set(pci,[]);
    groups.get(pci).push(gpu);
  }
  // A failed or absent library excludes that backend only. Memoize success
  // and failure within a scan, never across scans or software changes.
  const hashes=new Map();
  function checkedFiles(backend) {
    if(!hashes.has(backend)) hashes.set(backend,Promise.resolve().then(()=>files(backend)));
    return hashes.get(backend);
  }
  let scan;
  for(const pci of [...groups.keys()].sort()) {
    const aliases=groups.get(pci).sort((a,b)=>ordinal(a.id)-ordinal(b.id));
    const [gpu,...rest]=aliases,{id}=gpu;
    for(const other of rest) skip(other.id,'Duplicate PCI device '+pci);
    if(devices.length>=maxDevices) {skip(id,'Site device limit');continue;}
    try {
      const {card}=admitCard(gpu,'linux',id,{backend:'native'});
      if(aliases.some(g=>!positive(g.totalBytes)||!Number.isSafeInteger(g.freeBytes)||g.freeBytes<0||g.freeBytes>g.totalBytes))
        throw Error('Invalid Vulkan VRAM reading');
      // Two Vulkan ICDs can report one adapter. Neither a larger heap
      // estimate nor a different alias may bypass a configured ceiling.
      const ceiling=Math.min(...aliases.map(g=>caps[g.id]??Infinity));
      const visible=Math.min(...aliases.map(g=>g.freeBytes));
      if(Math.min(visible,ceiling)<minFreeBytes) throw Error('Insufficient free VRAM or operator limit');
      scan??=Promise.resolve().then(()=>inventory());
      const native=await scan;
      if(native?.kind!=='moenet-native-info-v1'||!Array.isArray(native.backends)) throw Error('Invalid native inventory');
      const [worker]=await resolveWorkers({site:'linux',linuxDevices:[id],profile,backend:'native',experts},
        async()=>[gpu],{inventory:async()=>native,files:checkedFiles});
      peerWorkers([workerSummary(worker)],[id],profile);
      const {backend,index}=worker;
      const adapter=native.backends.find(b=>b?.backend===backend&&!b.error)?.devices?.find(d=>d?.index===index);
      if(!adapter||pciAddress(adapter.deviceId)!==pci) throw Error('Ambiguous native GPU address');
      const freeBytes=Math.min(visible,available(gpu,adapter,backend)),budgetBytes=Math.min(freeBytes,ceiling);
      if(budgetBytes<minFreeBytes) throw Error('Insufficient native VRAM');
      devices.push({id,card,pci,deviceId:pci,pciId:gpu.pciId,name:gpu.name,freeBytes,totalBytes:gpu.totalBytes,
        budgetBytes,...(Number.isFinite(ceiling)&&{vramLimitBytes:ceiling})});
      workers.push(worker);
      linuxDevices.push(id);
    } catch(e) {skip(id,e instanceof Error?e.message:String(e));}
  }
  return {linuxDevices,workers,devices,skipped};
}
