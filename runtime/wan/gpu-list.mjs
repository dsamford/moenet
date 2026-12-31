// The GPUs of this machine, by the slot names that both sites use. Windows and Linux list
// them with Vulkan. macOS has no Vulkan, so its Metal library lists them there. The slot
// is still called Vulkan0: that name is part of the protocol, not of the driver.
import {execFile} from 'node:child_process';
import {totalmem} from 'node:os';
import {join} from 'node:path';
import {promisify} from 'node:util';
import {gpuBin} from './gpu-bin.mjs';
import {nativeEnvironment} from './gpu-env.mjs';
import {deviceMemory,nvidia,pciAddress} from './gpu-memory.mjs';
import {nativeInventory} from './gpu-native.mjs';

const run=promisify(execFile);

// Bytes that macOS can hand out without swapping: unused pages, cached files and
// memory that programs marked as discardable. Memory in use by programs counts as taken.
export function reclaimable(text) {
  const page=Number(/page size of (\d+) bytes/.exec(text)?.[1]);
  const pages=name=>Number(new RegExp('^'+name+':\\s+(\\d+)\\.?\\s*$','m').exec(text)?.[1]);
  const bytes=page*(pages('Pages free')+pages('File-backed pages')+pages('Pages purgeable'));
  if(!Number.isSafeInteger(bytes)||bytes<=0) throw Error('Unexpected vm_stat output');
  return bytes;
}

// The GPU shares the memory with macOS and every program. Leave them this much.
export const systemReserve=total=>Math.max(4*2**30,Math.floor(total/16));

const vmStat=async()=>(await run('/usr/bin/vm_stat',[],{timeout:5000,env:{LC_ALL:'C'}})).stdout;

// Never more than Metal recommends for the GPU, nor more than macOS can free now.
export async function metalDevices(native,{stat=vmStat,total=totalmem()}={}) {
  const records=native.backends.filter(b=>b?.backend==='metal'),[record]=records;
  if(!record||record.error||!Array.isArray(record.devices)) throw Error('No Metal GPU worker'+(record?.error?': '+record.error:'')+'. Run runtime/backend/build-macos.sh');
  if(!record.devices.length) throw Error('Metal lists no supported GPU. Moenet needs a Mac with Apple Silicon');
  // Metal devices on one host draw from the same physical pool. The current
  // planner tracks memory per adapter, so never offer this pool twice.
  if(records.length!==1||record.devices.length!==1||record.devices[0]?.index!==0||record.devices[0]?.deviceId!=='metal:0')
    throw Error('Expected one unified Metal GPU at metal:0');
  if(!Number.isSafeInteger(total)||total<=0) throw Error('Invalid system memory reading');
  const system=Math.max(0,Math.min(total,reclaimable(await stat()))-systemReserve(total));
  return {kind:'moenet-vulkan-info-v1',devices:record.devices.map(({index,name,deviceId,freeBytes,totalBytes})=>{
    if(![freeBytes,totalBytes].every(Number.isSafeInteger)||totalBytes<=0||freeBytes<0||freeBytes>totalBytes)
      throw Error('Invalid Metal memory reading');
    return {id:'Vulkan'+index,name,type:'GPU',deviceId,freeBytes:Math.min(freeBytes,totalBytes,system),totalBytes,
      memorySource:'metal+vm_stat',driverFreeBytes:freeBytes};
  })};
}

// Windows can run a Tesla card in a mode for computing only (TCC or MCDM), where
// Vulkan does not see it. CUDA does, and a native worker needs no more. So add the
// cards that nvidia-smi names and Vulkan lacks, under the next free slot names in
// PCI order. `noVulkan` keeps them from Vulkan workers and the decoder. Without such
// a card this starts no native program.
export async function addCudaCards(table,{bin,signal},{native=nativeInventory,smi=nvidia}={}) {
  try {
    const listed=new Set(table.devices.map(d=>pciAddress(d.deviceId)));
    const missing=(await smi()).split(/\r?\n/).map(l=>pciAddress(l.split(',')[0].trim())).filter(bus=>bus&&!listed.has(bus));
    if(!missing.length) return table;
    const cuda=(await native(bin,signal)).backends.find(b=>b?.backend==='cuda'&&!b.error)?.devices??[];
    const next=Math.max(-1,...table.devices.map(d=>Number(/^Vulkan(\d+)$/.exec(d.id)?.[1]??-1)))+1;
    const found=[...new Set(missing)].sort().map(bus=>cuda.filter(d=>pciAddress(d.deviceId)===bus)).filter(m=>m.length===1);
    return {...table,devices:[...table.devices,...found.map(([{name,deviceId,freeBytes,totalBytes}],i)=>
      ({id:'Vulkan'+(next+i),name,deviceId,type:'GPU',freeBytes,totalBytes,noVulkan:true}))]};
  } catch {
    signal?.throwIfAborted();
    return table; // No NVIDIA driver or no native worker, so no such card either.
  }
}

// Without the driver's own memory counters, as the program lists them.
export async function listGpus({bin=gpuBin(),platform=process.platform,signal,integrated=false}={},{native=nativeInventory,...memory}={}) {
  const {smi,...metal}=memory;
  if(platform==='darwin') return metalDevices(await native(bin,signal),metal);
  const file=join(bin,'moenet-vulkan-info'+(platform==='win32'?'.exe':''));
  let table,none;
  try {table=JSON.parse((await run(file,[],{windowsHide:true,timeout:60000,env:nativeEnvironment(),signal})).stdout);}
  catch(error) {
    // The inventory tool deliberately exits 2 if only integrated GPUs exist.
    if((!integrated&&platform!=='win32')||error.code!==2||!error.stdout) throw error;
    table=JSON.parse(error.stdout);
    if(!integrated) none=error;
  }
  if(platform==='win32') table=await addCudaCards(table,{bin,signal},{native,smi});
  if(none&&!table.devices.some(d=>d.type==='GPU')) throw none;
  return table;
}

export const gpuMemory=(table,platform=process.platform)=>platform==='darwin'?table:deviceMemory(table);

// The Metal device list and its capacity come from the same native probe.
// Enumerating it twice can compile all shaders twice during one refresh.
export async function gpuInventory({bin=gpuBin(),signal,platform=process.platform}={},{native=nativeInventory,...memory}={}) {
  let scan;
  const once=()=>scan??=native(bin,signal);
  const table=await listGpus({bin,signal,platform},{native:once,...memory});
  return {...table,native:await once()};
}
