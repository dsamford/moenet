// Vulkan's heap budget is process-relative. Where possible bound it by a
// second, device-wide reading. Never join a second provider by adapter order.
import {readFile} from 'node:fs/promises';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {join} from 'node:path';

export function parseVramLimit(value) {
  if(value==='auto') return {};
  if(typeof value!=='string'||value.length>512) throw Error('Invalid --vram-limit');
  const limits={};
  for(const item of value.split(',')) {
    const match=/^(Vulkan(?:0|[1-9]\d*))=(\d+)(?:\.(\d{1,9}))?(B|MB|MiB|GB|GiB)?$/.exec(item);
    if(!match) throw Error('Expected --vram-limit Vulkan0=23GB,Vulkan1=24GiB or auto');
    const [,id,whole,fraction='',unit='B']=match;
    if(Object.hasOwn(limits,id)) throw Error('Repeated --vram-limit device '+id);
    const factor={B:1n,MB:1000000n,MiB:1048576n,GB:1000000000n,GiB:1073741824n}[unit];
    const bytes=BigInt(whole+fraction)*factor,scale=10n**BigInt(fraction.length);
    if(bytes<=0n||bytes%scale||bytes/scale>BigInt(Number.MAX_SAFE_INTEGER))
      throw Error('Expected a positive whole number of bytes for '+id);
    limits[id]=Number(bytes/scale);
  }
  return limits;
}

// The physical identity of a GPU within one machine. A GPU of Apple Silicon has no PCI
// address, so its Metal device number stands there.
export function pciAddress(value) {
  if(typeof value!=='string') return;
  if(/^metal:(0|[1-9]\d?)$/.test(value)) return value;
  const m=/^(?:0000)?([a-f0-9]{4}:[a-f0-9]{2}:[a-f0-9]{2}\.[0-7])$/i.exec(value);
  return m?.[1].toLowerCase();
}

// NVIDIA's own names of older Tesla cards leave out the maker: "Tesla P40".
export const nvidiaName=name=>/NVIDIA|^Tesla /i.test(name);

export async function nvidia() {
  const bin=process.platform==='win32'?join(process.env.SystemRoot,'System32','nvidia-smi.exe'):'/usr/bin/nvidia-smi';
  const {stdout}=await promisify(execFile)(bin,['--query-gpu=pci.bus_id,memory.free,pci.device_id,driver_version','--format=csv,noheader,nounits'],
    {windowsHide:true,timeout:5000});
  return stdout;
}

async function sysfs(bus,key) {
  return readFile('/sys/bus/pci/devices/'+bus+'/mem_info_vram_'+key,'utf8');
}

async function identity(bus) {
  const [vendor,device]=await Promise.all(['vendor','device'].map(key=>readFile('/sys/bus/pci/devices/'+bus+'/'+key,'utf8')));
  return vendor.trim().replace(/^0x/,'')+':'+device.trim().replace(/^0x/,'');
}

// For lists from Vulkan. macOS reads its memory in gpu-list.mjs.
export async function deviceMemory(info,{smi=nvidia,read=sysfs,pciId=identity,platform=process.platform}={}) {
  const devices=info.devices;
  if(!Array.isArray(devices)) throw Error('Missing Vulkan inventory');
  const counters=new Map(),ids=new Map(),versions=new Map();
  if(devices.some(g=>nvidiaName(g.name)&&pciAddress(g.deviceId))) {
    try {
      for(const line of (await smi()).trim().split(/\r?\n/)) {
        const [id,mib,chip,version,...extra]=line.split(',').map(s=>s.trim()),bus=pciAddress(id);
        if(!bus||extra.length) continue;
        // The device is in the upper half and the vendor in the lower half.
        const m=/^0x([a-f0-9]{4})([a-f0-9]{4})$/i.exec(chip??'');
        if(m) ids.set(bus,(m[2]+':'+m[1]).toLowerCase());
        if(/^\d+(\.\d+)+$/.test(version??'')) versions.set(bus,version);
        // Duplicate physical ids (including some virtual partitions) are ambiguous.
        counters.set(bus,counters.has(bus)||!/^\d+$/.test(mib)?null:Number(mib)*2**20);
      }
    } catch { /* Optional driver utility unavailable. Keep Vulkan's reading. */ }
  }
  return {...info,devices:await Promise.all(devices.map(async listed=>{
    const bus=pciAddress(listed.deviceId),g={...listed};
    if(bus&&platform==='linux') try {
      g.pciId=await pciId(bus);
    } catch { /* A container can hide it. A card that needs it is then refused. */ }
    else if(ids.has(bus)) g.pciId=ids.get(bus);
    if(versions.has(bus)) g.driverVersion=versions.get(bus);
    const lister=g.noVulkan?'cuda':'vulkan';
    let driverFreeBytes,source=lister;
    if(bus&&nvidiaName(g.name)) {
      driverFreeBytes=counters.get(bus);
      source='nvidia-smi';
    } else if(bus&&platform==='linux'&&/AMD|Radeon|Instinct/i.test(g.name)) {
      try {
        const [total,used]=await Promise.all(['total','used'].map(async key=>{
          const s=(await read(bus,key)).trim();
          return /^\d+$/.test(s)?Number(s):NaN;
        }));
        if(Number.isSafeInteger(total)&&total>0&&Number.isSafeInteger(used)&&used<=total) {
          driverFreeBytes=total-used;
          source='amdgpu';
        }
      } catch { /* Optional kernel counters unavailable. */ }
    }
    const vulkanFreeBytes=g.freeBytes;
    if(!Number.isSafeInteger(driverFreeBytes)||driverFreeBytes<0||
       !Number.isSafeInteger(vulkanFreeBytes)||vulkanFreeBytes<0||vulkanFreeBytes>g.totalBytes)
      return {...g,memorySource:lister};
    return {...g,vulkanFreeBytes,driverFreeBytes,memorySource:lister+'+'+source,
      freeBytes:Math.min(vulkanFreeBytes,driverFreeBytes)};
  }))};
}
