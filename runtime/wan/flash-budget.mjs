import {readFile} from 'node:fs/promises';
import {join} from 'node:path';
import {parseVramLimit,pciAddress} from './gpu-memory.mjs';

// Elastic Nano workers can have saved limits for cards outside this route.
// Read only this enrollment's local settings. Missing means automatic.
export async function savedFlashLimits(state) {
  try {return JSON.parse(await readFile(join(state,'vram.local.json'),'utf8'));}
  catch(e) {if(e.code!=='ENOENT') throw e;return {};}
}

// Preserve route identity. Apply stricter local caps to the fresh probe and
// allocation checks without changing the approved plan or either settings file.
export function enrolledFlashConfig(config,plan,limits={},bindings=[]) {
  if(!limits||typeof limits!=='object'||Array.isArray(limits)||
     Object.entries(limits).some(([id,bytes])=>!/^Vulkan(0|[1-9]\d*)$/.test(id)||!Number.isSafeInteger(bytes)||bytes<=0))
    throw Error('Invalid operator VRAM limits in vram.local.json');
  const local=parseVramLimit(config.vramLimit??'auto'),effective=[];
  for(const d of plan.devices) {
    if(d.site!==config.site) continue;
    const id=d.deviceId,bus=pciAddress(d.pci);
    // The native server may know the same physical GPU under an earlier
    // Vulkan ordinal. In that case both local limits must still hold.
    const native=bus&&bindings.find(w=>pciAddress(w.pci)===bus);
    const cap=Math.min(local[id]??Infinity,limits[id]??Infinity,limits[native?.id]??Infinity);
    if(cap<d.estimatedVramBytes)
      throw Error('Replan Flash for operator VRAM limit on '+d.id+' ('+cap+' bytes)');
    if(Number.isFinite(cap)) effective.push(id+'='+cap+'B');
  }
  return effective.length?{...config,vramLimit:effective.join(',')}:config;
}
