// The HIP cards that one native worker sees. An AMD card has few hardware slots for
// compute queues, and a HIP process opens queues on every card it sees. Several
// workers then fill each other's slots, and some starts run at half speed.
//
// A device number names a card only within one list. The native library leaves out
// cards that it can't use, so its number can differ from the one that
// HIP_VISIBLE_DEVICES expects. So choose the cards by their unique ids, then let the
// same program list what it sees with this choice, and find every card by its PCI
// address. Without that proof nothing is loaded.
import {readFile} from 'node:fs/promises';
import {nativeInventory} from './gpu-native.mjs';
import {pciAddress} from './gpu-memory.mjs';

// HIP accepts "GPU-" and 16 hex digits next to numbers. Some older cards have no id.
async function uniqueId(pci,read=readFile) {
  try {
    const id=(await read('/sys/bus/pci/devices/'+pci+'/unique_id','utf8')).trim().toLowerCase();
    return /^[0-9a-f]{16}$/.test(id)&&/[1-9a-f]/.test(id)?'GPU-'+id:undefined;
  } catch { /* A container can hide it. */ }
}

const filters=['HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES','GPU_DEVICE_ORDINAL'];
const line=error=>String(error?.message??error).split('\n')[0];

// `worker` and `helpers` are entries of the unrestricted native list: {backend,pci,index}.
// Returns undefined for a worker that opens no HIP card or runs on another system,
// else {visible,index}: the value for HIP_VISIBLE_DEVICES and each card's new number by
// PCI address. An operator's own choice of cards stays, and `visible` is then missing.
export async function hipView(worker,helpers=[],{bin,signal,source=process.env,platform=process.platform,id=uniqueId,list=nativeInventory}={}) {
  if(platform!=='linux') return;
  const cards=new Map();
  // The worker's own card comes last. If a card were missing later on, that number
  // would not exist, so the worker could not open another card in its place.
  for(const c of [...helpers,worker]) if(c.backend==='hip') {
    const pci=pciAddress(c.pci);
    if(!pci||pci.startsWith('metal:')) throw Error('Missing PCI address of a HIP card');
    cards.delete(pci);
    cards.set(pci,c.index);
  }
  if(!cards.size) return;
  const choices=[];
  if(filters.some(k=>source[k]!==undefined)) choices.push(undefined);
  else {
    const ids=await Promise.all([...cards.keys()].map(pci=>id(pci)));
    if(ids.every(Boolean)) choices.push(ids.join(','));
    // Right as long as the library left out no card before these. The list below tells.
    if([...cards.values()].every(i=>Number.isSafeInteger(i)&&i>=0)) choices.push([...cards.values()].join(','));
  }
  let problem='';
  for(const visible of choices) {
    signal?.throwIfAborted();
    let found;
    try {
      const {backends}=await list(bin,signal,visible===undefined?source:{...source,HIP_VISIBLE_DEVICES:visible});
      const records=backends.filter(b=>b?.backend==='hip');
      if(records.length>1) throw Error('ambiguous HIP device lists');
      const [hip]=records;
      if(!hip||hip.error||!Array.isArray(hip.devices)) throw Error(hip?.error||'no HIP device list');
      found=hip.devices;
    } catch(error) {
      signal?.throwIfAborted();
      problem=' ('+line(error)+')';
      continue;
    }
    const index=new Map([...cards.keys()].map(pci=>{
      const same=found.filter(d=>pciAddress(d?.deviceId)===pci);
      return [pci,same.length===1?same[0].index:undefined];
    }));
    const numbers=[...index.values()];
    // An operator filter may leave extra cards visible. Even an unselected
    // card must not claim the ordinal we are about to give to the worker.
    if(numbers.every(i=>Number.isSafeInteger(i)&&i>=0&&i<65535&&i<found.length&&
         found.filter(d=>d?.index===i).length===1)&&
       (visible===undefined||found.length===cards.size&&numbers.every((n,i)=>n===i))) return {visible,index};
    problem='';
  }
  throw Error('HIP did not confirm the AMD card'+(cards.size>1?'s ':' ')+[...cards.keys()].join(', ')+
    ' for this worker'+problem+'. Nothing was loaded. '+(choices[0]===undefined&&choices.length?
      'Check the cards that HIP_VISIBLE_DEVICES chooses':'Set HIP_VISIBLE_DEVICES to the cards for moenet and start again'));
}

// The worker's variables and its own device number within the view.
export function ownCards(env,{backend,pci,index},view) {
  if(!view) return {env,index};
  const seen=address=>{
    const n=view.index.get(pciAddress(address));
    if(n===undefined) throw Error('The HIP card '+address+' was not confirmed for this worker');
    return n;
  };
  const own=backend==='hip'?seen(pci):index,move=env.MNB_HIP_EXPERT_MOVE?.split(','),pool=env.MNB_EXPERT_POOL_MOVE?.split(',');
  if(move) move[2]=seen(move[3]);
  if(pool?.[4]==='hip') pool[2]=seen(pool[3]);
  return {index:own,env:{...env,...(view.visible!==undefined&&{HIP_VISIBLE_DEVICES:view.visible}),
    MNB_DEVICE:env.MNB_DEVICE.replace(/\d+$/,own),...(move&&{MNB_HIP_EXPERT_MOVE:move.join(',')}),
    ...(pool&&{MNB_EXPERT_POOL_MOVE:pool.join(',')})}};
}

// The helpers of a worker, from its variables and its expert list: {backend,pci,index}.
export function hipHelpers(env,placements=[]) {
  const move=env.MNB_HIP_EXPERT_MOVE?.split(','),pool=env.MNB_EXPERT_POOL_MOVE?.split(',');
  return [...(move?[{backend:'hip',index:Number(move[2]),pci:move[3]}]:[]),
    ...(pool?[{backend:pool[4],index:Number(pool[2]),pci:pool[3]}]:[]),...placements];
}
