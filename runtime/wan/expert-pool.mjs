// Native pool v1. A logical assignment never carries a backend index, local
// path or PCI address. Only this site's checked inventory may supply them.
import {pciAddress} from './gpu-memory.mjs';

const paths={
  hip:['matrix','dot','dot-wave','baseline'],
  cuda:['matrix','dot','baseline'],
  sycl:['matrix','baseline']
};

export function poolWorker(w) {
  return w?.expertPoolV1===true&&w.experts==='int8'&&typeof w.arch==='string'&&!!w.arch.trim()&&
    Object.hasOwn(paths,w.backend)&&paths[w.backend].includes(w.path);
}

// A PCI address identifies the physical card across all runtimes. Native
// ordinals, by contrast, start at zero independently inside each backend.
export function poolPair(a,b) {
  return poolWorker(a)&&poolWorker(b)&&a!==b&&
    (a.pci===undefined||b.pci===undefined||pciAddress(a.pci)!==pciAddress(b.pci))&&
    (a.backend!==b.backend||a.index===undefined||b.index===undefined||a.index!==b.index);
}

function localDevice(d) {
  return Number.isInteger(d.index)&&d.index>=0&&d.index<65535&&
    typeof d.pci==='string'&&/^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$/.test(d.pci)&&pciAddress(d.pci)===d.pci;
}

export function checkPoolDevices(from,to) {
  if(!poolPair(from,to)||!localDevice(from)||!localDevice(to))
    throw Error('Invalid local native expert pool binding');
}
export function poolMove(block,firstExpert,to,from) {
  checkPoolDevices(from,to);
  if(!Number.isInteger(block)||block<0||block>51||!Number.isInteger(firstExpert)||
    firstExpert<32||firstExpert>480||firstExpert%32)
    throw Error('Invalid local native expert pool binding');
  return [block,firstExpert,to.index,to.pci,to.backend,to.path,from.pci].join(',');
}

// The CUDA/HIP mixer overlap switch is unrelated to a SYCL helper's
// independent queue. Keep profiling on all workers. Unrelated launches
// retain the ordinary unsupported-backend diagnostic.
export function poolSource(worker,active,source=process.env) {
  return active&&source.MOENET_EXPERT_OVERLAP==='1'&&['sycl','metal'].includes(worker.backend)?
    {...source,MOENET_EXPERT_OVERLAP:'0'}:source;
}
