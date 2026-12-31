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

// Capability and numerical policy are independent. A PCI binding, matching
// vendor, or low measured price cannot certify identical native arithmetic.
export function mixedKernel(a,b) {
  return a?.backend!==b?.backend||a?.arch!==b?.arch||a?.path!==b?.path;
}

export function poolAllowed(a,b,inexact) {
  return !mixedKernel(a,b)||inexact===true;
}

// Mark only a selected heterogeneous edge. A grant for one move must not
// make unrelated pairs eligible when the local roster is resolved again.
export function kernelPolicy(a,b,inexact) {
  if(!poolAllowed(a,b,inexact)) throw Error('Mixed expert kernels require inexact:true');
  return mixedKernel(a,b)?{inexact:true}:{};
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

export function checkPoolDevices(from,to,inexact) {
  if(!poolPair(from,to)||!localDevice(from)||!localDevice(to))
    throw Error('Invalid local native expert pool binding');
  if(inexact!==(mixedKernel(from,to)?true:undefined))
    throw Error('Native expert pool binding does not match its inexact permission');
  if(inexact) console.error('Mixed expert kernels enabled (inexact:true). Rounding may change output hashes and tokens.');
}
export function poolMove(block,firstExpert,to,from,inexact) {
  checkPoolDevices(from,to,inexact);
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
