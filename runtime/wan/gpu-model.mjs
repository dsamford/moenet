import {routed} from './network.mjs';

// The two pinned target GGUFs share a tokenizer and a separate MXFP4 MTP head.
// Each split is [spine, segment 0, segment 1, segment 2, segment 3].
const iq2={
  id:'iq2',bytes:26760020512,
  sha256:'72a642e0b534291b6af359d08813d31d674d33cd0c5312ee035c0dc081b55839',
  files:[
    [1395221152,'e0526bc760f9beb426a9e9c088b4553ed5cc7bc0a770269b9d54031078115493'],
    [6458591168,'75b2c0a2ba5627f755cbe082a9ac171f3bdac9d594663ee13f06c82449c7b36f'],
    [6871085728,'a87cd66fd9db95902d5c3ee5b92ca629f70c0cd120e2a95237dfee4bc5a97e7a'],
    [6458591360,'9ae53712f36ee0a28c66c958d6637a459b959849ffeeaccf99824ca45bc2c112'],
    [5653284992,'65ac883bbe12d2f3902f434f872831ea8fe2561c9edd1ade8d37b79e75ad01ad']
  ]
};
const mxfp4={
  id:'mxfp4',bytes:53382640032,
  sha256:'ddd9c24d20d8d7b0d7c0a0f20a57f547eb09296ad45817645e0c3a2baa1d6347',
  files:[
    [2380282368,'93a5c54f4546a8dd092882c05869154ff1e02d10a07733ca4f21ffbdb36c29d7'],
    [12786216512,'099c5ebe37a9da4fc2182fcb7e7ed3ad4098c74391c0a63ca4b4d48f25717aee'],
    [12720437568,'df2ac36d0f3490da55060b4eec66fba41c4b9eeb1c987ae6741f18c633b9d85b'],
    [12786216704,'698a3c4ce6cfc359217ffc240c5dd14f84e473e6ef2c488d34476d085fd93297'],
    [12786216704,'0e9ed7aab5f27b9abf946eb3f45c0a5e6926cc411fc80bc1b6c79e33d433c6b1']
  ]
};

// Deterministic subset of the pinned MXFP4 spine, described in split.mjs.
export const gpuTail=Object.freeze({file:'nano-tail-mxfp4.gguf',bytes:311211040,
  sha256:'21b9701a6f192adab905e1afa35bfaee3425bd27e379cb85737dcd9b5519a914'});

const targets=[iq2,mxfp4];
for(const model of targets) {
  model.files.forEach(Object.freeze);
  Object.freeze(model.files);
  Object.freeze(model);
}

export function targetByHash(hash) {
  const target=targets.find(model=>model.sha256===hash);
  if(!target) throw Error('Unknown Nano model identity');
  return target;
}

export function gpuModel(profile='iq2') {
  if(profile==='iq2') return iq2;
  if(profile==='mxfp4') return mxfp4;
  throw Error('Expected model profile iq2 or mxfp4');
}

export function gpuGroups(linuxCount,profile) {
  const model=gpuModel(profile);
  if(linuxCount===1) return [[0,1],[2,3]];
  if(linuxCount!==2) throw Error('Expected one or two Linux GPUs');
  // Leave room on the Windows card for the decoder, MTP head and desktop.
  return model===mxfp4?[[0],[1],[2,3]]:[[0,1],[2],[3]];
}

// The regular dual MXFP4 cache on Linux starts at shard 1. When shard 0 is
// also verified, the coordinator can keep as few as one routed layer.
export function windowsRange(linuxCount,profile,flexible,fullCache=false) {
  const first=gpuGroups(linuxCount,profile)[0].length*7;
  if(flexible&&first===7) return [fullCache?1:7,14];
  return [first,first];
}

// The GPU worker launcher accepts at most three GGUF paths. Count touched
// files, including partial intersections at both ends of a worker's span.
export function fitsGpuFileLimit(counts) {
  let start=0;
  for(const count of counts) {
    const end=start+count;
    if(Math.ceil(end/7)-Math.floor(start/7)>3) return false;
    start=end;
  }
  return true;
}

// Two adjacent GPUs can reference the same file, each loading a disjoint span.
export function gpuLayout(linuxCount,profile,counts) {
  const groups=gpuGroups(linuxCount,profile);
  if(counts===undefined) counts=groups.map(parts=>parts.length*7);
  if(!Array.isArray(counts)||counts.length!==groups.length||
     Array.from(counts).some(n=>!Number.isSafeInteger(n)||n<1||n>routed.length)||
     counts.reduce((a,b)=>a+b,0)!==routed.length)
    throw Error('Expected positive layerCounts per GPU covering all 28 routed layers');
  // Explicit assignments describe a physical cut. Automatic negotiation
  // separately restricts the search to the files verified by both sites.
  const [min,max]=windowsRange(linuxCount,profile,true,true);
  if(counts[0]<min||counts[0]>max)
    throw Error('layerCounts exceed the cached Windows and Linux shard assignments');
  if(!fitsGpuFileLimit(counts)) throw Error('layerCounts require more than three GGUF files on one GPU');
  let start=0;
  return counts.map(count=>{
    const end=start+count,blocks=routed.slice(start,end),segments=[];
    for(let part=Math.floor(start/7);part*7<end;part++) segments.push(part);
    start=end;
    return {segments,blocks};
  });
}
