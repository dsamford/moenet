import {routed} from './network.mjs';

// All pinned target GGUFs share a tokenizer. Each split is
// [spine, segment 0, segment 1, segment 2, segment 3]. The head is the separate
// MTP GGUF. A tail is the output stage that the last GPU can run.
const publicHead={file:'mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf',bytes:3530462432,
  sha256:'36ce093d088dd22895b633231b15a126de621ebe18b4b9d68d5d222734b51b19'};
const iq2={
  id:'iq2',head:publicHead,bytes:26760020512,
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
  id:'mxfp4',head:publicHead,bytes:53382640032,
  sha256:'ddd9c24d20d8d7b0d7c0a0f20a57f547eb09296ad45817645e0c3a2baa1d6347',
  files:[
    [2380282368,'93a5c54f4546a8dd092882c05869154ff1e02d10a07733ca4f21ffbdb36c29d7'],
    [12786216512,'099c5ebe37a9da4fc2182fcb7e7ed3ad4098c74391c0a63ca4b4d48f25717aee'],
    [12720437568,'df2ac36d0f3490da55060b4eec66fba41c4b9eeb1c987ae6741f18c633b9d85b'],
    [12786216704,'698a3c4ce6cfc359217ffc240c5dd14f84e473e6ef2c488d34476d085fd93297'],
    [12786216704,'0e9ed7aab5f27b9abf946eb3f45c0a5e6926cc411fc80bc1b6c79e33d433c6b1']
  ],
  // Deterministic subset of the pinned spine, described in split.mjs.
  tail:{file:'nano-tail-mxfp4.gguf',bytes:311211040,
    sha256:'21b9701a6f192adab905e1afa35bfaee3425bd27e379cb85737dcd9b5519a914'}
};
// The same MXFP4 experts. The Q8_0 tensors outside them were solved against
// calibration text instead of rounded, and token_embd stays BF16.
const mxfp4Q8={
  id:'mxfp4-q8',bytes:54137614752,
  sha256:'6abdca52ee5db052907890cdff35285d7d67b234e27f82c216920b3c2710403b',
  files:[
    [3135257088,'1f5b1087a38a7139bd85948dc1ac61262482dc343913855effdb3635eb94f7bc'],
    [12786216512,'485210d53cf21062fd256421896885d0f191f7172bea26a400b37b3336dac5fe'],
    [12720437568,'ddb1db59ee93024c1ce9d3a0503266edccbf4829c52b518abdbda61ab1bcba95'],
    [12786216704,'c6a8c7cfc25bb8609b9bb3b08ac3accfbf5a4c7c52873d85dce31ef932d1732b'],
    [12786216704,'e2d96c124a79c49ecfdf0b9264854d72667b9bfcb39ac0ded345d28ca7a47e05']
  ],
  head:{file:'mtp.gguf',bytes:4285437152,
    sha256:'839d3fdb0ddebfb1094908ea9d03aaaddeb1e7343b9027da227b0b0b423211e2'},
  tail:{file:'nano-tail-mxfp4-q8.gguf',bytes:311211040,
    sha256:'00fe06c58eaaeca3e920ec14a8cf3eece4e0441a975e1a66e8b7b196e186bafb'}
};

const targets=[iq2,mxfp4,mxfp4Q8];
for(const model of targets) {
  model.files.forEach(Object.freeze);
  Object.freeze(model.head);
  if(model.tail) Object.freeze(model.tail);
  Object.freeze(model.files);
  Object.freeze(model);
}

// Fine-tunes that the operator of this machine approved, see custom-model.mjs.
// Their id is the whole SHA-256 of their manifest.
const custom=new Map();
export const customModels=()=>[...custom.values()];
export function addCustomModel(model) {
  if(!/^[a-f0-9]{64}$/.test(model.id)||model.sha256!==model.id||targets.some(m=>m.sha256===model.id)||custom.has(model.id)) throw Error('Invalid custom model');
  custom.set(model.id,model);
  return model;
}
export const forgetCustomModels=()=>custom.clear();

export function targetByHash(hash) {
  const target=targets.find(model=>model.sha256===hash)??custom.get(hash);
  if(!target) throw Error('Unknown Nano model identity');
  return target;
}

export function gpuModel(profile='iq2') {
  const model=targets.find(m=>m.id===profile)??custom.get(profile);
  if(!model) throw Error('Expected model profile '+targets.map(m=>m.id).join(', '));
  return model;
}

// Reports and references name the head that belongs to their target.
export const headByModel=hash=>(targets.find(m=>m.sha256===hash)??custom.get(hash)??iq2).head;

export const gpuProfiles=Object.freeze(targets.map(m=>m.id));
// Both MXFP4 files have the same layers and sizes, so they share the placement
// rules, the full cache and head returns.
export const nativeExperts=profile=>gpuModel(profile).tail!==undefined;

export function gpuGroups(linuxCount,profile) {
  const model=gpuModel(profile);
  if(linuxCount===1) return [[0,1],[2,3]];
  if(linuxCount!==2) throw Error('Expected one or two Linux GPUs');
  // Leave room on the Windows card for the decoder, MTP head and desktop.
  return nativeExperts(model.id)?[[0],[1],[2,3]]:[[0,1],[2],[3]];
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
