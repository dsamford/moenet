// One GGUF per routed layer. File N holds routed layer N and the dense blocks
// that follow it, up to the next routed layer. Workers and planner already give
// a dense block to the routed layer before it, so every cut between two routed
// layers is a cut between two files. Blocks 0-2 stay in the spine, 38 and 39 in
// the tail.
import {createHash} from 'node:crypto';
import {gpuModel} from './gpu-model.mjs';
import {flashMaxRemote} from './flash-model.mjs';
import {routed} from './network.mjs';
import {layerHashes} from './layer-hashes.mjs';

export const indexName='layers.json';
export const licenseName='MISTRAL-LICENSE.md';
// An active stage owns at least one routed layer. Bound an inventory
// independently of the old subset search and its bit masks. Flash has 36
// routed layers, one or more of which must run on the coordinator.
export const maxCards=routed.length; // Nano inventory per box
export const maxBoxes=Math.max(routed.length-1,flashMaxRemote); // active remote sites
export const maxOffers=128; // connected candidates, including idle sites
const tailStart=38;

// Numbered from 1, like the routed layers in every report and log line.
export const layerFile=part=>'layer-'+String(part+1).padStart(2,'0')+'.gguf';
export function layerBlocks(part) {
  if(!Number.isInteger(part)||part<0||part>=routed.length) throw Error('Unknown routed layer');
  const first=routed[part],end=routed[part+1]??tailStart;
  return Array.from({length:end-first},(_,i)=>first+i);
}
// The segment file of the older layout that holds the same tensors.
export const segmentOf=part=>Math.floor(part/7);

const entry=({file,bytes,sha256})=>({file,bytes,sha256});
const indexes=new Map();
// Identical on every machine. The text on disk is only a copy for people and
// other tools. Moenet always uses this pinned version.
export function layerIndex(profile) {
  const model=gpuModel(profile),{id}=model;
  if(indexes.has(id)) return indexes.get(id);
  const pins=model.custom?model.layers.map(l=>[l.bytes,l.sha256]):layerHashes[id];
  if(pins?.length!==routed.length) throw Error('Profile '+id+' has no layer files');
  const [spineBytes,spineSha256]=model.files[0];
  const index={kind:'moenet-layers-v1',profile:id,modelSha256:model.sha256,modelBytes:model.bytes,license:licenseName,
    spine:'spine.gguf',spineBytes,spineSha256,head:entry(model.head),...(model.tail&&{tail:entry(model.tail)}),
    layers:pins.map(([bytes,sha256],i)=>Object.freeze({layer:i+1,blocks:Object.freeze(layerBlocks(i)),file:layerFile(i),bytes,sha256}))};
  Object.freeze(index.layers);
  Object.freeze(index);
  indexes.set(id,index);
  return index;
}
// The description that lies beside the files. For a custom model it is the
// manifest that its owner approved.
export const indexFile=profile=>gpuModel(profile).custom?'moenet-model.json':indexName;
export const indexText=profile=>gpuModel(profile).manifest??JSON.stringify(layerIndex(profile),null,1)+'\n';
export const indexDigest=profile=>createHash('sha256').update(indexText(profile)).digest();
export const isLayerIndex=manifest=>manifest?.kind==='moenet-layers-v1';
// A worker's segments are positions in one of the two kinds of list.
export const partFiles=manifest=>isLayerIndex(manifest)?manifest.layers:manifest.banks;

// Any consecutive split. Memory and speed are the planner's business.
export function layerLayout(counts) {
  if(!Array.isArray(counts)||counts.length<2||Array.from(counts).some(n=>!Number.isSafeInteger(n)||n<1)||
     counts.reduce((a,b)=>a+b,0)!==routed.length)
    throw Error('Expected at least one layer per GPU, 28 routed layers in total');
  let start=0;
  return counts.map(count=>{
    const segments=Array.from({length:count},(_,i)=>start+i);
    start+=count;
    return {segments,blocks:segments.map(i=>routed[i])};
  });
}
export const evenCounts=cards=>Array.from({length:cards},(_,i)=>Math.floor(routed.length*(i+1)/cards)-Math.floor(routed.length*i/cards));

// The layers one site can use without a transfer: the coordinator needs an
// unbroken run from the first layer, a remote box one up to the last.
export function heldRange(held,remote) {
  if(!Array.isArray(held)||held.some((p,i)=>!Number.isInteger(p)||p<0||p>=routed.length||(i&&p<=held[i-1])))
    throw Error('Invalid list of layer files');
  const have=new Set(held);
  if(remote) {
    let start=routed.length;
    while(have.has(start-1)) start--;
    return start;
  }
  let end=0;
  while(have.has(end)) end++;
  return end;
}

// All unbroken runs as [first,end), for a machine between two others.
export function heldRuns(held) {
  heldRange(held,false); // The same checks.
  const runs=[];
  for(const p of held) if(runs.at(-1)?.[1]===p) runs.at(-1)[1]++;
  else runs.push([p,p+1]);
  return runs;
}

// "8-28" or "5", counted from 1.
export function parseLayers(value) {
  const m=/^(\d{1,2})(?:-(\d{1,2}))?$/.exec(value),first=m&&Number(m[1]),last=m&&Number(m[2]??m[1]);
  if(!m||first<1||last<first||last>routed.length) throw Error('Expected --layers FIRST-LAST between 1 and 28');
  return Array.from({length:last-first+1},(_,i)=>first-1+i);
}
