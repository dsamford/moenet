// Synthetic Nano MXFP4. No device, file transfer, service or model required.
import test from 'node:test';
import assert from 'node:assert/strict';
import {planInventory} from '../runtime/wan/elastic-pool.mjs';
import {ResidentMemory} from '../runtime/wan/resident-memory.mjs';

const GiB=2**30;
const worker={backend:'hip',arch:'gfx1201',experts:'int8',path:'matrix'};
const card=n=>({id:'Vulkan'+n,pci:'0000:0'+(n+1)+':00.0',worker,freeBytes:31*GiB,totalBytes:32*GiB,layerMs:1});
const options={tokens:4096,outputCap:256,rows:16,profile:'mxfp4',draftMode:'fixed',flexible:true,
  fullCache:true,returnHead:true,layers:{localCards:1},devices:[card(0),card(2)]};
// A spare can change the inventory order without being eligible to hold a layer.
const spare={...card(1),freeBytes:3*GiB,vramLimitBytes:GiB,layerMs:200};
for(const [name,snapshots] of [
  ['spare joins before active card',[[0,2],[0,1,2]]],
  ['spare leaves before active card',[[0,1,2],[0,2]]],
  ['spare moves behind active card',[[0,1,2],[0,2,1]]]
]) test(name,()=>{
  const memory=new ResidentMemory(),loaded=planInventory(options);
  assert.deepEqual(loaded.plan.layerCounts,[14,14]);
  const [local,remote]=loaded.active.map(d=>({...d,freeBytes:d.freeBytes-d.estimatedVramBytes}));
  for(const order of snapshots) {
    const devices=order.map(i=>[local,spare,remote][i]);
    // No reload: the resident plan and its actual allocations stay fixed.
    const review=planInventory({...options,devices},loaded,true,memory);
    assert.equal(review.moved,false);
    assert.deepEqual(review.active.map(d=>[d.id,d.freeBytes]),[['Vulkan0',31*GiB],['Vulkan2',31*GiB]]);
  }
});
