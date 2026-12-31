import test from 'node:test';
import assert from 'node:assert/strict';
import {borderWireBytes,meanBorderBytes} from '../runtime/wan/border-cost.mjs';
const direct={model:'flash',rows:4,path:'direct'};
const relay={...direct,path:'relay'};
test('border wire estimate includes padding, aligned positions and one tag per relay part',()=>{
  assert.equal(borderWireBytes(direct,10),61748);
  assert.equal(borderWireBytes({...direct,rows:16},160),984368);
  assert.equal(borderWireBytes({...direct,model:'nano'},1),48+240+4+3072);
  assert.equal(borderWireBytes(relay,10),98640);
  assert.equal(borderWireBytes({...relay,parts:'split'},0),98704);
  assert.equal(borderWireBytes({...relay,padding:'full'},0),246144);
  assert.equal(borderWireBytes(relay,40),246144);
  for(let n=0;n<=16;n++) assert.equal(borderWireBytes(relay,n),98640);
  assert.throws(()=>borderWireBytes({...relay,padding:'none'},17));
  assert.throws(()=>borderWireBytes(relay,41));
});
test('apply padding before averaging, including empty batches',()=>{
  const counts=Array(41).fill(0);
  assert.throws(()=>meanBorderBytes(relay,counts));
  counts[15]=counts[17]=1;
  assert.equal(meanBorderBytes(relay,counts),(98640+borderWireBytes(relay,32))/2);
  assert.ok(meanBorderBytes(relay,counts)>borderWireBytes(relay,16));
  counts[0]=-1;
  assert.throws(()=>meanBorderBytes(relay,counts));
});
