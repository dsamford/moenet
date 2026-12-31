import test from 'node:test';
import assert from 'node:assert/strict';
import {automaticCosts,automaticHistory} from '../runtime/wan/automatic-costs.mjs';

const scope={model:'flash',profile:'flash-mxfp4',digest:'a'.repeat(64),rows:16,verifyRows:4,
  joinRows:64,joinWaitUs:0,joinPolicy:'ready-v1/12'};
const sites=['home','left','right'].map((id,i)=>({id,devices:Array.from({length:i?2:1},(_,slot)=>({
  id:'Vulkan'+slot,worker:{backend:i?'hip':'cuda',arch:i?'gfx1201':'sm_120',path:'matrix'}
}))}));
const controls=[sites[1].devices[0],sites[2].devices[1]];
const endpoints=[sites[1].devices[1],sites[2].devices[0]];

// Home has four layers. On each worker site a neighbouring ordinary
// stage still joins pairs of frames while the border stages cannot.
function sample(border) {
  const devices=sites.flatMap(({devices},site)=>devices.map(({id,worker},slot)=>{
    const index=site?2*site+slot-1:0,layers=index?8:4,edge=border&&(index===2||index===3);
    const single=!site||edge;
    return {index,site,id,...worker,layers,coordinator:!site,tail:false,
      splits:edge&&index===3?[{layer:21,to:2,experts:128}]:[],helperOwners:edge&&index===2?[3]:[],
      ...(edge&&{border:true}),
      prefill:single?[{rows:16,batches:16,serviceMs:edge?79:6,dispatchMs:1}]:[],
      executions:single?[]:[{phase:'prefill',rows:16,computeRows:32,frames:2,executions:8,runMs:16}],
      generation:[{rows:4,batches:8,serviceMs:edge?99:8,dispatchMs:.5}]};
  }));
  return {model:scope.model,profile:scope.profile,rows:scope.rows,modelSha256:scope.digest,devices};
}
const price=h=>automaticCosts(h,scope,sites,{partial:true,head:false});
function twice(h,s) {for(let i=0;i<2;i++) h.record(scope,sites,s);}

test('forced border singletons cannot change a previous clean joined price or supply dispatch',()=>{
  const h=automaticHistory();
  twice(h,sample(false));
  const previous=price(h);
  assert.equal(previous.cards[2].prefillUs[0],1000);
  twice(h,sample(true));
  assert.deepEqual(price(h),previous);
  endpoints.forEach((d,i)=>{
    const id=sites[i+1].id;
    assert.equal(h.lookup(scope,id,d).prompt.gpuRows,32);
    for(const phase of ['gen','prompt']) assert.equal(h.extras(scope,id,d,phase),undefined);
  });
});

test('a first border run teaches only the ordinary cards, including with unusable border widths',()=>{
  const h=automaticHistory(),s=sample(true);
  // A width outside this policy must never poison the other workers or
  // turn these participants into unobserved standbys with joined prices.
  s.devices[2].executions=[{phase:'prefill',rows:16,computeRows:128,frames:8,executions:8,runMs:1}];
  twice(h,s);
  controls.forEach((d,i)=>{
    const id=sites[i+1].id,clean=h.lookup(scope,id,d);
    assert.equal(clean.prompt.layerUs,1000);
    assert.equal(clean.gen.layerUs,938);
    assert.deepEqual(h.lookup(scope,id,endpoints[i]),{gen:undefined,prompt:undefined});
  });
  assert.equal(price(h),undefined);
  twice(h,sample(false));
  assert.equal(price(h).cards[3].prefillUs[0],1000);
});

test('identity checks on border cards still bind the entire request',()=>{
  const h=automaticHistory(),s=sample(true);
  s.devices[3].arch='gfx906';
  twice(h,s);
  assert.deepEqual(h.lookup(scope,'left',controls[0]),{gen:undefined,prompt:undefined});
});
