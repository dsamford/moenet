import test from 'node:test';
import assert from 'node:assert/strict';
import {borderExtraBytes,expertBytes,margin,pairBytes,planPrivateFlash} from '../runtime/wan/flash-private-plan.mjs';
import {phaseSamples} from '../runtime/wan/phase-samples.mjs';
import {phaseRates} from '../runtime/wan/phase-costs.mjs';
import {automaticHistory} from '../runtime/wan/automatic-costs.mjs';

const gpu='Vulkan0',modelSha256='b'.repeat(64);
const worker={backend:'hip',arch:'gfx1201',path:'matrix',experts:'int8',expertPoolV1:true};
function layout(layer=4) {
  const sites=['home','left','right'].map(id=>({id,devices:[{id:gpu,worker:{...worker},freeBytes:256*2**30}]}));
  const privateExperts={version:2,modelSha256,layers:[['home/'+gpu,1],['left/'+gpu,layer-2],['right/'+gpu,37-layer]],
    moves:[{site:'right',from:gpu,toSite:'left',to:gpu,layer,experts:64,set:'c'.repeat(64)}]};
  const plan=()=>planPrivateFlash({sites,privateExperts});
  return {plan,privateExperts,left:sites[1].devices[0],right:sites[2].devices[0]};
}

test('a Flash border sender needs room for its own missing files and one more unless cached',()=>{
  const {plan,left}=layout();
  left.fetchBudget={groups:0,cached:[2,3]};
  assert.throws(plan,/left\/Vulkan0 has no room/);
  left.fetchBudget.groups=1;
  assert.ok(plan().fits);
  left.fetchBudget={groups:1,cached:[2]};
  assert.throws(plan,/left\/Vulkan0 has no room/);
  left.fetchBudget={groups:0,cached:[2,3,4]};
  assert.ok(plan().fits);
  const last=layout(36);
  last.left.fetchBudget={groups:0,cached:Array.from({length:34},(_,i)=>i+2)};
  assert.throws(last.plan,/left\/Vulkan0 has no room/);
  last.left.fetchBudget.groups=1;
  assert.equal(last.plan().devices[1].lastLayer,35);
});

test('border router and copied frame require a separate sender budget before loading',()=>{
  const {plan,left,right,privateExperts}=layout();
  const [,sender,owner]=plan().devices;
  privateExperts.version=1;
  const moves=privateExperts.moves;
  privateExperts.moves=[];
  const [,plainLeft,plainRight]=plan().devices;
  Object.assign(privateExperts,{version:2,moves});
  const payload=64*expertBytes;
  assert.ok(borderExtraBytes>=4*(5632*(512+1536)+16*5632*3));
  assert.equal(sender.estimatedVramBytes,plainLeft.estimatedVramBytes+payload+pairBytes+borderExtraBytes);
  assert.equal(owner.estimatedVramBytes,plainRight.estimatedVramBytes-payload+pairBytes);
  assert.equal(sender.stateBytes,plainLeft.stateBytes);
  assert.equal(owner.stateBytes,plainRight.stateBytes);
  left.vramLimitBytes=sender.estimatedVramBytes+margin;
  right.freeBytes=owner.estimatedVramBytes+margin;
  assert.ok(plan().fits);
  left.vramLimitBytes--;
  assert.throws(plan,/left\/Vulkan0 lacks 1 bytes/);
  left.vramLimitBytes++;
  right.freeBytes--;
  assert.throws(plan,/right\/Vulkan0 lacks 1 bytes/);
});

test('an explicit refusal of border support overrides an otherwise eligible pool',()=>{
  for(const side of ['left','right']) {
    const route=layout();
    route[side].worker.borderV1=false;
    assert.throws(route.plan,/cannot share a border/);
  }
});

// Four sites. The middle worker handles both directions, and the first
// worker has an independent GPU that should retain its useful observations.
function report() {
  const seq=Array.from({length:16},(_,i)=>i+1),eight=Array(8).fill(1);
  const layerCounts=[7,7,7,7,8];
  const sites=[[0],[1,2],[3],[4]].map((indices,site)=>{
    const options={profile:'flash-mxfp4',rows:8,promptTokens:64,returnMode:'head',layerCounts};
    const columns={seq,pos:seq.map((_,i)=>i<8?i*8:64+i-8),rows:seq.map((_,i)=>i<8?8:4)};
    const gpus=indices.map((index,slot)=>{
      columns['service'+slot+'Ms']=seq.map(()=>index+4);
      columns['gpu'+slot+'Ms']=seq.map(()=>index+3.75);
      return {index,device:'Vulkan'+slot,...worker,firstLayer:1+index*7,lastLayer:index*7+layerCounts[index],
        layers:layerCounts[index],...(index>2&&{splits:[{layer:1+index*7,to:index-1,experts:128}]})};
    });
    return {site,role:site?'worker':'coordinator',status:'ok',options,gpus,software:{modelSha256},batches:{columns}};
  });
  sites[0].result={promptTokens:64,outputTokens:9};
  sites[0].rounds={columns:{draft:eight.map(()=>3),committed:eight}};
  return {sites,status:'ok',complete:true};
}

test('border participants retain diagnostics without teaching local cost or losing clean cards',()=>{
  const r=report(),s=phaseSamples(r);
  assert.deepEqual(s.devices.map(d=>!!d.border),[false,false,true,true,true]);
  assert.deepEqual(s.devices.map(d=>d.helperOwners),[[],[],[3],[4],[]]);
  assert.equal(s.devices[3].generation[0].serviceMs,7);
  assert.deepEqual(phaseRates(s).map(r=>r.index),[0,0,1,1]);
  const h=automaticHistory(),scope={model:'flash',digest:modelSha256,profile:s.profile,rows:8,verifyRows:4};
  const sites=r.sites.map(p=>({id:'s'+p.site,devices:p.gpus.map(g=>({id:g.device,worker}))}));
  for(let i=0;i<2;i++) h.record(scope,sites,phaseSamples(report()));
  const clean=h.lookup(scope,'s1',sites[1].devices[0]);
  assert.ok(clean.gen&&clean.prompt);
  for(const [site,slot] of [[1,1],[2,0],[3,0]]) {
    const {id,devices}=sites[site],card=devices[slot];
    assert.deepEqual(h.lookup(scope,id,card),{gen:undefined,prompt:undefined});
    for(const phase of ['gen','prompt']) assert.equal(h.extras(scope,id,card,phase),undefined);
  }
});

test('only a valid Flash split at a worker boundary can cross sites in calibration',()=>{
  for(const edit of [
    d=>d.splits[0].layer++,d=>d.splits[0].to=1,d=>d.splits[0].to=4,
    d=>d.splits[0].experts=481,d=>d.splits.push({...d.splits[0]}),
    d=>{delete d.splits;d.moved={layer:d.firstLayer,to:2,firstExpert:384};},
    (_,sites)=>sites[1].gpus[0].splits=[{to:0,layer:8,experts:128}],
    (_,sites)=>{for(const p of sites) {p.options.profile='mxfp4';p.options.layerCounts=[7,7,7,6,1];}
      Object.assign(sites[2].gpus[0],{layers:6,lastLayer:27});
      Object.assign(sites[3].gpus[0],{layers:1,firstLayer:28,lastLayer:28,splits:[]});}
  ]) {
    const r=report();
    edit(r.sites[2].gpus[0],r.sites);
    assert.equal(phaseSamples(r),undefined,String(edit));
  }
});
