import test from 'node:test';
import assert from 'node:assert/strict';
import {applyResidentSplit,residentPrices,residentStages,validateExpertPlan} from '../runtime/wan/resident-experts.mjs';
import {nanoSplitCuts,nanoSplits} from '../runtime/wan/nano-split-layout.mjs';

const modelSha256='b'.repeat(64),site='lab';
const devices=[0,1].map(i=>({site,id:'Vulkan'+i,nanoSplit:true,
  worker:{backend:'hip',arch:'gfx1201',path:'matrix',experts:'int8'},
  budgetBytes:8*2**30,estimatedVramBytes:2**30}));
const [a,b]=devices.map(d=>d.id);

test('Nano rescue cuts compare prefill prices on the selected suffix, even at equal generation cost',()=>{
  const plan={model:'nano',modelSha256,cards:devices.map(({site,id})=>({site,id,
    us:Array(28).fill(1000),prefillUs:Array(28).fill(1000)})),
    splits:[13,14].map(layer=>({site,from:a,to:b,layer,deltaUs:Array(15).fill(0)}))};
  const search=()=>nanoSplitCuts({cards:devices,stages:residentStages(validateExpertPlan(plan,'nano'),devices,'nano'),
    cut:(i,start)=>i===0?start===0:start===13||start===14,
    vram:i=>i===0?devices[i].budgetBytes+1:devices[i].estimatedVramBytes});
  assert.deepEqual(search(),[14,14]);
  plan.splits[1].prefillDeltaUs=Array(15).fill(1000);
  assert.deepEqual(search(),[13,15]);
});

for(const [model,n] of [['nano',28],['flash',36]]) {
  const counts=[1,n-1];
  // The layer handoff is A -> B. The final layer sends a suffix B -> A.
  const table=()=>({model,modelSha256,
    cards:devices.map(({site,id},i)=>({site,id,us:Array(n).fill(1000),prefillUs:Array(n).fill(2000),
      fixedUs:i?110:100,prefillFixedUs:i?220:200})),
    links:[{site,from:a,to:b,us:33,prefillUs:44}],
    splits:[{site,from:b,to:a,layer:n,deltaUs:[-120,...Array(14).fill(5)],prefillDeltaUs:Array(15).fill(50)}]});
  const stagesOf=plan=>residentStages(validateExpertPlan(plan,model),devices,model);
  test(model+' applies directed suffix prices once at each phase width',()=>{
    const stages=stagesOf(table());
    assert.ok(stages.measuredService&&stages.wholePhases&&stages.pricedSplits);
    assert.equal(stages.split(0,1,n,32,'prefill'),undefined);
    assert.equal(stages.split(1,0,n,32),-.12);
    assert.equal(stages.split(1,0,n,32,'prefill'),.05);
    const costs=residentPrices(stages,counts);
    applyResidentSplit(costs,stages,1,0,n,32);
    assert.deepEqual(costs,{
      expertCostMs:[1.1,((n-1)*1000+110+33-120)/1000],
      expertPrefillMs:[2.2,((n-1)*2000+220+44+50)/1000],
      expertServiceMs:[2.2,((n-1)*2000+220+50)/1000]
    });
    if(model==='nano') {
      const {devices:assigned,expertMoves,...actual}=nanoSplits({devices,layerCounts:counts,stages});
      assert.equal(assigned.length,2);
      assert.deepEqual(expertMoves.map(m=>[m.from,m.to,m.layer,m.experts]),[[b,a,n,32]]);
      assert.deepEqual(actual,costs);
    }
  });

  test(model+' allows shared deltas and copy prices while keeping scalar plans unphased',()=>{
    const plan=table();
    delete plan.splits[0].prefillDeltaUs;
    delete plan.links[0].prefillUs;
    for(const c of plan.cards) {delete c.fixedUs;delete c.prefillFixedUs;}
    const stages=stagesOf(plan);
    assert.equal(stages.split(1,0,n,32,'prefill'),-.12);
    const costs=applyResidentSplit(residentPrices(stages,counts),stages,1,0,n,32);
    assert.deepEqual(costs.expertPrefillMs,[2,((n-1)*2000+33-120)/1000]);
    assert.deepEqual(costs.expertServiceMs,[2,((n-1)*2000-120)/1000]);
    for(const c of plan.cards) delete c.prefillUs;
    const legacy=stagesOf(plan);
    assert.deepEqual(applyResidentSplit(residentPrices(legacy,counts),legacy,1,0,n,32),
      {expertCostMs:costs.expertCostMs});
  });

  test(model+' rejects incomplete split phases and deltas invalid at either base price',()=>{
    for(const change of [
      p=>delete p.cards[0].prefillUs,p=>delete p.cards[1].fixedUs,
      p=>p.splits[0].prefillDeltaUs.pop(),p=>p.splits[0].prefillDeltaUs[0]=-2000,
      p=>{delete p.splits[0].prefillDeltaUs;p.cards[1].prefillUs[n-1]=120;},
      p=>{for(const c of p.cards) {delete c.fixedUs;delete c.prefillFixedUs;delete c.prefillUs;}
        delete p.links[0].prefillUs;},
      p=>p.splitCosts=2
    ]) {
      const plan=table();
      change(plan);
      assert.throws(()=>stagesOf(plan),/Invalid resident/);
    }
    const marked={...table(),splitCosts:1};
    if(model==='flash') assert.ok(stagesOf(marked));
    else assert.throws(()=>stagesOf(marked),/Invalid resident/);
    for(const c of marked.cards) {delete c.fixedUs;delete c.prefillFixedUs;}
    assert.throws(()=>stagesOf(marked),/Invalid resident/);
  });
}
