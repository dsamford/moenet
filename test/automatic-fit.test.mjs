import test from 'node:test';
import assert from 'node:assert/strict';
import {phaseHistory} from '../runtime/wan/phase-costs.mjs';
import {automaticCosts} from '../runtime/wan/automatic-costs.mjs';
import {residentStages,residentPrices,validateExpertPlan} from '../runtime/wan/resident-experts.mjs';
import {gpuModel} from '../runtime/wan/gpu-model.mjs';
import {assembleFlash,validateFlashAssignment} from '../tools/flash-auto.mjs';
import {flashRoute} from '../runtime/wan/flash-runtime.mjs';
import {chooseGpuLayout,nanoCalibration} from '../tools/gpu-plan.mjs';

function rig(model,workers=2) {
  const nano=model==='nano',n=nano?28:36;
  const scope={model,profile:nano?'mxfp4':'flash-mxfp4',digest:nano?gpuModel('mxfp4').sha256:'e'.repeat(64),
    rows:nano?16:8,verifyRows:nano?5:4};
  const sites=['coordinator','lab'].map((id,i)=>({id,manifestSha256:scope.digest,
    devices:Array.from({length:i?workers:1},(_,j)=>({id:'Vulkan'+j,pci:'0000:0'+(j+1)+':00.0',freeBytes:96*2**30,
      worker:i?{backend:'hip',arch:'gfx1201',expertIpc:true}:{backend:'cuda',arch:'sm_120'}}))}));
  const history=phaseHistory(),cards=sites.flatMap(s=>s.devices.map(d=>({...d,site:s.id})));
  const run=(counts,head=true)=>{
    assert.equal(counts.reduce((x,y)=>x+y),n);
    return {model,profile:scope.profile,modelSha256:scope.digest,rows:scope.rows,returnMode:head?'head':'full',
      devices:cards.map((c,index)=>{
        const layers=counts[index],tail=head&&index===workers,coordinator=!index;
        return {...c.worker,id:c.id,site:Number(!coordinator),index,tail,coordinator,layers,splits:[],helperOwners:[],
          generation:[{rows:scope.verifyRows,batches:25,serviceMs:layers*(coordinator?.5:1)+.6+(tail?2:0)}],
          prefill:[{rows:scope.rows,batches:50,serviceMs:layers*(coordinator?1:2)+1.2+(tail?4:0)}]};
      })};
  };
  const record=(request,k=2)=>{for(let i=0;i<k;i++) history.record(scope,sites,structuredClone(request));};
  const prices=options=>history.prices(scope,sites,options);
  const stages=plan=>residentStages(plan,cards,model);
  return {n,scope,sites,cards,run,record,prices,stages,history};
}

for(const model of ['nano','flash']) {
  test(model+' two matching remote GPUs calibrate after two stable requests and reprice the tail once',()=>{
    const {n,run,record,prices,stages}=rig(model);
    const first=run([n-20,10,10]);
    record(first,1);
    assert.equal(prices(),undefined);
    record(first,1);
    const plan=prices();
    assert.ok(plan);
    const stage=stages(plan);
    assert.equal(stage.cost(1,n-20,10),10.6);
    assert.equal(stage.cost(2,n-10,10),12.6);
    assert.equal(stage.prefillCost(2,n-10,10),25.2);
    assert.equal(stage.cost(2,n-11,10),10.6);
  });

  test(model+' two distinct stable cuts separate fixed, marginal and final work for planning',()=>{
    const {n,scope,run,record,prices,stages,sites,cards}=rig(model);
    record(run([n-20,10,10]));
    record(run([n-12,6,6]));
    const plan=prices(),p=stages(plan);
    for(const [i,c] of plan.cards.entries()) {
      assert.equal(c.fixedUs,600);
      assert.equal(c.prefillFixedUs,1200);
      assert.equal(c.us[0],i?1000:500);
      assert.equal(c.prefillUs[0],i?2000:1000);
      assert.equal(p.cost(i,5,0),0);
      assert.equal(p.serviceCost(i,5,0),0);
    }
    const next=[n-14,7,7],actual=residentPrices(p,next);
    assert.deepEqual(actual.expertCostMs,[next[0]*.5+.6,7.6,9.6]);
    assert.deepEqual(actual.expertPrefillMs,[next[0]+1.2,15.2,19.2]);
    assert.equal(p.cost(1,n-7,7),9.6);
    assert.equal(p.cost(2,1,7),7.6);
    if(model==='nano') {
      const layout=chooseGpuLayout({profile:scope.profile,tokens:16384,outputCap:4096,returnHead:true,rows:16,
        layers:{localCards:1},devices:cards,expertPlan:prices({single:'lab'})});
      assert.deepEqual(layout.expertCostMs,residentPrices(p,layout.layerCounts).expertCostMs);
    } else {
      const route=assembleFlash({context:32768,epoch:1,manifestSha256:scope.digest,rows:8,relay:true,expertPlan:plan,
        include:['lab']},sites);
      const {plan:layout,session}=flashRoute(route.snapshot,route.options);
      const worker=validateFlashAssignment({coordinator:false,site:'lab',manifestSha256:scope.digest},sites[1],route);
      assert.equal(worker.session.fingerprint,session.fingerprint);
      assert.equal(layout.expertCostMs.at(-1),layout.layerCounts.at(-1)+2.6);
    }
  });

  test(model+' configured layer prices wait for a separable terminal charge on a two-GPU route',()=>{
    const {n,scope,sites,cards,run,record,history,stages}=rig(model,1);
    const configured={model,modelSha256:scope.digest,splits:[],links:[],
      cards:cards.map(({site,id})=>({site,id,us:Array(n).fill(1000),prefillUs:Array(n).fill(2000)}))};
    const price=()=>automaticCosts(history,scope,sites,{partial:true,expertPlan:configured});
    record(run([n-10,10]));
    assert.equal(price(),configured,'a bundled head cost cannot establish zero final work');
    record(run([n-5,5]));
    const measured=stages(price());
    assert.equal(measured.measuredService,true);
    assert.equal(measured.cost(1,n-6,6),8.6);
    assert.equal(measured.prefillCost(1,n-6,6),17.2);
  });

  test(model+' coordinator and one worker keep terminal overhead bundled until a control is available',()=>{
    const {n,run,record,prices,stages}=rig(model,1);
    record(run([n-10,10]));
    assert.equal(stages(prices()).cost(1,n-10,10),12.6);
    assert.equal(prices({head:false}),undefined);
    record(run([n-5,5]));
    assert.equal(stages(prices()).cost(1,n-6,6),8.6);
    // Until a plain observation, a fitted head intercept includes both fixed costs.
    assert.equal(prices({head:false}),undefined);
    record(run([n-5,5],false));
    assert.equal(stages(prices({head:false})).cost(1,n-6,6),6.6);
    assert.equal(stages(prices()).cost(1,n-6,6),8.6);
  });

  test(model+' one control must be local and comparable, and an isolated new cut cannot change the fit',()=>{
    const {n,run,record,prices,sites}=rig(model);
    sites[1].devices[0].worker.experts='nvfp4';
    record(run([n-20,10,10]));
    assert.equal(prices(),undefined);
    delete sites[1].devices[0].worker.experts;
    sites[1].devices[0].worker.arch='other';
    record(run([n-20,10,10]));
    assert.equal(prices(),undefined);
    sites[1].devices[0].worker.arch='gfx1201';
    record(run([n-20,10,10]));
    const before=prices();
    assert.ok(before);
    record(run([n-10,5,5]),1);
    assert.deepEqual(prices(),before);
    const poisoned=run([n-10,5,5]);
    for(const d of poisoned.devices) {
      d.generation[0].serviceMs*=10;
      d.prefill[0].serviceMs*=10;
    }
    record(poisoned,1);
    assert.deepEqual(prices(),before);
  });

  test(model+' measured dispatch is fixed and a fast terminal has zero additional charge',()=>{
    const {n,run,record,prices,stages}=rig(model);
    const first=run([n-20,10,10]);
    for(const d of first.devices) {
      d.generation[0].dispatchMs=.6;
      d.prefill[0].dispatchMs=1.2;
    }
    first.devices[2].prefill[0].serviceMs=20.2;
    record(first);
    const plan=prices(),costs=stages(plan);
    assert.equal(costs.cost(2,n-7,7),9.6);
    assert.equal(costs.prefillCost(2,n-10,10),20.2);
    assert.equal(costs.prefillCost(2,n-11,10),20.2);
    assert.equal(plan.cards[2].prefillFixedUs,1200);
    const old=prices({fixed:false});
    assert.equal(old.cards[1].fixedUs,undefined);
    assert.equal(stages(old).cost(2,n-10,10),12.6);
  });

  test(model+' full return after a solitary head cut identifies its extra work without a loader restart',()=>{
    const {n,run,record,prices,stages}=rig(model,1);
    record(run([n-10,10]));
    record(run([n-10,10],false));
    assert.equal(stages(prices()).cost(1,n-10,10),12.6);
    assert.equal(stages(prices({head:false})).cost(1,n-10,10),10.6);
  });

  test(model+' impossible marginal rates fall back independently for each phase',()=>{
    for(const ms of [6,10.55,11]) {
      const {n,run,record,prices}=rig(model);
      record(run([n-24,12,12]));
      const next=run([n-16,8,8]);
      next.devices[1].prefill[0].serviceMs=2*ms;
      record(next);
      const helper=prices().cards[1];
      assert.equal(helper.prefillFixedUs,0);
      assert.equal(helper.prefillUs[0],Math.round(ms*2000/8));
      assert.equal(helper.fixedUs,600);
      assert.equal(helper.us[0],1000);
    }
  });
}

test('elastic Nano records the active GPU order without crediting an omitted card',()=>{
  const {sites,scope}=rig('nano',3);
  const h=phaseHistory(),settings={...scope,draftMode:'adaptive',policy:'fixed-4',tokens:4096};
  const start=roster=>nanoCalibration(h,roster,settings,{single:'lab'});
  const subset=rig('nano'),run=subset.run([8,10,10]);
  const [one,,three]=sites[1].devices;
  sites[1].binding='bound-offer';
  const active=[sites[0].devices[0],one,three];
  run.devices[2].id=three.id;
  Object.assign(run,{draftMode:settings.draftMode,policy:settings.policy});
  const {onPhaseSample}=start(sites);
  for(let i=0;i<2;i++) onPhaseSample(run,active);
  assert.equal(start(sites).expertPlan,undefined);
  const subsetPrices=devices=>start([sites[0],{...sites[1],devices}]).expertPlan;
  assert.equal(subsetPrices(sites[1].devices.slice(0,2)),undefined);
  const plan=subsetPrices([one,three]);
  assert.deepEqual(plan.cards.slice(1).map(d=>d.id),[one.id,three.id]);
  assert.equal(plan.cards[2].us[27],3060);
});

test('resident stage intercepts are bounded nonnegative integers on complete phase tables only',()=>{
  const {n,run,record,prices}=rig('flash');
  record(run([n-20,10,10]));
  const plan=prices();
  assert.ok(plan);
  for(const edit of [
    c=>c.cards[0].fixedUs=-1,c=>c.cards[1].prefillFixedUs=.1,c=>c.cards[0].fixedUs=600000001,
    c=>delete c.cards[1].prefillFixedUs,c=>delete c.cards[0].fixedUs,
    c=>delete c.cards[0].prefillUs
  ]) {
    const changed=structuredClone(plan);
    edit(changed);
    assert.throws(()=>validateExpertPlan(changed,'flash'),/Invalid resident/);
  }
});
