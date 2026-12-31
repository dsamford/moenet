import test from 'node:test';
import assert from 'node:assert/strict';
import {phaseHistory,phaseIdentity} from '../runtime/wan/phase-costs.mjs';

function rig(model,options) {
  const history=phaseHistory(options),nano=model==='nano',count=nano?28:36;
  const scope={model,profile:nano?'mxfp4':'flash-mxfp4',digest:'e'.repeat(64),rows:nano?16:8,verifyRows:nano?5:4};
  const device=(i,backend='hip',arch='gfx1201')=>({id:'Vulkan'+i,pci:'0000:0'+i+':00.0',worker:{backend,arch}});
  const home={id:'coordinator',devices:[device(0,'cuda','sm_120')]};
  const lab={id:'lab',binding:['lab','offer'],devices:[device(1),device(2)]};
  const spare=device(3,'sycl','b70');
  const sites=()=>[home,{...lab,devices:[...lab.devices,spare]}];
  const prices=(options={},roster=sites())=>history.prices(scope,roster,{head:false,partial:true,...options});
  const lookup=d=>history.lookup(scope,lab.binding,d);
  function record({layers=8,head=false,include=false,last=4,pair=false,edit=()=>{}}={},repeats=2) {
    const active=pair?[home,{...lab,devices:[lab.devices[0]]}]:include?sites():[home,lab];
    const devices=active.flatMap(({devices},site)=>devices.map(d=>({...d,site})));
    const sample={model,profile:scope.profile,modelSha256:scope.digest,rows:scope.rows,
      devices:devices.map(({site,id,worker},index)=>{
        const n=index===0?count-(pair?0:8)-layers-(include?last:0):index===1?layers:index===2?8:last;
        const tail=head&&index===devices.length-1;
        const point=(rows,rate,dispatch)=>[{rows,batches:16,dispatchMs:dispatch,
          serviceMs:n*rate+dispatch+(tail?2:0)}];
        return {site,id,index,...worker,layers:n,tail,coordinator:!index,splits:[],helperOwners:[],
          generation:point(scope.verifyRows,[.1,.5,1.6,3][index],[.1,.02,.06,.07][index]),
          prefill:point(scope.rows,[.2,1.5,2.4,4][index],[.1,.08,.02,.03][index])};
      })};
    edit(sample.devices);
    for(let i=0;i<repeats;i++) history.record(scope,active,sample);
  }
  return {history,sites,scope,lab,spare,record,prices,lookup};
}

test('Nano estimates an unused device from separate median generation and prefill benchmark ratios',()=>{
  const {lab,spare,record,prices,lookup}=rig('nano');
  lab.devices[0].layerMs=1;
  lab.devices[1].layerMs=2;
  spare.layerMs=4;
  record();
  assert.equal(prices({partial:false}),undefined);
  assert.equal(prices({fixed:false}),undefined);
  const card=prices().cards.at(-1);
  assert.deepEqual([card.us[0],card.prefillUs[0],card.fixedUs,card.prefillFixedUs],[2600,5400,40,50]);
  assert.deepEqual(lookup(spare),{gen:undefined,prompt:undefined});
  for(const bad of [0,-1,Infinity,NaN,600001,1e-10]) {
    spare.layerMs=bad;
    assert.equal(prices(),undefined);
  }
  spare.layerMs=4;
  lab.devices[1].layerMs=NaN;
  assert.equal(prices(),undefined);
});

test('Nano requires a matching worker or paired benchmark for heterogeneous standby pricing',()=>{
  const {lab,spare,record,prices}=rig('nano');
  record();
  assert.equal(prices(),undefined);
  spare.layerMs=2;
  assert.equal(prices(),undefined);
  spare.worker={...lab.devices[0].worker,path:'dot'};
  assert.equal(prices(),undefined);
});

test('Flash uses the largest local charges for a new architecture only until selected',()=>{
  const {record,prices,lookup,spare}=rig('flash');
  record();
  const card=prices().cards.at(-1);
  assert.deepEqual([card.us[0],card.prefillUs[0],card.fixedUs,card.prefillFixedUs],[1600,2400,60,80]);
  assert.equal(lookup(spare).gen,undefined);
  record({include:true},1);
  assert.equal(prices(),undefined,'one active request cannot substitute for two stable observations');
  record({include:true},1);
  assert.equal(lookup(spare).gen.layerUs,3000);
  assert.equal(prices().cards.at(-1).prefillUs[0],4000);
});

for(const model of ['nano','flash']) {
  test(model+' two stable, well-separated head cuts isolate a unique terminal architecture',()=>{
    const {record,lookup,spare,prices}=rig(model);
    const head={head:true};
    const cut=(last,n)=>record({include:true,head:true,last},n);
    cut(4);
    assert.equal(prices(head),undefined);
    assert.equal(lookup(spare).gen,undefined);
    cut(5);
    assert.equal(prices(head),undefined,'a near cut is insufficient');
    cut(7,1);
    assert.equal(prices(head),undefined,'a new cut needs two stable requests');
    cut(7,1);
    const plan=prices(head),terminal=plan.cards.at(-1);
    assert.deepEqual([terminal.us[0],terminal.us.at(-1),terminal.fixedUs],[3000,5000,70]);
    assert.deepEqual([terminal.prefillUs[0],terminal.prefillUs.at(-1),terminal.prefillFixedUs],[4000,6000,30]);
    assert.equal(lookup(spare).gen.headOnly,true);
    assert.equal(prices(),undefined,'the intercept has no independent full-return control yet');
    record({include:true,last:7});
    assert.equal(prices().cards.at(-1).us.at(-1),3000);
    assert.equal(prices(head).cards.at(-1).us.at(-1),5000);
  });

  test(model+' a unique head stage can use an equal-sized plain control measured later',()=>{
    const {record,prices}=rig(model);
    record({include:true,head:true});
    assert.equal(prices({head:true}),undefined);
    record({include:true});
    const card=prices({head:true}).cards.at(-1);
    assert.deepEqual([card.us[0],card.us.at(-1),card.fixedUs],[3000,5000,70]);
  });

  test(model+' two-card head measurements can price a larger pool only with adequate terminal support',()=>{
    const {lab,spare,record,prices,lookup}=rig(model);
    spare.worker={...lab.devices[0].worker};
    record({pair:true,layers:5,head:true});
    assert.equal(prices({head:true}),undefined);
    record({pair:true,layers:8,head:true});
    const plan=prices({head:true});
    assert.deepEqual(plan.cards.slice(1).map(c=>[c.us[0],c.us.at(-1),c.fixedUs]),
      [[500,2500,20],[500,2500,20],[500,2500,20]]);
    assert.equal(prices(),undefined);
    assert.equal(lookup(spare).gen,undefined);
  });

  test(model+' split-exposed estimates need clean local support and independent terminal evidence',()=>{
    const seen=[];
    const {record,lab,lookup,spare,prices,scope}=rig(model,{observe:(s,sites,sample)=>{
      seen.push(phaseIdentity(s,sites[1].binding,sites[1].devices[2]));
      assert.equal(sample.devices.length,4);
    }});
    spare.worker={...lab.devices[0].worker};
    const edit=d=>{
      d[2].helperOwners.push(3);
      d[3].splits.push({layer:model==='nano'?28:36,to:2,experts:128});
      d[3].generation[0].serviceMs=750;
      d[2].prefill[0].serviceMs=860;
    };
    record({include:true,head:true,edit:d=>{edit(d);d[3].id='other';}});
    assert.equal(seen.length,0);
    record({include:true,head:true,edit});
    assert.deepEqual(seen,[0,1].map(()=>phaseIdentity(scope,lab.binding,spare)));
    const options={head:true,allowExposed:true};
    assert.equal(prices(options),undefined);
    const extras=(binding,d,phase)=>{
      assert.deepEqual(binding,lab.binding);
      assert.ok(['Vulkan2','Vulkan3'].includes(d.id));
      if(d===spare) return {tailUs:phase==='gen'?250:500,fixedUs:phase==='gen'?50:100,layerUs:50000};
    };
    assert.equal(prices({...options,allowExposed:false,extras}),undefined);
    assert.equal(prices({...options,extras:()=>({tailUs:-1})}),undefined);
    const plan=prices({...options,extras});
    assert.deepEqual(plan.cards.slice(1).map(c=>[c.us[0],c.prefillUs[0],c.fixedUs,c.prefillFixedUs]),[
      [500,1500,20,80],[500,1500,20,80],[500,1500,50,100]
    ]);
    assert.equal(plan.cards[3].us.at(-1),750);
    assert.equal(plan.cards[3].prefillUs.at(-1),2000);
    assert.deepEqual(lookup(spare),{gen:undefined,prompt:undefined});
    spare.worker.driver='changed';
    assert.equal(prices({...options,extras}),undefined);
  });

  test(model+' split-exposed cards of a different architecture cannot use the slowest unmeasured fallback',()=>{
    const {record,prices,lab,spare}=rig(model);
    record({include:true,edit:d=>{d[3].helperOwners.push(1);d[1].splits.push({layer:20,to:3,experts:32});}});
    assert.equal(prices({allowExposed:true}),undefined);
    lab.devices[1].layerMs=2;
    spare.layerMs=3;
    assert.equal(prices({allowExposed:true}).cards[3].us[0],2400);
  });

  test(model+' estimates an equivalent standby only at its own site and returns detached confirmations',()=>{
    const {history,scope,sites,lab,spare,record,prices,lookup}=rig(model);
    spare.worker={...lab.devices[0].worker};
    assert.equal(prices(),undefined);
    record();
    assert.equal(history.prices(scope,sites(),{head:false}),undefined);
    assert.equal(prices({head:true}),undefined,'no observed tail');
    const card=prices().cards.at(-1);
    assert.deepEqual([card.us[0],card.prefillUs[0]],[1050,1950]);
    assert.equal(prices({},[...sites(),{id:'other',devices:[spare]}]),undefined);
    const observed=lookup(lab.devices[0]);
    observed.gen.fixedUs=900;
    observed.prompt.layerUs=900;
    assert.equal(lookup(lab.devices[0]).gen.fixedUs,20);
    assert.equal(lookup(lab.devices[0]).prompt.layerUs,1500);
    assert.equal(history.lookup(scope,'another',lab.devices[0]).gen,undefined);
  });

  test(model+' cannot replace changed bindings, helpers or sparse active reports with estimates',()=>{
    for(const edit of [
      d=>d[3].helperOwners.push(1),d=>d[3].splits.push({layer:25,to:1,experts:128}),
      d=>d[3].generation[0].batches=2,d=>d[3].prefill=[]
    ]) {
      const {lab,spare,record,prices}=rig(model);
      spare.worker={...lab.devices[0].worker};
      record({include:true,edit});
      assert.equal(prices(),undefined);
    }
    for(const change of [d=>d.pci='different',d=>d.worker.driver='new']) {
      const {lab,spare,record,prices}=rig(model);
      spare.worker={...lab.devices[0].worker};
      record();
      assert.ok(prices());
      change(lab.devices[0]);
      assert.equal(prices(),undefined);
    }
  });

  test(model+' a near cut cannot establish a marginal fit even with two stable observations',()=>{
    for(const [a,b,accepted] of [[1,2,false],[8,10,false],[4,6,true]]) {
      const {lab,record,lookup}=rig(model);
      const cut=layers=>record({layers,edit:d=>{d[1].generation[0].serviceMs+=.24;}});
      cut(a);cut(b);
      const {gen}=lookup(lab.devices[0]);
      assert.equal(gen.fixedUs,accepted?260:20);
      assert.equal(gen.layerUs,accepted?500:500+240/b);
    }
  });
}
