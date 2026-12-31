import test from 'node:test';
import assert from 'node:assert/strict';
import {automaticCosts,automaticHistory} from '../runtime/wan/automatic-costs.mjs';
import {residentStages,validateExpertPlan} from '../runtime/wan/resident-experts.mjs';
import {nanoCalibration} from '../tools/gpu-plan.mjs';

function rig(model,verifyRows=model==='nano'?5:4) {
  const n=model==='nano'?28:36;
  const scope={model,profile:model==='nano'?'mxfp4':'flash-mxfp4',rows:model==='nano'?16:8,
    verifyRows,digest:'d'.repeat(64)};
  const history=automaticHistory(),single=model==='nano'?'lab':undefined;
  const sites=['coordinator','lab'].map((id,site)=>({id,binding:id+'-enrolled',tail:!!site,
    devices:Array.from({length:site?4:1},(_,i)=>({id:'Vulkan'+i,pci:'bus'+i,
      worker:{backend:site?'hip':'cuda',arch:site?'gfx1201':'sm_120',path:'matrix'}}))}));
  const devices=sites.flatMap((s,site)=>s.devices.map((d,i)=>({...d,site,index:site?i+1:0})));
  const cards=devices.map(d=>({site:d.site&&single?'remote':sites[d.site].id,id:d.id,
    us:Array(n).fill(710),prefillUs:Array(n).fill(1300)}));
  const site=cards[1].site;
  const expertPlan=validateExpertPlan({model,modelSha256:scope.digest,cards,
    splits:[{site,layer:n,from:'Vulkan3',to:'Vulkan0',deltaUs:Array(15).fill(100),prefillDeltaUs:Array(15).fill(230)}],
    links:[{site,from:'Vulkan2',to:'Vulkan3',us:40,prefillUs:70}]},model);
  const price=(options={},roster=sites)=>automaticCosts(history,scope,roster,{partial:true,single,expertPlan,...options});
  const request=(split=false)=>({model,modelSha256:scope.digest,profile:scope.profile,rows:scope.rows,
    draftMode:'adaptive',policy:'fixed-4',devices:devices.map(({site,index,id,worker})=>{
      const layers=site?5:n-20,tail=index===4;
      const pair=split&&index>0;
      const point=(rows,rate,dispatchMs,end)=>({rows,batches:16,dispatchMs,
        serviceMs:dispatchMs+rate*layers+(tail?end:0)+(pair?(index<=2?.75:.5):0)});
      return {id,index,site,layers,...worker,tail,coordinator:!site,
        splits:pair&&index>2?[{to:index-2,layer:n-(4-index)*5,experts:128}]:[],
        helperOwners:pair&&index<=2?[index+2]:[],
        prefill:[point(scope.rows,1.2,.22,1.3)],generation:verifyRows?[point(verifyRows,.7,.11,2)]:
          [point(3,.65,.1,1),point(5,.75,.2,2)]};
    })});
  const learn=(sample,repeats=2)=>{for(let i=0;i<repeats;i++) history.record(scope,sites,sample);};
  return {history,sites,request,learn,scope,n,price,expertPlan,cards};
}

for(const model of ['nano','flash']) {
  test(model+' adds terminal and dispatch once on top of public split prices and handoff',()=>{
    const {request,learn,price,expertPlan,n,cards}=rig(model);
    const original=structuredClone(expertPlan);
    learn(request(),1);
    assert.equal(price(),expertPlan);
    learn(request(),1);
    const result=price();
    assert.equal(result.splitCosts,model==='flash'?1:undefined);
    assert.deepEqual(expertPlan,original);
    const stages=residentStages(result,cards,model);
    assert.ok(stages.measuredService);
    assert.equal(stages.cost(4,n-5,5),5.7); // 5*.71 + .11 + .04 + 2
    assert.equal(stages.serviceCost(4,n-5,5),8.02);
    assert.equal(stages.prefillCost(4,n-5,5).toFixed(2),'8.09');
    assert.equal(stages.cost(4,n-6,5),3.7);
    assert.equal(stages.cost(4,n,0),0);
    assert.equal(stages.split(4,1,n,32),.1);
    assert.equal(stages.split(4,1,n,32,'prefill'),.23);
    assert.equal(stages.cost(2,n-1,1),2.82,'the stage acquiring the end pays its tail');
    assert.equal(price({head:false}).cards[4].us.at(-1),710);
    assert.equal(price({partial:false}),expertPlan);
    assert.deepEqual(price(),result);
    assert.equal(price({expertPlan:result}),result,'no double charge');
    assert.equal(price({expertPlan:undefined}).cards[4].us.at(-1),2700);
  });

  test(model+' two matched exposed stages can isolate tail work without training a layer rate',()=>{
    const {request,learn,history,scope,sites,price,expertPlan}=rig(model);
    const split=request(true);
    learn(split);
    const result=price();
    assert.equal(result.cards[4].us.at(-1),2710);
    assert.equal(result.cards[4].prefillUs.at(-1),2600);
    assert.equal(result.cards[4].fixedUs,110);
    assert.equal(result.cards[4].prefillFixedUs,220);
    assert.equal(result.cards[4].us[0],710);
    assert.equal(result.cards[1].us[0],710);
    assert.equal(history.lookup(scope,sites[1].binding,sites[1].devices[3]).gen,undefined);
    assert.equal(price({expertPlan:undefined}),undefined);
    const changed=structuredClone(sites);
    changed[1].devices[3].pci='replacement';
    assert.equal(price({},changed),expertPlan);
  });

  test(model+' different split exposure, unsupported data and out-of-range prices stay conservative',()=>{
    const {request,learn,price,expertPlan}=rig(model);
    const different=request(true);
    different.devices[3].splits[0].experts=32;
    learn(different);
    assert.equal(price().cards.at(-1).us.at(-1),710);
    const legacy=structuredClone(expertPlan);
    for(const c of legacy.cards) delete c.prefillUs;
    assert.equal(price({expertPlan:legacy}),legacy);
    learn(request());
    const expensive=structuredClone(expertPlan);
    expensive.cards[1].us[expensive.cards[1].us.length-1]=600000000;
    assert.equal(price({expertPlan:expensive}),expensive);
  });

  test(model+' requires stable split samples at the actual serving widths',()=>{
    for(const edit of [p=>p.batches=2,p=>p.rows++,p=>p.serviceMs*=2,p=>p.dispatchMs=null]) {
      const {request,learn,price,expertPlan}=rig(model);
      learn(request(true),1);
      const sample=request(true);
      edit(sample.devices[4].generation[0]);
      learn(sample,1);
      assert.equal(price(),expertPlan);
    }
  });
}

test('variable draft widths weight dispatch and terminal work by verified batches',()=>{
  const {request,learn,price}=rig('nano',0);
  learn(request(true));
  const last=price().cards.at(-1);
  assert.equal(last.fixedUs,150);
  assert.equal(last.us.at(-1),2210);
});

test('Nano elastic reporting binds the actual subset, learns its prices and retains the unused GPU',()=>{
  const {request,sites,history,scope}=rig('nano');
  const extra={...sites[1].devices[1],id:'Vulkan7',pci:'spare'};
  const active=sites.flatMap(s=>s.devices);
  sites[1].devices.splice(1,0,extra);
  const start=()=>nanoCalibration(history,sites,{...scope,tokens:16384,draftMode:'adaptive',policy:'fixed-4'},
    {head:true,single:'lab',partial:true});
  for(let i=0;i<2;i++) start().onPhaseSample(request(),active);
  const result=start().expertPlan;
  assert.equal(result.cards.length,6);
  assert.equal(result.cards[2].id,'Vulkan7');
  assert.equal(result.cards[2].us[0],700);
  assert.equal(result.cards[2].us.at(-1),2700);
  assert.equal(result.cards[2].site,'remote');
  assert.equal(result.cards[5].prefillFixedUs,220);
});
