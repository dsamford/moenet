import test from 'node:test';
import assert from 'node:assert/strict';
import {duplexPair} from 'node:stream';
import {exactPlanner,flashDiscovery,receiveFlashAssignment} from '../tools/flash-discovery.mjs';
import {phaseHistory,phaseRates} from '../runtime/wan/phase-costs.mjs';
import {residentStages,residentPrices} from '../runtime/wan/resident-experts.mjs';
import {gpuModel} from '../runtime/wan/gpu-model.mjs';
import {chooseGpuLayout,nanoCalibration} from '../tools/gpu-plan.mjs';
import {assembleFlash,validateFlashAssignment} from '../tools/flash-auto.mjs';
import {flashRoute} from '../runtime/wan/flash-runtime.mjs';
import lab from './fixtures/automatic-lab.json' with {type:'json'};
import archived from './fixtures/nano-phase-replay.json' with {type:'json'};
import pair from './fixtures/nano-two-worker-replay.json' with {type:'json'};

const scope=model=>model==='flash'?
  {model,digest:'f'.repeat(64),profile:'flash-mxfp4',rows:8,verifyRows:4}:
  {model,digest:gpuModel('mxfp4').sha256,profile:'mxfp4',rows:16,verifyRows:5};
const sitesFor=(model,count)=>['coordinator','lab'].map((id,site)=>({
  id,manifestSha256:scope(model).digest,devices:Array.from({length:site?count-1:1},(_,i)=>({
    id:'Vulkan'+i,pci:'0000:0'+(i+1)+':00.0',freeBytes:64*2**30,
    worker:site?{backend:'hip',arch:'gfx1201',expertIpc:true}:{backend:'cuda',arch:'sm_120'}
  }))
}));
function sample(model,{layerCounts,prefill,generation}) {
  const {rows,profile,digest}=scope(model);
  let offset=0;
  const devices=sitesFor(model,layerCounts.length).flatMap(({devices},site)=>devices.map(d=>({...d,site})));
  return {model,profile,modelSha256:digest,rows,returnMode:'head',devices:devices.map(({site,id,worker},index)=>{
    const layers=layerCounts[index],firstLayer=offset+1;
    offset+=layers;
    const point=({rows,batches,serviceMs,dispatchMs})=>[{rows,batches,serviceMs:serviceMs[index],dispatchMs:dispatchMs?.[index]}];
    return {site,id,index,layers,firstLayer,lastLayer:offset,tail:index===devices.length-1,coordinator:!index,
      ...worker,splits:[],helperOwners:[],generation:point(generation),prefill:point(prefill)};
  })};
}
const total=a=>a.reduce((x,y)=>x+y,0);
const mae=(actual,predicted)=>total(actual.map((a,i)=>Math.abs(a-predicted[i])))/actual.length;

test('independent Nano terminal residual passes the lab generation range check, with prefill uncertainty visible',t=>{
  // Estimate from the archived 5090 route alone. The 4090 lab supplied
  // ranges across cards, so this is a consistency check, not paired MAE.
  const excess=phase=>archived.map(r=>phaseRates(sample('nano',r))
    .find(d=>d.tail&&d.phase===phase).tailUs/1000).sort((a,b)=>a-b)[2];
  const gen=excess('generation'),prompt=excess('prefill');
  for(const row of lab.nano.r9700.filter(r=>r.queues===4)) {
    // A has equal worker counts. W ends with the shorter four-layer
    // stage, so the lower endpoint is the whole-layer prediction there.
    const [min,max]=row.generation.measuredMs;
    const predicted=row.generation.planMs[0]+gen;
    assert.ok(predicted>=min&&predicted<=max);
    const prefill=row.prefill.planMs[0]+prompt;
    const shortfall=Math.max(0,row.prefill.measuredMs[0]-prefill);
    t.diagnostic(row.layout+' estimated terminal ms '+JSON.stringify({generation:predicted,prefill,shortfall}));
    if(row.layout==='W') assert.ok(shortfall>0,'the final blocks alone do not explain the prompt error');
  }
});

test('Nano 16K fixed-4 learns two R9700s with head return before each of five later requests',t=>{
  const s=scope('nano'),sites=sitesFor('nano',3),history=phaseHistory();
  const cards=sites.flatMap(({id,devices})=>devices.map(d=>({...d,site:id})));
  const errors=[];
  let frozen;
  for(const [i,run] of pair.entries()) {
    // First score the next request. Only then is it eligible for training.
    const plan=history.prices(s,sites);
    if(i<2) assert.equal(plan,undefined);
    else {
      const stages=residentStages(plan,cards,'nano');
      assert.ok(plan.cards.every(c=>c.fixedUs>0&&c.prefillFixedUs>0));
      const {expertCostMs,expertPrefillMs}=residentPrices(stages,run.layerCounts);
      frozen??=stages;
      const baseline=residentPrices(frozen,run.layerCounts);
      errors.push([mae(expertPrefillMs,run.prefill.serviceMs),mae(expertCostMs,run.generation.serviceMs),
        mae(baseline.expertPrefillMs,run.prefill.serviceMs),mae(baseline.expertCostMs,run.generation.serviceMs)]);
    }
    history.record(s,sites,sample('nano',run));
  }
  const mean=i=>total(errors.map(row=>row[i]))/errors.length;
  assert.equal(errors.length,5);
  t.diagnostic('Two-worker MAE in ms per stage '+JSON.stringify({prefill:mean(0),generation:mean(1),
    frozenPrefill:mean(2),frozenGeneration:mean(3)}));
  assert.ok(mean(0)<mean(2)&&mean(1)<mean(3),'compare against keeping the first confirmed calibration');
});

test('Nano fixed-4 WAN replay trains on two earlier runs and scores three held-out cuts',t=>{
  const s=scope('nano'),sites=sitesFor('nano',5),history=phaseHistory();
  const [a,b,...holdout]=archived;
  history.record(s,sites,sample('nano',a));
  assert.equal(history.prices(s,sites),undefined);
  history.record(s,sites,sample('nano',b));
  const plan=history.prices(s,sites,{single:'lab'}),devices=sites.flatMap(x=>x.devices);
  assert.ok(plan);
  const tables=residentStages(plan,devices.map((d,i)=>({...d,site:i?'remote':'coordinator'})),'nano');
  const errors={prefill:[],generation:[],singleRate:[],tail:[],withoutTail:[]};
  for(const run of holdout) {
    const {expertCostMs:gen,expertPrefillMs:prompt}=residentPrices(tables,run.layerCounts);
    const actual=run.generation.serviceMs;
    errors.prefill.push(mae(run.prefill.serviceMs,prompt));
    errors.generation.push(mae(actual,gen));
    errors.singleRate.push(mae(actual,prompt));
    errors.tail.push(Math.abs(gen.at(-1)-actual.at(-1)));
    errors.withoutTail.push(Math.abs(plan.cards.at(-1).us[0]*run.layerCounts.at(-1)/1000-actual.at(-1)));
  }
  const means=Object.fromEntries(Object.entries(errors).map(([k,v])=>[k,Number((total(v)/v.length).toFixed(3))]));
  t.diagnostic('Held-out mean absolute error in ms per stage '+JSON.stringify(means));
  assert.ok(means.generation<means.singleRate&&means.tail<means.withoutTail);
  assert.ok(means.generation<.4&&means.prefill<.6);
  const predicted=chooseGpuLayout({profile:'mxfp4',tokens:16384,rows:16,outputCap:4096,returnHead:true,
    layers:{localCards:1},devices,expertPlan:plan});
  assert.equal(total(predicted.layerCounts),28);
  assert.ok(predicted.expertPrefillMs[0]>predicted.expertCostMs[0]);
  assert.ok(predicted.layerCounts[0]>predicted.layerCounts.at(-1));
  assert.equal(history.prices(s,sites,{head:false}).cards.at(-1).us.at(-1),plan.cards.at(-1).us[0]);
  const changed=structuredClone(sites);
  changed[1].devices[0].pci='0000:00:02.0';
  assert.equal(history.prices(s,changed),undefined);
  for(const patch of [{rows:8},{verifyRows:4},{digest:'d'.repeat(64)}]) assert.equal(history.prices({...s,...patch},sites),undefined);
});

test('Flash relay replay distinguishes final-stage residuals from the layer rate and rejects a short calibration',()=>{
  const {flash:f}=lab;
  const point=(name,rows,batches)=>({rows,batches,serviceMs:[1,...f.r9700.map(d=>d[name+'ServiceMs'])]});
  // Only the last six devices are real observations. A synthetic prefix
  // represents the omitted first twelve groups and is never a peer control.
  const sampleData=sample('flash',{layerCounts:[12,...f.r9700.map(d=>d.lastLayer-d.firstLayer+1)],
    prefill:point('prefill',f.prefillRows,f.prefillSamples),generation:point('generation',f.generationRows,f.generationSamples)});
  const rates=phaseRates(sampleData).filter(r=>r.tail);
  assert.deepEqual(rates.map(r=>r.tailUs),[862,1634]);
  const h=phaseHistory(),s=scope('flash'),sites=sitesFor('flash',7);
  for(let i=0;i<2;i++) h.record(s,sites,sampleData);
  assert.equal(h.prices(s,sites),undefined);
});

test('Flash phase-only assignments replay on the worker and price the final blocks once at the chosen cut',()=>{
  const s=scope('flash'),sites=sitesFor('flash',5),h=phaseHistory();
  const run=sample('flash',{layerCounts:[8,7,7,7,7],
    prefill:{rows:8,batches:50,serviceMs:[8,14,14,14,18]},
    generation:{rows:4,batches:50,serviceMs:[4,7,7,7,10]}});
  h.record(s,sites,run);
  h.record(s,sites,structuredClone(run));
  const expertPlan=h.prices(s,sites);
  assert.equal(expertPlan.cards.at(-1).us.at(-1),4000);
  const route=assembleFlash({context:32768,epoch:1,manifestSha256:s.digest,rows:8,relay:true,expertPlan},sites);
  const {plan,session}=flashRoute(route.snapshot,route.options);
  const validated=validateFlashAssignment({coordinator:false,site:'lab',manifestSha256:s.digest},sites[1],route);
  assert.equal(validated.session.fingerprint,session.fingerprint);
  assert.equal(total(plan.layerCounts),36);
  assert.ok(expertPlan.cards.slice(1).every(c=>c.us.at(-1)===4000));
  assert.equal(plan.expertCostMs.at(-1),plan.layerCounts.at(-1)+3);
  assert.equal(plan.expertPrefillMs.at(-1),plan.layerCounts.at(-1)*2+4);
  assert.equal(plan.expertServiceMs.at(-1),plan.expertPrefillMs.at(-1));
});

test('Nano full-return measurements cannot price unmeasured head work as free',()=>{
  const h=phaseHistory(),sites=sitesFor('nano',5),s=scope('nano');
  const run=sample('nano',archived[0]);
  const last=run.devices.at(-1);
  run.returnMode='full';
  last.tail=false;
  // Exact millisecond rates avoid any rounding of the per-layer control.
  last.generation[0].serviceMs=last.layers;
  last.prefill[0].serviceMs=2*last.layers;
  for(let i=0;i<2;i++) h.record(s,sites,run);
  assert.ok(h.prices(s,sites,{head:false}));
  assert.equal(h.prices(s,sites,{head:true}),undefined);
  run.returnMode='head';
  last.tail=true;
  // A measured zero residual is valid. Both phases need evidence.
  last.generation[0].serviceMs+=1;
  last.prefill[0].batches=2;
  for(let i=0;i<2;i++) h.record(s,sites,run);
  assert.equal(h.prices(s,sites,{head:true}),undefined);
  last.prefill[0].batches=32;
  for(let i=0;i<2;i++) h.record(s,sites,run);
  const card=h.prices(s,sites,{head:true}).cards.at(-1);
  assert.equal(card.us.at(-1)-card.us[0],1000);
  assert.equal(card.prefillUs.at(-1),card.prefillUs[0]);
});

test('volatile or split-contaminated measurements never calibrate a whole layer',()=>{
  const s=scope('nano'),sites=sitesFor('nano',5);
  for(const alter of [
    a=>a.devices[1].helperOwners.push(2),
    a=>a.devices[1].splits.push({layer:7,to:2,experts:128}),
    a=>a.devices[4].generation[0].serviceMs*=3,
    a=>a.devices[0].backend='hip',
    a=>a.modelSha256='d'.repeat(64)
  ]) {
    const a=sample('nano',archived[0]),h=phaseHistory();
    h.record(s,sites,a);alter(a);h.record(s,sites,a);
    assert.equal(h.prices(s,sites),undefined);
  }
});

for(const draftMode of ['adaptive','fixed','ahead']) {
  test('Nano learns '+draftMode+' with the null policy from a completed report',()=>{
    const h=phaseHistory(),sites=sitesFor('nano',5);
    const start=()=>nanoCalibration(h,sites,{...scope('nano'),tokens:16384,draftMode});
    const {onPhaseSample}=start();
    for(const observation of archived.slice(0,2)) {
      const run={...sample('nano',observation),draftMode,policy:null};
      // Fixed mode verifies three proposals and the current row.
      if(draftMode==='fixed') for(const d of run.devices) d.generation[0].rows=4;
      onPhaseSample(run);
    }
    assert.ok(start().expertPlan);
  });
}

test('resident Nano can change policy without cross-training another policy or swapped GPUs',()=>{
  const h=phaseHistory(),sites=sitesFor('nano',5);
  for(const d of sites[1].devices) delete d.pci;
  sites[1].binding=['lab',['a','b','c','d']];
  const start=policy=>nanoCalibration(h,sites,{...scope('nano'),tokens:16384,draftMode:'adaptive',policy});
  const {onPhaseSample}=start('cost');
  const run={...sample('nano',archived[0]),draftMode:'adaptive',policy:'fixed-4'};
  onPhaseSample(run);
  onPhaseSample({...run,policy:'cost'});
  assert.equal(start('fixed-4').expertPlan,undefined);
  onPhaseSample(structuredClone(run));
  assert.equal(start('cost').expertPlan,undefined);
  assert.ok(start('fixed-4').expertPlan);
  sites[1].devices[0].worker.driver='other';
  assert.equal(start('fixed-4').expertPlan,undefined);
  delete sites[1].devices[0].worker.driver;
  sites[1].binding[1].reverse();
  assert.equal(start('fixed-4').expertPlan,undefined);
});

test('variable verification weights each measured width by batches and applies the matching tail once',()=>{
  const s={...scope('nano'),verifyRows:0},sites=sitesFor('nano',5),history=phaseHistory();
  const run=sample('nano',archived[0]);
  for(const d of run.devices) d.generation=[
    {rows:2,batches:9,serviceMs:d.layers*.4+(d.tail?.2:0)},
    {rows:5,batches:27,serviceMs:d.layers*1.2+(d.tail?1:0)}
  ];
  history.record(s,sites,run);
  history.record(s,sites,structuredClone(run));
  const plan=history.prices(s,sites);
  assert.equal(plan.cards[1].us[0],1000);
  assert.equal(plan.cards[4].us[27],1800);
  assert.equal(history.prices(scope('nano'),sites),undefined);
});

test('Flash discovery reapplies local phase history on a fresh offer only for a compatible bound roster',async t=>{
  const [home,remote]=sitesFor('flash',5);
  const aux={...remote,id:'aux',devices:[remote.devices.pop()]};
  const messages=new Map(),workers=new Map();
  let upgradedLab=false,splitReady=false,expectStage;
  const server=flashDiscovery({beat:Buffer.alloc(16),log(){},busy:()=>false,
    put:async(socket,msg)=>messages.set(socket,msg),
    get:async socket=>{
      const msg=messages.get(socket),inventory=workers.get(socket);
      if(msg.op==='refresh') {
        assert.equal(msg.stageCosts,expectStage);
        assert.equal(msg.splitCosts,expectStage);
        return {inventory,...((inventory===aux||upgradedLab)&&msg.stageCosts===1&&{stageCosts:1}),
          ...(splitReady&&msg.splitCosts===1&&{splitCosts:1})};
      }
      assert.equal(msg.op,'assign');
      const {session}=validateFlashAssignment({site:inventory.id,coordinator:false},inventory,msg.route);
      return {accepted:session.fingerprint};
    }});
  async function assign(exact=exactPlanner,id='site1') {
    expectStage=exact===exactPlanner?1:undefined;
    const offers=[aux,remote].map(inventory=>{
      const [a,b]=duplexPair();
      t.after(()=>{a.destroy();b.destroy();});
      workers.set(a,inventory);
      return server.offer(a,a,{id:inventory===aux?'site2':id,inventory,exact,pools:1});
    });
    const binding=await server.assign({context:32768,epoch:1,include:['aux','lab'],links:{lab:{rttMs:20},aux:{rttMs:20}}},{},home,{});
    await Promise.all(offers);
    return binding;
  }
  const first=await assign();
  assert.equal(first.route.snapshot.expertPlan,undefined);
  const {plan}=flashRoute(first.route.snapshot,first.route.options);
  const {layerCounts}=plan;
  assert.equal(layerCounts.length,4);
  const point=(rows,cost,extra)=>({rows,batches:80,serviceMs:layerCounts.map((k,i)=>k*cost+(i===layerCounts.length-1?extra:0))});
  const request=sample('flash',{layerCounts,prefill:point(8,2,4),generation:point(4,1,3)});
  for(const d of request.devices) {
    const card=plan.devices[d.index];
    d.id=card.deviceId;
    d.site=first.session.sites.findIndex(s=>s.id===card.site);
  }
  first.onPhaseSample(request);
  first.onPhaseSample(structuredClone(request));
  assert.equal((await assign()).route.snapshot.expertPlan,undefined);
  upgradedLab=true;
  assert.equal((await assign()).route.snapshot.expertPlan,undefined);
  splitReady=true;
  const partial=(await assign()).route.snapshot.expertPlan;
  assert.equal(partial.splitCosts,1);
  assert.equal(partial.cards.length,5);
  assert.ok(partial.cards.every(c=>c.us[0]===1000&&c.prefillUs[0]===2000));
  splitReady=false;
  upgradedLab=false;
  // Reoffer the measured cards alone. An unmeasured fifth GPU must
  // neither inherit a neighbour's observations nor shift sample indices.
  remote.devices=remote.devices.filter(d=>plan.devices.some(v=>v.site===remote.id&&v.deviceId===d.id));
  const legacy=(await assign()).route.snapshot.expertPlan;
  assert.equal(legacy.cards[3].us[35],4000);
  assert.ok(legacy.cards.every(c=>!('fixedUs' in c)&&!('prefillFixedUs' in c)));
  upgradedLab=true;
  const upgraded=(await assign()).route.snapshot.expertPlan;
  assert.ok(upgraded.cards.every(c=>Number.isSafeInteger(c.fixedUs)&&Number.isSafeInteger(c.prefillFixedUs)));
  assert.equal((await assign(exactPlanner-1)).route.snapshot.expertPlan,undefined);
  assert.equal((await assign(exactPlanner,'other')).route.snapshot.expertPlan,undefined);
});

test('Flash workers acknowledge stage costs only on explicit refresh requests',async t=>{
  const [home,lab]=sitesFor('flash',5);
  const {manifestSha256}=home;
  const route=assembleFlash({manifestSha256,epoch:1,context:32768,relay:true},[home,lab]);
  const {session:{fingerprint}}=flashRoute(route.snapshot,route.options);
  const [socket,b]=duplexPair();
  t.after(()=>{socket.destroy();b.destroy();});
  const sent=[],queue=[{offered:true},{op:'refresh'},{op:'refresh',stageCosts:1},{op:'refresh',stageCosts:true},
    {op:'assign',route,fingerprint},{op:'load',fingerprint}];
  await receiveFlashAssignment({config:{site:'lab',coordinator:false,manifestSha256},id:'worker',
    inventory:lab,probe:async()=>({snapshot:lab}),state:import.meta.filename+'.unused',socket,read:socket,
    beat:Buffer.alloc(16),log(){},pricer:()=>undefined,put:async(_,msg)=>sent.push(msg),get:async()=>queue.shift()});
  assert.deepEqual(sent.filter(m=>m.inventory).map(m=>m.stageCosts),[undefined,undefined,1,undefined]);
});
