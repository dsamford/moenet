import test from 'node:test';
import assert from 'node:assert/strict';
import {duplexPair} from 'node:stream';
import {planFlashDistributed} from '../runtime/wan/flash-placement.mjs';
import {flashRoute} from '../runtime/wan/flash-runtime.mjs';
import {assembleFlash,validateFlashAssignment} from '../tools/flash-auto.mjs';
import {receiveFlashAssignment} from '../tools/flash-discovery.mjs';

const manifestSha256='e'.repeat(64),trial={manifestSha256,context:32768,epoch:1,rows:8,relay:true,
  links:{lab:{rttMs:1,upMbps:8000,downMbps:8000}}};
function rig(memory=[[96],[96,96]]) {
  const sites=memory.map((sizes,i)=>({id:['coordinator','lab','extra'][i],manifestSha256,
    devices:sizes.map((size,j)=>({id:'Vulkan'+j,pci:'0000:0'+(j+1)+':00.0',freeBytes:size*2**30,
      worker:i?{backend:'hip',arch:'gfx1201',expertIpc:true}:{backend:'cuda',arch:'sm_120'}}))}));
  // One dispatch per active device and a larger intercept only on layer 36.
  const cards=sites.flatMap(s=>s.devices.map(({id})=>({site:s.id,id,fixedUs:400,prefillFixedUs:600,
    us:[...Array(35).fill(1000),3000],prefillUs:[...Array(35).fill(2000),5000]})));
  const expertPlan={model:'flash',modelSha256:manifestSha256,cards,splits:[],splitCosts:1};
  return {sites,expertPlan};
}
function check(plan,{gen=0,prompt=0}={}) {
  const {layerCounts,expertCostMs,expertPrefillMs,expertServiceMs,networkEstimate}=plan;
  const last=layerCounts.length-1;
  assert.deepEqual(expertCostMs,layerCounts.map((n,i)=>(n*1000+400+(i===last?2000:0)+(i===1?gen:0))/1000));
  assert.deepEqual(expertPrefillMs,layerCounts.map((n,i)=>(n*2000+600+(i===last?3000:0)+(i===1?prompt:0))/1000));
  assert.deepEqual(expertServiceMs,expertPrefillMs);
  assert.ok(Math.abs(networkEstimate.roundMs-networkEstimate.linkMs-expertCostMs.reduce((sum,x)=>sum+x))<1e-9);
  assert.equal(networkEstimate.batchMs,Math.max(...expertPrefillMs));
}

test('Flash suffix pricing applies the selected width once after omitting a card',()=>{
  const {sites,expertPlan}=rig([[96],[96,1,96]]);
  const whole=planFlashDistributed({sites,expertPlan},trial);
  assert.equal(whole.devices.length,3);
  expertPlan.splits.push({site:'lab',from:'Vulkan0',to:'Vulkan2',layer:whole.devices[1].lastLayer,
    deltaUs:Array.from({length:15},(_,i)=>i===4?-300:40),prefillDeltaUs:Array(15).fill(-100)});
  const route=assembleFlash({...trial,expertPlan},sites);
  const {plan,session}=flashRoute(route.snapshot,route.options);
  assert.deepEqual(plan.expertMoves.map(m=>m.experts),[160]);
  check(plan,{gen:-300,prompt:-100});
  const again=validateFlashAssignment({site:'lab',coordinator:false,manifestSha256},sites[1],route);
  assert.equal(again.session.fingerprint,session.fingerprint);
});

test('Flash capacity-only cuts keep measured costs only with negotiated support',()=>{
  const {sites,expertPlan}=rig([[23],[101,106],[26]]);
  const options={...trial,links:{lab:trial.links.lab,extra:trial.links.lab}};
  const run=()=>planFlashDistributed({sites,expertPlan,context:1048576},options);
  const plan=run();
  assert.equal(plan.expertMoves.length,1);
  check(plan);
  // No price for the moved layer. The capacity fallback still binds the
  // per-card estimates to the actual cut, without inventing a split delta.
  expertPlan.splits.push({site:'lab',from:'Vulkan0',to:'Vulkan1',layer:1,deltaUs:Array(15).fill(500)});
  const fallback=run();
  assert.equal(fallback.expertMoves.length,1);
  check(fallback);
  expertPlan.splits=[];
  delete expertPlan.splitCosts;
  const legacy=run();
  assert.equal(legacy.expertCostMs,undefined);
  assert.deepEqual(legacy.expertMoves,planFlashDistributed({sites,context:1048576},options).expertMoves);
});

test('Flash capacity search prices links from the previous active GPU only',()=>{
  const {sites,expertPlan}=rig([[23],[75,1,69,67],[26]]);
  for(const card of expertPlan.cards) {
    card.us.fill(1000);
    card.prefillUs.fill(2000);
  }
  const run=()=>planFlashDistributed({sites,expertPlan,context:1048576},trial);
  const plain=run();
  assert.deepEqual(plain.layerCounts,[1,11,11,10,3]);
  assert.ok(plain.expertMoves.length);
  expertPlan.links=[{site:'lab',from:'Vulkan1',to:'Vulkan2',us:15000,prefillUs:15000}];
  const skipped=run();
  assert.deepEqual(skipped.layerCounts,plain.layerCounts);
  assert.deepEqual(skipped.expertPrefillMs,plain.expertPrefillMs);
  expertPlan.links[0].from='Vulkan0';
  const used=run();
  assert.notDeepEqual(used.layerCounts,plain.layerCounts);
  assert.equal(used.expertPrefillMs[2],used.expertServiceMs[2]+15);
});

test('exact Flash lists keep the dispatch and terminal costs on the final placement',()=>{
  const {sites,expertPlan}=rig();
  for(const d of sites[1].devices) Object.assign(d.worker,{expertPoolV1:true,path:'matrix',experts:'int8'});
  const tiles=Buffer.from(Array.from({length:256},(_,i)=>(i>>4)*17)),usage=Buffer.alloc(128);
  usage.writeUInt32LE(40e6,0);
  usage.writeUInt32LE(10e6,4);
  // Only the first tile is active. The fixed split moves one idle expert.
  const layer=24;
  expertPlan.exact={version:1,maxExperts:32,maxHelpers:1,rates:expertPlan.cards.map(()=>[500,100]),
    edges:[[1,2,1,1e6]],blocks:[{layer,tiles:tiles.toString('base64'),usage:usage.toString('base64')}],
    fixed:[{site:'lab',from:'Vulkan0',to:'Vulkan1',layer,ids:[400],jobs:0,distinct:0}]};
  const route=assembleFlash({...trial,expertPlan},sites);
  const {plan}=flashRoute(route.snapshot,route.options);
  assert.deepEqual(plan.expertMoves.map(m=>m.ids),[[400]]);
  check(plan);
});

test('Flash workers require the latest refresh to confirm both stage and split costs',async t=>{
  const {sites,expertPlan}=rig(),inventory=sites[1];
  const route=assembleFlash({...trial,expertPlan},sites);
  const {session:{fingerprint}}=flashRoute(route.snapshot,route.options);
  async function assign(...refreshes) {
    const [socket,peer]=duplexPair();
    t.after(()=>{socket.destroy();peer.destroy();});
    const queue=[{offered:true},...refreshes.map(options=>({op:'refresh',...options})),
      {op:'assign',route,fingerprint},{op:'load',fingerprint}];
    const sent=[];
    await receiveFlashAssignment({config:{site:'lab',coordinator:false,manifestSha256},id:'worker',
      inventory,probe:async()=>({snapshot:inventory}),state:import.meta.filename+'.unused',socket,read:socket,
      beat:Buffer.alloc(16),log(){},pricer:()=>undefined,put:async(_,msg)=>sent.push(msg),get:async()=>queue.shift()});
    return sent.filter(m=>m.inventory).map(m=>m.splitCosts);
  }
  const modern={stageCosts:1,splitCosts:1};
  assert.deepEqual(await assign({},{splitCosts:1},{...modern,splitCosts:true},modern),[undefined,undefined,undefined,undefined,1]);
  await assert.rejects(assign(modern,{stageCosts:1}),/Unnegotiated Flash split costs/);
  delete expertPlan.splitCosts;
  route.snapshot.expertPlan=expertPlan;
  await assign({stageCosts:1});
  expertPlan.splits.push({site:'lab',from:'Vulkan0',to:'Vulkan1',layer:1,deltaUs:Array(15).fill(200)});
  await assert.rejects(assign({stageCosts:1}),/Unnegotiated Flash split costs/);
});
