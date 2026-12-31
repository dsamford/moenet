import test from 'node:test';
import assert from 'node:assert/strict';
import {routed} from '../runtime/wan/network.mjs';
import {flashRouted} from '../runtime/wan/flash-model.mjs';
import {compileResidentPlan} from '../tools/resident-planner.mjs';
import {exactExpertBytes,exactLayout} from '../runtime/wan/resident-exact.mjs';

const modelSha256='a'.repeat(64),site='lab',rows=8,count=512,phase='prefill';
const id=i=>'Vulkan'+i;
const move=(owner,helper,n,active)=>({site,from:id(owner),to:id(helper),layer:owner+1,
  ids:Array.from({length:n},(_,k)=>k<active?k:10+k-active)});

// All rows of a batch use the same ten experts. For fixed layouts these
// are IDs 0..9. For automatic placement rotate them for equal popularity.
function profile(model,rotate,layers) {
  const bins=()=>Array(512).fill(0);
  const batchPresence=bins(),batchMinCounts=bins(),batchMaxCounts=bins();
  for(let i=0;i<count;i++) {
    const ids=Array.from({length:10},(_,k)=>rotate?(i+k)%512:k);
    for(const n of ids) batchPresence[n]++;
    batchMinCounts[Math.min(...ids)]++;
    batchMaxCounts[Math.max(...ids)]++;
  }
  const native=model==='nano'?routed:flashRouted;
  const blocks=native.slice(0,layers).map(block=>({block,phase,rows,count,batchPresence,batchMinCounts,batchMaxCounts,
    activationCounts:batchPresence.map(n=>n*rows),rowMaxCounts:batchMaxCounts.map(n=>n*rows),
    selections:count*rows*10,distinctExpertSum:count*10,helperBatches:0,helperRows:0,helperSelections:0}));
  return {kind:'moenet-expert-stats-v1',model:'mistral-5-'+model+'-mxfp4',modelSha256,runId:'1'.repeat(32),
    backend:'hip',device:0,arch:'gfx1201',path:'matrix',overlap:false,complete:true,droppedBatches:0,pairs:false,
    batches:[{phase,rows,count,rolledBackRows:0}],blocks};
}

function layout(model,baseByDevice,edges,{fixed,shortOwner,backend='hip',spare={},diagnostics}={}) {
  // Memory-bound at 20 us per distinct expert. Eight jobs per active
  // expert transfer in 1 us. The common outgoing tensor adds < 0.5 us.
  const memoryGBps=exactExpertBytes(model)/(20*1000),latent=model==='nano'?768:1536;
  const bandwidthGBps=4*rows*(3*latent+2)/1000;
  const links=edges.map(([from,to,latencyUs=1])=>({site,from:id(from),to:id(to),latencyUs,bandwidthGBps,split:true}));
  const prices=baseByDevice.map((baseMs,i)=>({site,id:id(i),baseMs,memoryGBps,computeTops:50}));
  const cards=prices.map(({site,id},i)=>({site,id,nanoSplit:true,firstLayer:i+1,lastLayer:i+1,spareBytes:8*2**30,
    worker:{backend,arch:backend==='hip'?'gfx1201':'sm_120',path:'matrix',experts:'int8',expertPoolV1:true}}));
  for(const i of [shortOwner].flat()) if(i!==undefined) cards[i].spareBytes=528*2**20-256*exactExpertBytes(model);
  for(const [i,bytes] of Object.entries(spare)) cards[i].spareBytes=bytes;
  const layers=Math.max(2,...edges.map(([from])=>from+1));
  const plan=compileResidentPlan(model,{modelSha256,cards:prices,links,
    exact:{maxExperts:256,maxHelpers:1,fixed}},[profile(model,!fixed,layers)]);
  const result=exactLayout({model,cards,plan,diagnostics});
  assert.equal(result.fits,true);
  return result;
}

for(const model of ['nano','flash']) {
  test(model+' avoids a second HIP owner even with idle service capacity and preserves other backends',()=>{
    const edges=[[0,2],[1,2]];
    const r=layout(model,[.5,.5,0],edges);
    assert.equal(r.moves.length,1);
    assert.equal(layout(model,[.5,.5,0],edges,{backend:'cuda'}).moves.length,2);
    const alternate=layout(model,[.5,.5,0,0],[...edges,[1,3,5]]);
    assert.deepEqual(alternate.moves.map(m=>m.to),[id(2),id(3)]);
  });
  test(model+' can still fit two mandatory owners on a single HIP helper',()=>{
    const r=layout(model,[.5,.5,0],[[0,2],[1,2]],{shortOwner:[0,1]});
    assert.deepEqual(r.moves.map(m=>[m.from,m.to,m.experts]),[[id(0),id(2),256],[id(1),id(2),256]]);
  });
  test(model+' charges two owners to one helper without charging their serial rounds twice',()=>{
    const r=layout(model,[0,0,0],[[0,2],[1,2]],{fixed:[move(0,2,128,4),move(1,2,256,6)]});
    assert.equal(r.deltas[2],384*exactExpertBytes(model));
    // 6+4 and 4+6 active experts both take 120 us on the critical path,
    // down from 200. The two links cost 5 and 7 us including latency.
    assert.deepEqual(r.costUs,[-75,-73,0]);
    assert.deepEqual(r.prefillUs,[-75,-73,0]);
    assert.deepEqual(r.serviceDeltaUs,[-80,-120,200]);
  });
  test(model+' a mandatory HIP share leaves the other owner on its slower available helper',()=>{
    const r=layout(model,[.5,.5,.5,0,0],[[0,3],[1,3],[1,4,25],[2,3]],
      {shortOwner:[0,1,2],spare:{3:16*2**30}});
    assert.deepEqual(r.moves.map(m=>[m.from,m.to]),[[id(0),id(3)],[id(1),id(4)],[id(2),id(3)]]);
  });
  test(model+' HIP retry can make room on an unused helper instead of a third direct share',()=>{
    // 0 and 1 must share 4. Card 2 could share it too, but 3 can
    // accommodate it by first giving some of its own layer to 5.
    const r=layout(model,[.5,.5,.5,.5,0,0],[[0,4],[1,4],[2,4],[2,3,5],[3,4],[3,5,10]],
      {shortOwner:[0,1,2],spare:{3:544*2**20,4:16*2**30}});
    assert.deepEqual(r.moves.map(m=>[m.from,m.to]),
      [[id(0),id(4)],[id(1),id(4)],[id(2),id(3)],[id(3),id(5)]]);
  });
  test(model+' HIP retry keeps the original fit if greedy preference strands a later owner',()=>{
    // If owner 1 takes helper 4, owner 2 cannot place any experts.
    const r=layout(model,[.5,.5,.5,0,0],[[0,3],[1,3],[1,4,25],[2,4]],
      {shortOwner:[0,1,2],spare:{4:528*2**20+256*exactExpertBytes(model)}});
    assert.deepEqual(r.moves.map(m=>[m.from,m.to]),[[id(0),id(3)],[id(1),id(3)],[id(2),id(4)]]);
  });
  test(model+' optional HIP diagnostic measures one skipped saving without changing placement or prices',()=>{
    const edges=[[0,2],[1,2]],costs=[.5,.5,0];
    const baseline=layout(model,costs,edges),unrestricted=layout(model,costs,edges,{backend:'cuda'});
    const {hipDiagnostics,...observed}=layout(model,costs,edges,{diagnostics:true});
    assert.deepEqual(observed,baseline);
    assert.ok(unrestricted.costUs[1]<0);
    assert.deepEqual(hipDiagnostics,{blockedOwners:1,bestSingleSavingUs:-unrestricted.costUs[1]});
    const fixed=[move(0,2,128,4),move(1,2,256,6)];
    assert.deepEqual(layout(model,costs,edges,{fixed,diagnostics:true}).hipDiagnostics,
      {blockedOwners:0,bestSingleSavingUs:0});
  });

  test(model+' combines incoming and retained work when a helper itself delegates',()=>{
    const r=layout(model,[0,0,0],[[0,1],[1,2]],{fixed:[move(0,1,128,4),move(1,2,256,6)]});
    // GPU 1 takes four experts from GPU 0, delegates six of its own and
    // retains four. Its wait for GPU 2 is elapsed time, not GPU work.
    assert.deepEqual(r.serviceDeltaUs,[-80,-40,120]);
    assert.deepEqual(r.prefillUs,[-75,-73,0]);
    assert.deepEqual(r.costUs,[-75,-73,0]);
  });

  test(model+' reserves inactive experts without counting helper work',()=>{
    const r=layout(model,[0,0],[[0,1]],{fixed:[move(0,1,128,0)]});
    assert.equal(r.deltas[1],128*exactExpertBytes(model));
    assert.ok(r.ipc[1]>0);
    assert.deepEqual(r.serviceDeltaUs,[0,0]);
  });

  test(model+' prefers a less contended helper even when its link is slower',()=>{
    // Two 300 us owners, two 200 us helpers. A 256-ID half costs 100 us.
    // Both owners prefer GPU 2 in isolation, but together exceed its room.
    const r=layout(model,[.1,.1,0,0],[[0,2],[1,2],[1,3,2]]);
    assert.deepEqual(r.moves.map(m=>[m.from,m.to,m.experts]),[[id(0),id(2),256],[id(1),id(3),256]]);
    assert.deepEqual(r.serviceDeltaUs,[-100,-100,100,100]);
  });

  test(model+' skips an optional split that would overload a full helper',()=>{
    // Both GPUs already perform 200 us of useful work per prompt batch.
    // Point the offer backwards so it cannot also price a layer handoff.
    const r=layout(model,[0,0],[[1,0]]);
    assert.equal(r.moves.length,0);
    assert.deepEqual(r.serviceDeltaUs,[0,0]);
  });

  test(model+' still permits a busy helper when the layer cannot otherwise fit',()=>{
    // GPU 1 must delegate 256 experts to fit with the runtime and IPC reserves.
    const r=layout(model,[0,0],[[1,0]],{shortOwner:1});
    assert.equal(r.moves.length,1);
    assert.equal(r.moves[0].experts,256);
    assert.deepEqual(r.serviceDeltaUs,[100,-100]);
  });
}
