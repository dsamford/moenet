import test from 'node:test';
import assert from 'node:assert/strict';
import {routed} from '../runtime/wan/network.mjs';
import {flashRouted} from '../runtime/wan/flash-model.mjs';
import {compileResidentPlan,priceRoster} from '../tools/resident-planner.mjs';
import {validateExpertPlan} from '../runtime/wan/resident-experts.mjs';
import {exactExpertBytes,exactLayout} from '../runtime/wan/resident-exact.mjs';

const sha='c'.repeat(64),MiB=2**20;
const edge=(to,latencyUs=5)=>({site:'lab',from:'Vulkan0',to:'Vulkan'+to,bandwidthGBps:35,latencyUs,split:true});
const cfg={inexact:true,modelSha256:sha,cards:[0,1,2].map(i=>({site:'lab',id:'Vulkan'+i,memoryGBps:600,computeTops:50})),
  links:[edge(1),edge(2)],exact:{maxExperts:256,maxHelpers:2}};
function devices() {
  return cfg.cards.map(({site,id},i)=>({site,id,nanoSplit:true,firstLayer:i?i+2:1,lastLayer:i+2,spareBytes:4*2**30,
    worker:{backend:['hip','cuda','sycl'][i],arch:'test',path:'matrix',experts:'int8',expertPoolV1:true}}));
}
function profile(model,uniform=false) {
  const rows=1,count=512,phase='verify';
  const bin=()=>Array(512).fill(0);
  const entries=model==='nano'?routed:flashRouted;
  return {kind:'moenet-expert-stats-v1',model:'mistral-5-'+model+'-mxfp4',modelSha256:sha,runId:'7'.repeat(32),
    backend:'hip',device:0,arch:'gfx1201',path:'matrix',overlap:false,complete:true,droppedBatches:0,pairs:false,
    batches:[{phase,rows,count,rolledBackRows:0}],blocks:entries.slice(0,2).map(block=>{
      const activationCounts=bin(),batchMinCounts=bin(),batchMaxCounts=bin();
      for(let j=0;j<count;j++) {
        const ids=Array.from({length:10},(_,k)=>uniform?(j+k)%512:2*k);
        for(const id of ids) activationCounts[id]++;
        batchMinCounts[Math.min(...ids)]++;
        batchMaxCounts[Math.max(...ids)]++;
      }
      return {phase,rows,count,block,selections:count*10,distinctExpertSum:count*10,activationCounts,
        batchPresence:[...activationCounts],batchMinCounts,batchMaxCounts,rowMaxCounts:[...batchMaxCounts],
        helperBatches:0,helperRows:0,helperSelections:0};
    })};
}

for(const model of ['nano','flash']) {
  const bytes=exactExpertBytes(model);
  test(model+' only accepts an explicit boolean for inexact and filters automatic mixed helpers',()=>{
    const p=profile(model),cards=devices();
    cards[0].spareBytes=-1;
    const compile=inexact=>compileResidentPlan(model,{...cfg,inexact},[p]);
    for(const v of [null,1,'true',{}]) {
      assert.throws(()=>compile(v),/settings/);
      assert.throws(()=>validateExpertPlan({...compile(false),inexact:v},model,sha),/costs/);
    }
    for(const v of [false,undefined]) {
      const plan=compile(v);
      assert.equal(Object.hasOwn(plan,'inexact'),false);
      assert.equal(exactLayout({model,cards,plan}).fits,false);
    }
    const result=exactLayout({model,cards,plan:compile(true)});
    assert.ok(result.fits&&result.moves.length>0&&result.moves.every(m=>m.inexact===true));
  });
  test(model+' frees space on a helper through a second local placement only when necessary',()=>{
    const cards=devices(),count=224,links=[edge(1),{...edge(2),from:'Vulkan1'}];
    cards[0].lastLayer=1;
    cards[1].firstLayer=cards[1].lastLayer=2;
    cards[0].spareBytes=528*MiB-count*bytes;
    cards[1].spareBytes=600*MiB; // too little for one tile after margin + IPC
    cards[2].spareBytes=528*MiB+count*bytes;
    const run=connections=>exactLayout({model,cards,plan:compileResidentPlan(model,
      {...cfg,links:connections,exact:{maxExperts:count,maxHelpers:1}},[profile(model)])});
    const placed=run(links);
    assert.ok(placed.fits);
    assert.deepEqual(placed.moves.map(m=>[m.from,m.to,m.layer,m.experts]),[
      ['Vulkan0','Vulkan1',1,count],['Vulkan1','Vulkan2',2,count]]);
    assert.deepEqual(placed.ipc,[16*MiB,32*MiB,16*MiB]);
    assert.deepEqual(placed.deltas,[-count*bytes,0,count*bytes]);
    assert.deepEqual(run(links),placed);
    assert.deepEqual(run([...links,edge(2)]).moves.map(m=>m.to),['Vulkan2']);
    cards[2].spareBytes--;
    assert.equal(run(links).fits,false);
    assert.equal(run([edge(1),{...edge(0),from:'Vulkan1'}]).fits,false);
  });
  test(model+' bounds exact native launch text per owner across many banks',()=>{
    const cards=devices(),p=profile(model),entries=model==='nano'?routed:flashRouted;
    p.blocks=entries.slice(0,17).map(block=>({...p.blocks[0],block}));
    const plan=compileResidentPlan(model,{...cfg,links:[edge(1)],exact:true},[p]);
    cards[0].lastLayer=17;
    cards[1].firstLayer=cards[1].lastLayer=18;
    cards[2].firstLayer=cards[2].lastLayer=19;
    cards[1].spareBytes=528*MiB+17*480*bytes;
    cards[0].spareBytes=528*MiB-15*480*bytes;
    assert.ok(exactLayout({model,cards,plan}).fits);
    cards[0].spareBytes=528*MiB-17*480*bytes;
    assert.equal(exactLayout({model,cards,plan}).fits,false);
    plan.exact.fixed=p.blocks.map((_,i)=>({site:'lab',from:'Vulkan0',to:'Vulkan1',layer:i+1,
      ids:Array.from({length:480},(_,j)=>j+32),jobs:0,distinct:0}));
    assert.equal(exactLayout({model,cards,plan}).fits,false);
  });
  test(model+' selects rare IDs, shares two helpers and reserves a single scratch area per directed pair',()=>{
    const cards=devices(),plan=compileResidentPlan(model,cfg,[profile(model)]);
    cards[0].spareBytes=544*MiB-256*bytes;
    cards[1].spareBytes=cards[2].spareBytes=528*MiB+128*bytes;
    const run=()=>exactLayout({model,cards,plan});
    const r=run();
    assert.equal(r.fits,true);
    assert.deepEqual(r.ipc,[32*MiB,16*MiB,16*MiB]);
    assert.deepEqual(r.deltas,[-bytes*256,bytes*128,bytes*128]);
    assert.equal(r.moves.length,2);
    const ids=r.moves.flatMap(m=>m.ids);
    assert.equal(new Set(ids).size,256);
    assert.ok(ids.includes(1)&&ids.every(id=>id>=20||id%2));
    assert.deepEqual(run(),r);
    cards[2].spareBytes--;
    assert.equal(run().fits,false);
    cards[2].spareBytes++;
    plan.exact.maxHelpers=1;
    assert.equal(run().fits,false);
  });
  test(model+' prices hardware, link cost and held capacity before adding an optional split',()=>{
    const cards=devices(),p=profile(model,true);
    const run=links=>exactLayout({model,cards,plan:compileResidentPlan(model,{...cfg,links},[p])});
    const r=run([edge(1,20000),edge(2,0)]);
    assert.ok(r.fits&&r.moves.length>0&&r.moves.every(m=>m.to==='Vulkan2'));
    assert.equal(r.ipc[2],16*MiB);
    assert.equal(r.moves.length,2);
    assert.deepEqual(run([edge(2,20000)]).moves,[]);
    const slow=structuredClone(cfg);
    slow.cards[2].computeTops=.0001;
    slow.cards[1].memoryGBps=0.1;
    assert.deepEqual(exactLayout({model,cards,plan:compileResidentPlan(model,slow,[p])}).moves,[]);
  });
  test(model+' checks a fixed map, rebinds the one-site alias and refuses unpriced helpers or altered demand',()=>{
    const m={site:'lab',from:'Vulkan0',to:'Vulkan2',layer:1,ids:[1,3,7,15]};
    const p=profile(model),compile=fixed=>compileResidentPlan(model,{...cfg,exact:{fixed}},[p]);
    const plan=compile([m]),source={plan,bindings:cfg.cards};
    const cards=devices();
    const r=priceRoster(source,sha,[{id:'lab',devices:[cards[2],cards[0]]}],{single:'lab'});
    assert.deepEqual(r.exact.edges,[[1,0,5,35]]);
    assert.equal(r.exact.fixed[0].site,'remote');
    assert.throws(()=>priceRoster(source,sha,[{id:'lab',devices:cards.slice(0,2)}]),/fixed/);
    assert.deepEqual(exactLayout({model,cards,plan}).moves[0].ids,m.ids);
    for(const bad of [{ids:[1,1]},{ids:[7,5]},{ids:[-1]},{ids:[0,512]},{to:'Vulkan9'},{layer:3}])
      assert.throws(()=>compile([{...m,...bad}]),/exact/);
    assert.throws(()=>compile([m,{...m,to:'Vulkan1'}]),/duplicate/);
    for(const edit of [x=>x.fixed[0].path='x',x=>x.edges[0][2]=-1,x=>x.blocks[0].tiles='',
      x=>x.rates[0][0]=0,x=>x.blocks[0].usage=Buffer.alloc(128).toString('base64')]) {
      const bad=structuredClone(plan);edit(bad.exact);
      assert.throws(()=>validateExpertPlan(bad,model,sha),/exact/);
    }
  });
}
