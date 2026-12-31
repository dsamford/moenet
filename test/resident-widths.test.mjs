import test from 'node:test';
import assert from 'node:assert/strict';
import {deflateRawSync,inflateRawSync} from 'node:zlib';
import {routed} from '../runtime/wan/network.mjs';
import {flashRouted} from '../runtime/wan/flash-model.mjs';
import {compileResidentPlan,priceRoster} from '../tools/resident-planner.mjs';
import {exactLayout,exactExpertBytes} from '../runtime/wan/resident-exact.mjs';
import {validateExpertPlan} from '../runtime/wan/resident-experts.mjs';

const digest='a'.repeat(64),site='lab';
function snapshot(model,suffix=false) {
  const block=model==='flash'?flashRouted[0]:routed[0];
  // Ten active IDs per row, shared across all rows of each batch. The
  // fixed helper holds IDs 0..9. At verify width 1 the helper does all
  // the work. At width 2 the same owner does all of it.
  const blocks=[['verify',1,20,10],['verify',2,20,0],['prefill',8,60,5],['prefill',16,20,8]]
    .map(([phase,rows,count,hits])=>{
      const ids=Array.from({length:10},(_,i)=>i<hits?(suffix?480:0)+i:i+10).sort((a,b)=>a-b);
      const histogram=selected=>Array.from({length:512},(_,k)=>selected.includes(k)?count:0);
      const batchPresence=histogram(ids),batchMaxCounts=histogram([ids.at(-1)]);
      return {phase,rows,count,block,batchPresence,batchMinCounts:histogram([ids[0]]),batchMaxCounts,
        activationCounts:batchPresence.map(n=>n*rows),rowMaxCounts:batchMaxCounts.map(n=>n*rows),
        selections:count*rows*10,distinctExpertSum:count*10,helperBatches:0,helperRows:0,helperSelections:0};
    });
  return {kind:'moenet-expert-stats-v1',model:'mistral-5-'+model+'-mxfp4',modelSha256:digest,
    runId:'3'.repeat(32),backend:'hip',device:0,arch:'gfx1201',path:'matrix',overlap:false,
    complete:true,droppedBatches:0,pairs:false,blocks,
    batches:blocks.map(({phase,rows,count})=>({phase,rows,count,rolledBackRows:0}))};
}
function setup(model,jobUs=0) {
  const bytes=exactExpertBytes(model);
  const cards=[0,1].map(i=>({site,id:'Vulkan'+i,memoryGBps:bytes/20000,
    computeTops:jobUs?bytes*(64/17)/1e6/jobUs:500}));
  const devices=cards.map(({site,id},i)=>({site,id,firstLayer:i+1,lastLayer:i+1,spareBytes:4*2**30,nanoSplit:true,
    worker:{backend:'hip',path:'matrix',experts:'int8',expertPoolV1:true,arch:'gfx1201'}}));
  const link={site,from:cards[0].id,to:cards[1].id};
  const settings={cards,modelSha256:digest,links:[{...link,latencyUs:0,bandwidthGBps:1e6,split:true}],
    exact:{fixed:[{...link,layer:1,ids:Array.from({length:10},(_,i)=>i)}]}};
  const reference=[],byRows=new Map();
  const plan=compileResidentPlan(model,settings,[snapshot(model)],reference,[],byRows);
  const priced=(rows,measured=devices,options)=>priceRoster({plan,bindings:cards,reference,byRows},digest,
    [{id:site,devices:measured}],{rows,...options});
  const layout=p=>exactLayout({model,cards:devices,plan:JSON.parse(JSON.stringify(p))});
  return {plan,devices,priced,layout};
}

function suffixPrices(model,profile,cardCount=2,minBatches=20) {
  const cards=Array.from({length:cardCount},(_,i)=>({site,id:'Vulkan'+i,
    memoryGBps:exactExpertBytes(model)/20000,computeTops:exactExpertBytes(model)*(64/17)/3e6}));
  const links=cards.slice(1).map(({id})=>({site,from:cards[0].id,to:id,latencyUs:12,bandwidthGBps:.004,split:true}));
  const settings={modelSha256:digest,cards,links,minBatches};
  const reference=[],poolSplits=[],byRows=new Map();
  const plan=compileResidentPlan(model,settings,[profile],reference,poolSplits,byRows);
  return (pool,options)=>{
    const worker={backend:'hip',arch:'gfx1201',path:'matrix',experts:'int8',expertPoolV1:pool};
    return priceRoster({plan,bindings:cards,reference,poolSplits,byRows},digest,
      [{id:site,devices:cards.map(c=>({...c,worker:{...worker}}))}],options);
  };
}

test('oversize Flash suffix phase costs fall back to the original public prices',()=>{
  const p=snapshot('flash',true);
  p.blocks=flashRouted.flatMap(block=>p.blocks.map(b=>({...b,block})));
  const price=suffixPrices('flash',p,7),messages=[];
  const plan=price(false,{rows:8,verifyRows:1,phaseCosts:true,log:s=>messages.push(s)});
  assert.deepEqual(plan,price(false,{rows:8}));
  assert.match(messages[0],/original resident prices/);
  assert.equal(plan.splits.length,6*36);
});
test('Flash checks each transmitted width against the frame limit even when the combined table is too large',()=>{
  const p=snapshot('flash');
  p.blocks=flashRouted.flatMap(block=>p.blocks.map(b=>({...b,block})));
  const cards=Array.from({length:13},(_,i)=>({site,id:'Vulkan'+i+'x'.repeat(70),
    memoryGBps:exactExpertBytes('flash')/20000,computeTops:500}));
  const links=cards.flatMap(a=>cards.filter(b=>a!==b).map(b=>({site,from:a.id,to:b.id,
    latencyUs:0,bandwidthGBps:1e6,split:true}))).slice(0,120);
  const settings={cards,links,modelSha256:digest,exact:true},byRows=new Map();
  assert.throws(()=>compileResidentPlan('flash',settings,[p]),/48000/);
  const plan=compileResidentPlan('flash',settings,[p],[],[],byRows);
  for(const rows of [8,16]) {
    const selected=priceRoster({plan,bindings:cards,byRows},digest,[{id:site,devices:cards}],{rows});
    assert.ok(Buffer.byteLength(JSON.stringify(selected))<=48000);
    assert.deepEqual(selected.exact.shapes.filter(s=>s.phase==='prefill').map(s=>s.rows),[rows]);
  }
});
for(const model of ['nano','flash']) {
  test(model+' uses matching verification and prompt widths for both suffix kernels',()=>{
    const data=snapshot(model,true),price=suffixPrices(model,data);
    const only=widths=>suffixPrices(model,{...data,blocks:data.blocks.filter(b=>widths.includes(b.rows)),
      batches:data.batches.filter(b=>widths.includes(b.rows))});
    const prompt=only([16]),verify=only([2]),mix=only([1,2]);
    for(const pool of [false,true]) {
      const original=price(pool,{rows:16});
      assert.equal(original.cards[0].prefillUs,undefined);
      for(const [verifyRows,expected] of [[2,verify],[0,mix]]) {
        const gen=expected(pool),pre=prompt(pool);
        const p=price(pool,{phaseCosts:true,rows:16,verifyRows});
        assert.deepEqual(p.cards[0].us,gen.cards[0].us);
        assert.deepEqual(p.cards[0].prefillUs,pre.cards[0].us);
        assert.equal(p.links[0].us,gen.links[0].us);
        assert.equal(p.links[0].prefillUs,pre.links[0].us);
        assert.deepEqual(p.splits[0].deltaUs,gen.splits[0].deltaUs);
        assert.deepEqual(p.splits[0].prefillDeltaUs,pre.splits[0].deltaUs);
        assert.notDeepEqual(p.splits[0].deltaUs,p.splits[0].prefillDeltaUs);
      }
      for(const opts of [{rows:16,verifyRows:5},{rows:4,verifyRows:2},{rows:16}])
        assert.deepEqual(price(pool,{phaseCosts:true,...opts}),original);
      assert.deepEqual(price(pool,{rows:16,verifyRows:2}),original);
    }
    const opts={phaseCosts:true,rows:16,verifyRows:2};
    assert.notDeepEqual(price(true,opts).splits,price(false,opts).splits);
    // The 60 prefill batches pass the threshold but neither verification
    // width does. A single-phase sample cannot set a new generation price.
    const sparse=suffixPrices(model,data,2,21);
    assert.deepEqual(sparse(true,{phaseCosts:true,rows:8,verifyRows:0}),sparse(true,{rows:8}));
  });

  test(model+' exact maps preserve approved IDs when narrowing observed verification widths',()=>{
    const {priced}=setup(model);
    const fixed=priced(8,undefined,{phaseCosts:true,verifyRows:2});
    assert.deepEqual(fixed.exact.shapes.map(s=>s.rows).sort((a,b)=>a-b),[2,8]);
    assert.deepEqual(fixed.exact.fixed[0].ids,priced(8).exact.fixed[0].ids);
    assert.deepEqual(priced(8,undefined,{phaseCosts:true,verifyRows:0}),priced(8));
    assert.deepEqual(priced(8,undefined,{phaseCosts:true,verifyRows:3}),priced(8));
  });

  test(model+' prices the slower branch per width before averaging observations by phase',()=>{
    const {plan,priced,layout}=setup(model);
    assert.equal(plan.exact.version,2);
    const r=layout(plan);
    // The 1:1 verify mix saves zero time. max(mean) would claim 100 us.
    // The 3:1 prefill mix saves (3*100+40)/4 us on the critical path.
    assert.deepEqual(r.costUs,[0,0]);
    assert.deepEqual(r.prefillUs,[-85,0]);
    assert.deepEqual(r.serviceDeltaUs,[-115,115]);
    for(const [rows,duration,busy] of [[8,-100,100],[16,-40,160],[4,-85,115]]) {
      const result=layout(priced(rows));
      assert.deepEqual(result.costUs,[0,0]);
      assert.deepEqual(result.prefillUs,[duration,0]);
      assert.deepEqual(result.serviceDeltaUs,[-busy,busy]);
      assert.deepEqual(result.moves,r.moves);
    }
  });

  test(model+' uses separate roofline costs for prefill and verify and counts measured residual once',()=>{
    const {priced,layout,devices}=setup(model,3);
    const p=priced(16,devices.map(d=>({...d,layerMs:0.6})));
    // 20 us per distinct weight, 3 us per job. Verification is bound
    // by reads, 16-row prefill by compute. 120 us of other work remain.
    assert.equal(p.cards[0].us[0],320);
    assert.equal(p.cards[0].prefillUs[0],600);
    assert.deepEqual(layout(p).serviceDeltaUs,[-384,384]);
    assert.deepEqual(layout(p).prefillUs,[-96,0]);
    assert.deepEqual(layout(p).costUs,[0,0]);
  });

  test(model+' rejects inconsistent width metadata, usage vectors and oversized or trailing compressed input',()=>{
    const {plan}=setup(model);
    assert.doesNotThrow(()=>validateExpertPlan(plan,model,digest));
    for(const alter of [
      x=>x.shapes[1]={...x.shapes[0]},
      x=>x.shapes[0].count=0,
      x=>x.shapes[0].rows=7,
      x=>x.fixed[0].jobs.pop(),
      x=>x.fixed[0].distinct[0]=-1,
      x=>x.blocks[0].usage=Buffer.concat([Buffer.from(x.blocks[0].usage,'base64'),Buffer.alloc(1)]).toString('base64'),
      x=>x.blocks[0].usage=deflateRawSync(Buffer.alloc(128*x.shapes.length+1)).toString('base64'),
      x=>{
        const data=inflateRawSync(Buffer.from(x.blocks[0].usage,'base64'));
        data.writeUInt32LE(300000000,128);
        x.blocks[0].usage=deflateRawSync(data).toString('base64');
      }]) {
      const bad=structuredClone(plan);
      validateExpertPlan(bad,model,digest);
      alter(bad.exact);
      assert.throws(()=>validateExpertPlan(bad,model,digest),/Invalid exact/);
    }
  });
}
