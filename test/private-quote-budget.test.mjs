import test from 'node:test';
import assert from 'node:assert/strict';
import {choosePrivateFlash} from '../runtime/wan/private-search.mjs';
import {budget} from '../runtime/wan/flash-private-plan.mjs';
import {choosePrivateNano} from '../runtime/wan/nano-private-search.mjs';
import {gpuModel} from '../runtime/wan/gpu-model.mjs';
import {runtimeReserve} from '../runtime/wan/gpu-cards.mjs';
import {gpuPlan} from '../tools/gpu-plan.mjs';
import {privateQuotes} from '../runtime/wan/private-quotes.mjs';
import {maxSessionSplits,priceCounts} from '../runtime/wan/private-prices.mjs';

const GiB=2**30,worker='1234567890abcdef';
const card=(index,backend='hip')=>({id:'Vulkan'+index,freeBytes:64*GiB,layerMs:1,nanoSplit:true,
  pci:'0000:0'+(index+1)+':00.0',worker:{backend,index,arch:backend==='hip'?'gfx1201':'sm_120',
    expertIpc:true,expertPoolV1:true,path:'matrix',experts:'int8'}});

// The first remote card is 128 MiB short. It alone has a measured
// outgoing link. Earlier queries cover different layers/owners.
async function fixture(model,previous,{warm=false,tight=true}={}) {
  const flash=model==='flash',layers=flash?36:28,n=flash?5:6;
  const modelSha256=flash?'a'.repeat(64):gpuModel('mxfp4').sha256;
  const home=card(0,'cuda'),probe=Array.from({length:n},(_,i)=>card(i));
  const slots=new Map(),logs=[];
  const cache=id=>{
    if(!slots.has(id)) slots.set(id,{whole:new Map(),splits:new Map()});
    return slots.get(id);
  };
  const shapes=[{phase:'verify',rows:flash?4:5,share:1},{phase:'prefill',rows:flash?8:16,share:1}];
  let asked=0;
  function ask(site,q) {
    asked+=q.splits.length;
    return {version:1,modelSha256,shapes,
      whole:q.cards.map(card=>({card,us:Array.from({length:layers},()=>[500,1000])})),
      splits:q.splits.map(s=>s.from==='Vulkan0'&&s.helpers.length===1&&s.helpers[0][1]===(flash?128:256)?
        {sets:[s.layer.toString(16).padStart(64,'0')],us:[[501,465,25],[1001,950,50]]}:null)};
  }
  const hooks={cache,ask,log:line=>logs.push(line),priced:()=>true};
  let run;
  if(flash) {
    const sites=[{id:'home',devices:[home]},{id:worker,devices:probe}];
    const settings={context:32768,rollback:7,mtp:true,returnHead:true,scratchBytes:GiB};
    for(const [i,d] of [home,...probe].entries())
      d.freeBytes=budget(d,i*6,(i+1)*6,settings,!i).estimatedVramBytes+(tight&&i===1?-.125:2)*GiB;
    run=()=>choosePrivateFlash({sites,modelSha256,...hooks});
  } else {
    const devices=[home,...probe],layers={localCards:1,localTo:10,remoteFrom:10};
    const options={tokens:16384,outputCap:4096,profile:'mxfp4',rows:16,draftMode:'fixed',devices,layers};
    const sizes=gpuPlan(16384,n,'mxfp4',[10,3,3,3,3,3,3],4096,16,'fixed',false,
      devices.map(d=>runtimeReserve(d.worker)),undefined,layers).sites.linux.gpus;
    for(const [i,d] of probe.entries())
      d.vramLimitBytes=sizes[i].estimatedVramBytes+(tight&&i===0?-128:1490)*2**20;
    run=()=>choosePrivateNano({worker,options,...hooks});
  }
  const splits=[];
  if(warm) splits.push({from:'Vulkan0',layer:flash?7:11,helpers:[['Vulkan1',flash?128:256]]});
  for(let layer=layers;layer>0&&splits.length<previous;layer--) for(const {id:from} of probe)
    if(from!=='Vulkan0'||layer>14) for(const {id:to} of probe) if(to!==from)
      for(const count of priceCounts) splits.push({layer,from,helpers:[[to,count]]});
  if(previous) await privateQuotes({model,modelSha256,site:worker,probe,splits:splits.slice(0,previous),cache,ask});
  assert.equal(cache(worker).splits.size,previous);
  asked=0;
  return {run,logs,asked:()=>asked};
}

test('Flash can spend remaining quote capacity on mandatory relief after 1600 earlier questions',async()=>{
  const {run,logs,asked}=await fixture('flash',1600);
  const result=await run();
  assert.equal(result.route.moves.length,1);
  assert.ok(asked()>0&&asked()<=maxSessionSplits-1600);
  assert.equal(result.quoteBudget,undefined);
  assert.deepEqual(logs,[]);
});

for(const model of ['nano','flash']) {
  function check(value,logs) {
    assert.equal(value.quoteBudget.limitedSites,1);
    assert.equal(value.quoteBudget.limitPerSite,maxSessionSplits);
    assert.ok(value.quoteBudget.skippedAttempts>0);
    assert.equal(logs.length,1);
    assert.match(logs[0],/quote limit/i);
    assert.doesNotMatch(JSON.stringify([logs,value.quoteBudget]),/Vulkan|1234567890abcdef|[a-f0-9]{64}/);
  }

  test(model+' distinguishes a truncated private search from insufficient capacity',async()=>{
    const {run,logs,asked}=await fixture(model,maxSessionSplits);
    await assert.rejects(run(),error=>{
      assert.equal(error.code,model==='flash'?'PRIVATE_FLASH_NO_FIT':'NANO_PRIVATE_CAPACITY');
      assert.match(error.message,/quote limit/i);
      check(error,logs);
      return true;
    });
    assert.equal(asked(),0);
  });

  test(model+' can still use whole layers after spending its last quote on a partial search',async()=>{
    const {run,logs,asked}=await fixture(model,maxSessionSplits-1,{tight:false});
    const result=await run();
    check(result,logs);
    assert.equal(asked(),1);
    assert.equal(result.questions[worker],maxSessionSplits);
    assert.equal(result.route.moves.length,0);
  });

  test(model+' keeps cached private answers and warns on skipped candidates at the cap',async()=>{
    const {run,logs,asked}=await fixture(model,maxSessionSplits,{warm:true});
    const result=await run();
    check(result,logs);
    assert.equal(asked(),0);
    assert.equal(result.route.moves.length,1);
    assert.equal(result.route.moves[0].layer,model==='flash'?7:11);
    assert.equal(result.questions[worker],maxSessionSplits);
    assert.ok(!('quoteBudget' in result.route));
  });
}
