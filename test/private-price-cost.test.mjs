import test from 'node:test';
import assert from 'node:assert/strict';
import {privatePriceCosts,privatePriceSession,validatePrivatePrices} from '../runtime/wan/private-price-cost.mjs';
import {residentPrices} from '../runtime/wan/resident-experts.mjs';

const a='Vulkan0',b='Vulkan1',c='Vulkan2';
const digest=n=>String(n).repeat(64);
const matrix=(n,row)=>Array.from({length:n},()=>[...row]);
const modelSha256=digest('a'),base={version:1,modelSha256};

function fixture(model='flash') {
  const layers=model==='flash'?36:28;
  const request={...base,cards:[a,b],splits:[
    {layer:12,from:a,helpers:[[b,128],[c,64]]},
    {layer:layers,from:b,helpers:[[c,256]]},
    {layer:12,from:a,helpers:[[b,384]]}]};
  const whole=[{card:b,us:matrix(layers,[1000,2000])},{card:a,us:matrix(layers,[1400,2950])}];
  const answer={...base,shapes:[{phase:'verify',rows:4,share:1},{phase:'prefill',rows:16,share:1}],
    whole,splits:[
      {sets:[digest(1),digest(2)],us:[[1430,1210,160,90],[2700,2300,610,330]]},
      {sets:[digest(3)],us:[[800,600,500],[1500,1200,420]]},null]};
  return {model,modelSha256,cards:[c,b,a],request,answer,selected:[0,1]};
}

for(const model of ['nano','flash']) {
  test(model+' private prices align to local card IDs, combine helpers and leave generation on the owner',()=>{
    const opts=fixture(model),before=structuredClone(opts);
    assert.equal(validatePrivatePrices(opts),true);
    const charge=privatePriceCosts(opts);
    assert.deepEqual(charge,{costUs:[0,-200,30],prefillUs:[0,-500,-250],serviceDeltaUs:[750,-190,-650]});
    assert.deepEqual(privatePriceCosts({...opts,selected:[1,0]}),charge);
    assert.deepEqual(opts,before);
    // Site C serves both owners. B also serves A, while waiting for C.
    const stages={plan:{exact:true},costs:()=>[1,1,1.4],prefillCosts:()=>[2,2,2.95],serviceCosts:()=>[2,2,2.95]};
    assert.deepEqual(residentPrices(stages,[1,1,1],charge),{
      expertCostMs:[1,.8,1.43],expertPrefillMs:[2,1.5,2.7],expertServiceMs:[2.75,1.81,2.3]});
  });

  test(model+' normalizes shape shares inside each phase, using the active prefill width when available',()=>{
    const opts=fixture(model),{request,answer}=opts;
    opts.selected=[0];
    request.splits.length=answer.splits.length=1;
    request.cards=[a];
    answer.shapes=[['verify',1,.25],['verify',4,.75],['prefill',8,1/3],['prefill',16,2/3]]
      .map(([phase,rows,share])=>({phase,rows,share}));
    const us=matrix(model==='nano'?28:36,[500,500,500,500]);
    us[11]=[1000,2000,3000,4000];
    answer.whole=[{card:a,us}];
    answer.splits[0].us=[[1040,900,20,30],[1840,1400,200,50],[3300,2700,150,90],[3400,3100,900,150]];
    for(const [rows,prompt,service] of [[undefined,-300,[130,650,-700]],[8,300,[90,150,-300]],
      [16,-600,[150,900,-900]],[4,-300,[130,650,-700]]]) {
      assert.deepEqual(privatePriceCosts({...opts,rows}),{costUs:[0,0,-110],prefillUs:[0,0,prompt],serviceDeltaUs:service});
    }
    answer.shapes[2].phase=answer.shapes[3].phase='inference';
    assert.deepEqual(privatePriceCosts({...opts,rows:8}).serviceDeltaUs,[130,650,-700]);
  });

  test(model+' split-only quotes use the earlier whole answer on this connection',()=>{
    const opts=fixture(model);
    const session=privatePriceSession(opts),{request,answer,selected}=opts;
    const split={request:{...request,cards:[]},answer:{...answer,whole:[]},selected};
    assert.throws(()=>session(split),/missing whole/);
    session({request:{...request,splits:[]},answer:{...answer,splits:[]}});
    const expected=privatePriceCosts(opts);
    answer.whole[1].us[11][0]++;
    assert.deepEqual(session(split),expected);
    assert.throws(()=>privatePriceSession(opts)(split),/missing whole/);
    const width=structuredClone(split);
    width.answer.shapes[0]={phase:'inference',rows:0,share:1};
    assert.throws(()=>session(width),/changed batch/);
    assert.equal(validatePrivatePrices({...opts,...width}),true);
  });

  test(model+' accepts unavailable private split prices only when they are not selected',()=>{
    const opts=fixture(model);
    const skip={...opts,selected:[]};
    assert.deepEqual(privatePriceCosts(skip),{costUs:[0,0,0],prefillUs:[0,0,0],serviceDeltaUs:[0,0,0]});
    for(const selected of [[2],[0,2],[0,0],[-1],[3],['0'],[.1]])
      assert.throws(()=>privatePriceCosts({...opts,selected}),/Invalid private expert price/);
    opts.answer.splits[2]=structuredClone(opts.answer.splits[1]);
    assert.throws(()=>privatePriceCosts({...opts,selected:[2,0]}),/repeated layer/);
    assert.deepEqual(privatePriceCosts({...opts,selected:[2]}).serviceDeltaUs,[0,420,-1750]);
  });
}

test('four helpers are charged as one joint quote, including idle helpers',()=>{
  const opts=fixture();
  opts.cards.push('Vulkan3','Vulkan4');
  opts.request.splits[0].helpers=[[b,64],[c,128],['Vulkan3',64],['Vulkan4',128]];
  opts.answer.splits[0]={sets:[1,2,3,4].map(digest),us:[[1430,1210,160,90,0,100],[2700,2300,610,330,0,200]]};
  opts.selected=[0];
  assert.deepEqual(privatePriceCosts(opts),{
    costUs:[0,0,30,0,0],prefillUs:[0,0,-250,0,0],serviceDeltaUs:[330,610,-650,0,200]});
  opts.cards.push('Vulkan5');
  opts.request.splits[0].helpers.push(['Vulkan5',64]);
  assert.throws(()=>privatePriceCosts(opts),/split request/);
});

test('private pricing validates every request, answer and time vector before any selection',()=>{
  for(const breakIt of [
    o=>o.model='other',
    o=>o.modelSha256=digest(0),
    o=>o.cards.push(a),
    o=>o.cards.shift(),
    o=>o.request.cards=[b,c],
    o=>o.request.version=2,
    o=>o.answer.modelSha256=digest(5),
    o=>o.request.splits[0].layer=0,
    o=>o.request.splits[0].layer=37,
    o=>o.request.splits[0].toSite='remote',
    o=>o.request.splits[0].helpers=[[b,32]],
    o=>o.request.splits[0].helpers=[[b,384],[c,128]],
    o=>o.request.splits[0].helpers=[[b,64],[b,64]],
    o=>o.request.splits[0].helpers[1][0]=a,
    o=>o.request.splits[0].helpers[0][0]='Vulkan3',
    o=>o.request.splits=Array(241).fill(o.request.splits[0]),
    o=>o.answer.shapes[1].phase='warmup',
    o=>o.answer.shapes[1]=o.answer.shapes[0],
    o=>o.answer.shapes[1].rows=17,
    o=>o.answer.shapes[0].rows=0,
    o=>o.answer.shapes[0].share=.2,
    o=>o.answer.splits[0].us[0][1]=0,
    o=>o.answer.shapes[1].share=0,
    o=>o.answer.shapes[1].share=NaN,
    o=>o.answer.shapes[1].share=1.001,
    o=>o.answer.shapes=Array(17).fill(o.answer.shapes[1]),
    o=>o.answer.whole[1].card=b,
    o=>o.answer.whole[0].us.pop(),
    o=>o.answer.whole[0].us[3].push(4),
    o=>o.answer.whole[1].us[3][0]=0,
    o=>o.answer.splits.pop(),
    o=>delete o.answer.splits[0],
    o=>o.answer.splits.reverse(),
    o=>o.answer.splits[1].ids=[0],
    o=>o.answer.splits[0].sets[0]='x',
    o=>o.answer.splits[0].sets[0]=digest(2),
    o=>o.answer.splits[0].us[0].pop(),
    o=>o.answer.splits[1].us[0][0]=1.1,
    o=>o.answer.splits[1].us[0][1]=-1,
    o=>o.answer.splits[1].us[0][1]=9999,
    o=>o.answer.splits[1].us[0][2]=Infinity,
    o=>o.answer.splits[1].us[1][0]=600000001,
    o=>o.answer.splits[1].us[1][2]='0',
    o=>o.answer.activationCounts=[]]) {
    const opts=fixture();
    breakIt(opts);
    assert.throws(()=>validatePrivatePrices(opts),/Invalid private expert price/,String(breakIt));
    assert.throws(()=>privatePriceCosts({...opts,selected:[]}),/Invalid private expert price/,String(breakIt));
  }
});

test('private prices bound the serialized answer and accept valid whole-only queries',()=>{
  const opts=fixture('nano');
  opts.request.splits=[];opts.answer.splits=[];
  opts.selected=[];
  assert.equal(validatePrivatePrices(opts),true);
  opts.cards=opts.request.cards=Array.from({length:64},(_,i)=>'Vulkan'+i);
  opts.answer.shapes=Array.from({length:16},(_,i)=>({phase:'verify',rows:i+1,share:1/16}));
  opts.answer.whole=opts.cards.map(card=>({card,us:matrix(28,Array(16).fill(2950))}));
  assert.throws(()=>validatePrivatePrices(opts),/answer size/);
});
