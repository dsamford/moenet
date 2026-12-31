import test from 'node:test';
import assert from 'node:assert/strict';
import {automaticCosts,automaticHistory} from '../runtime/wan/automatic-costs.mjs';
import {phaseSamples} from '../runtime/wan/phase-samples.mjs';

// Adjacent workers may combine different frames. The first card always
// runs one invocation per frame. The other cards mix widths and leftovers.
const mix=[2,3,2,2,3,2,3,1];
function rig(model,{groups=mix,split=false,short=0}={}) {
  const flash=model==='flash',rows=flash?8:16,n=flash?36:28,verifyRows=flash?4:5;
  const profile=flash?'flash-mxfp4':'mxfp4',digest='a'.repeat(64);
  const scope={model,rows,verifyRows,profile,digest,joinRows:3*rows,joinWaitUs:0,joinPolicy:'lab/3'};
  const layerCounts=split?[n-20,5,5,5,5]:[n-20,10,10];
  const frames=groups.reduce((a,b)=>a+b,0),promptTokens=frames*rows-short;
  const seq=Array.from({length:frames+8},(_,i)=>51+i);
  const sites=['coordinator','lab'].map((id,site)=>({id,tail:!!site,
    devices:Array.from({length:site?layerCounts.length-1:1},(_,slot)=>({id:'Vulkan'+slot,
      worker:{backend:site?'hip':'cuda',arch:site?'gfx1201':'sm_120',path:'matrix'}}))}));
  const report={complete:true,status:'ok',sites:sites.map(({devices},site)=>{
    const c={seq,rows:seq.map((_,i)=>i>=frames?verifyRows:i===frames-1?rows-short:rows),
      pos:seq.map((_,i)=>i>=frames?promptTokens+i-frames:i*rows)};
    const gpus=devices.map(({id,worker},slot)=>{
      const index=site?slot+1:0,layers=layerCounts[index],tail=index===layerCounts.length-1;
      const firstLayer=1+layerCounts.slice(0,index).reduce((a,b)=>a+b,0);
      const native=seq.map((_,i)=>i<frames?1.2*layers+(tail?1.8:0):.7*layers+(tail?2:0));
      const service=native.map((v,i)=>v+(i<frames?.18:.1));
      c['gpu'+slot+'Ms']=native;
      c['service'+slot+'Ms']=service;
      c['queue'+slot+'Ms']=seq.map(()=>10000);
      if(site) {
        let i=0;
        for(const size of groups) {
          if(size>1) {
            const ms=(.6+.6*size)*layers+(tail?1.8:0);
            const width=c.rows.slice(i,i+size).reduce((a,b)=>a+b,0);
            for(const [k,v] of Object.entries({Seq:seq[i],Rows:width,Ms:ms,ServiceMs:ms+.18,WaitMs:5000}))
              (c['join'+slot+k]??=seq.map(()=>null)).fill(v,i,i+size);
            // Never count placeholder timings of original frames.
            service.fill(5000,i,i+size);
            native.fill(null,i,i+size);
          }
          i+=size;
        }
      }
      return {index,device:id,...worker,layers,firstLayer,lastLayer:firstLayer+layers-1,
        ...(split&&index>2&&{splits:[{to:index-2,layer:firstLayer,experts:128}]})};
    });
    return {site,role:site?'worker':'coordinator',status:'ok',batches:{columns:c},gpus,
      software:{modelSha256:digest},options:{rows,profile,promptTokens,returnMode:'head',layerCounts,pipeline:12},
      ...(!site&&{rounds:{columns:{draft:Array(8).fill(verifyRows-1),committed:Array(8).fill(1)}},
        result:{promptTokens,outputTokens:9}})};
  })};
  const history=automaticHistory(),worker=sites[1].devices.at(-1);
  const learn=(policy=scope)=>history.record(policy,sites,phaseSamples(report));
  const price=()=>automaticCosts(history,scope,sites,{partial:true});
  return {scope,sites,worker,report,history,learn,price,c:report.sites[1].batches.columns};
}

for(const model of ['nano','flash']) {
  test(model+' prices matched GPU invocations per wire frame, excluding wait and queue time',()=>{
    const {report,scope,price,learn}=rig(model);
    const [local,plain,tail]=phaseSamples(report).devices;
    assert.equal(local.prefill[0].batches,18);
    assert.equal(plain.frameRows,scope.rows);
    assert.deepEqual(plain.prefill.map(p=>[p.rows,p.batches,p.frames,p.gpuMs]),
      [[scope.rows,1,1,12],[scope.rows*2,4,8,18],[scope.rows*3,3,9,24]]);
    assert.equal(tail.generation[0].batches,8);
    learn();
    assert.equal(price(),undefined);
    learn();
    const [a,b,t]=price().cards;
    assert.equal(a.prefillUs[0],1200);
    assert.equal(a.prefillFixedUs,180);
    assert.equal(b.prefillFixedUs,80); // 8 launches at 180 us across 18 frames
    assert.equal(t.prefillUs[0],867);
    assert.equal(t.prefillUs.at(-1)-t.prefillUs[0],800);
    assert.equal(t.fixedUs,100);
    assert.equal(t.us[0],700);
    assert.equal(t.us.at(-1)-t.us[0],2000);
  });

  test(model+' split owners learn independent per-frame charges without training layer rates',()=>{
    const {scope,learn,history,worker}=rig(model,{split:true});
    learn();learn();
    assert.deepEqual(history.extras(scope,'lab',worker,'prompt'),{fixedUs:80,tailUs:800});
    assert.deepEqual(history.extras(scope,'lab',worker,'gen'),{fixedUs:100,tailUs:2000});
    assert.equal(history.lookup(scope,'lab',worker).prompt,undefined);
  });
}

test('a changed prefill policy keeps verification history only',()=>{
  const {scope,worker,learn,history}=rig('nano');
  learn();learn();
  const original=history.lookup(scope,'lab',worker);
  for(const extra of [{joinPolicy:'other'},{joinRows:64},{joinWaitUs:400}]) {
    const value=history.lookup({...scope,...extra},'lab',worker);
    assert.deepEqual(value.gen,original.gen);
    assert.equal(value.prompt,undefined);
  }
  const {joinRows,joinWaitUs,joinPolicy,...legacy}=scope;
  assert.deepEqual(history.lookup(legacy,'lab',worker),{gen:original.gen,prompt:undefined});
});

test('one launch per group for minimum evidence, including a short final joined prompt',()=>{
  const {report,price,learn}=rig('flash',{groups:Array(7).fill(2),short:3});
  const {prefill}=phaseSamples(report).devices[1];
  assert.deepEqual(prefill.map(p=>[p.rows,p.batches,p.frames]),[[13,1,2],[16,6,12]]);
  learn();learn();
  assert.equal(price(),undefined,'14 frames are not eight measurements');
});

test('native-only joined samples carry no dispatch charge',()=>{
  const {c,report,learn,price}=rig('nano',{groups:Array(8).fill(2)});
  for(const slot of [0,1]) c['join'+slot+'ServiceMs'].fill(null);
  const point=phaseSamples(report).devices[1].prefill[0];
  assert.equal(point.dispatchMs,null);
  assert.equal(point.serviceMs,point.gpuMs);
  learn();learn();
  assert.equal(price().cards[1].prefillFixedUs,0);
  assert.equal(price().cards[1].prefillUs[0],900);
});

test('no tail control from another physical batch width',()=>{
  const {c,learn,price}=rig('nano',{groups:Array(8).fill(2)});
  for(const key of Object.keys(c)) if(key.startsWith('join0')) delete c[key];
  c.service0Ms.fill(12.18,0,16);
  c.gpu0Ms.fill(12,0,16);
  learn();learn();
  assert.equal(price(),undefined);
});

test('malformed groups, joins in generation and mismatched caps cannot teach placement',()=>{
  for(const corrupt of [c=>c.join0Seq[0]++,c=>c.join0Ms[1]++,c=>c.join0WaitMs[1]++,
    c=>c.join0Rows.fill(15,0,2),c=>c.join0Ms.pop(),c=>{
      for(const key of Object.keys(c)) if(key.startsWith('join0'))
        c[key].fill(key==='join0Seq'?c.seq[17]:key==='join0Rows'?12:c[key][0],17,19);
    }]) {
    const {report,c}=rig('flash');
    corrupt(c);
    assert.equal(phaseSamples(report),undefined,String(corrupt));
  }
  const {scope,history,worker,learn}=rig('flash');
  const wrong={...scope,joinRows:16};
  learn(wrong);learn(wrong);
  assert.equal(history.lookup(wrong,'lab',worker).prompt,undefined);
});
