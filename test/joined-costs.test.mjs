import test from 'node:test';
import assert from 'node:assert/strict';
import {automaticCosts,automaticHistory} from '../runtime/wan/automatic-costs.mjs';
import {phaseSamples} from '../runtime/wan/phase-samples.mjs';
import {checkPart,RunRecorder} from '../runtime/wan/run-report.mjs';

// Adjacent workers may combine different frames. The first card always
// runs one invocation per frame. The other cards mix widths and leftovers.
const mix=[2,3,2,2,3,2,3,1];
function rig(model,{groups=mix,split=false,short=0,width}={}) {
  const flash=model==='flash',rows=width??(flash?8:16),n=flash?36:28,verifyRows=flash?4:5;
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

// Exercise the native worker's real BATCH order. DECODE excludes the
// final blocks. SEGMENT spreads the run evenly across its frames, which
// must never masquerade as a single-frame width control.
function measured(model,{groups=Array(8).fill(2),split=false}={}) {
  const result=rig(model,{groups,split,width:16}),{report,c,scope}=result;
  const peer=report.sites[1];
  peer.options.pipeline=128;
  Object.assign(scope,{joinRows:1024,joinPolicy:'ready-v1/128'});
  const rec=new RunRecorder({site:1,role:'worker',joinedBatches:true,slots:peer.gpus.length});
  rec.set(peer.options);
  rec.begin();
  for(const [slot,g] of peer.gpus.entries()) {
    rec.gpu(g.index,g);
    const tail=slot===peer.gpus.length-1;
    let first=0;
    for(const size of groups) {
      const decode=(.6+.6*size)*g.layers,run=decode+(tail?1.8:0);
      rec.line(g.index,'MOENET_GPU_BATCH '+[c.seq[first],size,size*16,run,decode,.75,9000].join(' '));
      for(let i=first;i<first+size;i++)
        rec.line(g.index,'MOENET_GPU_SEGMENT '+[c.seq[i],c.pos[i],16,run/size].join(' '));
      first+=size;
    }
    for(let i=first;i<c.seq.length;i++)
      rec.line(g.index,'MOENET_GPU_SEGMENT '+[c.seq[i],c.pos[i],c.rows[i],c['gpu'+slot+'Ms'][i]].join(' '));
  }
  for(const [i,seq] of c.seq.entries()) rec.batch({seq,pos:c.pos[i],rows:c.rows[i],at:performance.now(),
    workers:peer.gpus.map(({index},slot)=>({index,serviceMs:c['service'+slot+'Ms'][i],queueMs:10000}))});
  result.raw=rec.finish('ok');
  peer.batches=result.raw.batches;
  return result;
}

for(const model of ['nano','flash']) {
  test(model+' BATCH run includes terminal blocks once, without subtracting them as dispatch',()=>{
    const {report,learn,price}=measured(model);
    const {prefill,executions}=phaseSamples(report).devices.at(-1);
    assert.deepEqual(prefill,[]);
    assert.deepEqual(executions,[{phase:'prefill',rows:16,computeRows:32,frames:2,executions:8,
      runMs:19.8,decodeMs:18,gatherMs:.75,backlogMs:9000}]);
    learn();learn();
    const t=price().cards.at(-1);
    assert.equal(t.prefillFixedUs,0);
    assert.equal(t.prefillUs[0],900);
    assert.equal(t.prefillUs.at(-1),1800);
    assert.equal(t.us.at(-1),2700);
  });

  test(model+' BATCH split overhead uses matched exposure, excluding helper exchange and backlog',()=>{
    const {scope,sites,learn,history,worker}=measured(model,{split:true,groups:mix});
    learn();learn();
    assert.deepEqual(history.extras(scope,'lab',worker,'prompt'),{fixedUs:0,tailUs:800});
    assert.deepEqual(history.extras(scope,'lab',sites[1].devices[0],'prompt'),{fixedUs:0});
    assert.equal(history.lookup(scope,'lab',worker).prompt,undefined);
  });
}

test('native singleton markers discard JavaScript queue time and preserve real verification widths',()=>{
  const {report,learn,price}=measured('nano',{groups:Array(8).fill(1)});
  const c=report.sites[1].batches.columns;
  c.service0Ms.fill(80,0,8);
  const {prefill,executions,generation}=phaseSamples(report).devices[1];
  assert.equal(executions,undefined);
  assert.equal(prefill[0].serviceMs,12);
  assert.equal(prefill[0].dispatchMs,null);
  assert.equal(generation[0].rows,5);
  learn();learn();
  assert.equal(price().cards[1].prefillFixedUs,0);
  assert.equal(price().cards[1].prefillUs[0],1200);
});

for(const model of ['nano','flash']) test(model+' split owners and helpers borrow only confirmed rates at their own widths',()=>{
  for(const singletons of [8,0]) {
    const groups=[...Array(singletons).fill(1),...Array(8).fill(2)];
    const {report,history,scope,sites,learn}=measured(model,{groups,split:true});
    const peer=report.sites[1],c=peer.batches.columns;
    // Slots 0 and 2 are clean. Slot 3 uses slot 1, so both stay at
    // 16-row execution while the other two can join up to 32.
    delete peer.gpus[2].splits;
    const plain=measured(model,{groups:Array(singletons+16).fill(1),split:true});
    for(const [name,values] of Object.entries(plain.report.sites[1].batches.columns))
      if(/^(join|gpu|service)[13]/.test(name)) c[name]=values;
    learn();learn();
    const plan=automaticCosts(history,scope,sites,{partial:true,head:false});
    if(singletons) {
      assert.deepEqual(plan.cards.slice(1).map(c=>c.prefillUs[0]),[1000,1200,1000,1200]);
      assert.equal(history.lookup(scope,'lab',sites[1].devices[1]).prompt,undefined);
    } else assert.equal(plan,undefined,'joined runs cannot supply a 16-row control');
  }
});

test('a 2,048-row in-flight window serves up to 1,024 rows in each native execution',()=>{
  const {report,learn,price}=measured('flash',{groups:Array(8).fill(64)});
  const {executions,prefill}=phaseSamples(report).devices[1];
  assert.equal(executions[0].computeRows,1024);
  assert.equal(executions[0].executions,8);
  assert.equal(prefill.length,0);
  learn();learn();
  assert.equal(price().cards[1].prefillUs[0],609);
});

test('an invalid execution marker never falls through to SEGMENT fractions at the frame width',()=>{
  const {report,learn,price}=measured('nano');
  const c=report.sites[1].batches.columns;
  for(const key of Object.keys(c)) if(key.startsWith('join0')) delete c[key];
  c.join0Invalid=c.seq.map((_,i)=>i?null:1);
  const card=phaseSamples(report).devices[1];
  assert.deepEqual(card.prefill,[]);
  assert.equal(card.generation[0].batches,8);
  learn();learn();
  assert.equal(price(),undefined);
});

test('the lab first-frame-only format supplies the same physical observations',()=>{
  const {report,raw}=measured('nano'),legacy=structuredClone(raw);
  const before=phaseSamples(report),c=legacy.batches.columns;
  for(const slot of [0,1]) {
    const seq=c['join'+slot+'Seq'];
    c['frames'+slot]=seq.map(v=>v===null?null:2);
    for(const [field,old] of [['Seq','execution'],['Rows','computeRows'],['ServiceMs','execution'],
      ['Ms','decode'],['WaitMs','gather'],['QueuedMs','backlog']]) {
      const timing=field.endsWith('Ms'),name='join'+slot+field;
      c[old+slot+(timing?'Ms':'')]=c[name].map((v,i)=>!timing||seq[i]===c.seq[i]?v:null);
      delete c[name];
    }
  }
  report.sites[1].batches=checkPart(legacy).batches;
  assert.deepEqual(phaseSamples(report),before);
  c.computeRows0[1]=16; // Discard damaged evidence instead of pricing its frame time.
  report.sites[1].batches=checkPart(legacy).batches;
  const [,bad,good]=phaseSamples(report).devices;
  assert.deepEqual(bad.prefill,[]);
  assert.equal(bad.executions,undefined);
  assert.deepEqual(good,before.devices[2]);
});

for(const model of ['nano','flash']) {
  test(model+' prices matched GPU invocations per wire frame, excluding wait and queue time',()=>{
    const {report,scope,price,learn}=rig(model);
    const [local,plain,tail]=phaseSamples(report).devices;
    assert.equal(local.prefill[0].batches,18);
    assert.deepEqual(plain.prefill.map(p=>[p.rows,p.batches,p.gpuMs]),[[scope.rows,1,12]]);
    assert.deepEqual(plain.executions.map(p=>[p.rows,p.computeRows,p.executions,p.frames,p.decodeMs]),
      [[scope.rows,scope.rows*2,4,2,18],[scope.rows,scope.rows*3,3,3,24]]);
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
  const {prefill,executions}=phaseSamples(report).devices[1];
  assert.deepEqual(prefill,[]);
  assert.deepEqual(executions.map(p=>[p.computeRows,p.executions,p.frames]),[[13,1,2],[16,6,2]]);
  learn();learn();
  assert.equal(price(),undefined,'14 frames are not eight measurements');
});

test('native-only joined samples carry no dispatch charge',()=>{
  const {c,report,learn,price}=rig('nano',{groups:Array(8).fill(2)});
  for(const slot of [0,1]) c['join'+slot+'ServiceMs'].fill(null);
  const point=phaseSamples(report).devices[1].executions[0];
  assert.equal(point.dispatchMs,null);
  assert.equal(point.runMs,point.decodeMs);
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
