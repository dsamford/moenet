import test from 'node:test';
import assert from 'node:assert/strict';
import {ResidentMemory} from '../runtime/wan/resident-memory.mjs';
import {planInventory} from '../runtime/wan/elastic-pool.mjs';
import {chooseAfterUnload,reviewResident} from '../tools/gpu-benchmark.mjs';
import {chooseChain,reviewChain} from '../tools/gpu-chain-plan.mjs';

// Made-up sizes throughout. The coordinator has 24 GiB and the faster GPU, so it
// wants as many layers as fit. Its real use differs from the estimate by `gap`.
const GiB=2**30,MiB=2**20,sizes=[24,32,32].map(n=>n*GiB),run={tokens:4096,outputCap:256,rows:16};
const card=(i,freeBytes)=>({id:'Vulkan'+Math.max(0,i-1),freeBytes,totalBytes:sizes[i],layerMs:i?1:.55});
const every=Array.from({length:28},(_,i)=>i);
const worker={backend:'hip',arch:'gfx1201',experts:'int8',path:'matrix'};
const chain=free=>({...run,profile:'mxfp4',depth:12,order:['a','b'],include:['a','b'],spare:true,coordinator:{id:'coordinator',cards:[card(0,free[0])],held:every},
  machines:['a','b'].map((id,i)=>({id,cards:[{...card(i+1,free[i+1]),id:'Vulkan0'}],held:every,download:true,rttMs:1,upMbps:1000,downMbps:1000,link:'local',tail:true}))});
const pair=free=>({...run,profile:'mxfp4',draftMode:'fixed',flexible:true,fullCache:true,returnHead:true,layers:{localCards:1},devices:free.map((f,i)=>card(i,f))});
const pool=free=>({...pair(free),devices:free.map((f,i)=>({...card(i,f),pci:'0000:0'+(i+1)+':00.0',worker}))});
const planners={
  'two sites':{place:free=>chooseAfterUnload(pair(free)),review:(free,plan,memory)=>reviewResident(pair(free),plan,memory),plan:p=>p},
  'a chain of machines':{place:free=>chooseChain(chain(free)),review:(free,plan,memory)=>reviewChain(chain(free),plan,memory),plan:p=>p},
  'an automatic pool':{place:(free,old)=>planInventory(pool(free),old),plan:p=>p.plan,
    review:(free,old,memory)=>({reload:planInventory(pool(free),old,true,memory).moved})}
};

// `others(t)` is what other programs hold on the coordinator at request t.
function session({place,review,plan},cold,gap,others=()=>0,requests=6) {
  const memory=new ResidentMemory(),free=t=>[cold-others(t),31*GiB,31*GiB],layouts=[];
  let now=place(free(0)),useless=0;
  const start=plan(now).layerCounts;
  for(let t=1;t<=requests;t++) {
    const loaded=free(t).map((n,i)=>Math.max(0,n-plan(now).devices[i].estimatedVramBytes-(i?0:gap)));
    const {reload}=review(loaded,now,memory);
    if(reload) {
      const next=place(free(t),now);
      if(String(plan(next).layerCounts)===String(plan(now).layerCounts)) useless++;
      now=next;
    }
    layouts.push([reload,plan(now).layerCounts]);
  }
  return {start,useless,layouts};
}
const steps=[];
for(let n=20*GiB;n<=24*GiB;n+=128*MiB) steps.push(n);

for(const [name,planner] of Object.entries(planners)) {
  test(name+': an estimate above the real use never reloads the same layout',()=>{
    for(const cold of steps) for(const gap of [0,-300,-768,-1536]) {
      const {layouts}=session(planner,cold,gap*MiB);
      assert.ok(layouts.every(([reload])=>!reload),name+' '+cold+' '+gap);
    }
  });
  test(name+': real use above the estimate costs at most one reload into the same layout',()=>{
    let once=0;
    for(const cold of steps) for(const gap of [200,500,900]) {
      const {useless,layouts}=session(planner,cold,gap*MiB);
      assert.ok(useless<=1,name+' '+cold+' '+gap+' '+useless);
      assert.ok(layouts.slice(2).every(([reload])=>!reload));
      once+=useless;
    }
    assert.ok(once>0,'the case never came up');
  });
  test(name+': memory that other programs take or return still moves layers',()=>{
    const taken=session(planner,23.5*GiB,-200*MiB,t=>t>=3?6*GiB:0);
    assert.deepEqual(taken.layouts.map(([reload])=>reload),[false,false,true,false,false,false]);
    assert.ok(taken.layouts.at(-1)[1][0]<taken.start[0]);
    const returned=session(planner,23.5*GiB,-200*MiB,t=>t>=3?0:6*GiB);
    assert.deepEqual(returned.layouts.map(([reload])=>reload),[false,false,true,false,false,false]);
    assert.ok(returned.layouts.at(-1)[1][0]>returned.start[0]);
    // Taken between loading and the first review: it looks like our own use, but
    // only until the next load.
    const early=session(planner,23.5*GiB,-200*MiB,t=>t?6*GiB:0);
    assert.ok(early.layouts.at(-1)[1][0]<early.start[0]);
    assert.ok(early.layouts.slice(3).every(([reload])=>!reload));
  });
}

test('what a session holds is measured once per load and never exceeds the card',()=>{
  const memory=new ResidentMemory(),plan={layerCounts:[4]},loaded=[{id:'x',freeBytes:100,estimatedVramBytes:60}];
  const free=(freeBytes,totalBytes=110,p=plan)=>memory.unloaded(p,[{id:'x',freeBytes,totalBytes}],loaded)[0];
  assert.equal(free(50),100);
  assert.equal(free(55),105);
  assert.equal(free(80),110);
  // 90 held against an estimate of 60: believed on the second load of the same layout.
  const heavy=()=>free(10,110,{layerCounts:[5]});
  assert.equal(heavy(),70);
  assert.equal(heavy(),100);
  assert.equal(free(10,110,{layerCounts:[4]}),70,'another layout starts again');
  // The same layer counts with experts on a second card are another layout too.
  const split=()=>free(10,110,{layerCounts:[4],expertMoves:[{from:'x',to:'y',layer:4,firstExpert:256}]});
  assert.equal(split(),70);
  assert.equal(split(),100);
  assert.equal(memory.unloaded({layerCounts:[4]},[{id:'x',freeBytes:7}],[undefined])[0],7,'nothing of ours on this card');
});

// A resident pool lists its idle cards too, and that list can change between requests.
const spare=(id,bus)=>({id,pci:'0000:'+bus+':00.0',freeBytes:GiB,totalBytes:32*GiB,layerMs:1,worker});
const active=[31,31,31].map((n,i)=>({...card(i,n*GiB),totalBytes:32*GiB,pci:'0000:0'+(i+1)+':00.0',worker,layerMs:1,...(i&&{id:'Vulkan'+i})}));
const small=(devices)=>({...pair([0,0,0]),devices});
const held=(old,gap=0)=>old.active.map(d=>({...d,freeBytes:d.freeBytes-d.estimatedVramBytes-gap}));
for(const [name,first,second] of [
  ['a spare that appears ahead of an active card',c=>c,c=>[c[0],c[1],spare('Vulkan0','09'),c[2]]],
  ['a spare that goes away',c=>[c[0],c[1],spare('Vulkan0','09'),c[2]],c=>c],
  ['a spare that changes its place',c=>[c[0],spare('Vulkan0','09'),c[1],c[2]],c=>[c[0],c[1],c[2],spare('Vulkan0','09')]],
  ['active cards that change places',c=>[c[0],c[1],spare('Vulkan0','09'),c[2]],c=>[c[0],c[2],c[1],spare('Vulkan0','09')]]
]) test('resident memory follows the card, not its place in the list: '+name,()=>{
  const old=planInventory(small(active)),memory=new ResidentMemory(),loaded=held(old);
  assert.equal(old.active.length,3);
  assert.equal(planInventory(small(first(loaded)),old,true,memory).moved,false);
  const {plan,active:now}=planInventory(small(second(loaded)),old,true,memory);
  assert.deepEqual([...now].map(d=>[d.pci,d.freeBytes]).sort(),active.map(d=>[d.pci,d.freeBytes]).sort());
  assert.equal(plan.layerCounts.reduce((a,b)=>a+b),28);
});

test('a spare with little free memory beside two active cards keeps the 14/14 layout',()=>{
  const two=[active[0],{...active[1],id:'Vulkan2'}],old=planInventory(small(two)),memory=new ResidentMemory(),loaded=held(old,-300*MiB);
  assert.deepEqual(old.plan.layerCounts,[14,14]);
  for(const list of [loaded,[loaded[0],spare('Vulkan1','09'),loaded[1]],[loaded[0],loaded[1],spare('Vulkan3','09')],loaded])
    assert.equal(planInventory(small(list),old,true,memory).moved,false);
});

test('two loads confirm each other only on the same cards',()=>{
  const memory=new ResidentMemory(),d=(id,pci,extra)=>({id,pci,freeBytes:100,estimatedVramBytes:20,...extra});
  const one=d('Vulkan0','a'),two=d('Vulkan0','b');
  const load=(placed,order=placed)=>memory.unloaded({layerCounts:[2,2]},order.map(c=>({id:c?.id??'spare',freeBytes:50})),order,placed);
  assert.deepEqual(load([one,two]),[70,70]);
  // The second card is the same Vulkan number on another machine. Order and spares don't matter.
  assert.deepEqual(load([one,two],[two,undefined,one]),[100,50,100]);
  assert.deepEqual(load([one,d('Vulkan0','c')]),[70,70],'another card in the same place');
  assert.deepEqual(load([d('Vulkan0','a',{machine:'x'}),two]),[70,70],'the same address on another machine');
});

test('two fixed sites never credit a replacement at the same ordinal for a prior load',()=>{
  const memory=new ResidentMemory(),base=pair([31*GiB,31*GiB]);
  const options=(deviceId,machine='host-b')=>({...base,devices:base.devices.map((d,i)=>({
    ...d,totalBytes:32*GiB,layerMs:1,...(i?{deviceId,machine}:{pci:'0000:01:00.0',machine:'host-a'})
  }))});
  const first=options('0000:02:00.0'),next=options('0000:03:00.0');
  function load(snapshot) {
    const plan=chooseAfterUnload(snapshot);
    assert.deepEqual(plan.layerCounts,[14,14]);
    assert.doesNotMatch(JSON.stringify(plan),/0000:0|host-[ab]/);
    const probe=snapshot.devices.map((d,i)=>({...d,freeBytes:d.freeBytes-plan.devices[i].estimatedVramBytes-GiB}));
    return memory.unloaded(plan,probe,plan.devices)[1]/GiB;
  }
  assert.deepEqual([load(first),load(first),load(next),load(next),load(options('0000:03:00.0','host-c'))],[30,31,30,31,30]);
  assert.throws(()=>reviewResident(next,chooseAfterUnload(first),memory),/Invalid resident GPU probe/);
});

test('an active card that the first review misses is measured when it is back',()=>{
  const memory=new ResidentMemory(),plan={layerCounts:[2,2]},[a,b]=['a','b'].map(pci=>({id:pci,pci,freeBytes:100,estimatedVramBytes:60}));
  const free=(...list)=>memory.unloaded(plan,list.map(c=>({id:c.id,freeBytes:50})),list,[a,b]);
  assert.deepEqual(free(a),[100]);
  assert.deepEqual(free(b,a),[100,100]);
});
