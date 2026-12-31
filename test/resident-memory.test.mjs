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
