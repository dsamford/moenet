import test from 'node:test';
import assert from 'node:assert/strict';
import {execFileSync,spawnSync} from 'node:child_process';
import {mkdtemp,readFile,rm,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {addCopies,assignExperts,busiest,loadCounts,random,readCounts,replay} from '../tools/expert-balance.mjs';
import {capacity,evaluate,pools,prepare,search,transferMs} from '../tools/placement-search.mjs';
import {noFit,override} from '../tools/placement.mjs';

const tool=fileURLToPath(new URL('../tools/placement.mjs',import.meta.url));
const example=async n=>JSON.parse(await readFile(new URL('../examples/placement-'+n+'.json',import.meta.url),'utf8'));
const near=(a,b,e=1e-6)=>assert.ok(Math.abs(a-b)<=e,a+' != '+b);

// A layer weighs 10 bytes, 8 of them experts, plus 1 byte of state.
function problem({cards,links=[],layers=4,fixedMs=0,bytes=0,...model}) {
  return {kind:'moenet-placement-input-v1',
    model:{layers,experts:8,expertsPerToken:2,batchTokens:4,wireBytes:1000,expertWireBytes:100,expertTimeFraction:.5,
      overheadBytes:0,stateBytes:1,formats:{q:{layerBytes:10,expertBytes:8}},...model},
    coordinator:{card:cards[0].id,fixedMs,bytes},pool:{maxRttMs:1},cards,links};
}
const card=(id,layerMs,freeBytes,more={})=>({id,system:'box',freeBytes,formats:{q:{layerMs}},...more});
const link=(a,b,rttMs,mbps=1000,more={})=>({a,b,rttMs,jitterMs:0,loss:0,mbps,...more});
const layout=(p,x)=>x.stages.map(s=>s.cards.map(c=>c.id).join('+')+'='+s.layers).join(',');

test('a single card runs every layer without network time',()=>{
  const p=prepare(problem({cards:[card('a',2,44)],fixedMs:3})),x=search(p,'serial');
  assert.equal(layout(p,x),'a=4');
  assert.equal(x.cycleMs,11);
  assert.deepEqual(x.hops,[]);
  assert.equal(x.inFlight,1);
  near(x.serialTokensPerSecond,4000/11);
  assert.equal(x.serialTokensPerSecond,search(p,'pipeline').pipelineTokensPerSecond);
  assert.equal(x.stages[0].cards[0].spareBytes,0);
});

test('nothing fits by one byte of cache, overhead or coordinator state',()=>{
  for(const change of [{cards:[card('a',2,43)]},{cards:[card('a',2,44)],overheadBytes:1},{cards:[card('a',2,44)],bytes:1}]) {
    const p=prepare(problem(change));
    assert.equal(search(p,'serial'),null);
    assert.equal(search(p,'pipeline'),null);
    assert.match(noFit(p),/Nothing fits: 4 layers are needed.*a 3/);
  }
  assert.match(noFit(prepare(problem({cards:[card('a',2,44)],bytes:45}))),/coordinator and overhead need/);
  // Two cards with enough memory together still need a link.
  const cards=[card('a',1,22),card('b',1,22)];
  assert.match(noFit(prepare(problem({cards}))),/missing link/);
  assert.equal(layout(null,search(prepare(problem({cards,links:[link('a','b',10)]})),'serial')),'a=2,b=2');
});

test('the capacity diagnostic accounts for forced returns to a system or site',()=>{
  // All links and cuts exist. Only a and c fit the outer layers, only b the middle.
  for(const kind of ['site','system']) {
    const cards=['a','b','c'].map((id,i)=>card(id,1,11,{
      site:'one-site',system:id,[kind]:i===1?'away':'home',formats:{[i===1?'inner':'outer']:{layerMs:1}}
    }));
    const input=problem({layers:3,cards,links:[link('a','b',2),link('b','c',2),link('a','c',2)],
      formats:{outer:{layerBytes:[10,20,10]},inner:{layerBytes:[20,10,20]}}});
    const p=prepare(input,{sharing:false});
    assert.equal(search(p,'serial'),null);
    assert.equal(search(p,'pipeline'),null);
    assert.match(noFit(p),/revisit a system or site/);
    const separate=cards.map(c=>({...c,[kind]:c.id}));
    assert.ok(search(prepare({...input,cards:separate},{sharing:false}),'serial'));
  }
});

test('a card without a usable format holds nothing and says so',()=>{
  const odd={id:'b',freeBytes:1000,formats:{other:{layerMs:.1}}},none={id:'c',freeBytes:1000,formats:{}};
  const p=prepare(problem({cards:[card('a',2,44),odd,none],links:[link('a','b',.1),link('a','c',.1)]}));
  for(const mode of ['serial','pipeline']) assert.equal(layout(p,search(p,mode)),'a=4');
  for(const c of capacity(p).slice(1)) assert.match(c.reason,/no format/);
  assert.throws(()=>evaluate(p,[{cards:[1],start:0,end:4}]),/do not fit/);
});

test('the coordinator must fit even when all layers run remotely',()=>{
  const input=problem({cards:[card('home',1,9),card('b',1,48)],links:[link('home','b',10)],bytes:6,overheadBytes:4});
  const p=prepare(input);
  for(const mode of ['serial','pipeline']) assert.equal(search(p,mode),null);
  assert.match(noFit(p),/coordinator and overhead need/);
  assert.throws(()=>evaluate(p,[{cards:[1],start:0,end:4}]),/coordinator and overhead do not fit/);
  input.cards[0].freeBytes++;
  for(const mode of ['serial','pipeline']) assert.equal(layout(null,search(prepare(input),mode)),'b=4');
});

test('VRAM limits apply before reserves, overhead and coordinator memory on each GPU',()=>{
  const input=problem({cards:[card('home',1,100,{reserveBytes:2}),card('remote',1,100,{reserveBytes:3})],
    links:[link('home','remote',10)],bytes:6,overheadBytes:4});
  assert.deepEqual(capacity(prepare(input)).map(c=>c.spareBytes),[88,93]);
  input.cards[0].vramLimitBytes={assumed:12};
  input.cards[1].vramLimitBytes=51;
  const p=prepare(input),remote=[{cards:[1],start:0,end:4}];
  assert.deepEqual(capacity(p).map(c=>c.spareBytes),[0,44]);
  for(const mode of ['serial','pipeline']) assert.equal(layout(p,search(p,mode)),'remote=4');
  const c=evaluate(p,remote).stages[0].cards[0];
  assert.deepEqual([c.freeBytes,c.vramLimitBytes,c.budgetBytes,c.keptBytes,c.spareBytes],[100,51,51,7,0]);
  for(const i of [0,1]) {
    const tight=structuredClone(input);
    tight.cards[i].vramLimitBytes=i===0?11:50;
    const p=prepare(tight);
    for(const mode of ['serial','pipeline']) assert.equal(search(p,mode),null);
    assert.throws(()=>evaluate(p,remote),i===0?/coordinator and overhead/:/layers do not fit/);
  }
  input.cards[1].vramLimitBytes={measured:101};
  assert.equal(capacity(prepare(input))[1].spareBytes,93);
});

test('the VRAM budget also limits shared expert copies and respects single-byte differences',()=>{
  const p=prepare(problem({cards:[card('a',1,100,{vramLimitBytes:7}),card('b',1,100,{vramLimitBytes:4})],
    layers:1,links:[link('a','b',.1)]}));
  const shared=evaluate(p,[{cards:[0,1],start:0,end:1}]);
  for(const c of shared.stages[0].cards) assert.deepEqual([c.copySlots,c.spareBytes],[0,0]);
  const large=problem({layers:1,experts:1,expertsPerToken:1,stateBytes:0,formats:{q:{layerBytes:2e9}},
    cards:[card('a',1,3e9,{vramLimitBytes:2e9-1})]});
  assert.equal(search(prepare(large),'serial'),null);
  large.cards[0].vramLimitBytes++;
  assert.equal(search(prepare(large),'serial').stages[0].cards[0].spareBytes,0);
});

test('VRAM limits require positive safe integers and CLI overrides work on omitted fields',()=>{
  for(const vramLimitBytes of [0,-1,1.5,Number.MAX_SAFE_INTEGER+1,NaN,null,'1',{assumed:0}])
    assert.throws(()=>prepare(problem({cards:[card('a',1,100,{vramLimitBytes})]})),/vramLimitBytes/);
  const file=fileURLToPath(new URL('../examples/placement-mxfp4.json',import.meta.url));
  const run=(home,remote)=>spawnSync(process.execPath,[tool,file,'--json','--no-sharing','--set','model.cutEvery=7',
    '--set','cards.rtx5090.vramLimitBytes='+home,'--set','cards.r9700-a.vramLimitBytes='+remote],{encoding:'utf8'});
  const good=run(21e9,16e9);
  assert.equal(good.status,0,good.stderr);
  const {capacity:room,assumed}=JSON.parse(good.stdout);
  assert.deepEqual(room.map(c=>c.budgetBytes),[21e9,16e9,room[2].freeBytes]);
  assert.deepEqual(room.map(c=>c.layers),[7,7,14]);
  assert.ok(assumed.some(a=>a.name==='r9700-a.vramLimitBytes'&&a.value===16e9));
  assert.equal(run(21e9,1).status,1);
  assert.equal(run(1,16e9).status,1);
});

test('exhausting the search budget does not prove infeasibility',()=>{
  const p=prepare(problem({cards:[card('a',1,22),card('b',1,22)],links:[link('a','b',10)]}));
  for(const mode of ['serial','pipeline']) {
    assert.throws(()=>search(p,mode,{budget:1}),/Feasibility is unknown/);
    assert.equal(search(p,mode,{budget:2}).complete,false);
    assert.equal(search(p,mode).complete,true);
  }
});

test('between equal cards the better network wins in both modes',()=>{
  for(const [worse,better] of [[{rttMs:40},{rttMs:20}],[{jitterMs:5},{jitterMs:1}],[{loss:.02},{loss:0}],[{mbps:10},{mbps:20}]]) {
    const cards=[card('home',9,0),card('b',1,44),card('c',1,44)];
    for(const mode of ['serial','pipeline']) for(const flip of [false,true]) {
      const [b,c]=flip?[better,worse]:[worse,better];
      const p=prepare(problem({cards,links:[link('home','b',30,100,b),link('home','c',30,100,c)]}));
      assert.equal(layout(p,search(p,mode)),(flip?'b':'c')+'=4',mode+JSON.stringify(better));
    }
  }
});

test('a faster card with more memory gets more layers',()=>{
  const p=prepare(problem({layers:9,cards:[card('home',9,0),card('slow',2,99),card('fast',1,99)],
    links:[link('home','slow',20),link('home','fast',20),link('slow','fast',20)]}));
  assert.deepEqual(search(p,'pipeline').stages.map(s=>s.cards[0].id+s.layers).sort(),['fast6','slow3']);
  assert.equal(layout(p,search(p,'serial')),'fast=9');
});

test('only cards of one low-latency pool may share a layer',()=>{
  const cards=[card('a',8,1000),card('b',8,1000),card('far',8,1000)];
  const links=[link('a','b',.2,1e5),link('a','far',5,1e5),link('b','far',.2,1e5)];
  const p=prepare(problem({cards,links}));
  assert.deepEqual(pools(p),[[0,1],[1,2]]);
  assert.ok(p.stages.every(t=>!(t.cards.includes(0)&&t.cards.includes(2))));
  assert.throws(()=>evaluate(p,[{cards:[0,2],start:0,end:4}]),/too far apart/);
  assert.equal(layout(p,search(p,'serial')),'a+b=4');
  // The limit is configurable, and jitter counts against it.
  assert.equal(pools(prepare({...problem({cards,links}),pool:{maxRttMs:5}})).length,1);
  const shaky=[link('a','b',.2,1e5,{jitterMs:2}),...links.slice(1)];
  assert.deepEqual(pools(prepare(problem({cards,links:shaky}))),[[0],[1,2]]);
  // Too small to hold a layer alone, a pool can still hold it together.
  const small=[card('a',8,9),card('b',8,9)],one={cards:small,layers:1};
  assert.equal(search(prepare(problem({...one,links:[link('a','b',5)]})),'serial'),null);
  assert.equal(layout(null,search(prepare(problem({...one,links:[link('a','b',.5)]})),'serial')),'a+b=1');
});

test('a layer stays on one system unless that is overridden',()=>{
  // Two machines 0.2 ms apart: fast enough to share, but not one system.
  const small=(systems,pool={maxRttMs:1})=>({...problem({cards:systems.map((system,i)=>card('ab'[i],8,9,{system})),
    links:[link('a','b',.2,1e5)],layers:1}),pool});
  for(const systems of [['x','y'],['x',undefined],[undefined,undefined]]) {
    const p=prepare(small(systems));
    assert.deepEqual(pools(p),[[0],[1]]);
    assert.equal(search(p,'serial'),null);
    assert.equal(search(p,'pipeline'),null);
    assert.throws(()=>evaluate(p,[{cards:[0,1],start:0,end:1}]),/not on one system/);
    const open=prepare(small(systems,{maxRttMs:1,acrossSystems:true}));
    assert.equal(layout(open,search(open,'serial')),'a+b=1');
  }
  assert.equal(layout(null,search(prepare(small(['x','x'])),'serial')),'a+b=1');
  // The override does not lift the latency limit.
  const slow=small(['x','y'],{maxRttMs:.1,acrossSystems:true});
  assert.throws(()=>evaluate(prepare(slow),[{cards:[0,1],start:0,end:1}]),/too far apart/);
  // Whole layers still go to both systems.
  const wide=problem({cards:[card('a',8,22,{system:'x'}),card('b',8,22,{system:'y'})],links:[link('a','b',.2,1e5)]});
  assert.equal(layout(null,search(prepare(wide),'serial')),'a=2,b=2');
  assert.throws(()=>prepare(small(['x','y'],{acrossSystems:'yes'})),/acrossSystems/);
  assert.throws(()=>prepare(small(['','y'])),/system/);
});

test('the formats of a card trade speed against memory',()=>{
  const formats={q:{layerBytes:10,expertBytes:8},big:{layerBytes:20,expertBytes:16}};
  const both=free=>({id:'a',freeBytes:free,formats:{q:{layerMs:2},big:{layerMs:1}}});
  assert.equal(search(prepare(problem({cards:[both(84)],formats})),'serial').stages[0].cards[0].format,'big');
  assert.equal(search(prepare(problem({cards:[both(83)],formats})),'serial').stages[0].cards[0].format,'q');
});

test('latency, serialization, loss and shared site lines are charged once each',()=>{
  const l={rttMs:20,jitterMs:0,loss:0,mbps:8};
  near(transferMs(l,1000,1000),1);
  assert.ok(transferMs({...l,loss:.01},1000,1000)>1.2);
  near(transferMs({rttMs:20,loss:0,transferMs:6},500,1000),3);
  const cards=[card('a',1,22,{site:'x'}),card('b',1,11,{site:'y'}),card('c',1,11,{site:'z'})];
  const links=[link('a','b',20,8),link('b','c',20,8),link('a','c',20,{ab:4,ba:2})];
  const p=prepare(problem({cards,links,fixedMs:2}));
  const x=evaluate(p,[{cards:[0],start:0,end:2},{cards:[1],start:2,end:3},{cards:[2],start:3,end:4}]);
  // a>b 10+1, b>c 10+1, c>a 10+4, compute 4, coordinator 2.
  near(x.cycleMs,42);
  assert.equal(x.bottleneck.ms,4);
  assert.equal(x.inFlight,11);
  // The coordinator a sits at site x but holds no layers. Both hops into
  // site x, to c and back to a, use the same line, so their times add up.
  const twice=problem({cards:[card('a',.1,0,{site:'x'}),card('b',.1,22,{site:'y'}),card('c',.1,11,{site:'x'}),card('d',.1,11,{site:'z'})],
    links:[link('a','b',4,8),link('b','c',4,8),link('c','d',4,8),link('d','a',4,8)]});
  const y=evaluate(prepare(twice),[{cards:[1],start:0,end:2},{cards:[2],start:2,end:3},{cards:[3],start:3,end:4}]);
  near(y.bottleneck.ms,2);
});

// Enumerate stage orders and cuts independently of the search. Whole-layer
// costs are recomputed from the input. Shared stages use evaluate().
function brute(input,p,sharing) {
  const L=input.model.layers,n=input.cards.length,best={serial:Infinity,pipeline:Infinity,cycle:Infinity};
  const groups=[];
  for(let mask=1;mask<1<<n;mask++) {
    const g=[...Array(n).keys()].filter(i=>mask>>i&1);
    // Checked here from the input, not through the planner's own rule.
    const systems=new Set(g.map(i=>input.cards[i].system));
    if(g.length===1||(sharing&&systems.size===1&&!systems.has(undefined))) for(const lead of g) groups.push([lead,...g.filter(i=>i!==lead)]);
  }
  const between=(a,b)=>{
    const l=input.links.find(l=>[l.a,l.b].includes(input.cards[a].id)&&[l.a,l.b].includes(input.cards[b].id));
    return l&&{ms:l.rttMs/2+l.jitterMs,serial:8*input.model.wireBytes/l.mbps/1000};
  };
  // Independent of the planner: a machine left behind may not come back.
  const returns=stages=>{
    const names=stages.map(s=>input.cards[s.cards[0]].system);
    return names.some((x,i)=>x!==undefined&&i>0&&names[i-1]!==x&&names.slice(0,i).includes(x));
  };
  const whole=stages=>{
    if(returns(stages)) return null;
    if(input.cards[0].freeBytes<input.coordinator.bytes) return null;
    let cycle=input.coordinator.fixedMs,at=0;
    const busy=[cycle],out=Array(n).fill(0),into=Array(n).fill(0);
    const go=to=>{
      if(to===at) return true;
      const h=between(at,to);
      if(!h) return false;
      cycle+=h.ms+h.serial; out[at]+=h.serial; into[to]+=h.serial; at=to;
      return true;
    };
    for(const {cards:[i],start,end} of stages) {
      const c=input.cards[i],m=end-start;
      if(c.freeBytes-(i?0:input.coordinator.bytes)<11*m||!go(i)) return null;
      const ms=c.formats.q.layerMs*m;
      cycle+=ms; busy.push(ms+(i?0:input.coordinator.fixedMs));
    }
    return go(0)?{cycleMs:cycle,slowest:Math.max(...busy,...out,...into)}:null;
  };
  let count=0;
  const visit=(stages,used,start)=>{
    if(start===L) {
      let x;
      if(sharing) {
        try { const e=evaluate(p,stages); x={cycleMs:e.cycleMs,slowest:e.bottleneck.ms}; } catch { return; }
      } else if(!(x=whole(stages))) return;
      count++;
      best.serial=Math.min(best.serial,x.cycleMs);
      if(x.slowest<best.pipeline-1e-9) { best.pipeline=x.slowest; best.cycle=x.cycleMs; }
      else if(x.slowest<best.pipeline+1e-9) best.cycle=Math.min(best.cycle,x.cycleMs);
      return;
    }
    for(const g of groups) if(!g.some(i=>used.has(i))) for(let end=start+1;end<=L;end++)
      visit([...stages,{cards:g,lead:g[0],start,end}],new Set([...used,...g]),end);
  };
  visit([],new Set(),0);
  return {...best,count};
}

test('layers on one machine or site are always consecutive',()=>{
  // a and c are neighbors in one box. b is far away, but going a, b, c would
  // win if a machine could be visited twice, because a-c has a bad link.
  const make=place=>prepare(problem({cards:[card('a',1,22,place('here')),card('b',1,11,place('there')),card('c',1,11,place('here'))],
    links:[link('a','b',.1),link('b','c',.1),link('a','c',200)]}));
  for(const [kind,place] of [['system',x=>({system:x})],['site',x=>({system:undefined,site:x})]]) {
    const p=make(place);
    for(const mode of ['serial','pipeline']) {
      const x=search(p,mode),order=x.stages.map(s=>s.cards[0].id).join('');
      assert.ok(['acb','bac','bca','cab'].includes(order),mode+' '+order);
    }
    for(const order of [[0,1,2],[2,1,0]]) {
      const stages=order.map((i,k)=>({cards:[i],start:[0,1,2][k],end:[1,2,4][k]}));
      if(order[0]===0) stages[0].end=stages[1].start=2,stages[1].end=stages[2].start=3;
      else stages[1].end=2;
      assert.throws(()=>evaluate(p,stages),new RegExp('Layers on one '+kind+' must be consecutive: here appears twice'));
    }
  }
  // Without the shared name the same detour is allowed, and it wins.
  const free=make(x=>({system:undefined}));
  assert.match(search(free,'serial').stages.map(s=>s.cards[0].id).join(''),/^(abc|cba)$/);
});

for(const sharing of [false,true]) test('the search matches brute force '+(sharing?'with':'without')+' shared layers',()=>{
  const r=random(sharing?7:3),pick=(a,b)=>a+Math.floor(r()*(b-a+1));
  let fits=0,impossible=0,shared=0;
  for(let n=0;n<(sharing?160:250);n++) {
    const size=pick(1,sharing?3:4),cards=[],links=[];
    for(let i=0;i<size;i++) cards.push(card('c'+i,pick(1,12)/2,pick(0,60),
      r()<(sharing?.25:.5)?{system:r()<.7?'other':undefined}:{}));
    for(let i=0;i<size;i++) for(let j=0;j<i;j++) if(r()<.85)
      links.push(link('c'+j,'c'+i,r()<.5?.05*pick(1,9):pick(2,20),pick(5,400),{jitterMs:pick(0,2)/10}));
    const input=problem({cards,links,layers:pick(1,5),fixedMs:pick(0,4),bytes:pick(0,9)});
    const expertShares=Array.from({length:input.model.layers},()=>{
      const w=Array.from({length:8},()=>r()**3+.01),sum=w.reduce((a,b)=>a+b,0);
      return Float64Array.from(w,x=>x/sum);
    });
    const p=prepare(input,{expertShares,sharing}),b=brute(input,p,sharing);
    const serial=search(p,'serial'),pipeline=search(p,'pipeline');
    if(!b.count) { assert.equal(serial,null); assert.equal(pipeline,null); impossible++; continue; }
    fits++;
    near(serial.cycleMs,b.serial); near(pipeline.bottleneck.ms,b.pipeline); near(pipeline.cycleMs,b.cycle,1e-5);
    assert.ok(serial.complete&&pipeline.complete);
    shared+=Number([serial,pipeline].some(x=>x.stages.some(s=>s.cards.length>1)));
  }
  assert.ok(fits>20&&impossible>5,fits+' '+impossible);
  if(sharing) assert.ok(shared>5,'shared in '+shared);
});

test('popular experts go to the faster card and copies follow popularity',()=>{
  const w=Array.from({length:64},(_,i)=>1/(i+1)),sum=w.reduce((a,b)=>a+b,0),p=w.map(x=>x/sum);
  const x=assignExperts(p,[1,3],[64,64]),mean=k=>p.filter((_,e)=>x.owner[e]===k).reduce((a,b)=>a+b,0)/x.owner.filter(o=>o===k).length;
  assert.ok(mean(0)>5*mean(1));
  near(x.load[0],.75,.03);
  // The slow card has few slots. Cold experts return to the fast one.
  const tight=assignExperts(p,[1,3],[64,20]);
  assert.equal(tight.owner.filter(o=>o===1).length<=20,true);
  assert.equal(tight.owner.includes(-1),false);
  assert.equal(assignExperts(p,[1,3],[40,20]),null);
  assert.deepEqual(addCopies([.1,.4,.3,.2],[0,0,1,1],[1,2]),[[2],[1,0]]);
  const none=replay(p,x.owner,[[],[]],[1,3],[0,0],{tokens:8,picks:4});
  const copies=replay(p,x.owner,addCopies(p,x.owner,[0,20]),[1,3],[0,0],{tokens:8,picks:4});
  assert.ok(copies.ms<none.ms);
});

test('expert assignment stays close to the best of all assignments',()=>{
  const r=random(11);
  let worst=1,total=0;
  for(let n=0;n<200;n++) {
    const w=Array.from({length:9},()=>r()+.05),sum=w.reduce((a,b)=>a+b,0),p=w.map(x=>x/sum);
    const times=[1,1+2*r()],slots=[3+Math.floor(r()*7),6+Math.floor(r()*4)];
    let best=Infinity;
    for(let mask=0;mask<512;mask++) {
      let k=0,load=0;
      for(let e=0;e<9;e++) if(mask>>e&1) { k++; load+=p[e]; }
      if(k<=slots[1]&&9-k<=slots[0]) best=Math.min(best,Math.max(times[0]*(1-load),times[1]*load));
    }
    const x=assignExperts(p,times,slots);
    const ratio=x.finish/best;
    assert.ok(ratio>=1-1e-9);
    worst=Math.max(worst,ratio); total+=ratio/200;
  }
  // Nine experts are coarse. The gap shrinks with 512.
  assert.ok(total<1.1&&worst<1.6,total+' '+worst);
});

test('the batch imbalance matches a direct simulation',()=>{
  near(busiest([1,0],[2,2],[0,0],10),2);
  // One selection always lands on one of two equal cards.
  near(busiest([.5,.5],[1,1],[0,0],1),1);
  near(busiest([.5,.5],[1,1],[0,0],2),.75);
  const r=random(5);
  for(const [load,times] of [[[.6,.4],[1,1.5]],[[.5,.3,.2],[1,1.5,2]]]) {
    let sum=0;
    for(let n=0;n<20000;n++) {
      const k=load.map(()=>0);
      for(let i=0;i<40;i++) { const x=r(); k[x<load[0]?0:x<load[0]+load[1]?1:2]++; }
      sum+=Math.max(...k.map((c,i)=>c/40*times[i]));
    }
    near(busiest(load,times,load.map(()=>0),40),sum/20000,.02);
  }
});

const counts=(n,rows)=>({format:'radiance-expert-stats/1',n_layers:4,n_trunk_layers:3,n_experts:4,layer_experts:[0,4,4,4],
  counts:{prefill:[[],...rows,[n,n,n,n]],decode:[[],[1,0,0,0],[],[]],mixed:[[],[],[],[]],draft:[[],[],[],[9,9,9,9]]}});

test('expert counts skip the draft head and keep later files for the check',async()=>{
  const model={layers:2,experts:4,expertsPerToken:2};
  assert.deepEqual(readCounts([counts(5,[[1,2,3,4],[4,3,2,1]])],model).map(r=>[...r]),[[2,2,3,4],[4,3,2,1]]);
  assert.throws(()=>readCounts([{format:'other'}],model),/Unknown/);
  assert.throws(()=>readCounts([counts(1,[[1,2,3,4],[1,2,3,4]])],{...model,layers:3}),/routed layers/);
  const dir=await mkdtemp(join(tmpdir(),'moenet-placement-'));
  try {
    for(const [i,row] of [[8,0,0,0],[0,8,0,0],[0,0,8,0],[0,0,0,8]].entries())
      await writeFile(join(dir,'a-'+i+'.json'),JSON.stringify(counts(1,[row,row])));
    const c=await loadCounts(dir,model,.5);
    assert.deepEqual([c.train.files,c.test.files],[2,2]);
    assert.equal(c.train.shares[1][2]+c.train.shares[1][3],0);
    assert.equal(c.test.shares[1][0]+c.test.shares[1][1],0);
    await assert.rejects(loadCounts(dir,model,.01),/holdout/);
    for(const i of [2,3]) {
      const shifted=counts(1,[[1,2,3,4],[4,3,2,1]]);
      shifted.layer_experts=[4,0,4,4];
      shifted.counts.prefill[0]=[1,2,3,4];
      await writeFile(join(dir,'a-'+i+'.json'),JSON.stringify(shifted));
    }
    await assert.rejects(loadCounts(dir,model,.5),/different routed layers/);
  } finally { await rm(dir,{recursive:true,force:true}); }
});

test('the examples are consistent with both live runs',async()=>{
  // The inputs come from these runs. This checks the arithmetic, not accuracy.
  const input=await example('1r9700'),halves=[{cards:[0],start:0,end:14},{cards:[1],start:14,end:28}];
  const p=prepare(input),run2=evaluate(p,halves);
  near(run2.cycleMs,241,.1);
  near(run2.serialTokensPerSecond,33.2,.05);
  // The preflight of alpha.3 counted the same bytes for the R9700. The GGUF
  // headers of its two files add 38,415,552 bytes that are not tensors.
  const r=run2.stages[1].cards[0];
  assert.equal(r.weightBytes+r.stateBytes+38415552,33664352256-21318344960);
  // Run 1 differs only in the send time. It took 310 ms, 26 tok/s.
  override(input,'links.rtx5090-r9700-a.transferMs.ba',86,'measured');
  const run1=evaluate(prepare(input),halves);
  near(run1.cycleMs,307,.1);
  near(run1.serialTokensPerSecond,26,.1);
});

test('MXFP4 7/7/14 includes every shard, coordinator and cache at 32768 positions',async()=>{
  const input=await example('mxfp4');
  override(input,'model.cutEvery',7);
  const p=prepare(input,{sharing:false});
  const plan=evaluate(p,[{cards:[0],start:0,end:7},{cards:[1],start:7,end:14},{cards:[2],start:14,end:28}]);
  const cards=plan.stages.map(s=>s.cards[0]),kv=1280*32768,recurrent=2343168;
  assert.deepEqual(cards.map(c=>c.weightBytes),[12786216512,12720437568,12786216704*2]);
  assert.deepEqual(cards.map(c=>c.stateBytes),[2*kv+7*recurrent,2*kv+6*recurrent,4*kv+14*recurrent]);
  assert.equal(cards[0].keptBytes,p.model.overheadBytes+2380282368+3530462432+kv+5*recurrent);
  assert.ok(cards.every(c=>c.spareBytes>0));
});

test('assumed inputs are listed and malformed inputs are rejected',async()=>{
  const input=await example('2r9700'),p=prepare(input);
  assert.ok(p.assumed.some(a=>a.name==='coordinator.fixedMs'));
  assert.ok(!p.assumed.some(a=>a.name==='r9700-a.UD-IQ2_XXS.layerMs'));
  override(input,'coordinator.fixedMs',0);
  assert.equal(prepare(input).coordinator.fixedMs,0);
  assert.throws(()=>override(input,'cards.nope.freeBytes',1),/Unknown input path/);
  const good=()=>problem({cards:[card('a',1,99),card('b',1,99)],links:[link('a','b',5)]});
  const bare=good(); delete bare.links[0].loss;
  assert.deepEqual(prepare(bare).assumed.map(a=>a.name),['a-b.loss']);
  const dotted=good();
  dotted.cards[1].id=dotted.links[0].b='a.extra';
  override(dotted,'cards.a.extra.freeBytes',11);
  override(dotted,'model.batchTokens',8);
  assert.equal(prepare(dotted).cards[1].freeBytes,11);
  assert.equal(prepare(dotted).model.batchTokens,8);
  for(const change of [x=>{ x.cards[0].formats.q.layerMs=0; },x=>{ x.cards[1].id='a'; },x=>{ x.links[0].b='z'; },
    x=>{ x.model.stateBytes={assumed:[0,0,0,0],measured:[1,1,1,1]}; },x=>{ x.model.wireBytes=0; },
    x=>{ x.cpu=true; },x=>{ x.links[0].transferMs=1; },x=>{ x.model.formats.q.expertBytes=11; },x=>{ x.coordinator.card='z'; },
    x=>{ x.cards[0].freeBytes={measured:1,assumed:2}; },x=>{ x.links.push(link('b','a',5)); }]) {
    const x=good(); change(x);
    assert.throws(()=>prepare(x));
  }
});

test('the command prints its reasoning, JSON and a failing exit code when nothing fits',()=>{
  const file=fileURLToPath(new URL('../examples/placement-1r9700.json',import.meta.url));
  const text=execFileSync(process.execPath,[tool,file],{encoding:'utf8'});
  assert.match(text,/r9700-a is unused: the best placement with it/);
  assert.match(text,/Assumed, not measured/);
  const json=JSON.parse(execFileSync(process.execPath,[tool,file,'--json','--layers','rtx5090=14,r9700-a=14'],{encoding:'utf8'}));
  near(json.plans.given.cycleMs,241,.1);
  assert.match(execFileSync(process.execPath,[tool,file,'--splits','rtx5090,r9700-a'],{encoding:'utf8'}),/14\/14/);
  const splits=[tool,file,'--splits','rtx5090,r9700-a','--json','--set','model.cutEvery=10'];
  const rows=JSON.parse(execFileSync(process.execPath,splits,{encoding:'utf8'})).rows;
  assert.deepEqual(rows.slice(1).map(r=>r[0]),['0/28','10/18','20/8','28/0']);
  assert.equal(spawnSync(process.execPath,[...splits,'--set','cards.rtx5090.freeBytes=1']).status,1);
  assert.equal(spawnSync(process.execPath,[tool,file,'--splits','rtx5090,unknown']).status,1);
  const none=spawnSync(process.execPath,[tool,file,'--set','cards.r9700-a.freeBytes=2e9','--set','cards.rtx5090.freeBytes=2e10'],{encoding:'utf8'});
  assert.equal(none.status,1);
  assert.match(none.stdout,/Nothing fits/);
  assert.notEqual(spawnSync(process.execPath,[tool,file,'--mode','cpu']).status,0);
});
