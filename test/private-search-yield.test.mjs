import test from 'node:test';
import assert from 'node:assert/strict';
import {choosePrivateFlash} from '../runtime/wan/private-search.mjs';
import {budget} from '../runtime/wan/flash-private-plan.mjs';

// Run the same search with no elapsed time, then with time advancing
// between checkpoints. Cached quote promises cannot themselves yield a
// turn to the enrollment socket's heartbeat timer.
test('private Flash returns control during cached capacity and speed searches without changing the decision',async t=>{
  const GiB=2**30,modelSha256='a'.repeat(64),settings={context:32768,rollback:7,mtp:true,returnHead:true,scratchBytes:GiB};
  const cards=Array.from({length:6},(_,i)=>{
    const worker={backend:i?'hip':'cuda',arch:i?'gfx1201':'sm_120',path:'matrix',experts:'int8',expertIpc:true,expertPoolV1:true};
    const bytes=budget({worker},6*i,6*i+6,settings,!i).estimatedVramBytes;
    return {id:'Vulkan'+Math.max(0,i-1),pci:'0000:0'+(i+1)+':00.0',worker,freeBytes:bytes+(i===1?-.125:2)*GiB};
  });
  const sites=[{id:'home',devices:[cards[0]]},{id:'lab',devices:cards.slice(1)}];
  const caches=new Map(sites.map(s=>[s.id,{whole:new Map(),splits:new Map()}]));
  const options={sites,modelSha256,cache:id=>caches.get(id)};
  const ask=(_,q)=>({version:1,modelSha256,shapes:[{phase:'prefill',rows:8,share:1}],
    whole:q.cards.map(card=>({card,us:Array.from({length:36},()=>[1000])})),
    splits:q.splits.map(s=>s.helpers[0][1]===128?{sets:[s.layer.toString(16).padStart(64,'0')],us:[[950,900,50]]}:null)});
  let elapsed=0,step=0;
  t.mock.method(performance,'now',()=>elapsed+=step);
  const {trips,...cold}=await choosePrivateFlash({...options,ask});
  assert.ok(trips.lab>0&&cold.route.moves.length>0);
  let turns=0;
  const tick=()=>{turns++;timer=setImmediate(tick);};
  let timer=setImmediate(tick);
  try {
    step=2;
    const {trips,...warm}=await choosePrivateFlash({...options,ask:()=>assert.fail('expected cache hit')});
    assert.deepEqual(warm,cold);
    assert.deepEqual(trips,{home:0,lab:0});
    assert.ok(turns>1,'expected multiple event-loop turns while searching');
  } finally {clearImmediate(timer);}
});
