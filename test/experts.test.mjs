import test from 'node:test';
import assert from 'node:assert/strict';
import { selectDevices } from '../runtime/devices.mjs';
import { partition, prepare, gather, compare } from '../runtime/experts.mjs';
import { dist } from '../runtime/bench.mjs';

const hip={vendor:'amd',backend:'hip',name:'mock AMD',index:0};
const cuda={vendor:'nvidia',backend:'cuda',name:'mock NVIDIA',index:0};
const ids=Array.from({length:10},(_,i)=>i);
const latent=()=>new Float32Array(768);
const route={ids,weights:ids.map(()=>.316),input:latent()};
const bank={layer:5,route:async()=>route,load:async id=>({id,layer:5}),
  finish:async x=>new Float32Array(3072).fill(x[0]),
  shared:async()=>new Float32Array(3072).fill(1)};

test('auto uses distinct vendors, never counts duplicate adapters or unrequested CPU',()=>{
  assert.deepEqual(selectDevices([cuda,hip], 'auto'),[hip,cuda]);
  assert.deepEqual(selectDevices([cuda,hip], 'mixed-reverse'),[cuda,hip]);
  assert.deepEqual(selectDevices([cuda,cuda],'auto'),[cuda]);
  const direct={...cuda,backend:'d3d11'};
  assert.deepEqual(selectDevices([cuda,direct],'cross-api'),[cuda,direct]);
  assert.deepEqual(selectDevices([cuda,direct],'cross-api-reverse'),[direct,cuda]);
  assert.throws(()=>selectDevices([cuda,direct],'mixed'),/eligible/);
  assert.throws(()=>selectDevices([cuda,cuda],'mixed'),/eligible/);
  assert.throws(()=>selectDevices([],'auto'),/eligible/);
  assert.throws(()=>selectDevices([hip,cuda],'mixed','cuda'),/eligible/);
  assert.equal(selectDevices([],'cpu')[0].vendor,'cpu');
  assert.throws(()=>partition([1,1],[hip,cuda]));
});

test('one dispatch uses both worker queues and consumes every selected expert in either order',async()=>{
  for (const order of [[hip,cuda],[cuda,hip]]) {
    const assigned=new Map(),closed=[];
    let active=0,overlap=0;
    const session=await prepare(bank,order,undefined,device=>({
      load:async experts=>assigned.set(device,experts.map(e=>e.id)),
      run:async(slot,x)=>{
        assert.equal(x,route.input);
        active++;overlap=Math.max(active,overlap);
        await new Promise(r=>setImmediate(r));
        active--;
        return {values:latent().fill(assigned.get(device)[slot]+1),deviceMs:.2};
      },
      close:async()=>closed.push(device)
    }));
    const result=await session.forward();
    assert.equal(overlap,2);
    assert.deepEqual(assigned.get(order[0]),[0,2,4,6,8]);
    assert.deepEqual(assigned.get(order[1]),[1,3,5,7,9]);
    assert.ok(result.values.every(v=>Math.abs(v-(55*.316+1))<1e-5));
    assert.deepEqual(result.contributions.map(c=>c.consumedExperts),[5,5]);
    await session.close();
    assert.deepEqual(closed,order);
  }
});

test('failed worker closes both, prevents partial return or later stale responses',async()=>{
  const closed=[];
  const session=await prepare(bank,[hip,cuda],undefined,device=>({
    load:async()=>{},run:async()=>{
      if(device===cuda) throw Error('offline');
      return {values:latent(),deviceMs:.2};
    }, close:async()=>closed.push(device)
  }));
  await assert.rejects(session.forward(),/offline/);
  assert.equal(closed.length,2);
  await assert.rejects(session.forward(),/closed/);
});

test('gather rejects missing, duplicated, malformed and nonfinite values',()=>{
  const replies=ids.map(id=>({id,values:latent().fill(id)}));
  assert.deepEqual(gather(route,replies),gather(route,replies.slice().reverse()));
  assert.throws(()=>gather(route,replies.slice(1)));
  assert.throws(()=>gather(route,[replies[1],...replies.slice(1)]));
  replies[0].values[4]=NaN;
  assert.throws(()=>gather(route,replies));
  assert.throws(()=>compare([NaN],[1]));
  assert.equal(compare([0,1,1.2],[0.00001,1,1]).bad,1);
});

test('nearest rank percentiles preserve unsorted raw samples',()=>{
  const samples=[3,1,2];
  assert.deepEqual(dist(samples),{n:3,mean:2,p50:2,p95:3,p99:3});
  assert.deepEqual(samples,[3,1,2]);
  assert.throws(()=>dist([]));
});
