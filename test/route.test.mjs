import test from 'node:test';
import assert from 'node:assert/strict';
import {profiles,residential} from '../runtime/wan/network.mjs';
import {routeEdges,routeCost} from '../runtime/wan/route.mjs';

const mixed=residential({
  client:{upMbps:100,downMbps:60},
  workers:[
    {upMbps:50,downMbps:300,rttMs:8},
    {upMbps:90,downMbps:40,rttMs:14},
    {upMbps:220,downMbps:200,rttMs:20},
    {upMbps:20,downMbps:180,rttMs:32}
  ]
});

test('direct route forwards one trunk state over five serial transfers',()=>{
  assert.deepEqual(routeEdges(profiles.cable,true),[
    {from:-1,to:0,mbps:25,delayMs:15},
    {from:0,to:1,mbps:25,delayMs:15},
    {from:1,to:2,mbps:25,delayMs:15},
    {from:2,to:3,mbps:25,delayMs:15},
    {from:3,to:-1,mbps:300,delayMs:15}
  ]);
  assert.deepEqual(routeCost(profiles.cable,true),{fixedUs:75021,rowUs:48169});
  // Round once. Rounding each edge first would erase all header costs.
  assert.deepEqual(routeCost(profiles.fiber,true),{fixedUs:30001,rowUs:1475});
  assert.deepEqual(routeCost(profiles.gig8,true),{fixedUs:30000,rowUs:184});
  assert.deepEqual(routeCost(profiles.surge,true),routeCost(profiles.gig8,true));
});

test('coordinator route pays each residential path in both directions',()=>{
  assert.deepEqual(routeEdges(mixed,false),[
    {from:-1,to:0,mbps:100,delayMs:4},{from:0,to:-1,mbps:50,delayMs:4},
    {from:-1,to:1,mbps:40,delayMs:7},{from:1,to:-1,mbps:60,delayMs:7},
    {from:-1,to:2,mbps:100,delayMs:10},{from:2,to:-1,mbps:60,delayMs:10},
    {from:-1,to:3,mbps:100,delayMs:16},{from:3,to:-1,mbps:20,delayMs:16}
  ]);
  assert.deepEqual(routeCost(profiles.cable,false),{fixedUs:120022,rowUs:51118});
  assert.deepEqual(routeCost(profiles.fiber,false),{fixedUs:48001,rowUs:2359});
});

test('worker edges use their own endpoint limits and measured RTTs when available',()=>{
  assert.deepEqual(routeEdges(mixed,true),[
    {from:-1,to:0,mbps:100,delayMs:4},
    {from:0,to:1,mbps:40,delayMs:5.5},
    {from:1,to:2,mbps:90,delayMs:8.5},
    {from:2,to:3,mbps:180,delayMs:13},
    {from:3,to:-1,mbps:20,delayMs:16}
  ]);
  const timePerBit=1/100+1/40+1/90+1/180+1/20;
  const estimate=routeCost(mixed,true);
  assert.deepEqual(estimate,{fixedUs:Math.round(47000+128*timePerBit),rowUs:Math.round(294912*timePerBit)});
  const measured={...mixed,interWorkerRttMs:[0,10,22]};
  assert.deepEqual(routeEdges(measured,true).map(e=>e.delayMs),[4,0,5,11,16]);
  assert.deepEqual(routeCost(measured,true),{...estimate,fixedUs:estimate.fixedUs-11000});
  assert.deepEqual(routeEdges(measured,false),routeEdges(mixed,false));
});

test('unbounded directions have zero serialization and leave the other link limiting',()=>{
  assert.deepEqual(routeCost(profiles.loopback,true),{fixedUs:0,rowUs:0});
  assert.deepEqual(routeCost(profiles.latency,true),{fixedUs:75000,rowUs:0});
  assert.deepEqual(routeCost(profiles.latency,false),{fixedUs:120000,rowUs:0});
  for(const [upMbps,downMbps] of [[20,null],[null,20]]) {
    const p={rttMs:0,upMbps,downMbps};
    assert.deepEqual(routeEdges(p,true).map(e=>e.mbps),[upMbps,20,20,20,downMbps]);
    assert.deepEqual(routeCost(p,true),{fixedUs:26,rowUs:58982});
  }
});

test('route construction rejects invalid or conflicting path inputs',()=>{
  for(const interWorkerRttMs of [null,[],[1,2],[1,2,3,4],[1,-1,3],[1,NaN,3],[1,Infinity,3],[1,,3]]) {
    assert.throws(()=>routeEdges({...mixed,interWorkerRttMs},true));
  }
  assert.throws(()=>routeEdges({...mixed,workers:mixed.workers.slice(1)},true));
  assert.throws(()=>routeCost({...mixed,paths:mixed.paths.slice(1)},false));
  assert.throws(()=>routeEdges({...mixed,paths:mixed.paths.toReversed()},true));
  assert.throws(()=>routeEdges({...profiles.cable,upMbps:0},true));
  assert.throws(()=>routeEdges(profiles.cable,'false'));
});
