import test from 'node:test';
import assert from 'node:assert/strict';
import {networkCost,extend} from '../runtime/wan/net-cost.mjs';
import {profiles,residential,routed} from '../runtime/wan/network.mjs';

const banks=[{blocks:routed.slice(0,9)},{blocks:routed.slice(9)}];

test('network cost counts each of 28 routed sites and rounds only after summing',()=>{
  // Each request and reply has a 16-byte header. An extra row adds
  // 3152 bytes upstream and 3072 downstream at every routed site.
  const cases=[
    ['loopback',0,0],['latency',840000,0],['bandwidth',155,30536],
    ['cable',840155,30536],['fiber',336007,1394],['gig8',336001,174]
  ];
  for(const [name,fixedUs,rowUs] of cases) {
    assert.deepEqual(networkCost(profiles[name],banks),{fixedUs,rowUs},name);
    assert.deepEqual(networkCost(profiles[name],[{blocks:routed}]),{fixedUs,rowUs},name);
  }
  assert.deepEqual(networkCost(profiles.cable,[]),{fixedUs:0,rowUs:0});
});

test('residential costs weight each directional path by its assigned blocks',()=>{
  const profile=residential({
    client:{upMbps:100,downMbps:50},
    workers:[
      {rttMs:7,upMbps:100,downMbps:25},
      {rttMs:18,upMbps:10,downMbps:250}
    ]
  });
  // One 25/50 path and three 100/10 paths total 61049.92 and 9629.44 us.
  const owners=[{blocks:[3]},{blocks:[4,5,7]}];
  assert.deepEqual(networkCost(profile,owners),{fixedUs:61050,rowUs:9629});
  assert.throws(()=>networkCost(profile,owners.slice(0,1)));
  assert.throws(()=>networkCost(profile,[...owners,{blocks:[8]}]));
});

const compute={baseUs:400000,extraUs:110000};
const link=(rttMs,upMbps)=>({...networkCost({rttMs,upMbps,downMbps:300},banks),...compute});
const intervals=1000;

// Sweep gaps at both decision positions. Check ordering without fixing
// the policy's cutoffs. Count extensions over the interior of the sweep.
function decisions(cost,trust=2) {
  return [1,2].map(depth=>{
    let previous=false,extensions=0;
    for(let i=0;i<=intervals;i++) {
      const gap=i*10;
      const yes=extend(cost,Array(depth).fill(gap),Array(3).fill(trust));
      assert.equal(typeof yes,'boolean');
      assert.ok(!previous||yes,`larger gap suppressed extension at depth ${depth}, gap ${gap}`);
      if(yes&&i>0&&i<intervals) extensions++;
      previous=yes;
    }
    return extensions;
  });
}

function moreWilling(cautious,willing) {
  assert.ok(cautious.every((count,i)=>count<=willing[i]),'extension ordering reversed');
  assert.ok(willing.some((count,i)=>count>cautious[i]),
    'expected a different decision at an intermediate gap');
}

test('higher RTT favors extending the draft at the same upload rate',()=>{
  moreWilling(decisions(link(1,1000)),decisions(link(40,1000)));
});

test('a slower upload discourages extending at the same RTT',()=>{
  moreWilling(decisions(link(12,1)),decisions(link(12,1000)));
});

test('larger gaps and better acceptance history favor deeper drafts',()=>{
  // At very low latency even a confident second draft can cost more
  // than the expected benefit of attempting a third.
  const cost=link(18,100);
  const neutral=decisions(cost);
  assert.ok(neutral.every(count=>count>0&&count<intervals-1));
  moreWilling(decisions(cost,0),neutral);
  moreWilling(neutral,decisions(cost,4));
});

test('a one-token prefix can consider the next position but cannot use third-position feedback',()=>{
  const cost=link(1,100);
  let changed=false;
  for(let i=0;i<=intervals;i++) {
    const prefix=[10*i];
    const low=extend(cost,prefix,[2,0,0]);
    const high=extend(cost,prefix,[2,4,0]);
    assert.equal(high,extend(cost,prefix,[2,4,4]));
    assert.ok(!low||high);
    changed||=low!==high;
  }
  assert.ok(changed);
  assert.throws(()=>extend(cost,[],[2,2,2]));
  assert.throws(()=>extend(cost,[100,200,300],[2,2,2]));
});
