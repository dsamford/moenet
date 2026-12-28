import test from 'node:test';
import assert from 'node:assert/strict';
import {config,sequence} from '../runtime/wan/suite.mjs';
import {validate} from '../runtime/wan/decoder.mjs';
import {defaults,networkCost,extend,validateCost} from '../runtime/wan/net-cost.mjs';
import {profiles,routed} from '../runtime/wan/network.mjs';
import {decisions} from '../tools/network-sensitivity.mjs';

const args=['--dir','layout','--mtp','head','--control','base','--out','new.json','--widths','3,auto,net'];
const estimate=['--net-paths','tools/residential.json'];

test('net requires MTP, coherent cost parameters and separate estimates on unshaped peers',()=>{
  assert.throws(()=>config(['--model','m','--out','r.json','--widths','0,net']));
  assert.throws(()=>config([...args,'--peers','peers.json']));
  assert.throws(()=>config([...args,...estimate]));
  assert.throws(()=>config([...args,'--base-us','0']));
  assert.throws(()=>config([...args,'--extra-us','100000001']));
  assert.throws(()=>config([...args,'--extra-us','1.4']));
  assert.throws(()=>config([...args.slice(0,-2),'--extra-us','40000']));
  const real=config([...args,'--peers','peers.json',...estimate,'--base-us','90000']);
  assert.deepEqual(real.links,{internet:profiles.loopback});
  assert.equal(real.policy.baseUs,90000);
  assert.equal(real.policy.estimate.paths.length,4);
  const c=config([...args,'--links','residential,gig8']);
  assert.deepEqual(c.policy,defaults);
  const order=sequence(c);
  for(const link of Object.keys(c.links)) {
    const first=order.filter(r=>r.link===link).slice(0,9);
    for(const k of [3,'auto','net'])
      assert.deepEqual(first.flatMap((r,i)=>r.k===k?[i%3]:[]).sort(),[0,1,2]);
  }
});

const price={baseUs:400000,extraUs:110000,...networkCost(profiles.gig8,[{blocks:routed}])};

test('strict time-per-commit comparison stops on a tie and validates the input range',()=>{
  // A 1.4 logit gap gives 500/1000 first-prefix score with neutral
  // history, and a 250/1000 incremental score for a second proposal.
  const tie={baseUs:500000,extraUs:100000,fixedUs:0,rowUs:0};
  assert.equal(extend(tie,[1400],[2,2,2]),false);
  assert.equal(extend({...tie,fixedUs:1},[1400],[2,2,2]),true);
  for(const v of [{baseUs:0},{extraUs:-1},{fixedUs:Infinity},{rowUs:0.2},{fixedUs:100000001}])
    assert.throws(()=>validateCost({...price,...v}));
});

test('validator rejects same output when decision fails to account for the path',()=>{
  const net={method:'network',promptTokens:5,generatedTokens:4,tokens:[8,11,10,12],
    firstTokenMs:80,wallMs:140,logitHashes:Array(4).fill('1'.repeat(64)),eog:[2],stop:'cap',
    cost:price,checkpointBytes:0,draftMs:3,syncMs:1,syncRows:7,
    steps:[{draft:1,gaps:[500],proposals:[11],accepted:1,committed:2,replay:0,trimmed:0,ms:45},
           {draft:0,gaps:[],proposals:[],accepted:0,committed:1,replay:0,trimmed:0,ms:15}]};
  assert.equal(validate(net,'net',4).accepted,1);
  assert.throws(()=>validate({...net,cost:{...price,fixedUs:1200000}},'net',4),/depth/);
  assert.throws(()=>validate({...net,cost:undefined},'net',4),/cost/);
  const early={...net,tokens:[2],logitHashes:net.logitHashes.slice(0,1),stop:'eog',draftMs:0,
    generatedTokens:1,syncRows:5,steps:[]};
  assert.equal(validate(early,'net',64).passes,0);
});

test('independent path sensitivity keeps the same candidate states and respects terminal tokens',()=>{
  const row={cap:10,steps:[
    {draft:3,gaps:[4000,4000,4000],accepted:1,committed:2},
    {draft:1,gaps:[4000],accepted:1,committed:1}]};
  const expensive=decisions([row],{...price,fixedUs:3000000});
  assert.equal(expensive.positions,2);
  assert.equal(expensive.depth3,1);
  assert.equal(expensive.depth1,1);
  assert.equal(expensive.meanDepth,2);
  assert.throws(()=>decisions([{...row,cap:4}],price));
});
