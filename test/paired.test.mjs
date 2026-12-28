import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {residential,header,routed,maxContext} from '../runtime/wan/network.mjs';
import {chainHello,verifyHello} from '../runtime/wan/chain-protocol.mjs';
import {config} from '../runtime/wan/suite.mjs';
import {requestDeadline,nextHeaderDeadline} from '../runtime/wan/context.mjs';
import {order,scheduler} from '../tools/paired-run.mjs';
import {measuredPaths} from '../tools/paired-paths.mjs';
import {routeEdges} from '../runtime/wan/route.mjs';
import {summarize} from '../tools/wsl-links.mjs';
import {traffic,audit} from '../tools/paired-report.mjs';
import {prefillCost} from '../tools/paired-capacity.mjs';

const load=name=>JSON.parse(readFileSync(new URL('../results/paired-'+name+'.json',import.meta.url)));
test('context is explicit, bounded and checked at each peer',()=>{
  const make=size=>config(['--model','m','--out','demo.json','--context',String(size)]);
  const m=load('interop-direct').layout;
  const owners=m.banks.map((b,i)=>({
    ...b,blocks:routed.slice(7*i,7*i+7),device:'CPU',compact:true,segment:true,chain:true
  }));
  for(let context=4096;context<=maxContext;context*=2) {
    assert.equal(make(context).context,context);
    const nodes=owners.map(o=>({...o,context}));
    const hello=chainHello(m,nodes,Array(5).fill(100));
    for(let i=0;i<4;i++) verifyHello(hello,m,i,nodes[i]);
    nodes[1].context=context===4096?8192:4096;
    assert.throws(()=>verifyHello(hello,m,1,nodes[1]));
    assert.throws(()=>chainHello(m,nodes,Array(5).fill(100)));
  }
  for(const size of [0,4095,4097,1048577,2097152,'01000','1e6']) assert.throws(()=>make(size));
});

test('million-position prefill framing conserves bytes across all 16384 groups',()=>{
  const prompt=maxContext-48,widths=[];
  for(let p=0;p<prompt;p+=64) {
    const w=Math.min(64,prompt-p);
    const buf=Buffer.alloc(16);
    const wide=p>=65536;
    buf.write(wide?'MSG2':'MSG1');
    buf.writeUInt32LE(widths.length+1,4);
    buf.writeUInt32LE(3,8);
    buf.writeUInt32LE(wide?p*64+w-1:p*65536+w,12);
    const row=header(buf,widths.length+1);
    assert.equal(row.position,p);
    widths.push(row.rows);
  }
  const n=widths.length;
  assert.equal(n,16384);
  const one=prompt*36864+n*16;
  const take=direct=>traffic({groupRows:widths,calls:n*(direct?1:4),expertCalls:n*28,
    upBytes:one*(direct?1:4),downBytes:one*(direct?1:4),peerBytes:direct?one*3:0,
    telemetryBytes:direct?n*160:0},direct);
  const c=take(false),d=take(true);
  assert.equal(c.crossOsBytes,d.crossOsBytes);
  assert.equal(d.residualBytes,c.residualBytes*5/8);
  assert.equal(d.coordinatorBytes,c.coordinatorBytes/4);
  const hub=prefillCost(prompt,8000,12,false),chain=prefillCost(prompt,8000,12,true);
  assert.equal(chain.rawBytes,d.residualBytes);
  assert.equal(hub.rawBytes,c.residualBytes);
  assert.equal(chain.crossBytes-hub.crossBytes,d.diagnosticBytes);
  assert.ok(chain.allSeparateLinkSeconds<hub.allSeparateLinkSeconds);
  assert.ok(chain.twoSiteLinkSeconds>hub.twoSiteLinkSeconds);
});

test('counterbalanced scheduler waits for the expected participant, propagates failure',async()=>{
  const plan=order(4),clock=scheduler(plan);
  let busy=0;
  const runner=async mode=>{
    for(const step of ['warmup',1,2,3,4,'probe']) {
      await clock.schedule(mode,step,async()=>{
        assert.equal(busy++,0);
        await new Promise(resolve=>setImmediate(resolve));
        busy--;
        return {wallMs:0,tokenHash:'example'};
      });
    }
  };
  await Promise.all([runner('direct'),runner('compact')]);
  assert.deepEqual(clock.events.map(x=>[x.mode,x.step]),plan);
  assert.deepEqual(clock.events.filter(e=>typeof e.step==='number').map(e=>e.mode[0]),[...'cddccddc']);
  const failed=scheduler(plan);
  await Promise.all([
    assert.rejects(failed.schedule('direct','warmup',()=>{}),/session/),
    assert.rejects(failed.schedule('compact','warmup',()=>{throw Error('session failed');}),/session/)
  ]);
});

test('raw probe samples reconstruct all three observed inter-worker rates',()=>{
  const {sessions}=load('links');
  const measurements=summarize(sessions);
  const estimate=measuredPaths(sessions);
  assert.deepEqual(estimate,load('observed'));
  const profile=residential(estimate);
  const direct=routeEdges(profile,true);
  assert.deepEqual(direct.slice(1,4).map(e=>e.mbps),measurements.direct.slice(1,4).map(e=>e.goodputMbps.p50));
  for(const bad of [[1,2],[0,2,3],[1,2,8001],[NaN,2,3]])
    assert.throws(()=>residential({...estimate,interWorkerMbps:bad}));
  sessions[0].reverse.bulkMs.pop();
  assert.throws(()=>summarize(sessions));
});

test('the full paired experiment compares complete local outputs and disjoint timing windows',()=>{
  const l=load('local'),c=load('compact'),d=load('direct'),events=load('order'),links=load('links');
  const {summary,rows,pairs}=audit(l,c,d,events,links);
  assert.equal(pairs.length,4);
  assert.equal(rows.length,8);
  assert.ok(summary.every(s=>s.matchedTokens===s.tokens&&s.matchedLogits===s.tokens));
  const stale=structuredClone(events);
  stale[2].started=stale[1].started;
  assert.throws(()=>audit(l,c,d,stale,links),/overlap/);
  const bad=structuredClone(d);
  bad.rows[0].network.groupPositions[22]++;
  assert.throws(()=>audit(l,c,bad,events,links));
  const wrong=structuredClone(c);
  wrong.deployment.roles[1].platform='win32';
  assert.throws(()=>audit(l,wrong,d,events,links));
});

test('native endpoints retain token and logit evidence separately',()=>{
  const l=load('local'),c=load('linux-compact'),d=load('linux-direct'),events=load('linux-order');
  const {rows}=audit(l,c,d,events,load('links'),true);
  assert.equal(rows.length,4);
  assert.ok(rows.every(row=>row.engine==='native'));
  assert.ok(rows.every(row=>row.matchedTokens===46&&row.prefixTokens===24&&row.matchedLogits===0));
  const ref=l.rows.find(r=>r.k===0);
  for(const r of [...c.rows,...d.rows]) {
    assert.deepEqual(r.logitHashes,d.rows[0].logitHashes);
    assert.deepEqual(r.tokens,d.rows[0].tokens);
    assert.deepEqual(r.tokens.flatMap((v,i)=>v===ref.tokens[i]?[]:[i+1]),[25,38]);
    assert.equal(r.speedupVsLocalGreedy,null);
  }
  const mismatch=load('native-direct');
  assert.equal(mismatch.rows[0].matchesGreedy,true);
  assert.equal(mismatch.rows[0].matchesLogits,false);
  assert.equal(mismatch.rows[0].speedupVsLocalGreedy,null);
  const bad=structuredClone(c);
  bad.rows[0].matchesLogits=!c.rows[0].matchesLogits;
  assert.throws(()=>audit(l,bad,d,events,load('links'),true));
});

test('tokenizer boundary evidence reserves the output window',()=>{
  const report=load('tokenizer');
  assert.equal(report.contextAllocated,false);
  assert.equal(report.tokenizer.context,maxContext);
  assert.deepEqual(report.tokenizer.cases.map(c=>c.budgetAccepted),[true,false,false]);
  assert.deepEqual(report.tokenizer.cases.map(c=>c.promptTokens),[maxContext-48,maxContext-47,maxContext]);
});

test('only the paired endpoints wait through two full requests on the alternate graph',()=>{
  for(let size=4096;size<=maxContext;size*=2) {
    assert.equal(nextHeaderDeadline(600000,size),600000);
    assert.equal(nextHeaderDeadline(600000,size,false),600000);
    const budget=nextHeaderDeadline(600000,size,true);
    assert.ok(budget>2*requestDeadline(size)&&budget<2**31);
  }
});
test('same-shard synthetic check records a cross-build difference',()=>{
  const a=load('arithmetic'),bank=load('direct').layout.banks[1];
  assert.equal(a.sha256,bank.sha256);
  assert.deepEqual(a.blocks,bank.blocks);
  assert.equal(a.words,3*36864/4);
  assert.equal(a.mismatch,a.words);
  assert.notEqual(a.windows,a.linux);
  assert.ok(a.maxAbs>=a.rmse&&a.rmse>0&&a.relativeL2>0);
});

test('isolated native worker used the pinned shard at full capacity with a short synthetic prefix',()=>{
  const w=load('window'),bank=load('direct').layout.banks[1];
  assert.equal(w.kind,'moenet-context-segment-v1');
  assert.equal(w.sha256,bank.sha256);
  assert.deepEqual(w.blocks,bank.blocks);
  assert.equal(w.context,maxContext);
  assert.equal(w.generatedTokens,0);
  assert.equal(w.platform,'linux');
  assert.equal(w.device,'CPU');
  assert.ok(w.readyBytes.VmRSS>0&&w.afterBytes.VmHWM>=w.readyBytes.VmRSS);
  assert.deepEqual(w.steps.map(s=>[s.position,s.rows]),[[0,64],[64,4],[65,1],[0,64],[64,1],[65,1]]);
  for(const s of w.steps) {
    assert.match(s.residualSha256,/^[a-f0-9]{64}$/);
    assert.ok(s.serviceMs>0);
  }
  assert.equal(w.steps[0].residualSha256,w.steps[3].residualSha256);
  assert.equal(w.steps[2].residualSha256,w.steps[5].residualSha256);
  assert.ok(w.resetMatches&&w.rollbackMatches);
});
