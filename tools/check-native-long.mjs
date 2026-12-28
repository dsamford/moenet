// Offline evidence check. No native dependencies, model files or model execution.
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import {defaultContext} from '../runtime/wan/context.mjs';
import {cpuProfile} from '../runtime/wan/native-profile.mjs';
import {mtp} from '../runtime/wan/decoder.mjs';
import {routed} from '../runtime/wan/network.mjs';
import {controlIdentity,indexLimit,longCap as defaultCap,longInput,longTokens as defaultTokens,validateControl,
  stageFixture,firstPrefixDifference} from './native-long.mjs';
import {parity} from './native-parity.mjs';

export async function checkLong(report) {
  const {mixed,identity,workers,context,threads}=report;
  assert.equal(report.kind,'moenet-native-parity-v1');
  assert.ok(['direct','compact'].includes(report.layout));
  assert.equal(report.device,'CPU');
  assert.equal(report.transport,'Serial process pipes via Windows and WSL2');
  const fixture=report.stage===undefined?null:await stageFixture(report.stage);
  const longTokens=fixture?.promptTokens??defaultTokens;
  const longCap=fixture?.cap??defaultCap;
  assert.equal(context,fixture?.context??defaultContext);
  assert.ok(threads===1||threads===2);
  assert.deepEqual(report.inputs,fixture?.inputs??await longInput(),'Wrong regression prompt');
  assert.equal(report.cap,longCap);
  const local=validateControl(report,controlIdentity(threads,context,identity.engine,fixture));
  assert.ok(longTokens>indexLimit&&longTokens+longCap<=context);
  if(fixture) {
    assert.equal(report.layout,'direct');
    assert.equal(firstPrefixDifference(local,mixed,longTokens),null,'Prefill decision or logits diverged');
    assert.equal(mixed.firstPrefixDifference,null);
  }
  assert.equal(mixed.k,mtp.width);
  const comparison=parity(local,mixed);
  assert.deepEqual(comparison,{equal:true,firstTokenDifference:null,firstLogitDifference:null},
    'Distributed output differs from the local control');
  for(const [key,value] of Object.entries(comparison)) assert.equal(mixed[key],value);

  assert.equal(workers.length,4);
  for(const [i,w] of workers.entries()) {
    assert.equal(w.index,i);
    assert.equal(w.platform,i%2?'linux':'win32');
    assert.deepEqual(w.blocks,routed.slice(7*i,7*i+7),'Incorrect routed block assignment');
  }
  const participants=[mixed,...workers];
  for(const p of participants) {
    assert.equal(p.cpuProfile,cpuProfile);
    assert.ok(Number.isSafeInteger(p.cacheBytes)&&p.cacheBytes>0);
  }
  const bytes=participants.reduce((n,p)=>n+p.cacheBytes,0);
  assert.equal(bytes,local.cacheBytes);
  assert.equal(mixed.headCacheBytes,local.headCacheBytes);
  if(fixture) {
    // V4 split, one index+KV cache per attention layer and no spare replicas.
    const kv=1280*context,recurrent=2343168;
    assert.equal(local.headCacheBytes,kv);
    assert.deepEqual(participants.map(p=>p.cacheBytes),
      [5,7,6,7,7].map((count,i)=>count*recurrent+(i===0?0:2*kv)));
  }
  assert.deepEqual(report.state,{local:bytes,distributed:bytes,sameProfile:true,sameHead:true});

  const batches=[];
  for(let pos=0;pos<longTokens;pos+=64) batches.push([pos,Math.min(64,longTokens-pos)]);
  const prefill=batches.length;
  // The last prefill row emits token zero. Each subsequent pass starts
  // with the last committed token, even when a previous tail was discarded.
  let emitted=1,drafted=0,accepted=0,rollbacks=0;
  for(const step of mixed.steps) {
    const {draft,proposals}=step;
    assert.ok(Number.isInteger(draft)&&draft>=0&&draft<=Math.min(mtp.width,longCap-emitted-1));
    assert.ok(draft>0||emitted===longCap-1);
    assert.equal(proposals.length,draft);
    assert.ok(proposals.every(t=>Number.isInteger(t)&&t>=0&&t<262144));
    let hits=0;
    while(hits<draft&&proposals[hits]===local.tokens[emitted+hits]) hits++;
    assert.equal(step.accepted,hits,'Wrong accepted prefix');
    assert.equal(step.committed,hits+1,'Missing target correction or bonus');
    assert.equal(step.trimmed,draft-hits,'Wrong rejected tail');
    batches.push([longTokens+emitted-1,1+draft]);
    emitted+=hits+1;
    drafted+=draft;
    accepted+=hits;
    if(hits<draft) rollbacks++;
  }
  assert.equal(emitted,longCap);
  assert.deepEqual([mixed.drafted,mixed.accepted,mixed.trimmed],[drafted,accepted,drafted-accepted]);
  assert.deepEqual(mixed.batches,batches,'Missing or mispositioned sweep');
  assert.deepEqual(mixed.visits,workers.map(()=>batches.length),'Incomplete worker coverage');
  assert.equal(report.passed,true);
  return {layout:report.layout,promptTokens:longTokens,context,
    ...(fixture?{matchedPrefixes:local.prefixes.length}:{}),matchedTokens:emitted,matchedLogits:emitted,
    routedLayers:routed.length,prefill,verification:mixed.steps.length,visits:mixed.visits,
    drafted,accepted,trimmed:drafted-accepted,rollbacks};
}

if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url) {
  const files=process.argv.slice(2);
  if(!files.length) files.push(new URL('../results/native-long.json',import.meta.url));
  for(const file of files) console.log(await checkLong(JSON.parse(await readFile(file,'utf8'))));
}
