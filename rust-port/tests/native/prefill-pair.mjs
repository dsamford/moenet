// Recheck a pair of native segment runs. No checkpoint, driver or network access.
// The timings cover segment calls only. This tool cannot grant a session pass.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFileSync,realpathSync} from 'node:fs';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {forkDigest,verifyReplay} from './segment-diff.mjs';

const sha=data=>createHash('sha256').update(data).digest('hex');
function read(id){
  assert(/^[a-zA-Z0-9_-]{1,60}$/.test(id));
  const dir=fileURLToPath(new URL('../../../results/local/'+id+'/',import.meta.url));
  const data=name=>readFileSync(join(dir,name));
  const json=name=>JSON.parse(data(name).toString('utf8'));
  const plan=json('plan.json'), meta=json('rust.json'), cmp=json('comparison.json');
  const {tile,tokens,stages,family}=plan, rows=tokens.length;
  assert(['nano','flash'].includes(family)&&Number.isInteger(tile)&&tile>0&&tile<=4096);
  assert(Number.isSafeInteger(rows)&&rows>0&&rows<=4096);
  assert.equal(stages.length,1);
  const flash=family==='flash',stride=3*(flash?5632:3072)*4;
  assert.deepEqual([stages[0].first,stages[0].end],[3,flash?4:5]);
  const input=data('input.f32'),output=data('rust.f32');
  assert.equal(input.length,rows*stride);
  assert.equal(output.length,input.length);
  assert.equal(sha(input),plan.input.sha256);
  const digest=sha(output),log=data('rust.log').toString('utf8');
  assert(meta.exit===0&&/^[a-f0-9]{64}$/.test(meta.sha256));
  assert(cmp.exact===true&&cmp.digest===digest&&cmp.expected===digest);
  assert.deepEqual([cmp.tile,cmp.rows,cmp.forkTile],[tile,rows,16]);
  if(cmp.reference==='live fork'){
    assert.equal(json('fork.json').exit,0);
    assert.equal(sha(data('fork.f32')),digest);
  }else{
    assert.equal(cmp.reference,'RTX 5090 fork');
    assert.equal(forkDigest(flash,rows),digest);
  }
  verifyReplay(log,digest,rows,tile);
  const launches=[...log.matchAll(/^native_rust_segment,3,(\d+),dispatches,(\d+),device_bytes,(\d+)\r?$/gm)];
  assert(launches.length===1&&+launches[0][1]===stages[0].end-1);
  assert(+launches[0][2]>0&&+launches[0][3]>0);
  const elapsed=[0,0];
  for(const [,pass,ns] of log.matchAll(/^segment_ns,([01]),\d+,(\d+)\r?$/gm)){
    assert(Number.isSafeInteger(+ns)&&+ns>0);
    elapsed[pass]+=Number(ns);
  }
  assert(elapsed.every(ns=>Number.isSafeInteger(ns)&&ns>0));
  const cpu=[meta.beforePct,meta.duringPct];
  assert(cpu.every(p=>Number.isFinite(p)&&p>=0&&p<=100));
  // Remove only the two fields that must change between tile widths.
  const signature={...plan,input:{sha256:plan.input.sha256},tile:undefined,digest,runner:meta.sha256};
  return {signature,tile,cpu,elapsed,dispatches:+launches[0][2],deviceBytes:+launches[0][3]};
}

export function pair(base,trial){
  assert.deepEqual(base.signature,trial.signature,'Runs differ beyond the requested tile width');
  assert(base.tile<trial.tile&&trial.tile<=trial.signature.tokens.length);
  const shape=x=>({tile:x.tile,cpuBeforePct:x.cpu[0],cpuDuringPct:x.cpu[1],
    firstMs:x.elapsed[0]/1e6,replayMs:x.elapsed[1]/1e6,
    dispatches:x.dispatches,deviceBytes:x.deviceBytes});
  return {scope:'segment only',family:base.signature.family,rows:base.signature.tokens.length,
    baseline:shape(base),candidate:shape(trial),observedRatio:base.elapsed.map((v,i)=>v/trial.elapsed[i]),
    releaseEvidence:false};
}
if(process.argv[1]&&realpathSync(process.argv[1])===realpathSync(fileURLToPath(import.meta.url))){
  assert.equal(process.argv.length,4,'Expected BASE_RUN_ID WIDE_RUN_ID');
  console.log(JSON.stringify(pair(read(process.argv[2]),read(process.argv[3])),null,2));
}
