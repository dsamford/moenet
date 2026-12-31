// One observation per block, engine and order, across two complementary
// comparator processes. First touch here is relative to the other engine
// in the same block pair. Both processes hash the GGUFs before loading.
import assert from 'node:assert/strict';
import {resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {isDeepStrictEqual} from 'node:util';
import {checkedRun} from './bench-report.mjs';
import {firstLoader} from './compare-full.mjs';

const classes=['no_ffn','dense','routed_attention','routed_recurrent'];
function stats(values){
  assert(values.length>0&&values.every(n=>Number.isSafeInteger(n)&&n>0));
  const total=values.reduce((a,b)=>a+b,0);
  assert(Number.isSafeInteger(total));
  values.sort((a,b)=>a-b);
  const mid=Math.floor(values.length/2);
  return {count:values.length,totalSeconds:total/1e9,
    medianMs:(values[mid]+values[values.length-1-mid])/2e6};
}

export function pairedLoad(a,b){
  const {summary,spec}=a;
  assert(summary.qualified&&b.summary.qualified,'Both runs must pass the quiet gate');
  assert(!spec.reverse_load&&b.spec.reverse_load===true,'Expected forward then reversed loading');
  assert(isDeepStrictEqual({...spec,reverse_load:true},b.spec),'Plans differ beyond load order');
  assert(isDeepStrictEqual(a.identity,b.identity),'GPU or driver changed between passes');
  for(const key of ['runner','reference','verifiedBlocks','family','logitsSha256'])
    assert.equal(summary[key],b.summary[key],key+' changed');
  for(const run of [a,b]){
    assert.match(run.traceSha256??'',/^[0-9a-f]{64}$/,'Need a monitored trace with load order');
    assert.equal(run.blocks.length,summary.verifiedBlocks,'Incomplete block series');
  }
  const pairs=a.blocks.map((left,i)=>{
    const right=b.blocks[i];
    assert.equal(left.block,i);
    assert.equal(right.block,i);
    assert(classes.includes(left.class),'Missing block class');
    assert.equal(left.class,right.class);
    assert.equal(left.digest,right.digest);
    assert.equal(left.first_loader,firstLoader(spec,i));
    assert.equal(right.first_loader,firstLoader(b.spec,i));
    return left.first_loader==='rust'?[left,right]:[right,left];
  });
  const aggregate=rows=>({
    first:{rust:stats(rows.map(([r])=>r.load_ns[0])),fork:stats(rows.map(([,f])=>f.load_ns[1]))},
    second:{rust:stats(rows.map(([,f])=>f.load_ns[0])),fork:stats(rows.map(([r])=>r.load_ns[1]))},
  });
  const byClass=Object.fromEntries(classes.map(name=>[name,aggregate(pairs.filter(([r])=>r.class===name))]));
  return {family:summary.family,runner:summary.runner,reference:summary.reference,
    logitsSha256:summary.logitsSha256,qualified:true,
    runs:[a,b].map(({summary:r,traceSha256})=>({reverseLoad:r.reverseLoad,traceSha256,
      cpuDuringPct:r.cpuDuringPct,minFreeMiB:r.minFreeMiB,firstMs:r.firstMs,warmMedianMs:r.warmMedianMs})),
    all:aggregate(pairs),routed:aggregate(pairs.filter(([r])=>r.class.startsWith('routed_'))),byClass};
}

if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const [dir,plan,reverseDir,reversePlan,exe]=process.argv.slice(2);
  assert(exe,'Expected RUN_DIR CASE.json REVERSE_RUN_DIR REVERSE_CASE.json COMPARATOR');
  const result=pairedLoad(checkedRun(dir,plan,exe),checkedRun(reverseDir,reversePlan,exe));
  console.log(JSON.stringify(result,null,2));
}
