// Full-checkpoint comparator only. Stage counters are host wall times.
// Submission includes the driver's async copy and event enqueue. It is
// not a measurement of device transfer or matrix_pack execution time.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {join,resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {checkedRun} from './bench-report.mjs';

function counters(lines,tag,count){
  const rows=lines.filter(s=>s.startsWith(tag+','));
  assert.equal(rows.length,1,'Missing or duplicate '+tag);
  const parts=rows[0].split(',').slice(1);
  assert.equal(parts.length,count);
  assert(parts.every(x=>/^\d+$/.test(x)&&Number.isSafeInteger(Number(x))));
  return parts.map(Number);
}

export function loadProfile(blocks,log,arch){
  const sections=log.split(/^loading_block,/m).slice(1);
  assert.equal(sections.length,blocks.length);
  const rows=blocks.map((b,i)=>{
    const lines=sections[i].split(/\r?\n/);
    assert.equal(lines[0],String(b.block));
    const images=lines.filter(s=>s.startsWith('cuda_image,'));
    assert.equal(images.length,1);
    const image=images[0].split(',')[2];
    assert(['cubin','ptx'].includes(image));
    assert.equal(images[0],['cuda_image',arch,image].join(','));
    const [open,submit,drain]=counters(lines,'stage_load_ns',3);
    const [bytes,parallel,wait,stage,enqueue]=counters(lines,'cuda_stage',5);
    assert(bytes>0&&parallel<=bytes);
    assert(wait+stage+enqueue<=submit,'Pinned operations exceed host submission time');
    const total=b.load_ns[0];
    assert(open+submit+drain<=total,'Stage exceeds load measurement');
    return {image,first:b.first_loader==='rust',routed:b.class.startsWith('routed_'),
      total,bytes,parallel,open,stage,wait,enqueue,drain,other:total-open-stage-wait-enqueue-drain};
  });
  function totals(subset){
    const sum=key=>subset.reduce((a,r)=>a+r[key],0);
    const keys=['total','open','stage','wait','enqueue','drain','other'];
    return {blocks:subset.length,pinnedBytes:sum('bytes'),parallelBytes:sum('parallel'),
      ms:Object.fromEntries(keys.map(k=>[k,sum(k)/1e6]))};
  }
  return {images:[...new Set(rows.map(r=>r.image))],all:totals(rows),
    firstBlock:totals(rows.slice(0,1)),
    routedFirst:totals(rows.filter(r=>r.routed&&r.first)),
    routedSecond:totals(rows.filter(r=>r.routed&&!r.first))};
}

if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const [dir,plan,exe]=process.argv.slice(2);
  const {summary,blocks,spec}=checkedRun(dir,plan,exe);
  const log=readFileSync(join(dir,'worker.log'),'utf8');
  const profile=loadProfile(blocks,log,spec.reference.arch);
  console.log(JSON.stringify({qualified:summary.qualified,family:summary.family,...profile},null,2));
  if(!summary.qualified)process.exitCode=2;
}
