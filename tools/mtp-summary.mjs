// Pool matched measurements by link and mode. Refuse partial matrices and
// unverified outputs. Use totals for rates to avoid averaging row speedups.
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import {general} from '../runtime/wan/decoder.mjs';
import {check} from './spec-check.mjs';

export function summarize(local,wan) {
  check(local,local);
  check(local,wan);
  assert.equal(local.drafter?.type,'nano-mtp');
  assert.equal(wan.count,28);
  assert.equal(wan.layout.banks.reduce((n,b)=>n+b.blocks.length,0),28);
  const cases=r=>r.rows.map(x=>[x.workload,x.k,x.cap,x.repeat].join('/')).sort();
  const expected=cases(local);
  assert.deepEqual([...new Set(local.rows.map(x=>x.workload))].sort(),[...general].sort());
  const ids=[...new Set(local.rows.map(r=>r.k))].sort();
  assert.deepEqual(ids,[0,3]);
  const keys=k=>local.rows.filter(r=>r.k===k).map(r=>[r.workload,r.cap,r.repeat].join('/')).sort();
  assert.deepEqual(keys(0),keys(3));
  assert.ok(wan.rows.every(r=>Object.hasOwn(wan.links,r.link)));
  const links=['local',...Object.keys(wan.links)];
  const groups=[];
  for(const link of links) {
    const full=(link==='local'?local:wan).rows.filter(r=>r.link===link);
    assert.deepEqual(cases({rows:full}),expected,'Incomplete matrix for '+link);
    for(const k of ids) {
      const rows=full.filter(r=>r.k===k);
      const sum=f=>rows.reduce((total,r)=>total+f(r),0);
      const mean=f=>sum(f)/rows.length;
      const meanNetwork=name=>mean(r=>r.network?.[name]??0);
      const milliseconds=sum(r=>r.wallMs);
      const n=sum(r=>r.generatedTokens);
      const elapsed=milliseconds/rows.length/1000;
      const greedy=groups.find(g=>g.link===link&&g.k===0);
      const matched=groups.find(g=>g.link==='local'&&g.k===k);
      groups.push({link,k,requests:rows.length,tokens:n,seconds:elapsed,
        firstSeconds:mean(r=>r.firstTokenMs)/1000,tps:n*1000/milliseconds,
        calls:meanNetwork('calls'),upBytes:meanNetwork('upBytes'),downBytes:meanNetwork('downBytes'),
        propagationSeconds:meanNetwork('propagationMs')/1000,transferSeconds:meanNetwork('serializationMs')/1000,
        shapedSeconds:meanNetwork('shapedMs')/1000,headSeconds:mean(r=>r.draftMs+r.syncMs)/1000,
        accepted:sum(r=>r.accepted),proposed:sum(r=>r.drafted),trimmed:sum(r=>r.trimmed),
        passes:sum(r=>r.passes),replayRows:sum(r=>r.replayRows),
        speedupVsGreedy:greedy?greedy.seconds/elapsed:1,
        timeVsLocal:matched?elapsed/matched.seconds:1});
    }
  }
  return groups;
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href) {
  const paths=process.argv.slice(2);
  if(paths.length!==2) throw Error('Expected LOCAL.json and WAN.json');
  const groups=summarize(...await Promise.all(paths.map(async p=>JSON.parse(await readFile(p,'utf8')))));
  console.log(Object.keys(groups[0]).join(','));
  for(const g of groups) console.log(Object.values(g).map(x=>typeof x==='number'?+x.toFixed(5):x).join(','));
}
