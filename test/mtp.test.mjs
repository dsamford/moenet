import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {general,mtp,publicPrompts,validate} from '../runtime/wan/decoder.mjs';
import {check} from '../tools/spec-check.mjs';
import {summarize} from '../tools/mtp-summary.mjs';
import {config,sequence} from '../runtime/wan/suite.mjs';
import {placement} from '../runtime/wan/layout.mjs';
import {ledger,profiles} from '../runtime/wan/network.mjs';

const args=['--mtp','head.gguf','--out','new.json'];
const local=['--model','model.gguf',...args];
const banks=['--dir','layout','--control','base.json',...args];

test('explicit public prompt sets cannot change the standard control or inject another request',()=>{
  const input={story:'Once upon a time',science:'Give a short explanation of photosynthesis.'};
  assert.deepEqual(publicPrompts(input),input);
  assert.equal(publicPrompts({story:'x'.repeat(4097)}).story.length,4097);
  for(const x of [{},null,[],{name:' '},{name:'first\n0 10 second'},{name:'\x1A'},
      {name:'x'.repeat(16*1024*1024+1)},{prose:'new workload'},{'hyphen,comma':'label'}]) {
    assert.throws(()=>publicPrompts(x));
  }
});

test('learned mode uses general prompts and a paired greedy control',()=>{
  const c=config(local);
  assert.deepEqual(c.workloads,general);
  assert.deepEqual(c.widths,[0,3]);
  assert.throws(()=>config([...local,'--widths','3']));
  assert.throws(()=>config([...banks,'--widths','4']));
  const wan=config([...banks,'--links','cable,fiber,gig8,residential']);
  assert.deepEqual(wan.links.residential.paths.map(p=>p.downMbps),[25,100,1000,1000]);
  assert.equal(wan.links.gig8.upMbps,8000);
  assert.equal(sequence(wan).length,32);
  assert.deepEqual(config(['--model','m','--out','o.json']).widths,[0,8]);
});

const trial={method:'mtp',promptTokens:6,generatedTokens:6,tokens:[1,2,3,4,5,6],
  firstTokenMs:100,wallMs:350,checkpointBytes:0,syncRows:8,draftMs:2,syncMs:3,
  steps:[
    {draft:3,accepted:1,committed:2,trimmed:2,replay:0,proposals:[2,99,100]},
    {draft:2,accepted:2,committed:3,trimmed:0,replay:0,proposals:[4,5]}]};

test('MTP accepts a prefix, trims the rejected suffix and earns a bonus without WAN replay',()=>{
  const result=validate(trial,3,6);
  assert.equal(result.trimmed,2);
  assert.equal(result.drafted,5);
  assert.equal(result.accepted,3);
  assert.equal(result.replayRows,0);
  assert.equal(result.passes,2);
  const l=ledger([{device:'CPU',blocks:[3]}],profiles.cable);
  for(const rows of [6,4,3]) {
    const c=l.admit({block:3,rows,upBytes:16+rows*3152,downBytes:16+rows*3072});
    l.record(c.upMs+c.downMs,1);
  }
  const r=l.finish(trial);
  assert.equal(r.calls,3);
  assert.equal(r.decodeRows,7);
});

test('audit rejects missing head work, false acceptance, incorrect rollback and speculative state pollution',()=>{
  for(const changes of [{proposals:[3,99,100]},{proposals:[2,3,100]},{proposals:[2,99]},
    {proposals:[2,99,262144]},{trimmed:1},{replay:2},{accepted:2}]) {
    const bad=structuredClone(trial);
    Object.assign(bad.steps[0],changes);
    assert.throws(()=>validate(bad,3,6));
  }
  for(const changes of [{syncRows:10},{draftMs:0},{syncMs:-1},{checkpointBytes:30},{method:'greedy'}])
    assert.throws(()=>validate({...trial,...changes},3,6));
  assert.throws(()=>validate(trial,4,6));
});

test('MTP handles an early end token and no room for a proposal at the cap',()=>{
  const stop={...trial,tokens:[5,2],generatedTokens:2,syncRows:6,steps:[
    {draft:1,proposals:[2],committed:1,accepted:1,replay:0,trimmed:0}]};
  assert.equal(validate(stop,3,6).accepted,1);
  const short={...stop,draftMs:0,steps:[
    {draft:0,proposals:[],committed:1,accepted:0,replay:0,trimmed:0}]};
  assert.equal(validate(short,3,2).drafted,0);
  assert.throws(()=>validate(short,3,6));
  const greedy={...short,method:'greedy',syncRows:0,syncMs:0};
  assert.equal(validate(greedy,0,6).passes,1);
  assert.throws(()=>validate({...greedy,syncRows:6},0,6));
});

test('drafter bytes are charged once to the coordinator, never the remote banks',()=>{
  const m={spineBytes:3456462880,banks:[{bytes:5882826592},{bytes:5832494944}]};
  const p=placement(m,16*2**30,undefined,mtp.bytes);
  assert.deepEqual(p.weightBytes,[6986925312,5882826592,5832494944]);
  assert.throws(()=>placement(m,6*2**30,undefined,mtp.bytes),/budget/);
});

test('real learned control is checked against full target IDs, including the two earlier divergent cases',()=>{
  const r=JSON.parse(readFileSync(new URL('../results/mtp-reference.json',import.meta.url)));
  assert.equal(check(r,r).length,8);
  const rows=r.rows.filter(x=>x.method==='mtp');
  assert.equal(rows.length,4);
  assert.ok(rows.every(x=>x.accepted>0&&x.trimmed>0&&x.replayRows===0&&x.matchesGreedy));
  const altered=structuredClone(r);
  altered.drafter.sha256='0'.repeat(64);
  assert.throws(()=>check(r,altered));
});

test('saved MTP WAN matrix covers every prompt in both modes and charges all 28 blocks',()=>{
  const read=name=>JSON.parse(readFileSync(new URL('../results/mtp-'+name+'.json',import.meta.url)));
  const base=read('reference'),wan=read('wan');
  const groups=summarize(base,wan);
  assert.equal(groups.length,10);
  assert.equal(wan.rows.length,32);
  assert.equal(wan.layout.allocation.weightBytes[0],wan.layout.spineBytes+mtp.bytes);
  for(const group of groups) {
    assert.equal(group.tokens,64);
    assert.equal(group.replayRows,0);
    if(group.link!=='local') assert.equal(group.calls*group.requests,(group.passes+group.requests)*28);
  }
  for(const row of wan.rows) {
    const expected=base.rows.find(x=>x.k===row.k&&x.workload===row.workload);
    const decisions=r=>r.steps.map(({ms,...rest})=>rest);
    assert.deepEqual(decisions(row),decisions(expected));
  }
  wan.rows.pop();
  assert.throws(()=>summarize(base,wan),/Incomplete matrix/);
});
