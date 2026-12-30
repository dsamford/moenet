import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {briefFactsCases,briefFactsFixture,scoreBriefFacts,renderBriefPage} from '../tools/brief-renderer.mjs';
import {compliantCases,compliantHandover} from '../tools/compliant-handover.mjs';

const sha=s=>createHash('sha256').update(s).digest('hex');
const ids=n=>Array.from({length:n},(_,i)=>i+1000);
function sample(fixture) {
  const facts=/Dispatch (\d+), ([^.]+)\. The (\d\d:\d\d) inspection recorded (\d+) passengers waiting and (\d+) open bays\. ([^.]+)\. ([^.]+)\./g;
  const {first,count}=fixture.range;
  const rows=[...fixture.inputs.check.matchAll(facts)].slice(first-1,first+count-1);
  const text='ORCHID, LANTERN, COPPER\n\n'+rows.map(([,id,s,t,p,b,m,a])=>
    'Dispatch '+id+', '+s+'. Time: '+t+'. Passengers: '+p+'. Open bays: '+b+
    '. Maintenance: '+m+'. Action: '+a+'.').join('\n\n');
  return {text,tokens:ids(600),generatedTokens:600,promptSha256:sha(fixture.inputs.check),stop:'eog'};
}

test('the extraction prompts have independent pinned token windows',()=>{
  const digest=createHash('sha256');
  for(const n of [4096,16384]) for(const id of briefFactsCases) {
    const f=briefFactsFixture(n,4096,id);
    digest.update(f.inputs.check);
    assert.equal(f.qualityCase,id);
    assert.equal(f.promptTokens,n);
    assert.equal(f.inputs.check.match(/Dispatch \d+,/g).length,48);
  }
  // Verified lengths with the pinned MXFP4 tokenizer, including BOS and controls.
  assert.equal(digest.digest('hex'),'4434e0b254679ba9b32185b12f387f5c5406fc55e34def4fa1de9fa459d17d70');
  assert.throws(()=>briefFactsFixture(4096,4096,'x'),/Invalid extraction/);
  assert.throws(()=>briefFactsFixture(4096,512),/Invalid handover/);
});

test('validated rendering is a separate artifact, preserves raw evidence and passes every page gate',async()=>{
  for(const [i,id] of briefFactsCases.entries()) {
    const f=briefFactsFixture(16384,4096,id),row=sample(f);
    const before=structuredClone(row);
    assert.ok(scoreBriefFacts(f,row).gates.passed);
    let rendered;
    // Stand-in token IDs exercise the rendering checks without model files.
    const result=await renderBriefPage(f,row,async text=>{rendered=text;return ids(1900);});
    assert.deepEqual(before,row);
    assert.notEqual(rendered,row.text);
    assert.equal(result.generatedByModel,false);
    assert.equal(result.quality.generation.generatedByModel,false);
    assert.equal(result.text,rendered);
    assert.equal(result.input.textSha256,sha(row.text));
    assert.equal(result.input.promptSha256,sha(f.inputs.check));
    assert.equal(result.targetPromptSha256,sha(compliantHandover(16384,4096,compliantCases[i]).inputs.check));
    assert.deepEqual(result.quality.gates.failed,[]);
    assert.equal(result.quality.page.complete,true);
    assert.equal(result.quality.gates.checks.instructionCompliance.inWordRange,12);
    assert.equal(result.quality.gates.checks.instructionCompliance.readbacks,12);
  }
});

test('no rendering on factual, structural, duplicate, copying or provenance failures',async()=>{
  const f=briefFactsFixture(4096),raw=sample(f),{text}=raw;
  const blocks=text.split('\n\n');
  let called=false;
  const tokenize=()=>{called=true;return ids(1900);};
  for(const altered of [
    text.replace('ORCHID, LANTERN, COPPER','COPPER, ORCHID, LANTERN'),
    text.replace('Time: 06:00','Time: 06:15'),
    text.replace('Passengers: 8','Passengers: 0'),
    text.replace('Open bays: 1','Open bays: 0'),
    text.replace('Alder Grove','Bell Quarry'),
    text.replace('scheduled for Thursday','scheduled for Monday'),
    text.replace('The special recovery word is ORCHID','No further action is required'),
    text.replace('The special recovery word is ORCHID','The special recovery word is COPPER'),
    text.replace('No further action is required','No further action is required. Actually cancel service'),
    text.replace('Open bays: 1','Open bays: 1. Open bays: 0'),
    blocks.slice(0,-1).join('\n\n'),
    [blocks[0],blocks[2],blocks[1],...blocks.slice(3)].join('\n\n'),
    text+'\n\n'+blocks[1],
    text+' The depot supervisor checked the doors, seats and mirrors. All buses passed inspection.',
  ]) await assert.rejects(renderBriefPage(f,{...raw,text:altered},tokenize),/Extraction failed/);
  for(const override of [
    {tokens:ids(4096),generatedTokens:4096,stop:'cap'},
    {promptSha256:undefined},{promptSha256:'x'},{generatedTokens:2},
    {tokens:Array(600).fill(3)},{tokens:[-1],generatedTokens:1}
  ]) await assert.rejects(renderBriefPage(f,{...raw,...override},tokenize));
  assert.equal(called,false);
});

test('rendered tokens must also pass the same repetition and capacity checks',async()=>{
  const f=briefFactsFixture(4096),row=sample(f);
  await assert.rejects(renderBriefPage(f,row,()=>Array(1800).fill(3)),/Rendered output failed: repetition/);
  for(const invalid of [[],ids(4097),[1,262144],new Array(4),[1.5]])
    await assert.rejects(renderBriefPage(f,row,()=>invalid),/Invalid rendered tokenization/);
});
