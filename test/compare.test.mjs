import test from 'node:test';
import assert from 'node:assert/strict';
import {compareText,comparePairs} from '../tools/compare-text.mjs';

const control={kind:'nano-gguf-text',model:'x',engine:'test',prompt:'lesson',targetPromptTokens:512,
  runs:[{phase:'cold-server'}, {phase:'warm-server',promptTokens:512,generatedTokens:128,
    firstVisibleTextMs:500,wallMs:2000,serverDecodeMs:1500,serverDecodeTPS:84.67,text:'first',finishReason:'length'}]};
const change=patch=>({...control,runs:[{...control.runs[1],...patch}]});

test('compare only warm visible requests and report different answers without printing them',()=>{
  const r=compareText(control,change({text:'second',wallMs:1000,serverDecodeMs:500,serverDecodeTPS:254}));
  assert.equal(r.sameVisibleText,false);
  assert.equal(r.warmThroughputRatio,2);
  assert.equal(r.control.generatedTPS,64);
  assert.equal(r.trial.decodeTPS,254);
  assert.ok(!JSON.stringify(r).includes('"second"'));
  assert.equal(compareText(control,change({text:undefined})).sameVisibleText,null);
});

test('refuse to compare different prompts, output lengths, missing visible answers or wrong calibration',()=>{
  assert.throws(()=>compareText(control,{...control,prompt:'other'}),/setting/);
  assert.throws(()=>compareText(control,change({generatedTokens:98})),/token counts/);
  assert.throws(()=>compareText(control,change({firstVisibleTextMs:null})),/visible/);
  assert.throws(()=>compareText(control,change({promptTokens:511})),/target/);
  assert.throws(()=>compareText(control,{...control,runs:[]}),/warm/);
});

test('pooled comparisons weight by total warm wall and decode durations, checking placement',()=>{
  const extra=change({wallMs:4000,serverDecodeMs:3000,serverDecodeTPS:42.33});
  const r=comparePairs([control,control,control,extra]);
  assert.equal(r.trial.n,2);
  assert.equal(r.trial.generatedTPS,256000/6000);
  assert.equal(r.trial.decodeTPS,(84.67*1500+42.33*3000)/4500);
  assert.throws(()=>comparePairs([control]),/Usage/);
  assert.throws(()=>comparePairs([control,control,control,{...extra,layers:3}]),/placement/);
});
