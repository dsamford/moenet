import test from 'node:test';
import assert from 'node:assert/strict';
import {validateTape} from '../runtime/wan/gpu-experiment.mjs';
import {expandQ8} from '../tools/cuda-lab/bf16-fixture.mjs';
import {requireParity,rollbackTape,verifyWide,verifyWire,wideWidths} from '../tools/cuda-lab/wide-prefill.mjs';

test('synthetic BF16 fixture decodes signed Q8_0 blocks and rounds nearest-even',()=>{
  const input=Buffer.alloc(4*34),output=Buffer.alloc(4*64);
  for(const [i,d] of [0x3800,0x3c04,0x3c0c,0x0001].entries()) {
    input.writeUInt16LE(d,i*34);
    input.set([1,255,128,0],i*34+2);
  }
  expandQ8(input,output);
  const at=i=>output.readUInt16LE(i*2);
  assert.deepEqual([0,1,2,3,32,64,96].map(at),[0x3f00,0xbf00,0xc280,0,0x3f80,0x3f82,0x3380]);
  input.writeUInt16LE(0x7c00);
  assert.throws(()=>expandQ8(input,output),/non-finite/i);
  assert.throws(()=>expandQ8(input.subarray(1),output),/block/);
});

const prompt=2112,tokens=Array.from({length:21},(_,i)=>i+1);
function sample(hash='a'.repeat(64)) {
  const tape=rollbackTape(tokens);
  const prefixes=Array.from({length:prompt/64},(_,i)=>[64*(i+1),1,hash]);
  let pos=prompt;
  const frames=Array.from({length:prompt/16},(_,i)=>[i*16,16]);
  const steps=tape.batches.map(({keep,rows})=>{
    frames.push([pos,rows.length]);
    pos+=keep;
    return {draft:rows.length-1,committed:keep,trimmed:rows.length-keep};
  });
  return {frames,row:{promptTokens:prompt,generatedTokens:21,tokens:[...tokens],prefixes,
    logitHashes:tokens.map(()=>hash),steps,diagnostic:{firstMismatch:null}}};
}

test('wide CUDA replay checks each 16-row frame, partial last tile, and post-rejection position',()=>{
  const {row,frames}=sample();
  validateTape(rollbackTape(tokens),21,prompt,4096);
  verifyWire(row,frames,prompt);
  const wrong=structuredClone(frames);
  wrong[prompt/16+1][0]+=4;
  assert.throws(()=>verifyWire(row,wrong,prompt),/verification frame/);
  wrong[128][1]=64;
  assert.throws(()=>verifyWire(row,wrong,prompt),/prefill frame/);
  row.prefixes.pop();
  assert.throws(()=>verifyWire(row,frames,prompt),/checkpoints/);
});

test('wide CUDA parity distinguishes different graph hashes from token and checkpoint regressions',async()=>{
  let control;
  const runs=[];
  for(const width of wideWidths) {
    const frames=[],calls=[];
    const decoder={coordinatorRows:width,pipeline:16,sha256:'same-binary',
      async run(_workload,cap,k,_profile,tape) {
        assert.equal(cap,21);
        calls.push(k);
        if(tape) assert.deepEqual(tape,control?.tape??rollbackTape(tokens));
        const data=sample((width===16?'a':'b').repeat(64));
        frames.push(...data.frames);
        return data.row;
      }};
    const run=await verifyWide(decoder,frames,prompt,width,control);
    control??=run;
    runs.push(run.summary);
    assert.deepEqual(calls,[4,'prefix-replay',4]);
  }
  requireParity(runs);
  assert.throws(()=>requireParity(runs,true),/logit hash/);
  const matched=runs.map(r=>({...r,decisions:structuredClone(runs[0].decisions)}));
  for(const r of matched) r.decisions.recovered.hashesEqual=false;
  requireParity(matched,true);
  matched[1].decisions.recovered.logits.matching--;
  assert.throws(()=>requireParity(matched,true),/recovery agreement/);
  assert.throws(()=>requireParity(runs.slice(1)),/deep-equal/);
  for(const field of ['prefixes','tokens']) {
    const frames=[],decoder={coordinatorRows:256,pipeline:16,sha256:'same-binary',async run(){
      const data=sample();
      frames.push(...data.frames);
      if(field==='prefixes') data.row.prefixes[1][1]++;
      else data.row.tokens[2]++;
      return data.row;
    }};
    const {summary}=await verifyWide(decoder,frames,prompt,256,control);
    assert.throws(()=>requireParity([...runs.slice(0,-1),summary]),/Changed token or checkpoint/);
  }
});
