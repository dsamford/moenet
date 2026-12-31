// Single real Nano block, local pipe, synthetic text. Check the *wire*
// independently of the decoder report. Wide tiles must never reach workers.
import assert from 'node:assert/strict';
import {validatePrefixes} from '../../runtime/wan/decoder.mjs';
import {profiles} from '../../runtime/wan/network.mjs';

export const wireRows=16,wideWidths=[16,64,128,256],widePipeline=16;
const cap=21;

// Force the same inputs at each width, including four successive rollbacks.
// The pending token and accepted prefix come from the 16-row control. Each
// rejected suffix is evaluated but must not leak into the retained state.
export function rollbackTape(tokens) {
  assert.equal(tokens.length,cap);
  const prefix=tokens.slice(0,-1),batches=[];
  let offset=0;
  for(const keep of [1,2,3,4,5,5]) {
    const rows=prefix.slice(offset,offset+keep);
    while(rows.length<5) rows.push(tokens[offset+rows.length]===1032?1033:1032);
    batches.push({rows,keep});
    offset+=keep;
  }
  return {kind:'moenet-replay-input-v1',prefix,batches};
}

export function verifyWire(row,frames,prompt) {
  validatePrefixes(row,prompt);
  assert.equal(row.generatedTokens,cap);
  assert.equal(row.tokens.length,cap);
  assert.equal(row.logitHashes.length,cap);
  let index=0,pos=0;
  for(;pos<prompt;pos+=wireRows)
    assert.deepEqual(frames[index++],[pos,wireRows],'prefill frame '+index);
  for(const [i,s] of row.steps.entries()) {
    assert.deepEqual(frames[index++],[pos,s.draft+1],'verification frame '+i);
    assert.equal(s.trimmed,i+1<row.steps.length?s.draft+1-s.committed:0,'rollback at step '+i);
    pos+=s.committed;
  }
  assert.equal(pos,prompt+cap-1);
  assert.equal(index,frames.length);
}

const match=(control,row)=>{
  assert.equal(row.length,control.length);
  const first=row.findIndex((v,i)=>v!==control[i]);
  return {matching:row.filter((v,i)=>v===control[i]).length,total:row.length,firstMismatch:first===-1?null:first+1};
};
export function compareDecisions(control,row) {
  const column=(r,j)=>r.prefixes.map(c=>c[j]);
  assert.deepEqual(column(row,0),column(control,0));
  const checkpoints=match(column(control,1),column(row,1)),tokens=match(control.tokens,row.tokens);
  const checkpointHashes=match(column(control,2),column(row,2)),logits=match(control.logitHashes,row.logitHashes);
  return {decisionsEqual:!checkpoints.firstMismatch&&!tokens.firstMismatch,
    hashesEqual:!checkpointHashes.firstMismatch&&!logits.firstMismatch,checkpoints,tokens,checkpointHashes,logits};
}

// openDecoder verifies proposal/acceptance, stop, CUDA MTP counters, and
// replay rankings against the tape. Check actual request widths and reset
// between requests here. Keep all evidence even when two graphs disagree.
export async function verifyWide(decoder,frames,prompt,width,control) {
  assert.equal(decoder.coordinatorRows,width,'decoder did not confirm the requested coordinator width');
  assert.equal(decoder.pipeline,widePipeline);
  if(control) assert.equal(decoder.sha256,control.summary.decoderSha256,'decoder changed during parity run');
  async function request(tape) {
    frames.length=0;
    const row=await decoder.run('check',cap,tape?'prefix-replay':4,profiles.loopback,tape);
    verifyWire(row,frames,prompt);
    return row;
  }
  const fixed=await request(),tape=control?.tape??rollbackTape(fixed.tokens);
  const replay=await request(tape),repeat=await request();
  assert.deepEqual(replay.steps.map(s=>s.trimmed),[4,3,2,1,0,0]);
  const decisions={
    fixed:compareDecisions(control?.fixed??fixed,fixed),
    forced:compareDecisions(control?.replay??replay,replay),
    recovered:compareDecisions(control?.fixed??fixed,replay),
    afterRollback:compareDecisions(fixed,repeat)
  };
  const summary={coordinatorRows:width,targetMicroRows:decoder.targetMicroRows,mtpRows:decoder.mtpRows,wireRows,pipeline:decoder.pipeline,decoderSha256:decoder.sha256,
    computeBytes:decoder.computeBytes,promptTokens:prompt,outputTokens:cap,prefillFrames:prompt/wireRows,
    warmupMs:decoder.warmupMs,decisions,
    fixed:[fixed,repeat].map(r=>({firstTokenMs:r.firstTokenMs,wallMs:r.wallMs,syncMs:r.syncMs,
      draftMs:r.draftMs,cudaDraftStats:r.cudaDraftStats,rounds:r.steps.length,drafted:r.drafted,
      accepted:r.accepted,trimmed:r.trimmed,tokenHash:r.tokenHash})),
    replay:{firstMismatchWithFreePrefix:replay.diagnostic.firstMismatch,trimmed:replay.steps.map(s=>s.trimmed)}};
  return {summary,tape,fixed,replay};
}

export function requireParity(runs,strictHashes=false) {
  assert.deepEqual(runs.map(s=>s.coordinatorRows),wideWidths);
  for(const {coordinatorRows,decisions} of runs) for(const [pass,d] of Object.entries(decisions)) {
    assert.ok(d.decisionsEqual,'Changed token or checkpoint at '+coordinatorRows+' coordinator rows, '+pass);
    // A forced rejection tape uses different verification batches than a
    // free run. Compare full hashes across widths within each schedule.
    // Also require the cross-schedule agreement to match the 16-row control.
    if(strictHashes && pass==='recovered') assert.deepEqual(d,runs[0].decisions.recovered,
      'Different recovery agreement at '+coordinatorRows+' coordinator rows');
    else if(strictHashes) assert.ok(d.hashesEqual,'Changed logit hash at '+coordinatorRows+' coordinator rows, '+pass);
  }
}
