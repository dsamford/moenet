// The coordinator owns draft selection. All experimental policies negotiate
// the same seven-slot rollback window as an alpha.10 adaptive session.
import {createHash} from 'node:crypto';
import {aheadPattern,defaultAhead} from './context.mjs';

export function experiment(value,replay) {
  if(replay!==undefined) {
    if(typeof replay!=='string'||!replay||value!==undefined) throw Error('Choose either --draft or --replay-prefix');
    return {draftMode:'adaptive',policy:'prefix-replay',replay};
  }
  if(value==='ahead'||aheadPattern(value)) return {draftMode:'ahead',...(value!=='ahead'&&{policy:value})};
  if(value==='marginal'||value==='history'||/^fixed-[3-7]$/.test(value)) return {draftMode:'adaptive',policy:value};
  if(value!==undefined&&value!=='adaptive'&&value!=='fixed') throw Error('Choose adaptive, marginal, history, fixed, fixed-3 through fixed-7, ahead or a pattern such as ahead-1-4');
  return {draftMode:value};
}

export function decoderChoice(mode,policy) {
  if(policy===undefined) return mode==='ahead'?defaultAhead:mode==='adaptive'?'wan':3;
  if(aheadPattern(policy)) {
    if(mode!=='ahead') throw Error('Start the session with --draft ahead to send batches ahead');
    return policy;
  }
  if(mode!=='adaptive'&&mode!=='ahead') throw Error('A seven-slot GPU route is required for this experiment');
  if(policy==='marginal'||policy==='history'||policy==='prefix-replay') return policy;
  if(typeof policy==='string'&&/^fixed-[3-7]$/.test(policy)) return Number(policy.slice(-1));
  throw Error('Invalid GPU experiment');
}

const sha=value=>createHash('sha256').update(value).digest('hex');
const valid=t=>Number.isInteger(t)&&t>=0&&t<262144;
function ensure(ok,msg){if(!ok) throw Error('GPU replay: '+msg);}

// The donor's final sweep can be truncated or extended to test the same
// committed history with a different verification shape. Its future rows
// are discarded. No forced token counts as a generated answer.
export function makeReplay(history,tail,length,width) {
  ensure(Number.isSafeInteger(length)&&length>=1&&length<4096,'invalid prefix length');
  ensure(history.kind==='moenet-strict-gpu-v2'&&tail.kind===history.kind,'expected two free generations');
  for(const key of ['modelSha256','headSha256','promptSha256','promptTokens','context','prefillRows'])
    ensure(history[key]===tail[key],'different '+key);
  ensure(history.tokens.length>length&&tail.tokens.length>length&&
    history.tokens.slice(0,length).every((t,i)=>t===tail.tokens[i]),'input tokens differ');
  const prefix=history.tokens.slice(0,length),batches=[];
  let pos=0;
  for(const s of history.steps) {
    ensure(s.position===history.promptTokens+pos,'out-of-order trace');
    if(pos+s.committed>=length) {
      const last=tail.steps.find(t=>t.position===s.position);
      ensure(last,'no aligned terminal sweep');
      const n=width??last.proposals.length;
      ensure(Number.isInteger(n)&&n>=length-pos-1&&n<=last.proposals.length,'terminal width unavailable');
      batches.push({rows:[prefix[pos],...last.proposals.slice(0,n)],keep:length-pos});
      break;
    }
    batches.push({rows:[prefix[pos],...s.proposals],keep:s.committed});
    pos+=s.committed;
  }
  const replay={kind:'moenet-replay-input-v1',modelSha256:history.modelSha256,headSha256:history.headSha256,
    promptSha256:history.promptSha256,context:history.context,promptTokens:history.promptTokens,
    layerCounts:history.coverage.map(c=>c.blocks.length),prefillRows:history.prefillRows,prefix,batches};
  validateTape(replay,length+1,history.promptTokens,history.context);
  return replay;
}

export function validateTape(tape,cap,n,context) {
  ensure(tape?.kind==='moenet-replay-input-v1'&&Array.isArray(tape.prefix)&&tape.prefix.length===cap-1&&
    tape.prefix.every(valid)&&Array.isArray(tape.batches)&&tape.batches.length<cap,'invalid replay input');
  let offset=0;
  for(const {rows,keep} of tape.batches) {
    ensure(Array.isArray(rows)&&rows.length>=1&&rows.length<=8&&rows.every(valid)&&
      Number.isInteger(keep)&&keep>=1&&keep<=rows.length&&n+offset+rows.length<=context,'bad batch dimensions');
    ensure(rows.slice(0,keep).every((t,i)=>tape.prefix[offset+i]===t),'retained history changed');
    offset+=keep;
  }
  ensure(offset===cap-1,'incomplete history');
  return tape.batches.flatMap(({rows,keep})=>[rows.length,keep,...rows]).join(' ')+' ';
}

export function checkReplay(tape,fixture,plan,headHash) {
  ensure(tape.promptSha256===sha(fixture.inputs.check)&&tape.modelSha256===plan.modelSha256&&
    tape.headSha256===headHash&&tape.promptTokens===plan.promptTokens&&tape.prefillRows===plan.prefillRows&&
    tape.context===plan.context&&JSON.stringify(tape.layerCounts)===JSON.stringify(plan.layerCounts),
    'prompt, model, context or placement changed');
  validateTape(tape,fixture.cap,plan.promptTokens,plan.context);
}

export function replaySummary(tape,row) {
  ensure(row.method==='prefix-replay'&&row.generatedTokens===tape.prefix.length+1&&
    row.tokens.length===row.generatedTokens&&row.tokens.every(valid)&&row.logitHashes.length===row.tokens.length&&
    row.logitHashes.every(h=>/^[0-9a-f]{64}$/.test(h))&&row.steps.length===tape.batches.length,'bad prediction count');
  for(const [i,s] of row.steps.entries()){
    const b=tape.batches[i];
    ensure(s.draft+1===b.rows.length&&s.committed===b.keep&&s.ranking.length===b.keep&&
      s.trimmed===(i+1<row.steps.length?b.rows.length-b.keep:0)&&
      s.proposals.every((t,j)=>t===b.rows[j+1])&&s.proposals.length===s.draft,'batch evidence changed');
  }
  const ranking=row.steps.flatMap(s=>s.ranking);
  ensure(ranking.every(([a,x,b,y],i)=>a===row.tokens[i+1]&&a!==b&&valid(b)&&Number.isFinite(x)&&Number.isFinite(y)&&x>=y),
    'invalid top two logits');
  const mismatch=tape.prefix.findIndex((t,i)=>row.tokens[i]!==t);
  return {prefixSha256:sha(JSON.stringify(tape.prefix)),prefixLength:tape.prefix.length,
    firstMismatch:mismatch<0?null:mismatch+1,finalRow:ranking.at(-1),ranking,batches:tape.batches};
}
