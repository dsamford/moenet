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
  if(value==='cost'||value==='extend'||value==='marginal'||value==='history'||/^fixed-[3-7]$/.test(value)) return {draftMode:'adaptive',policy:value};
  if(value!==undefined&&value!=='adaptive'&&value!=='fixed') throw Error('Choose adaptive, cost, extend, marginal, history, fixed, fixed-3 through fixed-7, ahead or a pattern such as ahead-1-4');
  return {draftMode:value};
}

export function decoderChoice(mode,policy) {
  if(policy===undefined) return mode==='ahead'?defaultAhead:mode==='adaptive'?'wan':3;
  if(aheadPattern(policy)) {
    if(mode!=='ahead') throw Error('Start the session with --draft ahead to send batches ahead');
    return policy;
  }
  if(mode!=='adaptive'&&mode!=='ahead') throw Error('A seven-slot GPU route is required for this experiment');
  if(policy==='cost'||policy==='extend'||policy==='marginal'||policy==='history'||policy==='prefix-replay') return policy;
  if(typeof policy==='string'&&/^fixed-[3-7]$/.test(policy)) return Number(policy.slice(-1));
  throw Error('Invalid GPU experiment');
}

const sha=value=>createHash('sha256').update(value).digest('hex');
const valid=t=>Number.isInteger(t)&&t>=0&&t<262144;
function ensure(ok,msg){if(!ok) throw Error('GPU replay: '+msg);}

// Reconstruct only the batches whose replies were consumed. A send-ahead
// step can compare one more proposal (the first input of the next batch)
// than it supplied after the pending token. Discarded batches leave gaps
// in batch numbers and must never become inputs of a serial replay.
function retainedBatches(report,length) {
  const batches=new Map();
  const pattern=aheadPattern(report.draftPolicy==='ahead'?defaultAhead:report.draftPolicy);
  const chained=report.sendAhead!==undefined||pattern!==null;
  let pos=0,batch=Math.ceil(report.promptTokens/report.prefillRows),continuing=false;
  for(const s of report.steps) {
    ensure(s.position===report.promptTokens+pos,'out-of-order trace');
    ensure(Array.isArray(s.proposals)&&s.proposals.every(valid),'invalid recorded proposals');
    const n=s.proposals.length;
    let rows=n+1;
    if(chained||s.batch!==undefined||s.rows!==undefined||s.ahead!==undefined) {
      rows=s.rows;
      const limit=pattern?(continuing?pattern.next:pattern.first+1):8;
      ensure(Number.isInteger(rows)&&rows>=1&&rows<=limit&&(n===rows||n===rows-1),
        'missing or invalid send-ahead row count');
      ensure(Number.isInteger(s.discarded)&&s.discarded>=0&&s.batch===batch+1+s.discarded&&
        (!s.discarded||pos>0&&!continuing)&&s.ahead===(continuing?'used':s.discarded?'discarded':'none'),
        'inconsistent send-ahead batch sequence');
      ensure(Number.isInteger(s.accepted)&&s.accepted>=0&&s.accepted<=n&&
        (s.committed===s.accepted+1||s.committed===s.accepted)&&
        s.proposals.slice(0,s.accepted).every((t,i)=>report.tokens[pos+i+1]===t),
        'invalid send-ahead acceptance');
      continuing=s.committed===s.accepted;
      if(continuing&&pos+s.committed<length) ensure(s.committed===rows,'incomplete send-ahead batch');
      batch=s.batch;
    }
    ensure(Number.isInteger(s.committed)&&s.committed>0&&s.committed<=rows,'invalid commit count');
    batches.set(pos,{rows:[report.tokens[pos],...s.proposals.slice(0,rows-1)],keep:Math.min(s.committed,length-pos)});
    pos+=s.committed;
    if(pos>=length) return batches;
  }
  throw Error('GPU replay: incomplete history');
}

// Normally only the terminal sweep is swapped. An explicit shared boundary
// permits different numbers of terminal sweeps under identical forced text.
// Width counts proposals after the pending token in the last target batch.
export function makeReplay(history,tail,length,width,splitAt) {
  ensure(Number.isSafeInteger(length)&&length>=1&&length<4096,'invalid prefix length');
  ensure(history.kind==='moenet-strict-gpu-v2'&&tail.kind===history.kind,'expected two free generations');
  for(const key of ['modelSha256','headSha256','promptSha256','promptTokens','context','prefillRows'])
    ensure(history[key]===tail[key],'different '+key);
  ensure(history.tokens.length>length&&tail.tokens.length>length&&
    history.tokens.slice(0,length).every((t,i)=>t===tail.tokens[i]),'input tokens differ');
  const prefix=history.tokens.slice(0,length);
  const before=retainedBatches(history,length),after=history===tail?before:retainedBatches(tail,length);
  const split=splitAt===undefined?[...before.keys()].at(-1):splitAt;
  if(splitAt===undefined) ensure(split===[...after.keys()].at(-1),'no aligned terminal sweep');
  ensure(before.has(split)&&after.has(split),'no aligned terminal sweep at the requested boundary');
  const batches=[];
  for(const [pos,b] of before) if(pos<split) batches.push(b);
  for(const [pos,b] of after) if(pos>=split) batches.push(b);
  const last=batches.at(-1);
  if(width!==undefined) {
    ensure(Number.isInteger(width)&&width>=last.keep-1&&width<last.rows.length,'terminal width unavailable');
    last.rows.length=width+1;
  }
  const replay={kind:'moenet-replay-input-v1',modelSha256:history.modelSha256,headSha256:history.headSha256,
    promptSha256:history.promptSha256,context:history.context,promptTokens:history.promptTokens,
    layerCounts:history.coverage.map(c=>c.blocks.length),prefillRows:history.prefillRows,prefix,batches};
  validateTape(replay,length+1,history.promptTokens,history.context);
  return replay;
}

export function validateTape(tape,cap,n,context) {
  ensure(tape?.shadowDraft===undefined||typeof tape.shadowDraft==='boolean','invalid shadow replay option');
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
    const guesses=s.shadowProposals;
    if(tape.shadowDraft) {
      const limit=b.rows.length-1;
      ensure(Array.isArray(guesses)&&guesses.length<=limit&&guesses.every(valid)&&
        (guesses.length===limit||row.eog?.includes(guesses.at(-1)))&&
        !guesses.slice(0,-1).some(t=>row.eog?.includes(t)),'invalid shadow proposals');
    } else ensure(guesses===undefined,'unexpected shadow proposals');
    ensure(s.draft+1===b.rows.length&&s.committed===b.keep&&s.ranking.length===b.keep&&
      s.trimmed===(i+1<row.steps.length?b.rows.length-b.keep:0)&&
      s.proposals.every((t,j)=>t===b.rows[j+1])&&s.proposals.length===s.draft,'batch evidence changed');
  }
  const ranking=row.steps.flatMap(s=>s.ranking);
  ensure(ranking.every(([a,x,b,y],i)=>a===row.tokens[i+1]&&a!==b&&valid(b)&&Number.isFinite(x)&&Number.isFinite(y)&&x>=y),
    'invalid top two logits');
  const mismatch=tape.prefix.findIndex((t,i)=>row.tokens[i]!==t);
  const shadowProposals=tape.shadowDraft?row.steps.map(s=>s.shadowProposals):undefined;
  if(row.cudaDraftStats) ensure(row.cudaDraftStats.outputRows===(shadowProposals?.reduce((n,x)=>n+x.length,0)??0),
    'shadow prediction counter mismatch');
  return {prefixSha256:sha(JSON.stringify(tape.prefix)),prefixLength:tape.prefix.length,
    ...(shadowProposals&&{shadowProposals}),
    firstMismatch:mismatch<0?null:mismatch+1,finalRow:ranking.at(-1),ranking,batches:tape.batches};
}
