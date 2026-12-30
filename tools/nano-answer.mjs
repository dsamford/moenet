// Offline projection for the pinned Nano instruction benchmarks. A visible
// delimiter string in user/model text never authorizes dropping a prefix.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFile} from 'node:fs/promises';
import {join} from 'node:path';
import {pathToFileURL} from 'node:url';
import {loadVocabulary} from './cuda-lab/compare.mjs';
import {schedule,scoreAnswer} from './history-trial.mjs';

const OPEN=34,CLOSE=35,EOS=2;
export function nanoAnswer(row,decode) {
  const {tokens,text,stop}=row;
  assert.equal(row.instructionTemplateVersion,1);
  assert.ok(Array.isArray(tokens)&&tokens.length===row.generatedTokens&&tokens.every(
    id=>Number.isSafeInteger(id)&&id>=0&&id<262144));
  assert.equal(stop,'eog','An incomplete answer cannot be projected');
  assert.equal(tokens.at(-1),EOS);
  const ids=tokens.slice(0,-1);
  const boundary=ids.indexOf(CLOSE);
  const opening=ids[0]===OPEN;
  assert.ok(ids.every((x,i)=>x>=1000||(i===0&&x===OPEN)||(i===boundary&&x===CLOSE)),
    'Unexpected or repeated Nano control');
  assert.ok(!opening||boundary>0,'Unclosed block');
  assert.equal(decode(ids.filter(x=>x>=1000)),text,'Raw text does not match emitted tokens');
  // Nano can emit the closing marker alone after an assistant prefix.
  // Report that form separately. Do not call it a well-formed block.
  const visible=ids.slice(boundary+1);
  assert.ok(visible.length,'No final answer');
  return {format:boundary<0?'plain':opening?'paired':'close-only',
    skippedTokens:boundary+1,tokens:[...visible,EOS],text:decode(visible)};
}

export async function gradeAnswer(id,row,decode){
  const raw=await scoreAnswer(id,row);
  assert.deepEqual(row.quality,raw);
  const {format,skippedTokens,tokens,text}=nanoAnswer(row,decode);
  const answer=await scoreAnswer(id,{...row,tokens,text,generatedTokens:tokens.length});
  return {format,skippedTokens,generated:row.generatedTokens,answerTokens:tokens.length,
    answerSha256:createHash('sha256').update(text).digest('hex'),raw:raw.gates,answer:answer.gates,
    ...(answer.correct!==undefined&&{correct:answer.correct,expected:answer.expected})};
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){
  const [, ,dir,head]=process.argv;
  if(!dir)throw Error('Usage: node tools/nano-answer.mjs TRIAL_DIR [MTP_GGUF]');
  const read=async name=>JSON.parse(await readFile(join(dir,name+'.json'),'utf8'));
  const decode=await loadVocabulary(head??join(process.env.LOCALAPPDATA??'.','Moenet/models/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf'));
  const results={};
  for(const {label,id} of schedule((await read('plan')).cases).slice(1)) {
    const row=await read(label);
    if(row.instructionTemplateVersion!==1||row.stop!=='eog')continue;
    results[label]=await gradeAnswer(id,row,decode);
  }
  console.log(JSON.stringify(results,null,2));
}
