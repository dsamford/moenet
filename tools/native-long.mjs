import {createHash} from 'node:crypto';
import {readFile,writeFile} from 'node:fs/promises';
import {isDeepStrictEqual} from 'node:util';
import {cpuProfile} from '../runtime/wan/native-profile.mjs';
import {publicPrompts} from '../runtime/wan/decoder.mjs';
import {headByModel} from '../runtime/wan/gpu-model.mjs';
import {pinned} from '../runtime/wan/suite.mjs';
import {maxContext} from '../runtime/wan/network.mjs';

// Keep the earlier regression prompt and both historical mismatch positions.
export const longCap=48, longTokens=2174, indexLimit=2048;
const sha=data=>createHash('sha256').update(data).digest('hex');
const promptDigest='19358f60d9de99ef05024f8cdac76e30cff59d82107fa6143567b25891e2f82f';
export async function longInput() {
  const {handover}=JSON.parse(await readFile(new URL('./paired-long.json',import.meta.url),'utf8'));
  if(sha(handover)!==promptDigest) throw Error('Unexpected handover text');
  return publicPrompts({check:handover});
}

// Extend the same retrieval task between its first, middle and last keys.
// The pinned vocabulary uses 22 tokens per numbered entry and one for " today".
// The native decoder verifies the actual count before its first prefill batch.
export const stageCap=16,maxStageOutput=4096;
export const stages=Object.freeze([4096,8192,16384,32768,65536,131072,262144,524288,maxContext-stageCap]);
export function stageOutputCap(promptTokens,cap=stageCap) {
  if(!Number.isSafeInteger(cap)||cap<2||cap>maxStageOutput)
    throw Error('Expected --output-tokens from 2 through '+maxStageOutput);
  if(!stages.includes(promptTokens)&&promptTokens!==1000000&&
     !(promptTokens===maxContext-cap&&promptTokens%8===0))
    throw Error('Unsupported GPU prompt length. Choose --stage from '+stages.join(', ')+' or 1000000, or reserve the output in the full window');
  if(promptTokens+cap>maxContext) throw Error('Prompt plus output exceeds the Nano context window');
  return cap;
}
export function stageContext(promptTokens,cap=stageCap) {
  return 2**Math.ceil(Math.log2(promptTokens+stageOutputCap(promptTokens,cap)));
}

// A three-station note can end before a sustained decode trial. Keep all
// dispatches, ask for the detailed handover and remove the extra 46 tokens
// from the routine-log padding. Never suppress an actual end-of-generation.
function detailedHandover(check) {
  return check.replace('Use only the words from the requested dispatches in your answer.',
      'Use only the handover facts. Ignore routine depot logs.')
    .replace('Then write a short handover note identifying each station and its passenger count. Recovery words in order:',
      'Then write a detailed numbered handover for all 48 stations, in dispatch order from 1 through 48. '+
      'Give each station its own paragraph. Include the dispatch number, station name, time, passenger count, '+
      'open bays, maintenance notes and required action. Do not skip or combine any stations. Recovery words in order:');
}

// Longer writing exercise for sustained GPU timing. Keep all 48 dispatches
// and exchange exactly 87 routine log tokens for instructions in Nano's vocabulary.
const briefing='Write 100 to 120 words per station. For every station, start with a labeled field list, '+
  'then give two complete paragraphs for the incoming shift. In the first, explain the inspection and maintenance. '+
  'In the second, give a radio readback confirming the station, inspection time, passenger count, open bays and action. '+
  'Use the supplied facts only. Spell out numbers in the readback. Keep the list values in digits.';

export async function stageFixture(promptTokens,cap=stageCap,extended=false) {
  const context=stageContext(promptTokens,cap);
  const {check:base}=await longInput();
  if(extended&&cap<=stageCap) throw Error('Extended handover needs more than 16 output tokens');
  const standard=cap>stageCap?detailedHandover(base):base;
  const check=extended?standard.replace('Recovery words in order:',briefing+' Recovery words in order:'):standard;
  const extra=promptTokens-(cap>stageCap?2220:longTokens)-(extended?87:0);
  const logs=Array.from({length:Math.floor(extra/22)},(_,j)=>
    ' Routine log '+String(j+1).padStart(6,'0')+
    '. The depot supervisor checked the doors, seats and mirrors. All buses passed inspection'+
    (j<extra%22?' today.':'.'));
  const mid=Math.ceil(logs.length/2);
  const text=check.replace(' Dispatch 22,',logs.slice(0,mid).join('')+' Dispatch 22,')
                  .replace(' Dispatch 45,',logs.slice(mid).join('')+' Dispatch 45,');
  return {promptTokens,context,cap,...(extended&&{extended:true}),inputs:publicPrompts({check:text})};
}

export function validatePrefixes(row,n) {
  if(row.promptTokens!==n||!Array.isArray(row.prefixes)||row.prefixes.length!==Math.ceil(n/64))
    throw Error('Incomplete prefill checkpoints');
  for(const [i,entry] of row.prefixes.entries()) {
    if(!Array.isArray(entry)||entry.length!==3||entry[0]!==Math.min(64*(i+1),n)||
       !Number.isInteger(entry[1])||entry[1]<0||entry[1]>=262144||
       typeof entry[2]!=='string'||!/^[a-f0-9]{64}$/.test(entry[2]))
      throw Error('Bad prefill checkpoint at batch '+i);
  }
  const [,token,digest]=row.prefixes.at(-1);
  if(token!==row.tokens[0]||digest!==row.logitHashes[0])
    throw Error('Last prefix does not match first generated token');
}

export function firstPrefixDifference(local,mixed,n) {
  validatePrefixes(local,n);
  validatePrefixes(mixed,n);
  const mismatch=local.prefixes.findIndex((value,i)=>!isDeepStrictEqual(value,mixed.prefixes[i]));
  return mismatch<0?null:local.prefixes[mismatch][0];
}

// Bind the local reference to the target engine, exact prompt, thread
// count and artifact IDs. No worker reads the reference.
const binaries=['moenet-decode.exe','llama.dll','moenet-cpu.dll','ggml.dll','ggml-base.dll'];
export async function longIdentity(threads,context,stage,modelSha256=pinned) {
  const engine={};
  for(const name of binaries) {
    engine[name]=sha(await readFile(new URL('../.cache/wan-engine/'+name,import.meta.url)));
  }
  return controlIdentity(threads,context,engine,stage,modelSha256);
}

// Offline reviews validate the recorded build IDs without requiring a native build.
export function controlIdentity(threads,context,engine,stage,modelSha256=pinned) {
  if(typeof modelSha256!=='string'||!/^[a-f0-9]{64}$/.test(modelSha256))
    throw Error('Invalid model identity');
  if(!engine||Object.keys(engine).length!==binaries.length||
     !binaries.every(name=>typeof engine[name]==='string'&&/^[a-f0-9]{64}$/.test(engine[name])))
    throw Error('Missing native engine identity');
  if(stage) {
    if(context!==stage.context) throw Error('Stage window mismatch');
    return {kind:'moenet-prefix-control-v1',promptSha256:sha(stage.inputs.check),promptTokens:stage.promptTokens,
      modelSha256,mtpSha256:headByModel(modelSha256).sha256,threads,context,cap:stage.cap,cpuProfile,engine};
  }
  return {kind:'moenet-long-control-v1',promptSha256:promptDigest,modelSha256,mtpSha256:headByModel(modelSha256).sha256,
    threads,context,cap:longCap,cpuProfile,engine};
}

export function validateControl(record,identity) {
  if(!identity||!isDeepStrictEqual(record?.identity,identity)) throw Error('Stale or incompatible local reference');
  const row=record.local;
  if(!row||row.k!==0||row.drafted!==0||row.accepted!==0||row.trimmed!==0||
     row.stop!=='cap'||row.promptTokens!==(identity.promptTokens??longTokens)||row.cpuProfile!==cpuProfile||
     !Number.isSafeInteger(row.cacheBytes)||row.cacheBytes<=0||!Number.isSafeInteger(row.headCacheBytes)||
     row.headCacheBytes<=0||typeof row.text!=='string'||!row.text.trim()||
     !Array.isArray(row.tokens)||row.tokens.length!==identity.cap||
     !row.tokens.every(x=>Number.isInteger(x)&&x>=0&&x<262144)||
     !Array.isArray(row.logitHashes)||row.logitHashes.length!==identity.cap||
     !row.logitHashes.every(x=>typeof x==='string'&&/^[0-9a-f]{64}$/.test(x)))
    throw Error('Incomplete long-context reference');
  if(identity.promptTokens!==undefined) validatePrefixes(row,identity.promptTokens);
  return row;
}
export async function loadControl(file,identity) {
  return validateControl(JSON.parse(await readFile(file,'utf8')),identity);
}
export async function saveControl(file,identity,local) {
  const record={identity,local};
  validateControl(record,identity);
  await writeFile(file,JSON.stringify(record,null,2)+'\n',{flag:'wx'});
}
