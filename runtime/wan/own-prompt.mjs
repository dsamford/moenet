// A prompt of the operator's own: token ids from a file, or a text put into
// the model's chat format. Text, ids and their hash stay on the coordinator.
// The other site still computes the prompt: see docs/own-prompts.md.
import {spawn} from 'node:child_process';
import {createHash} from 'node:crypto';
import {readFile,stat} from 'node:fs/promises';
import {join} from 'node:path';
import {decoderDirectory,decoderProgram} from './cuda-coordinator.mjs';
import {nativeEnvironment} from './gpu-env.mjs';
import {maxContext} from './network.mjs';

export const rebuildForPrompts='This moenet-decode cannot take your own prompts. Rebuild it with runtime/wan/build.ps1 or build-wsl.sh';
const maxText=16*2**20,maxIdFile=32*2**20;
const sha=data=>createHash('sha256').update(data).digest('hex');

export const checkIds=ids=>Array.isArray(ids)&&ids.length>0&&ids.length<maxContext&&
  ids.every(t=>Number.isInteger(t)&&t>=0&&t<262144);
// The hash of the ids as a JSON array without spaces.
export const promptHash=ids=>sha(JSON.stringify(ids));

async function load(file,most) {
  const info=await stat(file);
  if(!info.isFile()||!info.size||info.size>most) throw Error('A prompt file needs 1 to '+most+' bytes');
  return readFile(file);
}

// Either a JSON array or numbers separated by white space or commas.
export function parseIds(text) {
  const body=text.trim();
  let ids;
  if(body.startsWith('[')) {
    try {ids=JSON.parse(body);} catch { /* Reported below, without the content. */ }
  } else if(/^[\d\s,]+$/.test(body)) ids=body.split(/\s*,\s*|\s+/).map(x=>x===''?NaN:Number(x));
  if(!checkIds(ids)) throw Error('Expected token ids from 0 to 262143, as a JSON array or separated by spaces, commas or line breaks');
  return ids;
}

// Take the text as it is. Refuse what could only be used after a change.
export function exactText(bytes) {
  if(bytes[0]===0xef&&bytes[1]===0xbb&&bytes[2]===0xbf) throw Error('The prompt file starts with a byte order mark. Save it as UTF-8 without one');
  try {return new TextDecoder('utf-8',{fatal:true,ignoreBOM:true}).decode(bytes);}
  catch {throw Error('The prompt file is not UTF-8 text');}
}

// The format below is what these two templates (iq2, then mxfp4 and mxfp4-q8)
// give for one user message. Another template may need another format.
export const chatTemplates=['efbd88e232fd71fa7cdf80842031aa757bc98fe8c97a01c94dd592ee6b57df76',
  '4cd6d842cba2a13e460a2049cc8ced4a0dfcae4daf37648e20240170dc368986'];
export const reasoningLevels=['low','high','max'];
export function chatPieces(text,reasoning='high') {
  if(!reasoningLevels.includes(reasoning)) throw Error('Choose --reasoning '+reasoningLevels.join(', '));
  return [['control','<s>'],['control','[MODEL_SETTINGS]'],['text','{"reasoning_effort": "'+reasoning+'"}'],
    ['control','[/MODEL_SETTINGS]'],['control','[INST]'],['text',text],['control','[/INST]']];
}

// The decoder program reads only the vocabulary for this, on the CPU.
export async function tokenize(model,pieces,{exe=join(decoderDirectory(),decoderProgram()),timeoutMs=30000}={}) {
  const child=spawn(exe,['--tokenize',model],{env:nativeEnvironment(),stdio:'pipe',windowsHide:true,timeout:timeoutMs});
  const out=[];
  let diag='';
  child.stdout.on('data',b=>out.push(b));
  child.stderr.on('data',b=>{diag=(diag+b).slice(-4000);});
  child.stdin.on('error',()=>{});
  const done=new Promise((resolve,reject)=>{
    child.once('error',reject);
    child.once('close',resolve);
  });
  child.stdin.end(pieces.map(([kind,value])=>kind+' '+(kind==='id'?value:Buffer.from(value).toString('hex'))+'\n').join(''));
  const code=await done;
  const said=/^moenet-tokenize: (.+)$/m.exec(diag)?.[1];
  if(code!==0) throw Error(said?'Prompt refused: '+said.trim():child.signalCode?'Reading the vocabulary took too long':rebuildForPrompts);
  let result;
  try {result=JSON.parse(Buffer.concat(out).toString('utf8'));} catch { /* An older program. */ }
  if(result?.tokenizer!==1||!checkIds(result.tokens)) throw Error(rebuildForPrompts);
  return {ids:result.tokens,template:sha(Buffer.from(result.chatTemplate,'hex'))};
}

export async function loadPrompt({idsFile,textFile,reasoning},model,run=tokenize) {
  if((idsFile===undefined)===(textFile===undefined)) throw Error('Choose --prompt-ids or --prompt-file');
  if(idsFile!==undefined) {
    if(reasoning!==undefined) throw Error('--reasoning belongs to --prompt-file. Token ids are used as they are');
    const ids=parseIds((await load(idsFile,maxIdFile)).toString('utf8'));
    const {ids:same}=await run(model,ids.map(id=>['id',id]));
    if(JSON.stringify(same)!==JSON.stringify(ids)) throw Error('The decoder changed the token ids');
    return {ids,sha256:promptHash(ids),source:'ids'};
  }
  const {ids,template}=await run(model,chatPieces(exactText(await load(textFile,maxText)),reasoning));
  if(!chatTemplates.includes(template)) throw Error('This model file has an unknown chat format. Use --prompt-ids');
  return {ids,sha256:promptHash(ids),source:'text',reasoning:reasoning??'high'};
}

// A session keeps one of the fixed sizes. A shorter prompt runs inside it.
export function reserveFor(n,cap,sizes,{asked,session}={}) {
  if(session!==undefined&&asked!==undefined&&asked!==session)
    throw Error('The resident session holds prompts of up to '+session+' tokens. Release it to change --tokens');
  const reserved=session??asked;
  if(reserved!==undefined) {
    if(n>reserved) throw Error('The prompt has '+n+' tokens, but '+(session!==undefined?'the resident session':'--tokens')+
      ' allows '+reserved+'. '+(session!==undefined?'Release it and start':'Start')+' with a larger --tokens value');
    return reserved;
  }
  const size=[...sizes,1000000,...(cap%8?[]:[maxContext-cap])].filter(s=>s>=n&&s+cap<=maxContext).sort((a,b)=>a-b)[0];
  if(size===undefined) throw Error('A prompt of '+n+' tokens and '+cap+' output tokens do not fit the context');
  return size;
}
