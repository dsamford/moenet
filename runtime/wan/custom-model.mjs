// Fine-tunes of a pinned Nano model. The whole model is described by one small
// text, moenet-model.json, and its SHA-256 is the model's identity everywhere.
// Each owner approves that digest on their own machine. Nothing that arrives
// over a connection can add a model here.
import {createHash} from 'node:crypto';
import {open} from 'node:fs/promises';
import {basename} from 'node:path';
import {addCustomModel,customModels,gpuModel,gpuProfiles} from './gpu-model.mjs';
import {layerFile} from './layer-files.mjs';
import {ggufPrints} from './gguf-prints.mjs';
import {checkGguf,maxHeader} from './gguf-check.mjs';

export const manifestName='moenet-model.json',maxManifest=48*1024;
export const customBases=Object.freeze(Object.keys(ggufPrints));
const kind='moenet-model-v1',hex=/^[a-f0-9]{64}$/,layerCount=28;
const digestOf=data=>createHash('sha256').update(data).digest('hex');

// Fixed names, so that a manifest never names a path.
export const customFiles=Object.freeze({spine:'spine.gguf',mtp:'mtp.gguf',tail:'tail.gguf'});

function fail(what) {throw Error('Invalid model manifest: '+what);}
function keys(value,required,optional=[]) {
  if(!value||typeof value!=='object'||Array.isArray(value)) fail('expected an object');
  const found=Object.keys(value);
  if(required.some(k=>!found.includes(k))||found.some(k=>!required.includes(k)&&!optional.includes(k))) fail('missing or unknown field');
}
// People read these texts before they approve. Control and direction characters
// could hide or rearrange what they see.
function statement(value,what) {
  if(typeof value!=='string'||value.trim()!==value||value.length<20||value.length>8000||/[^\P{C}\n]|[\p{Zl}\p{Zp}]/u.test(value))
    fail(what+' needs 20 to 8000 plain characters');
  return value;
}
function file(value,{payload}) {
  keys(value,['bytes','sha256']);
  const {bytes,sha256}=value;
  if(!Number.isSafeInteger(bytes)||bytes<=payload||bytes>payload+maxHeader||typeof sha256!=='string'||!hex.test(sha256)) fail('a file has an impossible size or checksum');
  return {bytes,sha256};
}

function checked(m) {
  keys(m,['kind','name','base','baseSha256','made','calibrated','spine','tail','layers'],['mtp']);
  if(m.kind!==kind) fail('unknown kind');
  if(typeof m.name!=='string'||!/^[A-Za-z0-9][A-Za-z0-9 ()+.,_-]{0,63}$/.test(m.name)||m.name.trim()!==m.name) fail('the name needs 1 to 64 plain letters, digits, spaces or ()+.,_-');
  if(gpuProfiles.includes(m.name.toLowerCase())||hex.test(m.name)) fail('this name belongs to another model');
  if(!customBases.includes(m.base)||m.baseSha256!==gpuModel(m.base).sha256) fail('unknown base model');
  const prints=ggufPrints[m.base];
  if(!Array.isArray(m.layers)||m.layers.length!==layerCount) fail('expected 28 layers');
  return {kind,name:m.name,base:m.base,baseSha256:m.baseSha256,made:statement(m.made,'"made"'),calibrated:statement(m.calibrated,'"calibrated"'),
    spine:file(m.spine,prints.spine),...(m.mtp!==undefined&&{mtp:file(m.mtp,prints.mtp)}),tail:file(m.tail,prints.tail),
    layers:m.layers.map((l,i)=>file(l,prints.layers[i]))};
}
export const manifestText=m=>JSON.stringify(checked(m),null,1)+'\n';

// The model that a manifest describes, in the shape of the pinned ones.
export function parseManifest(raw) {
  const data=Buffer.from(raw);
  if(data.length>maxManifest) fail('longer than '+maxManifest+' bytes');
  let m,text;
  try {text=new TextDecoder('utf-8',{fatal:true,ignoreBOM:true}).decode(data);m=JSON.parse(text);}
  catch {fail('not JSON');}
  // One spelling per content. Otherwise a repeated key could show one thing and
  // mean another.
  if(manifestText(m)!==text) fail('not in the form that moenet model make writes');
  const id=digestOf(data),base=gpuModel(m.base),entry=(name,{bytes,sha256})=>Object.freeze({file:name,bytes,sha256});
  const layers=Object.freeze(m.layers.map((l,i)=>entry(layerFile(i),l)));
  const spine=entry(customFiles.spine,m.spine),tail=entry(customFiles.tail,m.tail),head=m.mtp?entry(customFiles.mtp,m.mtp):base.head;
  return Object.freeze({id,sha256:id,custom:true,name:m.name,base:m.base,made:m.made,calibrated:m.calibrated,ownHead:Boolean(m.mtp),manifest:text,
    // The four older files exist only for pinned models. Their sizes still serve
    // the memory estimate, and without a hash none of them can ever match.
    files:Object.freeze([[spine.bytes,spine.sha256],...base.files.slice(1).map(([bytes])=>[bytes,undefined])].map(Object.freeze)),
    bytes:base.bytes,spine,head,tail,layers});
}
export const approveModel=raw=>{
  const model=parseManifest(raw);
  return customModels().find(m=>m.id===model.id)??addCustomModel(model);
};

// The files of a custom model, each with the header it must have.
export function customEntries(model) {
  const prints=ggufPrints[model.base];
  return [{...model.spine,print:prints.spine},...(model.ownHead?[{...model.head,print:prints.mtp}]:[]),
    ...model.layers.map((l,i)=>({...l,print:prints.layers[i]})),{...model.tail,print:prints.tail}];
}

// Before native code opens a file of a custom model for the first time. The
// caller has just compared its SHA-256.
export async function checkCustomFile(profile,path,sha256) {
  const model=gpuModel(profile),name=basename(path);
  if(!model.custom||(!model.ownHead&&sha256===model.head.sha256)) return; // The base's own MTP head is pinned.
  const entry=customEntries(model).find(e=>e.sha256===sha256);
  if(!entry) throw Error('Not a file of '+model.name+': '+name);
  const handle=await open(path,'r');
  try {
    const {size}=await handle.stat();
    if(size!==entry.bytes) throw Error('Wrong size for '+name);
    await checkGguf(handle,size,entry.print,name);
  } finally {await handle.close();}
}

// What an operator may type for --profile and --model. Everything behind this
// works with the whole digest.
export function profileId(value) {
  if(value===undefined||gpuProfiles.includes(value)) return value;
  const text=String(value).toLowerCase();
  if(!/^[a-f0-9]{8,64}$/.test(text)) return value;
  const found=customModels().filter(m=>m.id.startsWith(text));
  if(found.length>1) throw Error('Several approved models begin with '+text+'. Use more characters of the digest');
  if(!found.length) throw Error('No approved custom model '+text+'. Run model approve DIR first');
  return found[0].id;
}
// Anything else is a pinned name, or a mistake that needs no approvals.
export const customName=value=>/^[a-f0-9]{8,64}$/i.test(value??'');
export const isDigest=value=>typeof value==='string'&&hex.test(value);
