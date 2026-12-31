// Model files in the other direction: a coordinator fetches them from an
// enrolled worker whose owner shares a folder. Both sides hold the same pinned
// layout, a list of names, sizes and SHA-256. The coordinator asks for ranges of
// files in that list. It never names a path, and the worker never sends one.
import {createHash,randomBytes} from 'node:crypto';
import {link,lstat,open,statfs,unlink} from 'node:fs/promises';
import {join} from 'node:path';
import {limit,send} from './peer.mjs';
import {customModels,gpuModel,gpuProfiles} from './gpu-model.mjs';
import {layerIndex,indexFile,indexName,indexText} from './layer-files.mjs';
import {isDigest,manifestName} from './custom-model.mjs';
import {publishSmall,readSmall,transferDirectory,transferFile} from './gpu-transfer.mjs';

export const shareProtocol='moenet-share/1';
export const pieceBytes=1024*1024,window=16;
export const beatMs=20000,silenceMs=180000;
// After a crash the end of a partial file is not trustworthy. Everything up to
// the last sync is, so a restart steps back by one sync interval.
const syncBytes=256*1024*1024,spareBytes=1024**3,maxLayout=48*1024;
const license={part:'license',file:'MISTRAL-LICENSE.md',bytes:3010,sha256:'6fe2ba6703c7530629e338d7e6cbb5e31a3bce8140872798fd75f21f2f70d38b'};
const sha=data=>createHash('sha256').update(data).digest('hex');

// Pinned like the Nano hashes. Another split needs --layout-sha256 on both sites.
const flash={id:'flash',file:'flash-layout.json',sha256:'77f18527a223e373a93b3a8cf8c90fe5cc2a625545c573fa041f38d14537924a'};
export const shareModels=Object.freeze([flash.id,...gpuProfiles]);

// Names that mean the same single file in any folder on Linux and Windows.
function safeName(name) {
  return typeof name==='string'&&/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(name)&&!name.endsWith('.')&&!/\.partial$/i.test(name)&&
    !/^(con|prn|aux|nul|com\d|lpt\d)(\.|$)/i.test(name);
}
function checked({part,file,bytes,sha256}) {
  if(!safeName(file)||!Number.isSafeInteger(bytes)||bytes<1||typeof sha256!=='string'||!/^[a-f0-9]{64}$/.test(sha256)) throw Error('Invalid file in the model layout');
  return Object.freeze({part,file,bytes,sha256});
}
// In the order in which they become useful: what the coordinator itself needs
// first, then its layers from the first one up, then the output stage.
function layoutOf(id,sha256,name,text,entries) {
  const files=entries.map(checked),names=[name,...files.map(f=>f.file)].map(n=>n.toLowerCase());
  if(new Set(names).size!==names.length) throw Error('Repeated file in the model layout');
  return Object.freeze({id,sha256,name,text,files:Object.freeze(files)});
}

function parseFlash(raw,sha256) {
  const m=JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(raw));
  if(m?.kind!=='moenet-flash-layout-v1'||!Array.isArray(m.layers)||!m.layers.length||m.layers.length>256||
     m.layers.some((l,i)=>l?.layer!==i+1)) throw Error('Unknown model layout');
  return layoutOf(flash.id,sha256,flash.file,raw.toString('utf8'),[{...m.license,part:'license'},{...m.spine,part:'spine'},{...m.mtp,part:'mtp'},
    ...m.layers.map((l,i)=>({...l,part:i+1})),{...m.tail,part:'tail'}]);
}

function nano(profile) {
  const index=layerIndex(profile),text=indexText(profile),model=gpuModel(profile);
  return layoutOf(profile,sha(text),indexFile(profile),text,[license,{part:'spine',file:index.spine,bytes:index.spineBytes,sha256:index.spineSha256},
    {...model.head,part:'mtp'},...index.layers.map(l=>({...l,part:l.layer})),...(index.tail?[{...index.tail,part:'tail'}]:[])]);
}

function pinOf(value) {
  if(value===undefined) return flash.sha256;
  if(!/^[a-f0-9]{64}$/i.test(value)) throw Error('Invalid --layout-sha256');
  return value.toLowerCase();
}
export function askedLayout(model,pin) {
  if(isDigest(model)&&!customModels().some(m=>m.id===model)) throw Error('Custom model '+model+' is not approved here. Get its '+manifestName+' from its owner and run model approve FILE');
  if(!shareModels.includes(model)&&!isDigest(model)) throw Error('Expected --model '+shareModels.join(', ')+' or the digest of an approved custom model');
  if(model===flash.id) return {id:model,sha256:pinOf(pin)};
  if(pin!==undefined) throw Error('--layout-sha256 belongs to --model flash');
  return nano(model);
}
// The text that a worker sends is only believed if it has the asked digest.
export function openLayout({id,sha256},text) {
  if(id!==flash.id) return nano(id);
  if(typeof text!=='string'||text.length>maxLayout||sha(text)!==sha256) throw Error('The worker sent another model layout');
  return parseFlash(Buffer.from(text),sha256);
}

// "all", or a list such as spine,mtp,1-12,tail. The license always comes along.
export function chooseParts(layout,value='all') {
  const wanted=new Set(['license']);
  for(const item of String(value).split(',').map(s=>s.trim().toLowerCase())) {
    if(item==='all') {layout.files.forEach(f=>wanted.add(f.part));continue;}
    const m=/^(?:layers?[ :=]?)?(\d{1,3})(?:-(\d{1,3}))?$/.exec(item);
    if(!m) {wanted.add(['spine','mtp','tail'].includes(item)?item:fail(item));continue;}
    const first=Number(m[1]),last=Number(m[2]??m[1]);
    if(first<1||last<first) fail(item);
    for(let i=first;i<=last;i++) wanted.add(i);
  }
  const found=layout.files.filter(f=>wanted.has(f.part));
  if(found.length!==wanted.size) throw Error('Model '+layout.id+' has no part '+[...wanted].filter(p=>!found.some(f=>f.part===p)).join(', '));
  return found;
}
function fail(item) {throw Error('Unknown part "'+item+'". Use all, or a list such as spine,mtp,1-12,tail');}

export function speedLimit(value) {
  if(value===undefined) return undefined;
  const mbps=Number(value);
  if(!(mbps>=1&&mbps<=100000)) throw Error('Expected --max-mbps between 1 and 100000');
  return mbps;
}
// Milliseconds to wait before the next n bytes. Unused time is not saved up.
export function pacer(mbps,now=()=>performance.now()) {
  let next=-Infinity;
  return {wait:()=>mbps?Math.max(0,next-now()):0,
    spend(bytes) {if(mbps) next=Math.max(next,now())+bytes*8/mbps/1000;}};
}

async function sizeOf(path) {
  try {
    const st=await lstat(path,{bigint:true});
    if(!st.isFile()) throw Error('Expected a regular file: '+path);
    return st;
  } catch(e) {if(e.code!=='ENOENT') throw e;}
}

async function present(root,{files}) {
  const have=[];
  for(const [i,{file,bytes}] of files.entries()) if((await sizeOf(join(root,file)))?.size===BigInt(bytes)) have.push(i);
  return have;
}

// MXFP4 and MXFP4-Q8 have the same layer names and lengths, but different
// contents. Trust only a pinned index, never paths or sizes supplied by it.
async function nanoOffer(root) {
  const index=await readSmall(join(root,indexName));
  const profiles=index?gpuProfiles.filter(id=>index.equals(Buffer.from(indexText(id)))):gpuProfiles;
  if(!profiles.length) throw Error('Unknown '+indexName+' in '+root+'. Restore the original Nano layer index');
  const offers=[];
  for(const id of profiles) {
    const layout=nano(id),have=await present(root,layout);
    if(have.some(i=>!['license','mtp'].includes(layout.files[i].part))) offers.push({layout,have});
  }
  if(offers.length<=1) return offers[0];
  // A partial cache without the index can still have a distinctive spine or
  // tail. Avoid reading gigabytes to guess the profile on every reconnect.
  const identified=offers.filter(({layout,have})=>have.some(i=>['spine','tail'].includes(layout.files[i].part)));
  if(identified.length!==1) throw Error('Ambiguous Nano profiles in '+root+'. Restore '+indexName+' from the matching split');
  return identified[0];
}

// What the owner of a folder shares: the known layouts of which it has files.
export async function sharedLayouts(dir,pin) {
  const root=await transferDirectory(dir,false),found=[];
  const raw=await readSmall(join(root,flash.file));
  if(raw) {
    const digest=sha(raw);
    if(digest===pinOf(pin)) found.push(parseFlash(raw,digest));
    else throw Error(flash.file+' in this folder has SHA-256 '+digest+'. Name it with --layout-sha256 on both sites if you trust it');
  } else if(pin!==undefined) throw Error('No '+flash.file+' in '+dir);
  // A custom model has the same names and often the same sizes as its base, so
  // its manifest decides alone.
  const manifest=await readSmall(join(root,manifestName));
  if(manifest) {
    const digest=sha(manifest);
    if(!customModels().some(m=>m.id===digest)) throw Error('The custom model in this folder is not approved here. Run model approve '+dir);
    found.push(nano(digest));
  }
  const shared=[];
  for(const layout of found) {
    const have=await present(root,layout);
    // The license alone is no model, and a file two profiles share is not either.
    if(have.some(i=>!['license','mtp'].includes(layout.files[i].part))) shared.push({layout,have});
  }
  const offer=manifest?undefined:await nanoOffer(root);
  if(offer) shared.push(offer);
  if(!shared.length) throw Error('No complete file of a known model in '+dir);
  return {root,shared};
}

// Sender side of one connection. Requests are answered in order:
//   {open:LAYOUT_SHA256}    -> {layout:TEXT if the asker may not have it, have:[file indexes]}
//   {file:INDEX,from,bytes} -> exactly that many raw bytes, of the layout opened last
//   {beat:1}                -> {beat:1}, at least every few minutes while nothing is asked
//   {done:1}                -> {done:1}, and this function returns
// open, beat and done are sent only when no bytes are outstanding.
export async function serveShare({socket,read,put,get},{root,shared},{maxMbps,log=()=>{},progress=()=>{}}={}) {
  const pace=pacer(maxMbps);
  let current,have,file,handle;
  try {
    for(;;) {
      const message=await get(read,silenceMs);
      if(message.beat) {await put(socket,{beat:1});continue;}
      if(message.done) return void await put(socket,{done:1});
      if(message.open) {
        // The same index is another file in another layout.
        await handle?.close();
        handle=file=undefined;
        current=shared.find(s=>s.layout.sha256===message.open);
        if(!current) throw Error('The coordinator asked for a model that is not shared');
        have=await present(root,current.layout); // It may have changed since the connection began.
        log('The coordinator fetches files of '+current.layout.id+' from '+root);
        await put(socket,{layout:current.layout.id===flash.id?current.layout.text:undefined,have});
        continue;
      }
      const {file:index,from,bytes}=message,entry=current?.layout.files[index];
      if(!entry||!have.includes(index)||!Number.isSafeInteger(from)||from<0||!Number.isInteger(bytes)||bytes<1||bytes>pieceBytes||from+bytes>entry.bytes)
        throw Error('Invalid request for a model file');
      if(file!==index) {
        await handle?.close();
        handle=undefined;
        const opened=await transferFile(join(root,entry.file));
        if(!opened) throw Error('Shared file is gone: '+entry.file);
        ({handle}=opened);
        file=index;
        if(opened.size!==entry.bytes) throw Error('Shared file changed: '+entry.file);
        log('Sending '+entry.file+' from byte '+from);
      }
      const wait=pace.wait();
      if(wait) await new Promise(r=>setTimeout(r,wait));
      const piece=Buffer.allocUnsafe(bytes);
      for(let i=0;i<bytes;) {
        const {bytesRead}=await handle.read(piece,i,bytes-i,from+i);
        if(!bytesRead) throw Error('Shared file is shorter than expected: '+entry.file);
        i+=bytesRead;
      }
      pace.spend(bytes);
      await limit(send(socket,piece),silenceMs);
      progress(entry,from+bytes);
    }
  } finally {await handle?.close();}
}

// The asker's side of a clean end. The connection can then be used for something else.
export async function endShare({socket,read,put,get}) {
  await put(socket,{done:1});
  if(!(await get(read,silenceMs)).done) throw Error('Unexpected answer from the worker');
}

// Verified files keep a receipt, so a later try doesn't hash hundreds of
// gigabytes again. Any change of the file makes the receipt worthless.
const stamp=(st,sha256)=>[sha256,st.dev,st.ino,st.size,st.mtimeNs,st.ctimeNs].join(':');

async function hashFile(path,bytes,tick) {
  const {handle,size}=await transferFile(path);
  try {
    if(size!==bytes) return;
    const state=createHash('sha256'),buffer=Buffer.allocUnsafe(8*pieceBytes);
    for(let pos=0;pos<size;) {
      await tick();
      const {bytesRead}=await handle.read(buffer,0,buffer.length,pos);
      if(!bytesRead) return;
      state.update(buffer.subarray(0,bytesRead));
      pos+=bytesRead;
    }
    return state.digest('hex');
  } finally {await handle.close();}
}

// What is left to do in the destination folder, before the first byte moves.
export async function planFetch(dir,layout,files,receipts={},synced=new Map()) {
  const root=await transferDirectory(dir,true),todo=[];
  const known=await readSmall(join(root,layout.name));
  if(known&&!known.equals(Buffer.from(layout.text))) throw Error('Another '+layout.name+' is already in '+dir+'. Use a new --model-dir');
  for(const entry of files) {
    const path=join(root,entry.file),st=await sizeOf(path);
    if(st&&st.size!==BigInt(entry.bytes)) throw Error('Wrong size for '+entry.file+' in '+dir+'. Move it away to fetch it');
    if(st&&receipts[path]===stamp(st,entry.sha256)) continue;
    const partial=st?undefined:await sizeOf(path+'.partial');
    if(partial&&partial.size>BigInt(entry.bytes)) throw Error('Wrong size for '+entry.file+'.partial in '+dir);
    const size=Number(partial?.size??0),start=Math.max(size===entry.bytes?size:(Math.floor(size/syncBytes)-1)*syncBytes,Math.min(size,synced.get(path)??0));
    todo.push({...entry,path,exists:Boolean(st),start,allocated:size});
  }
  const need=todo.reduce((n,f)=>n+(f.exists?0:f.bytes-f.allocated),0);
  const {bsize,bavail}=await statfs(root),free=bsize*bavail;
  if(need&&free<need+spareBytes) throw Error('Not enough space in '+dir+'. The transfer needs '+gb(need+spareBytes)+' and '+gb(free)+' are free');
  if(!known||todo.some(f=>!f.exists)) await checkLinks(root);
  return {root,todo,need,synced};
}
export const gb=n=>(n/1e9).toFixed(1)+' GB';

// A finished file is published with a hard link, which FAT and exFAT lack. Find
// that out now and not after the first gigabytes.
async function checkLinks(root) {
  const name=join(root,'moenet-'+randomBytes(8).toString('hex')+'.partial'),other=name+'.link';
  await (await open(name,'wx',0o600)).close();
  try {
    await link(name,other).catch(cause=>{throw Error('This file system has no hard links. Use a folder on NTFS or a Linux file system',{cause});});
    await unlink(other);
  } finally {await unlink(name);}
}

// Coordinator side. While `busy` says that a session needs the link, nothing new
// is requested. At most `window` pieces are then still on their way.
export async function fetchFiles({socket,read,put,get},layout,plan,{busy=()=>false,stopped=()=>false,maxMbps,receipt=async()=>{},progress=()=>{},pause=ms=>new Promise(r=>setTimeout(r,ms))}={}) {
  const pace=pacer(maxMbps);
  let spoke=performance.now();
  // A sign of life while nothing else is sent. Only with no answers outstanding.
  async function alive() {
    if(performance.now()-spoke<beatMs) return;
    await put(socket,{beat:1});
    if(!(await get(read,silenceMs)).beat) throw Error('Unexpected answer from the worker');
    spoke=performance.now();
  }
  async function tick() {
    for(;;) {
      if(stopped()) throw Error('Transfer cancelled');
      await alive();
      if(!busy()) return;
      progress({paused:true});
      await pause(250);
    }
  }
  async function download(entry,index,start) {
    const partial=entry.path+'.partial',{handle}=await transferFile(partial,true);
    let asked=start,done=start,synced=start;
    try {
      const waiting=[];
      await handle.truncate(start);
      while(done<entry.bytes) {
        while(asked<entry.bytes&&waiting.length<window&&!busy()&&!stopped()) {
          const wait=pace.wait();
          if(wait) {
            if(waiting.length) break;
            await pause(Math.min(wait,1000));
            continue;
          }
          const bytes=Math.min(pieceBytes,entry.bytes-asked);
          await put(socket,{file:index,from:asked,bytes});
          pace.spend(bytes);
          waiting.push(bytes);
          asked+=bytes;
        }
        if(!waiting.length) {await tick();continue;}
        const piece=await limit(read(waiting[0]),silenceMs);
        waiting.shift();
        spoke=performance.now();
        for(let i=0;i<piece.length;) {
          const {bytesWritten}=await handle.write(piece,i,piece.length-i,done+i);
          if(!bytesWritten) throw Error('Short write for '+entry.file);
          i+=bytesWritten;
        }
        done+=piece.length;
        progress({entry,received:done,bytes:piece.length});
        if(done-synced>=syncBytes) {await handle.sync();synced=done;}
      }
    } finally {
      // A lost connection then costs nothing that is already written.
      try {await handle.sync();plan.synced?.set(entry.path,done);}
      finally {await handle.close();}
    }
  }
  for(const entry of plan.todo) {
    const index=layout.files.findIndex(f=>f.file===entry.file);
    await tick();
    if(entry.exists) {
      progress({entry,checking:true});
      if(await hashFile(entry.path,entry.bytes,tick)!==entry.sha256) throw Error('Wrong checksum for the existing '+entry.path+'. Move it away to fetch it');
    } else {
      // A damaged partial file from an earlier try costs one more download. A
      // whole new copy that is wrong comes from a wrong source.
      for(let start=entry.start;;start=0) {
        if(start<entry.bytes) await download(entry,index,start);
        progress({entry,checking:true});
        if(await hashFile(entry.path+'.partial',entry.bytes,tick)===entry.sha256) break;
        await unlink(entry.path+'.partial');
        plan.synced?.delete(entry.path);
        if(!start) throw Error('The worker has a damaged '+entry.file+'. Its checksum is wrong');
        progress({entry,received:0,again:true});
      }
      await tick();
      await link(entry.path+'.partial',entry.path);
      await unlink(entry.path+'.partial');
    }
    await receipt(entry.path,stamp(await sizeOf(entry.path),entry.sha256));
    progress({entry,finished:true});
  }
  await tick();
  const path=join(plan.root,layout.name),known=await readSmall(path);
  if(known&&!known.equals(Buffer.from(layout.text))) throw Error('Another '+layout.name+' appeared during the transfer');
  if(!known) await publishSmall(path,layout.text);
}
