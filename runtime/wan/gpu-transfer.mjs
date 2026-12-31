// Called only after the two site supervisors authenticate and register.
// One ordered exchange, with no network-selected paths, on their existing
// duplex stream. The caller owns the socket and closes it on any failure.
import assert from 'node:assert/strict';
import {createHash,randomBytes} from 'node:crypto';
import {constants as fs} from 'node:fs';
import {link,lstat,mkdir,open,statfs,unlink} from 'node:fs/promises';
import {join,parse,relative,resolve,sep} from 'node:path';
import {isDeepStrictEqual} from 'node:util';
import {extractGpuTail} from './split.mjs';
import {gpuGroups,gpuModel,gpuProfiles,nativeExperts,windowsRange} from './gpu-model.mjs';
import {validateLayout,digest as fileDigest} from './layout.mjs';
import {limit,send} from './peer.mjs';
import {indexDigest,indexFile,indexText,layerIndex} from './layer-files.mjs';
import {checkCustomFile} from './custom-model.mjs';
import {routed} from './network.mjs';

const manifestName='manifest.json',licenseName='MISTRAL-LICENSE.md';
export const licenseHash='6fe2ba6703c7530629e338d7e6cbb5e31a3bce8140872798fd75f21f2f70d38b';
const chunkBytes=1024*1024,maxMetadata=256*1024,idleMs=600000;
const hash=()=>createHash('sha256');
const digest=b=>hash().update(b).digest();
const ack=Buffer.from('MGA1');

export function checkLayout(manifest,license,profile) {
  const model=gpuModel(profile);
  const found=gpuProfiles.find(id=>gpuModel(id).sha256===manifest?.modelSha256);
  if(found&&found!==model.id)
    throw Error('These model files belong to --profile '+found+', not '+model.id+'. Use that profile on both sites or another --model-dir');
  assert.equal(validateLayout(manifest,Number.MAX_SAFE_INTEGER,model.sha256),28);
  assert.equal(manifest.version,4);
  assert.deepEqual([[manifest.spineBytes,manifest.spineSha256],
    ...manifest.banks.map(b=>[b.bytes,b.sha256])],model.files,'Unexpected V4 shard identities');
  if(manifest.banks.some(b=>b.codec!==undefined)||manifest.devices!==undefined)
    throw Error('Use a pristine direct V4 split manifest');
  if(license!==undefined&&digest(license).toString('hex')!==licenseHash)
    throw Error('Unexpected Mistral license checksum');
}

// The full-cache sync has a distinct preamble. Both sites must agree before
// exchanging offsets, since each prefix request is positional on the stream.
function transferTag({profile,linuxCount,fullCache=false,tailSync=false}={}) {
  if(typeof tailSync!=='boolean'||(tailSync&&(!nativeExperts(profile)||fullCache)))
    throw Error('Tail sync requires a separate MXFP4 session');
  if(typeof fullCache!=='boolean'||(fullCache&&(!nativeExperts(profile)||linuxCount!==2)))
    throw Error('Full cache sync requires MXFP4 and two Linux GPUs');
  return tailSync?'MGL3':fullCache?'MGL2':'MGL1';
}

function decodeManifest(raw,license,verify,{profile,linuxCount=1,fullCache=false,tailSync=false}={}) {
  if(!raw||!license) throw Error('Missing mandatory V4 manifest or Mistral license');
  const m=JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(raw));
  verify(m,license,profile);
  const parts=gpuGroups(linuxCount,profile).slice(1).flat();
  // Validate the three required shards first. Upgrade mode permits a
  // payload for shard 0 only, including when resuming a partial file.
  if(fullCache) parts.push(0);
  if(m.version!==4||m.license!==licenseName||
     parts.some(i=>{
       const bank=m.banks?.[i];
       return bank?.file!=='segment-'+i+'.gguf'||!Number.isSafeInteger(bank.bytes)||bank.bytes<1||
         bank.bytes>gpuModel(profile).files[i+1][0]||!/^[a-f0-9]{64}$/.test(bank.sha256);
     })) throw Error('Invalid layer transfer manifest');
  return {manifest:m,banks:tailSync?[gpuModel(profile).tail]:parts.map(i=>({...m.banks[i],existingOnly:fullCache&&i!==0}))};
}

// Use private, operator-controlled directories. Reject symlinks/junctions in
// every component, including a pre-existing partial file or final destination.
async function inspect(path) {
  try {return await lstat(path);}
  catch(e) {if(e.code!=='ENOENT') throw e;}
}

async function directory(dir,create) {
  const full=resolve(dir);
  let path=parse(full).root;
  for(const part of relative(path,full).split(sep)) {
    path=join(path,part);
    const st=await inspect(path);
    if(!st&&create) await mkdir(path,{mode:0o700});
    else if(!st?.isDirectory()) throw Error('Expected a real model directory: '+path);
  }
  return full;
}

async function regular(path,write=false) {
  const before=await inspect(path);
  if(!before&&!write) return null;
  if(before&&!before.isFile()) throw Error('Expected a regular file: '+path);
  const flags=write?fs.O_RDWR|(before?0:fs.O_CREAT|fs.O_EXCL):fs.O_RDONLY;
  const handle=await open(path,flags|(fs.O_NOFOLLOW??0),0o600);
  try {
    const st=await handle.stat();
    if(!st.isFile()||(write&&st.nlink!==1)||
       (before&&(before.dev!==st.dev||before.ino!==st.ino))) throw Error('Unsafe transfer file: '+path);
    return {handle,size:st.size};
  } catch(e) {await handle.close();throw e;}
}

// The optional HTTPS importer must enforce the same path and link checks.
export {directory as transferDirectory,regular as transferFile};

async function fill(handle,buffer,position) {
  for(let i=0;i<buffer.length;) {
    const {bytesRead}=await handle.read(buffer,i,buffer.length-i,position+i);
    if(!bytesRead) throw Error('Layer transfer source truncated');
    i+=bytesRead;
  }
}

export async function readSmall(path) {
  const file=await regular(path);
  if(!file) return null;
  try {
    if(!file.size||file.size>maxMetadata) throw Error('Invalid metadata size: '+path);
    const buf=Buffer.allocUnsafe(file.size);
    await fill(file.handle,buf,0);
    return buf;
  } finally {await file.handle.close();}
}

// Hard links provide no-replace publication on both supported filesystems.
// A concurrent creator wins without its file ever being overwritten.
export async function publishSmall(path,data) {
  const temp=path+'.'+randomBytes(16).toString('hex')+'.partial';
  const file=await open(temp,'wx',0o600);
  try {
    try {await file.writeFile(data);await file.sync();}
    finally {await file.close();}
    await link(temp,path);
  } finally {await unlink(temp);}
}

// Cache-only sessions authenticate all locally required files before readiness.
// Receipts live only on this connection. Recheck identity before reuse so an
// edit or replacement while waiting for the operator cancels the trial.
export async function cacheReceipt(files) {
  const checked=new Map();
  async function stamp(path,bytes,sha256) {
    const st=await lstat(path,{bigint:true});
    if(!st.isFile()||st.size!==BigInt(bytes)) throw Error('Wrong cached file '+path);
    return [sha256,st.dev,st.ino,st.size,st.mtimeNs,st.ctimeNs].join(':');
  }
  async function verify(path,bytes,sha256) {
    if(await stamp(path,bytes,sha256)!==checked.get(resolve(path)))
      throw Error('Cached file changed after verification '+path);
    return true;
  }
  for(const [path,bytes,sha256] of files) {
    const key=resolve(path);
    if(!checked.has(key)) {
      const before=await stamp(path,bytes,sha256);
      if(await fileDigest(path)!==sha256) throw Error('Wrong cached checksum '+path);
      checked.set(key,before);
    }
    await verify(path,bytes,sha256);
  }
  return {verify,async recheck(){for(const file of files) await verify(...file);}};
}

export async function prepareCache(config,head,flexible=false,tail=false) {
  if(tail&&!nativeExperts(config.profile)) throw Error('Tail cache requires MXFP4');
  const start=performance.now(),root=await directory(config.dir,false);
  const raw=await readSmall(join(root,manifestName));
  const license=await readSmall(join(root,licenseName));
  const linuxCount=config.linuxDevices.length,profile=config.profile;
  const {manifest,banks}=decodeManifest(raw,license,checkLayout,{linuxCount,profile});
  const windows=config.site==='windows';
  // For cache-only trials an existing, verified first shard can lower the
  // site boundary. Never fetch it here. Missing means the original range.
  const [,max]=windowsRange(linuxCount,profile,flexible);
  const fullCache=!windows&&flexible&&nativeExperts(profile)&&linuxCount===2&&
    Boolean(await inspect(join(root,'segment-0.gguf')));
  const local=windows?manifest.banks.slice(0,max/7):fullCache?manifest.banks:banks;
  const files=local.map(b=>[join(root,b.file),b.bytes,b.sha256]);
  if(windows) files.push([join(root,manifest.spine),manifest.spineBytes,manifest.spineSha256],
    [config.head,head.bytes,head.sha256]);
  if(tail&&!windows) {
    const stage=gpuModel(profile).tail;
    files.push([join(root,stage.file),stage.bytes,stage.sha256]);
  }
  const receipt=await cacheReceipt(files);
  return {...receipt,fullCache,reusedBytes:(fullCache?local:banks).reduce((n,b)=>n+b.bytes,0),verifyMs:performance.now()-start};
}

function channel(socket,read) {
  return {
    read:n=>limit(read(n),idleMs),
    write:b=>limit(send(socket,b),idleMs)
  };
}

// Offsets are 64-bit because each Linux shard exceeds 4 GiB.
function offset(n) {
  const buf=Buffer.alloc(8);
  buf.writeBigUInt64LE(BigInt(n));
  return buf;
}

async function prefix(handle,length) {
  const state=hash();
  const buf=Buffer.allocUnsafe(Math.min(chunkBytes,length));
  for(let i=0;i<length;i+=chunkBytes) {
    const b=buf.subarray(0,length-i);
    await fill(handle,b,i);
    state.update(b);
  }
  return state;
}

function reporter({file,bytes:total},onProgress) {
  let previous=-Infinity;
  return received=>{
    if(received-previous>=64*chunkBytes||received===total) {
      onProgress?.({file,received,total});
      previous=received;
    }
  };
}

async function sendBank(io,root,bank,progress) {
  const {bytes,sha256,file}=bank;
  const request=await io.read(40);
  const proposed=Number(request.readBigUInt64LE());
  if(proposed>bytes) throw Error('Invalid layer offset');
  if(proposed===bytes&&request.toString('hex',8)===sha256) {
    await io.write(offset(bytes));
    progress(bytes);
    return bytes;
  }
  if(bank.existingOnly) throw Error('Full cache sync requires a verified Linux copy of '+file);

  const source=await regular(join(root,file));
  if(!source) throw Error('Missing transfer source '+file);
  const {handle}=source;
  try {
    if(source.size!==bytes) throw Error('Wrong source length for '+file);
    let state=await prefix(handle,proposed);
    const start=state.copy().digest().equals(request.subarray(8))?proposed:0;
    if(!start) state=hash();
    await io.write(offset(start));
    progress(start);
    const buf=Buffer.allocUnsafe(chunkBytes+32);
    for(let pos=start;pos<bytes;pos+=chunkBytes) {
      const chunk=buf.subarray(32,32+bytes-pos);
      await fill(handle,chunk,pos);
      state.update(chunk);
      digest(chunk).copy(buf);
      await io.write(buf.subarray(0,32+chunk.length));
      progress(pos+chunk.length);
    }
    if(state.digest('hex')!==sha256) throw Error('Wrong source checksum for '+file);
    return start;
  } finally {await handle.close();}
}

async function receiveBank(io,root,bank,progress) {
  const {file,bytes,sha256}=bank;
  const path=join(root,file),partial=path+'.partial';
  const existing=await regular(path);
  if(!existing&&bank.existingOnly)
    throw Error('Full cache sync needs existing '+file+'. Run the normal MXFP4 sync first.');
  const {handle,size}=existing??await regular(partial,true);
  try {
    if(size>bytes||(existing&&size!==bytes))
      throw Error('Wrong existing length for '+file+'. Expected '+bytes+' bytes, found '+size+'.');
    let state=await prefix(handle,size);
    const check=state.copy().digest();
    if(existing&&check.toString('hex')!==sha256) throw Error('Wrong existing checksum for '+file);
    await io.write(Buffer.concat([offset(size),check]));
    const start=Number((await io.read(8)).readBigUInt64LE());
    if(start!==size&&(existing||start!==0)) throw Error('Invalid layer resume response');
    if(existing) {
      progress(bytes);
      return bytes;
    }
    if(start!==size) {
      await handle.truncate(0);
      state=hash();
    }
    const fsInfo=await statfs(root);
    if(fsInfo.bsize*fsInfo.bavail<bytes-start) throw Error('Insufficient disk space for '+file);
    progress(start);
    for(let pos=start;pos<bytes;pos+=chunkBytes) {
      const packet=await io.read(32+Math.min(chunkBytes,bytes-pos));
      const chunk=packet.subarray(32);
      if(!digest(chunk).equals(packet.subarray(0,32))) throw Error('Corrupt chunk for '+file);
      for(let i=0;i<chunk.length;) {
        const {bytesWritten}=await handle.write(chunk,i,chunk.length-i,pos+i);
        if(!bytesWritten) throw Error('Short write for '+file);
        i+=bytesWritten;
      }
      state.update(chunk);
      if(pos+chunk.length<bytes) progress(pos+chunk.length);
    }
    if(state.digest('hex')!==sha256) throw Error('Layer checksum mismatch for '+file);
    await handle.sync();
    const current=await handle.stat(),pending=await lstat(partial);
    if(!pending.isFile()||current.nlink!==1||current.size!==bytes||
       current.dev!==pending.dev||current.ino!==pending.ino||
       (await prefix(handle,bytes)).digest('hex')!==sha256) throw Error('Stored shard verification failed: '+file);
    await link(partial,path);
    await unlink(partial);
    if(start<bytes) progress(bytes);
    return start;
  } finally {await handle.close();}
}

// The next prefix request acknowledges the preceding verified shard. The
// final ack follows publication of the manifest, so inference may start on
// the very next byte of this stream. Transfer counts exclude framing.
async function transfer(io,root,manifest,banks,bankFn,onProgress) {
  let transferredBytes=0,reusedBytes=0;
  for(const bank of banks) {
    const reused=await bankFn(io,root,bank,reporter(bank,onProgress));
    reusedBytes+=reused;
    transferredBytes+=bank.bytes-reused;
  }
  return {manifest,transferredBytes,reusedBytes};
}

// Only a separate, authenticated sync may create this file. Pin the exact
// bytes on both sides and publish without replacing a pre-existing path.
export async function prepareGpuTail(dir,profile) {
  const {tail,files,custom}=gpuModel(profile);
  const root=await directory(dir,false);
  const dest=join(root,tail.file);
  if(!await inspect(dest)) {
    if(custom) throw Error('Missing '+tail.file+' in '+dir);
    const spine=join(root,'spine.gguf');
    const receipt=await cacheReceipt([[spine,...files[0]]]);
    const temp=dest+'.'+randomBytes(16).toString('hex')+'.partial';
    const handle=await open(temp,'wx',0o600);
    try {
      try {await extractGpuTail(spine,handle);}
      finally {await handle.close();}
      await receipt.recheck();
      await cacheReceipt([[temp,tail.bytes,tail.sha256]]);
      await link(temp,dest);
    } finally {await unlink(temp);}
  }
  return cacheReceipt([[dest,tail.bytes,tail.sha256]]);
}

// One file per layer. Both sites know every name, size and hash from the pinned
// index, so the header only selects entries of it. MGL4 | JSON length | license
// length | JSON | license, then the same exchange per file as above.
function selection({profile,parts,tail},index=layerIndex(profile)) {
  if(!Array.isArray(parts)||parts.some((p,i)=>!Number.isInteger(p)||p<0||p>=routed.length||(i&&p<=parts[i-1]))||
     typeof tail!=='boolean'||(tail&&!index.tail)||(!parts.length&&!tail)) throw Error('Invalid selection of layer files');
  return [...parts.map(p=>index.layers[p]),...(tail?[index.tail]:[])];
}

export async function sendLayerFiles(socket,read,dir,{profile,parts,tail=false,index,licenseSha=licenseHash},onProgress) {
  const files=selection({profile,parts,tail},index);
  const io=channel(socket,read),root=await directory(dir,false);
  const license=await readSmall(join(root,licenseName));
  if(!license||digest(license).toString('hex')!==licenseSha) throw Error('Missing or unexpected Mistral license in '+dir);
  if(tail&&!index) await prepareGpuTail(root,profile);
  const raw=Buffer.from(JSON.stringify({profile,index:indexDigest(profile).toString('hex'),parts,tail}));
  const header=Buffer.alloc(12);
  header.write('MGL4');
  header.writeUInt32LE(raw.length,4);
  header.writeUInt32LE(license.length,8);
  await io.write(Buffer.concat([header,raw,license]));
  const {transferredBytes,reusedBytes}=await transfer(io,root,null,files,sendBank,onProgress);
  if(!(await io.read(ack.length)).equals(ack)) throw Error('Missing layer transfer acknowledgement');
  return {parts,transferredBytes,reusedBytes};
}

// Refuse a whole transfer at the start, not after many gigabytes.
export async function requireSpace(root,files,free=async()=>{const s=await statfs(root);return s.bsize*s.bavail;}) {
  let missing=0;
  for(const {file,bytes} of files) {
    const done=await inspect(join(root,file));
    if(done) {
      if(!done.isFile()||done.size!==bytes) throw Error('Wrong existing length or type for '+file);
      continue;
    }
    const part=await inspect(join(root,file+'.partial'));
    if(part&&(!part.isFile()||part.nlink!==1||part.size>bytes)) throw Error('Invalid partial transfer for '+file);
    missing+=bytes-(part?.size??0);
  }
  if(!missing) return;
  const available=await free(),gb=n=>(n/1e9).toFixed(1)+' GB',need=missing+2**30;
  if(!Number.isFinite(available)||available<need) throw Error('Insufficient disk space. The assigned files need '+gb(missing)+' and 1.1 GB must stay free, but only '+
    gb(available)+' are free. Free some space, or take fewer layers with --layers or --vram-limit');
}

export async function receiveLayerFiles(socket,read,dir,{profile,index,assigned,held=[],tail,licenseSha=licenseHash},onProgress) {
  const io=channel(socket,read),header=await io.read(12);
  const n=header.readUInt32LE(4),k=header.readUInt32LE(8);
  if(header.toString('latin1',0,4)!=='MGL4'||!n||!k||n>maxMetadata||k>maxMetadata) throw Error('Invalid layer transfer header');
  const offer=JSON.parse(await io.read(n)),license=await io.read(k);
  if(offer?.profile!==profile||offer.index!==indexDigest(profile).toString('hex')||digest(license).toString('hex')!==licenseSha)
    throw Error('The coordinator has other layer files. Use the same version on both sites');
  if(tail!==undefined&&offer.tail!==tail) throw Error('Unexpected tail transfer');
  const files=selection({...offer,profile},index);
  // A coordinator can omit an assigned part only if this site already has
  // it. Never receive a file outside the negotiated range.
  if(assigned&&(offer.parts.some(p=>!assigned.includes(p))||
     assigned.some(p=>!held.includes(p)&&!offer.parts.includes(p))))
    throw Error('Transfer does not match the assigned layers');
  const root=await directory(dir,true),existingIndex=await readSmall(join(root,indexFile(profile)));
  if(existingIndex&&!existingIndex.equals(Buffer.from(indexText(profile))))
    throw Error('Existing layer index differs from coordinator');
  const notice=await readSmall(join(root,licenseName));
  if(notice&&!notice.equals(license)) throw Error('Existing Mistral license differs from coordinator');
  if(!notice) await publishSmall(join(root,licenseName),license);
  await requireSpace(root,files);
  const {transferredBytes,reusedBytes}=await transfer(io,root,null,files,receiveBank,onProgress);
  if(!existingIndex) await publishSmall(join(root,indexFile(profile)),indexText(profile));
  await io.write(ack);
  return {parts:offer.parts,transferredBytes,reusedBytes};
}

// Which layer files a folder has. Names and sizes only: a file is hashed when a
// placement first uses it.
export async function heldLayers(dir,profile) {
  const held=[];
  for(const [part,{file,bytes}] of layerIndex(profile).layers.entries()) {
    const st=await inspect(join(dir,file));
    if(st&&(!st.isFile()||st.size!==bytes)) throw Error('Wrong size for '+file+' in '+dir);
    if(st) held.push(part);
  }
  return held;
}

// The cached files of one connection. Everything the next start needs whatever
// the split is hashed now, a layer at its first use.
export async function prepareLayerCache(config,tail=false,index=layerIndex(config.profile)) {
  const start=performance.now(),root=await directory(config.dir,false),checked=new Map();
  async function verify(path,bytes,sha256) {
    const key=resolve(path);
    if(checked.has(key)) return checked.get(key).verify(path,bytes,sha256);
    const receipt=await cacheReceipt([[path,bytes,sha256]]);
    await checkCustomFile(config.profile,path,sha256);
    checked.set(key,receipt);
    return true;
  }
  if(tail&&!index.tail) throw Error('Tail cache requires MXFP4');
  const fixed=config.site==='windows'?[[join(root,index.spine),index.spineBytes,index.spineSha256],[config.head,index.head.bytes,index.head.sha256]]:
    tail?[[join(root,index.tail.file),index.tail.bytes,index.tail.sha256]]:[];
  for(const file of fixed) await verify(...file);
  return {verify,held:await heldLayers(root,config.profile),fullCache:false,reusedBytes:0,verifyMs:performance.now()-start,
    async recheck(){for(const receipt of checked.values()) await receipt.recheck();}};
}

export async function sendLayers(socket,read,dir,verify=checkLayout,onProgress,options) {
  const tag=transferTag(options);
  const io=channel(socket,read);
  const root=await directory(dir,false);
  const raw=await readSmall(join(root,manifestName));
  const license=await readSmall(join(root,licenseName));
  const {manifest,banks}=decodeManifest(raw,license,verify,options);
  if(options?.tailSync) await prepareGpuTail(root,options.profile);
  const header=Buffer.alloc(12);
  header.write(tag);
  header.writeUInt32LE(raw.length,4);
  header.writeUInt32LE(license.length,8);
  await io.write(Buffer.concat([header,raw,license]));
  const result=await transfer(io,root,manifest,banks,sendBank,onProgress);
  if(!(await io.read(ack.length)).equals(ack)) throw Error('Missing layer transfer acknowledgement');
  return result;
}

export async function receiveLayers(socket,read,dir,verify=checkLayout,onProgress,options) {
  const tag=transferTag(options);
  const io=channel(socket,read);
  const header=await io.read(12);
  const n=header.readUInt32LE(4),k=header.readUInt32LE(8);
  if(header.toString('latin1',0,4)!==tag||!n||!k||n>maxMetadata||k>maxMetadata)
    throw Error('Invalid layer transfer header');
  const raw=await io.read(n),license=await io.read(k);
  const {manifest,banks}=decodeManifest(raw,license,verify,options);
  const root=await directory(dir,true);
  const manifestPath=join(root,manifestName),licensePath=join(root,licenseName);
  const previous=await readSmall(manifestPath);
  if(options?.tailSync&&!previous) throw Error('Sync the base model before the GPU tail');
  if(previous&&!isDeepStrictEqual(JSON.parse(previous),manifest))
    throw Error('Existing V4 manifest differs from coordinator');
  const notice=await readSmall(licensePath);
  if(notice&&!notice.equals(license)) throw Error('Existing Mistral license differs from coordinator');
  if(!notice) await publishSmall(licensePath,license);
  const result=await transfer(io,root,manifest,banks,receiveBank,onProgress);
  if(!previous) await publishSmall(manifestPath,raw);
  await io.write(ack);
  return result;
}
