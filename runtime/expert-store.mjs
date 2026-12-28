// Per-layer expert files: index validation, single-expert reads from a local
// directory or HTTP(S) ranges, and a resumable local cache. docs/expert-layers.md
import { constants as fs } from 'node:fs';
import { access, link, mkdir, open, readFile, statfs, unlink, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { randomBytes } from 'node:crypto';
import { isDeepStrictEqual } from 'node:util';
import { nano } from '../tools/nano.mjs';
import { routed } from './wan/network.mjs';
import { digest, expertSpec } from './weights.mjs';

export const indexName='index.json',licenseName='MISTRAL-LICENSE.md';
export const alignment=4096;
const hex=/^[a-f0-9]{64}$/,maxIndex=64*2**20,maxHeader=16*2**20;
const cacheDir='experts';

// Checkpoint layer numbers of the routed experts, paired with the GGUF block
// numbers used everywhere else in moenet. A routed layer shares its number with
// the attention layer before it, hence the -1.
export const layers=Object.freeze([...nano.hybridLayerPattern]
  .flatMap((c,i)=>c==='E'?[i-1]:[]).map((layer,i)=>Object.freeze({layer,block:routed[i]})));

// Tensors of one expert in file order, relative to the start of the expert.
let cursor=0;
const tensors=Object.entries(expertSpec(0)).map(([name,[dtype,...shape]])=>{
  const length=shape[0]*shape[1],offset=cursor;
  cursor+=length;
  return {name:name.replace('experts.0.',''),dtype,shape,offset,length};
});
export const mxfp4={container:'safetensors',alignment,expertBytes:cursor,tensors,
  encoding:{codes:'e2m1',packing:'low-nibble-first',scale:'e8m0',scaleBias:127,scaleBlock:32}};

// On-load targets whose exactness the index records for every matrix.
export const repacks={int8:'codes -127..127 with one power-of-two float32 step per row',
  nvfp4:'e2m1 codes, low nibble first, one e4m3 scale per 16 values and one float32 scale per matrix'};

const fail=message=>{throw Error('Expert index: '+message);};
const count=(n,lo,hi=Number.MAX_SAFE_INTEGER)=>Number.isSafeInteger(n)&&n>=lo&&n<=hi;
export const fileName=(layer,format)=>`layer-${String(layer).padStart(2,'0')}.${format}.safetensors`;

// Weights are either an exact repack of the source or calibrated. A stored
// matrix that is neither is refused, whatever its format, known or not.
function checkProvenance(index,f,e) {
  for(const w of ['w1','w2']) {
    if(!Array.isArray(e.exact?.[w])) fail(`no exactness record for layer ${f.layer} expert ${e.id} ${w}`);
    const key=e.calibration?.[w];
    if(key===undefined&&e.exact[w].includes(f.format)) continue;
    const c=typeof key==='string'&&Object.hasOwn(index.calibrations??{},key)?index.calibrations[key]:null;
    if(!c||e.exact[w].includes(f.format)||![c.method,c.data].every(s=>typeof s==='string'&&s.trim())||
       !hex.test(c.dataSha256)||!hex.test(c.sourceIndexSha256))
      fail(`${f.format} ${w} of layer ${f.layer} expert ${e.id} is neither an exact repack nor calibrated`);
  }
}

// Unknown keys and unknown formats are ignored so that later writers can add
// them. Anything this reader does use is checked in full.
export function validateIndex(index) {
  if(index?.kind!=='moenet-expert-index'||index.version!==1) fail('unsupported kind or version');
  if(!index.model?.checkpoint||index.model.experts!==nano.experts) fail('wrong model');
  if(index.license!==licenseName||!hex.test(index.licenseSha256)) fail('missing license');
  if(!Array.isArray(index.files)||!isDeepStrictEqual(index.formats?.mxfp4,mxfp4)) fail('unexpected mxfp4 layout');
  const seen=new Set();
  for(const f of index.files) {
    if(!Array.isArray(f?.experts)) fail('file entry without experts');
    for(const e of f.experts) checkProvenance(index,f,e);
    if(f.format!=='mxfp4') continue;
    if(!layers.some(l=>l.layer===f.layer&&l.block===f.block)||seen.has(f.layer)) fail('invalid or repeated layer '+f.layer);
    seen.add(f.layer);
    if(f.file!==fileName(f.layer,f.format)||!hex.test(f.sha256)||!hex.test(f.header?.sha256)||
       !count(f.header.bytes,alignment,maxHeader)||f.header.bytes%alignment||!count(f.bytes,f.header.bytes)||
       !f.experts.length) fail('invalid file entry for layer '+f.layer);
    let id=-1,end=f.header.bytes;
    for(const e of f.experts) {
      if(!count(e.id,id+1,nano.experts-1)||!count(e.offset,end)||e.offset%alignment||
         e.length!==mxfp4.expertBytes||e.offset+e.length>f.bytes||!hex.test(e.sha256))
        fail(`invalid expert ${e.id} in layer ${f.layer}`);
      id=e.id;end=e.offset+e.length;
    }
  }
  if(!seen.size) fail('no mxfp4 layers');
  return index;
}

export function parseIndex(raw,pin) {
  if(pin!==undefined&&(!hex.test(pin)||digest(raw)!==pin)) fail('checksum differs from the pinned value');
  return validateIndex(JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(raw)));
}

// The safetensors header names every tensor, so it independently proves that
// the index points expert E of layer L at that expert and not at another one.
export function checkHeader(raw,f) {
  if(raw.length!==f.header.bytes||digest(raw)!==f.header.sha256||raw.readBigUInt64LE()!==BigInt(raw.length-8))
    fail('header mismatch in '+f.file);
  const header=JSON.parse(raw.subarray(8));
  for(const e of f.experts) for(const t of mxfp4.tensors) {
    const h=header[`layers.${f.layer}.experts.${e.id}.${t.name}`],at=e.offset-f.header.bytes+t.offset;
    if(h?.dtype!==t.dtype||!isDeepStrictEqual(h.shape,t.shape)||!isDeepStrictEqual(h.data_offsets,[at,at+t.length]))
      fail(`${f.file} does not hold expert ${e.id} where the index says`);
  }
}

class Transient extends Error {}

function localSource(dir) {
  return {
    async read(file,offset,length,size,onChunk) {
      const handle=await open(join(dir,file),'r');
      try {
        if(size!==undefined&&(await handle.stat()).size!==size) throw Error('Wrong length: '+file);
        const buf=Buffer.allocUnsafe(length);
        for(let i=0;i<length;) {
          const {bytesRead}=await handle.read(buf,i,Math.min(length-i,2**20),offset+i);
          if(!bytesRead) throw Error('Truncated: '+file);
          await onChunk(buf.subarray(i,i+bytesRead));
          i+=bytesRead;
        }
      } finally {await handle.close();}
    },
    async small(file,max) {
      const handle=await open(join(dir,file),'r');
      try {
        const {size}=await handle.stat();
        if(!size||size>max) throw Error('Invalid size: '+file);
        return await handle.readFile();
      } finally {await handle.close();}
    }
  };
}

function httpSource(root,{idleMs}) {
  async function request(file,headers,accept,onChunk) {
    const stop=new AbortController();
    let timer;
    const alive=()=>{clearTimeout(timer);timer=setTimeout(()=>stop.abort(),idleMs);};
    alive();
    try {
      let response;
      try {response=await fetch(new URL(file,root),{headers:{...headers,'Accept-Encoding':'identity'},signal:stop.signal});}
      catch(e) {throw new Transient(`${file}: ${e.cause?.code??e.message}`);}
      try {accept(response);}
      catch(e) {await response.body?.cancel();throw e;}
      const body=response.body[Symbol.asyncIterator]();
      for(;;) {
        let part;
        try {part=await body.next();}
        catch(e) {throw new Transient(`${file}: connection lost (${e.cause?.code??e.message})`);}
        if(part.done) return;
        alive();
        await onChunk(Buffer.from(part.value));
      }
    } finally {clearTimeout(timer);stop.abort();}
  }
  const refuse=(file,r)=>{
    const message=`Refused ${file}: HTTP ${r.status}, Content-Range ${r.headers.get('Content-Range')}`;
    throw r.status>=500||r.status===429||r.status===408?new Transient(message):Error(message);
  };
  return {
    async read(file,offset,length,size,onChunk) {
      const last=offset+length-1;
      let got=0;
      await request(file,{Range:`bytes=${offset}-${last}`},r=>{
        if(r.status!==206||r.headers.get('Content-Range')!==`bytes ${offset}-${last}/${size}`) refuse(file,r);
      },async chunk=>{
        if((got+=chunk.length)>length) throw Error('Server exceeded the requested range: '+file);
        await onChunk(chunk);
      });
      if(got!==length) throw new Transient('Truncated range: '+file);
    },
    async small(file,max) {
      const chunks=[];
      let got=0;
      await request(file,{},r=>{if(r.status!==200) refuse(file,r);},chunk=>{
        if((got+=chunk.length)>max) throw Error('Too large: '+file);
        chunks.push(chunk);
      });
      return Buffer.concat(chunks);
    }
  };
}

const pause=ms=>new Promise(done=>setTimeout(done,ms));

// No-replace publication, as in gpu-transfer.mjs.
async function publish(path,data) {
  const temp=path+'.'+randomBytes(8).toString('hex')+'.partial';
  await writeFile(temp,data,{flag:'wx'});
  try {await link(temp,path);}
  finally {await unlink(temp);}
}
export async function publishSame(path,data) {
  try {await publish(path,data);}
  catch(e) {
    if(e.code!=='EEXIST') throw e;
    if(!(await readFile(path)).equals(data)) throw Error('Existing file differs: '+path);
  }
}

// source: a directory with index.json (split output or a fetch destination), or
// an http(s) URL of one. pin: expected SHA-256 of index.json, from a trusted channel.
export async function openExperts(source,{pin,attempts=5,backoffMs=500,idleMs=30000}={}) {
  const remote=/^https?:\/\//.test(source);
  const io=remote?httpSource(source.endsWith('/')?source:source+'/',{idleMs}):localSource(source);
  async function retry(job) {
    for(let i=1;;i++) {
      try {return await job();}
      catch(e) {
        if(!(e instanceof Transient)||i>=attempts) throw e;
        await pause(backoffMs*2**(i-1));
      }
    }
  }
  const raw=await retry(()=>io.small(indexName,maxIndex));
  const index=parseIndex(raw,pin);
  const headers=new Map();

  function locate(layer,id) {
    const file=index.files.find(f=>f.format==='mxfp4'&&f.layer===layer);
    const expert=file?.experts.find(e=>e.id===id);
    if(!expert) throw Error(`Expert ${id} of layer ${layer} is not in this index`);
    return {file,expert};
  }
  // Fills `buffer` from `state.done` on, so a retry only asks for the rest.
  async function fill(file,offset,buffer,state,onChunk) {
    while(state.done<buffer.length) await retry(()=>io.read(file.file,offset+state.done,buffer.length-state.done,file.bytes,async chunk=>{
      chunk.copy(buffer,state.done);
      await onChunk?.(chunk,state.done);
      state.done+=chunk.length;
    }));
  }
  function headerOf(file) {
    let job=headers.get(file.file);
    if(!job) {
      job=(async()=>{
        const buffer=Buffer.allocUnsafe(file.header.bytes);
        await fill(file,0,buffer,{done:0});
        checkHeader(buffer,file);
      })();
      headers.set(file.file,job);
      job.catch(()=>headers.delete(file.file));
    }
    return job;
  }
  const verified=(buffer,layer,expert)=>{
    if(buffer.length!==expert.length||digest(buffer)!==expert.sha256)
      throw Error(`Checksum mismatch: layer ${layer} expert ${expert.id}`);
    return buffer;
  };
  const cached=async(dir,expert)=>{
    try {return await localSource(dir).small(join(cacheDir,expert.sha256+'.mxfp4'),expert.length);}
    catch(e) {if(e.code!=='ENOENT') throw e;}
  };

  async function readLicense() {
    const license=await retry(()=>io.small(index.license,2**20));
    if(digest(license)!==index.licenseSha256) throw Error('Unexpected license text');
    return license;
  }

  async function readExpert(layer,id) {
    const {file,expert}=locate(layer,id);
    const hit=remote?undefined:await cached(source,expert);
    if(hit) return verified(hit,layer,expert);
    await headerOf(file);
    const buffer=Buffer.allocUnsafe(expert.length);
    await fill(file,expert.offset,buffer,{done:0});
    return verified(buffer,layer,expert);
  }

  // One expert = one file named by its checksum. Its .partial survives a
  // crash; the next run continues after the bytes already on disk.
  async function store(dir,layer,id) {
    const {file,expert}=locate(layer,id);
    const path=join(dir,cacheDir,expert.sha256+'.mxfp4'),partial=path+'.partial';
    const hit=await cached(dir,expert);
    if(hit) {verified(hit,layer,expert);return {reused:expert.length,transferred:0};}
    // A previously fetched subset has content-addressed blobs only. Check
    // their bytes before copying, without requiring the original layer file.
    const local=remote?undefined:await cached(source,expert);
    if(local) {
      await publishSame(path,verified(local,layer,expert));
      return {reused:0,transferred:expert.length};
    }
    await headerOf(file);
    const handle=await open(partial,fs.O_RDWR|fs.O_CREAT|(fs.O_NOFOLLOW??0),0o644);
    try {
      const buffer=Buffer.allocUnsafe(expert.length),state={done:0};
      const info=await handle.stat(),{size}=info;
      if(!info.isFile()||info.nlink!==1) throw Error('Expected a private partial file: '+partial);
      if(size<=expert.length) while(state.done<size) {
        const {bytesRead}=await handle.read(buffer,state.done,size-state.done,state.done);
        if(!bytesRead) break;
        state.done+=bytesRead;
      }
      let resumed=state.done,transferred=0;
      for(;;) {
        await handle.truncate(state.done);
        await fill(file,expert.offset,buffer,state,async(chunk,at)=>{
          for(let i=0;i<chunk.length;) i+=(await handle.write(chunk,i,chunk.length-i,at+i)).bytesWritten;
          transferred+=chunk.length;
        });
        if(digest(buffer)===expert.sha256) break;
        // Damaged leftovers are discarded once; a bad source is refused.
        await handle.truncate(0);
        if(!resumed) verified(buffer,layer,expert);
        resumed=state.done=0;
      }
      await handle.sync();
      verified(await readFile(partial),layer,expert);
      try {await link(partial,path);} catch(e) {
        if(e.code!=='EEXIST') throw e;
        verified(await readFile(path),layer,expert);
      }
      await unlink(partial);
      return {reused:resumed,transferred};
    } finally {await handle.close();}
  }

  return {
    index,sha256:digest(raw),
    layers:index.files.filter(f=>f.format==='mxfp4').map(f=>f.layer),
    ids:layer=>index.files.find(f=>f.format==='mxfp4'&&f.layer===layer)?.experts.map(e=>e.id)??[],
    readExpert,readLicense,
    async load(layer,id) {
      const data=await readExpert(layer,id);
      const {exact,calibration}=locate(layer,id).expert;
      const part=name=>{const t=mxfp4.tensors.find(t=>t.name===name);return data.subarray(t.offset,t.offset+t.length);};
      const matrix=w=>({weight:part(w+'.weight'),scale:part(w+'.weight_scale'),
        ...(calibration?.[w]&&{calibration:index.calibrations[calibration[w]]})});
      return {layer,id,exact,w1:matrix('w1'),w2:matrix('w2')};
    },
    // selection: [{layer, ids}]. dir becomes a source that openExperts accepts.
    async fetch(selection,dir,{concurrency=4,onProgress}={}) {
      if(!Number.isInteger(concurrency)||concurrency<1||concurrency>32) throw Error('Invalid concurrency');
      const jobs=new Map();
      for(const {layer,ids} of selection) for(const id of ids) jobs.set(locate(layer,id).expert.sha256,{layer,id});
      const license=await readLicense();
      await mkdir(join(dir,cacheDir),{recursive:true});
      await publishSame(join(dir,licenseName),license);
      await publishSame(join(dir,indexName),raw);
      const {bsize,bavail}=await statfs(dir),todo=[...jobs.values()];
      let missing=0;
      for(const {layer,id} of todo) {
        const {expert}=locate(layer,id);
        await access(join(dir,cacheDir,expert.sha256+'.mxfp4')).catch(()=>{missing+=expert.length;});
      }
      if(bsize*bavail<missing) throw Error('Insufficient disk space');
      const total={experts:todo.length,reused:0,transferred:0};
      let next=0,failure;
      await Promise.all(Array.from({length:concurrency},async()=>{
        while(next<todo.length&&!failure) {
          const {layer,id}=todo[next++];
          try {
            const r=await store(dir,layer,id);
            total.reused+=r.reused;total.transferred+=r.transferred;
            onProgress?.({...total,layer,id});
          } catch(e) {failure??=e;}
        }
      }));
      if(failure) throw failure;
      return total;
    }
  };
}

// "5:0-99,200 7" or {"5":[0,1],"7":"all"} -> [{layer, ids}]
export function parseSelection(spec,store) {
  const entries=typeof spec==='string'
    ? spec.trim().split(/[\s;]+/).map(s=>{const m=/^(\d+)(?::([\d,-]+))?$/.exec(s);if(!m) throw Error('Invalid selection '+s);return [m[1],m[2]??'all'];})
    : Object.entries(spec);
  return entries.map(([key,want])=>{
    const layer=Number(key),available=store.ids(layer);
    if(!available.length) throw Error('Layer not in this index: '+key);
    const ids=want==='all'?available:Array.isArray(want)?want:want.split(',').flatMap(part=>{
      const m=/^(\d+)(?:-(\d+))?$/.exec(part),lo=Number(m?.[1]),hi=Number(m?.[2]??lo);
      if(!m||hi<lo||hi>=nano.experts) throw Error('Invalid expert range '+part);
      return Array.from({length:hi-lo+1},(_,i)=>lo+i);
    });
    if(!ids.every(id=>available.includes(id))) throw Error('Expert not in this index, layer '+key);
    return {layer,ids:[...new Set(ids)]};
  });
}
