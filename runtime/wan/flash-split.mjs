// Offline only. This layout has no authority to enable a runtime profile.
// Source headers are authenticated before parsing. The GGUFs were split by
// tensor size, so even the two expert matrices of block 24 span two files.
import {createHash} from 'node:crypto';
import {lstat,mkdtemp,open,rename,rm,statfs,writeFile} from 'node:fs/promises';
import {dirname,join,resolve} from 'node:path';
import * as pinned from './flash-model.mjs';
import {checkFile,writeAll} from './split.mjs';

const hash=()=>createHash('sha256');
const digest=b=>hash().update(b).digest('hex');
const align=n=>Math.ceil(n/32)*32;
const notice='MISTRAL-LICENSE.md';
const index='flash-layout.json';
const sizes={0:[1,4],8:[32,34],30:[1,2],39:[32,17]}; // F32, Q8_0, BF16, MXFP4

// The three split.* keys are the last metadata entries in these exact v3
// headers. Preserve the complete metadata prefix of part zero, including its
// tokenizer, and omit those three keys in every standalone output.
function parseShard(b,pin,part) {
  const fail=()=>{throw Error('Unexpected Flash GGUF header in '+pin.file);};
  if(b.length!==pin.headerBytes||digest(b)!==pin.headerSha256||
     b.toString('ascii',0,4)!=='GGUF'||b.readUInt32LE(4)!==3) fail();
  const count=Number(b.readBigUInt64LE(8)),keys=Number(b.readBigUInt64LE(16));
  const prefix=b.lastIndexOf('split.no')-8;
  if(prefix<24||keys<3||!count||count>100000||(part&&prefix!==24)) fail();
  let pos=prefix;
  const u32=()=>{const value=b.readUInt32LE(pos);pos+=4;return value;};
  const u64=()=>{const value=Number(b.readBigUInt64LE(pos));pos+=8;return value;};
  const name=()=>{
    const n=u64();
    if(!n||n>256||n>b.length-pos) fail();
    pos+=n;
    return b.toString('utf8',pos-n,pos);
  };
  for(const [key,value] of [['split.no',part],['split.count',3]]) {
    if(name()!==key||u32()!==2||b.readUInt16LE(pos)!==value) fail();
    pos+=2;
  }
  if(name()!=='split.tensors.count'||u32()!==5) fail();
  const total=u32(),rows=[];
  let cursor=0;
  for(let i=0;i<count;i++) {
    const start=pos,tensor=name(),rank=u32();
    if(rank<1||rank>4) fail();
    const dims=Array.from({length:rank},u64);
    const type=u32(),offset=u64(),layout=sizes[type];
    if(!layout||dims.some(d=>!Number.isSafeInteger(d)||d<=0)||dims[0]%layout[0]||offset!==cursor) fail();
    const bytes=dims.reduce((a,n)=>a*n,1)/layout[0]*layout[1],span=align(bytes);
    cursor+=span;
    if(!Number.isSafeInteger(bytes)||!Number.isSafeInteger(cursor)) fail();
    rows.push({name:tensor,info:b.subarray(start,pos),offset,span,dims,type});
  }
  if(align(pos)!==pin.headerBytes||cursor+pin.headerBytes!==pin.bytes) fail();
  return {meta:b.subarray(24,prefix),keys:keys-3,total,rows};
}

function layout(headers,spec,layersOnly=false) {
  const {flashFiles:files,flashRouted:routed,flashLayerBytes,flashBlocks}=spec;
  if(files.length!==4||headers.length!==(layersOnly?3:4)) throw Error('Wrong number of Flash source headers');
  const shards=files.slice(0,3).map((f,i)=>parseShard(headers[i],f,i));
  const mtp=files[3],count=shards.reduce((n,s)=>n+s.rows.length,0);
  if(!layersOnly&&(headers[3].length!==mtp.headerBytes||digest(headers[3])!==mtp.headerSha256)) throw Error('Wrong Flash MTP header');
  if(shards.some(s=>s.total!==count)) throw Error('Wrong total Flash tensor count');
  const spine={file:'flash-spine.gguf',blocks:[0,1,2],payload:spec.flashSpineBytes};
  const layers=routed.map((b,i)=>({file:'flash-layer-'+String(i+1).padStart(2,'0')+'.gguf',
    layer:i+1,routed:b,blocks:flashBlocks(i),payload:flashLayerBytes[i]}));
  const tail={file:'flash-tail.gguf',blocks:[50,51],payload:spec.flashTailBytes};
  const groups=[spine,...layers,tail],owners=new Map(),seen=new Set();
  for(const g of groups) {
    g.rows=[];
    for(const block of g.blocks) {
      if(owners.has(block)) throw Error('Overlapping Flash blocks');
      owners.set(block,g);
    }
  }
  const globals=new Map([['output.weight',spine],['token_embd.weight',spine],
    ['output_norm.weight',tail],['hc_head_read.weight',tail]]);
  for(const shard of shards) for(const t of shard.rows) {
    const block=/^blk\.(0|[1-9]\d*)\./.exec(t.name);
    const g=block?owners.get(Number(block[1])):globals.get(t.name);
    if(!g||seen.has(t.name)) throw Error('Unassigned or duplicate tensor '+t.name);
    seen.add(t.name);
    g.rows.push(t);
    t.owner=g;
  }
  if([...globals.keys()].some(k=>!seen.has(k))) throw Error('Incomplete Flash output stage');
  const {meta,keys}=shards[0];
  for(const g of groups) {
    const bytes=g.rows.reduce((n,t)=>n+t.span,0);
    if(!bytes||bytes!==g.payload) throw Error('Wrong Flash payload size in '+g.file);
    const start=24+meta.length,headerBytes=align(g.rows.reduce((n,t)=>n+t.info.length,start));
    // Keep a single copy of the large tokenizer metadata in memory.
    const prefix=Buffer.from(headers[0].subarray(0,24)),table=Buffer.alloc(headerBytes-start);
    prefix.writeBigUInt64LE(BigInt(g.rows.length),8);
    prefix.writeBigUInt64LE(BigInt(keys),16);
    let pos=0,off=0;
    for(const t of g.rows) {
      pos+=t.info.copy(table,pos);
      table.writeBigUInt64LE(BigInt(off),pos-8);
      off+=t.span;
    }
    g.header=[prefix,meta,table];
    g.bytes=headerBytes+bytes;
  }
  if(layersOnly) return {layers,shards};
  const entries=groups.map(({file,layer,routed,blocks,rows,bytes,payload})=>({
    file,...(layer&&{layer,routed}),blocks,tensors:rows.length,bytes,payload}));
  const manifest={kind:'moenet-flash-layout-v1',profile:spec.flashId,revision:spec.flashRevision,
    sources:files,license:{...spec.flashLicense,file:notice},spine:entries[0],layers:entries.slice(1,-1),
    tail:entries.at(-1),mtp,outputBytes:entries.reduce((n,e)=>n+e.bytes,mtp.bytes+spec.flashLicense.bytes)};
  return {manifest,groups,shards,entries};
}

// Build each standalone header exactly as the full splitter does, but use
// only the three text headers. Consecutive tensor spans can share a GET.
// The two expert matrices of block 24 are in different source files.
export function flashLayerSources(headers) {
  const {layers,shards}=layout(headers,pinned,true);
  const sources=layers.map(({header})=>({header,ranges:[]}));
  for(const [part,shard] of shards.entries()) {
    for(const {owner,offset,span} of shard.rows) {
      if(!owner.layer) continue;
      const {ranges}=sources[owner.layer-1],last=ranges.at(-1);
      const start=headers[part].length+offset;
      if(last?.part===part&&last.start+last.bytes===start) last.bytes+=span;
      else ranges.push({part,start,bytes:span});
    }
  }
  return sources;
}

// Header-only planning explicitly does not attest to payload integrity.
export function planFlashHeaders(headers) {
  return layout(headers,pinned).manifest;
}

// Reproduce the compact worker-side pins from authenticated upstream
// headers. Offsets are absolute in each standalone partition, including
// for expert pairs that originally crossed source files.
export function flashPartitionPins(headers) {
  const {groups,entries,manifest}=layout(headers,pinned);
  const {latent,expertWidth,experts}=pinned.flashGeometry;
  const outputs=entries.map((entry,i)=>{
    const {header,rows}=groups[i],h=hash();
    const headerBytes=entry.bytes-entry.payload;
    for(const chunk of header) h.update(chunk);
    const result={...entry,headerBytes,headerSha256:h.digest('hex')};
    if(!entry.layer) return result;
    let cursor=headerBytes;
    for(const {name,dims,type,span} of rows) {
      for(const dir of ['up','down']) {
        if(name!=='blk.'+entry.routed+'.ffn_'+dir+'_exps.weight') continue;
        const [a,b,c,d=1]=dims;
        if(type!==39||a!==(dir==='up'?latent:expertWidth)||b!==(dir==='up'?expertWidth:latent)||
           c!==experts||d!==1||span!==a*b*c/32*17) throw Error('Unexpected Flash expert geometry');
        result[dir+'Offset']=cursor;
      }
      cursor+=span;
    }
    if(!result.upOffset||!result.downOffset) throw Error('Missing Flash expert pair');
    return result;
  });
  return {spine:outputs[0],layers:outputs.slice(1,-1),tail:outputs.at(-1),mtp:manifest.mtp};
}

async function readExactly(fd,buffer,offset) {
  for(let i=0;i<buffer.length;) {
    const {bytesRead}=await fd.read(buffer,i,buffer.length-i,offset+i);
    if(!bytesRead) throw Error('Truncated Flash file');
    i+=bytesRead;
  }
  return buffer;
}

async function missing(file) {
  try {await lstat(file);return false;}
  catch(e) {if(e.code==='ENOENT') return true;throw e;}
}

async function materialize(temp,plan,inputs,license,log) {
  const {manifest,groups,shards,entries}=plan,buffer=Buffer.allocUnsafe(8*1024**2),outputs=[];
  async function output(file,header) {
    const stream={fd:await open(join(temp,file),'wx',0o600),hash:hash()};
    outputs.push(stream);
    for(const chunk of header) {
      await writeAll(stream.fd,chunk);
      stream.hash.update(chunk);
    }
    return stream;
  }
  try {
    for(const g of groups) g.stream=await output(g.file,g.header);
    for(const [i,{fd,pin,header}] of inputs.entries()) {
      log('Reading '+pin.file);
      const source=hash().update(header);
      // Keep MTP byte-identical, including its own metadata and embeddings.
      let rows=shards[i]?.rows;
      if(!rows) {
        const stream=await output(pin.file,[header]);
        rows=[{offset:0,span:pin.bytes-header.length,owner:{stream}}];
      }
      for(const {owner:{stream},offset,span} of rows) for(let k=0;k<span;) {
        const chunk=await readExactly(fd,buffer.subarray(0,Math.min(span-k,buffer.length)),header.length+offset+k);
        source.update(chunk);
        stream.hash.update(chunk);
        await writeAll(stream.fd,chunk);
        k+=chunk.length;
      }
      if(source.digest('hex')!==pin.sha256||(await fd.stat()).size!==pin.bytes)
        throw Error('Flash source checksum mismatch: '+pin.file);
    }
    for(const {fd} of outputs) await fd.sync();
  } finally {
    await Promise.all(outputs.map(s=>s.fd.close()));
  }
  await writeFile(join(temp,notice),license,{flag:'wx',mode:0o600});
  for(const [i,g] of groups.entries()) entries[i].sha256=g.stream.hash.digest('hex');
  for(const e of [...entries,manifest.mtp,manifest.license]) {
    log('Verifying '+e.file);
    await checkFile(join(temp,e.file),e.bytes,e.sha256,buffer);
  }
  await writeFile(join(temp,index),JSON.stringify(manifest,null,2)+'\n',{flag:'wx',mode:0o600});
}

// The CLI always uses the built-in source pins. Tiny offline test fixtures
// supply an independent descriptor to exercise multi-shard writes and errors.
export async function splitFlash({from,out,plan=false,log=()=>{}},spec=pinned) {
  if(spec!==pinned&&spec.flashId===pinned.flashId) throw Error('Cannot override Flash source pins');
  for(const pin of [...spec.flashFiles,spec.flashLicense]) {
    if(!/^[a-z0-9][a-z0-9._-]*$/i.test(pin.file)) throw Error('Invalid source filename');
  }
  if(!from||Boolean(out)===plan) throw Error('Give --from SOURCE and either --out NEW_DIRECTORY or --plan');
  const inputs=[],dest=out&&resolve(out);
  if(dest&&!await missing(dest)) throw Error('Destination exists: '+dest);
  try {
    for(const pin of spec.flashFiles) {
      const fd=await open(join(from,pin.file),'r');
      const input={fd,pin};
      inputs.push(input);
      const st=await fd.stat();
      if(!st.isFile()||st.size!==pin.bytes) throw Error('Wrong Flash file size: '+pin.file);
      input.header=await readExactly(fd,Buffer.alloc(pin.headerBytes),0);
    }
    const parsed=layout(inputs.map(i=>i.header),spec);
    if(plan) return parsed.manifest;
    const lic=spec.flashLicense,path=join(from,lic.file);
    const fd=await open(await missing(path)?join(from,notice):path,'r');
    let license;
    try {
      if((await fd.stat()).size!==lic.bytes) throw Error('Wrong Flash license size');
      license=await readExactly(fd,Buffer.alloc(lic.bytes),0);
      if(digest(license)!==lic.sha256) throw Error('Wrong Flash license checksum');
    } finally {await fd.close();}
    const fs=await statfs(dirname(dest));
    if(fs.bavail*fs.bsize<parsed.manifest.outputBytes+1024**2) throw Error('Insufficient space for Flash partitions');
    // Keep staging private and beside the target. Publishing the verified
    // directory needs a single rename instead of a second full-sized copy.
    const temp=await mkdtemp(dest+'.partial-');
    try {
      await materialize(temp,parsed,inputs,license,log);
      if(!await missing(dest)) throw Error('Destination exists: '+dest);
      await rename(temp,dest);
    } catch(e) {
      await rm(temp,{recursive:true,force:true,maxRetries:3});
      throw e;
    }
    return parsed.manifest;
  } finally {await Promise.all(inputs.map(i=>i.fd.close()));}
}
