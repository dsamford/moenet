// GGUF v3 -> compact Nano spine plus independent banks or trunk segments.
// Metadata is copied byte for byte (except split.tensors.count). Tensor entries
// keep their names, ranks, ggml types and shapes; only their offsets change.
import { createHash } from 'node:crypto';
import { readSync } from 'node:fs';
import { link, mkdir, open, readFile, readdir, statfs, writeFile } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import {gpuModel,gpuProfiles,nativeExperts} from './gpu-model.mjs';
import { assign, routed } from './network.mjs';

const sha = () => createHash('sha256');
const align = (n,a) => Math.ceil(n/a)*a;
const hashPattern = /^[a-f0-9]{64}$/;
const notice = 'MISTRAL-LICENSE.md';
const order = xs => [...xs].sort((a,b)=>a-b).join(',');

// [elements, bytes] from ggml-common.h in llama.cpp b13735. Unknown layouts
// must fail rather than accidentally carrying any adjacent tensor's bytes.
const layouts = {
  0:[1,4], 1:[1,2], 2:[32,18], 3:[32,20], 6:[32,22], 7:[32,24], 8:[32,34],
  10:[256,84], 11:[256,110], 12:[256,144], 13:[256,176], 14:[256,210],
  16:[256,66], 17:[256,74], 18:[256,98], 19:[256,50], 20:[32,18],
  21:[256,110], 22:[256,82], 23:[256,136], 29:[256,56], 30:[1,2], 39:[32,17]
};

export function parseHeader(fd, size, {mtp=false}={}) {
  let data=Buffer.alloc(0), pos=0;
  function take(n) {
    const start=pos;
    pos+=n;
    if(!Number.isSafeInteger(pos) || pos>size || pos>128*1024**2) throw Error('Truncated or excessive GGUF header');
    if(pos>data.length) {
      const next=Buffer.alloc(Math.min(size,128*1024**2,Math.max(pos,2*data.length,65536)));
      data.copy(next);
      for(let i=data.length;i<next.length;) {
        const got=readSync(fd,next,i,next.length-i,i);
        if(!got) throw Error('Truncated GGUF header');
        i+=got;
      }
      data=next;
    }
    return start;
  }
  function u32(){const i=take(4);return data.readUInt32LE(i);}
  function u64(){const i=take(8);return Number(data.readBigUInt64LE(i));}
  function str(){const n=u64(); const i=take(n);return data.toString('utf8',i,i+n);}
  const widths=[1,1,2,2,4,4,4,1,0,0,8,8,8];
  function value(t) {
    if(t===8) return str();
    if(t===9) {
      const type=u32(), len=u64();
      if(type===8) {
        for(let i=0;i<len;i++) take(u64());
      } else if(widths[type]) take(widths[type]*len);
      else throw Error('Unsupported GGUF array');
      return;
    }
    const n=widths[t];
    if(!n) throw Error('Invalid GGUF metadata type');
    const i=take(n);
    return n<=4 ? data.readUIntLE(i,n) : undefined;
  }
  const magic=take(4);
  if(data.toString('utf8',magic,4)!=='GGUF' || u32()!==3) throw Error('Expected GGUF v3');
  const nt=u64(), nk=u64();
  if(!nt || nt>100000 || nk>100000) throw Error('Invalid GGUF counts');
  const meta=new Map();
  let countPos;
  for(let i=0;i<nk;i++) {
    const key=str(), type=u32();
    if(meta.has(key)) throw Error('Duplicate GGUF key '+key);
    if(key==='split.tensors.count') {
      if(type!==5 && type!==4) throw Error('Unexpected split.tensors.count type');
      countPos=pos;
    }
    meta.set(key,value(type));
  }
  const kvEnd=pos, a=meta.get('general.alignment')??32;
  if(!a || a>65536 || (a & (a-1))) throw Error('Invalid GGUF alignment');
  if(meta.get('general.architecture')!=='nemochonk' || meta.has('prism.hadamard.version') ||
      (meta.get('split.no')??0)!==0 || (meta.get('split.count')??1)!==1 ||
      (meta.get('split.tensors.count')??nt)!==nt) throw Error('Expected a single untransformed Nano GGUF');
  const tensors=[], names=new Set();
  let cursor=0;
  for(let i=0;i<nt;i++) {
    const start=pos,name=str(),nd=u32();
    if(!nd || nd>4 || names.has(name)) throw Error('Invalid GGUF tensor '+name);
    names.add(name);
    const dims=Array.from({length:nd},u64);
    const type=u32(), offset=u64(), layout=layouts[type];
    if(!layout || dims[0]%layout[0] || dims.some(d=>!d)) throw Error('Unsupported GGUF layout '+name+' type '+type);
    const bytes=dims.reduce((s,n)=>s*n,1)/layout[0]*layout[1];
    if(!Number.isSafeInteger(bytes) || offset!==cursor) throw Error('Invalid GGUF tensor span '+name);
    const match=/^blk\.(\d+)\.ffn_(up|down)_exps\.weight$/.exec(name);
    if(!match && name.includes('_exps.')) throw Error('Unsupported auxiliary expert tensor '+name);
    // Only the standalone MTP sidecar has routed block 40. Never accept
    // that block in a normal target or segment split.
    if(match && ((mtp?match[1]!=='40':!routed.includes(+match[1])) || dims.length<3 || (dims[3]??1)!==1))
      throw Error('Invalid Nano expert shape or layer '+name);
    const span=align(bytes,a);
    tensors.push({name,start,end:pos,offset,span,dims,block:match?Number(match[1]):null});
    cursor+=span;
  }
  const base=align(pos,a);
  take(base-pos);
  if(base+cursor!==size) throw Error('Truncated or unaccounted GGUF data');
  return {data,kvEnd,base,a,countPos,tensors,meta};
}

export function outputHeader(src, rows) {
  const n=src.kvEnd+rows.reduce((s,t)=>s+t.end-t.start,0);
  const b=Buffer.alloc(align(n,src.a));
  src.data.copy(b,0,0,src.kvEnd);
  b.writeBigUInt64LE(BigInt(rows.length),8);
  if(src.countPos!==undefined) b.writeUInt32LE(rows.length,src.countPos);
  let k=src.kvEnd, off=0;
  for(const t of rows) {
    k+=src.data.copy(b,k,t.start,t.end);
    b.writeBigUInt64LE(BigInt(off),k-8);
    off+=t.span;
  }
  return b;
}

export async function writeAll(handle, chunk, position=null) {
  for(let i=0;i<chunk.length;) {
    const {bytesWritten}=await handle.write(chunk,i,chunk.length-i,position===null?null:position+i);
    if(!bytesWritten) throw Error('Short partition write');
    i+=bytesWritten;
  }
}
export async function checkFile(file,bytes,sha256,buffer,signal) {
  signal?.throwIfAborted();
  const fd=await open(file,'r');
  try {
    if((await fd.stat()).size!==bytes) throw Error('Partition byte count mismatch: '+file);
    const h=sha();
    for(let i=0;i<bytes;) {
      signal?.throwIfAborted();
      const {bytesRead}=await fd.read(buffer,0,Math.min(buffer.length,bytes-i),i);
      if(!bytesRead) throw Error('Short partition read: '+file);
      h.update(buffer.subarray(0,bytesRead)); i+=bytesRead;
    }
    if(h.digest('hex')!==sha256) throw Error('Partition checksum mismatch: '+file);
  } finally {await fd.close();}
}
async function prior(dir) {
  const m=JSON.parse(await readFile(join(dir,'manifest.json'),'utf8'));
  if(m.segments) throw Error('Segment files cannot be reused as expert banks');
  if(!hashPattern.test(m.modelSha256)||!Array.isArray(m.banks)) throw Error('Invalid prior manifest');
  return m;
}

// Consecutive groups of routed blocks. Dense blocks between the endpoints
// are part of each worker's execution span, but never enter its expert list.
const segmentBlocks=i=>routed.slice(7*i,7*i+7);

// Compact layouts assign entire trunk spans, including dense, recurrent and
// attention tensors, without changing the model's global block numbering.
function compactOwner(name,groups,chain) {
  if(!name.startsWith('blk.')) return groups[0];
  const match=/^blk\.(0|[1-9]\d*)\..+$/.exec(name);
  if(!match || Number(match[1])>=40) throw Error('Invalid Nano block name: '+name);
  const layer=Number(match[1]);
  // In v4, segment 0 also consumes the dense gap before segment 1, so
  // activations can traverse all four workers without a return to the spine.
  if(chain && layer===11) return groups[1];
  return groups.find(g=>g.blocks && layer>=g.blocks[0] && layer<=g.blocks.at(-1))??groups[0];
}

export async function split(model, destDir, owners, {reuseDir,chain=false,compact=chain,segments=compact}={}) {
  const selected=new Map();
  if(!Array.isArray(owners)||!owners.length) throw Error('Missing owners');
  if(typeof chain!=='boolean' || (chain && !compact)) throw Error('Chain output requires compact segments');
  if(typeof compact!=='boolean' || (compact && !segments)) throw Error('Compact output requires segments');
  if(typeof segments!=='boolean') throw Error('Expected boolean segments option');
  if(segments && (reuseDir!==undefined || owners.length!==4 || routed.length!==28))
    throw Error('Segments require four workers, 28 routed blocks and no reuse');
  for(const [i,{blocks,device}] of owners.entries()) {
    if(!Array.isArray(blocks)||!blocks.length||! /^(CPU|Vulkan\d+)$/.test(device)) throw Error('Invalid owner');
    if(segments && (blocks.length!==7 || segmentBlocks(i).some((b,j)=>b!==blocks[j])))
      throw Error('Expected seven consecutive routed blocks per segment, in model order');
    for(const b of blocks) {
      if(!routed.includes(b)||selected.has(b)) throw Error('Unsupported or duplicate block '+b);
      selected.set(b,i+1);
    }
  }
  const reuse=reuseDir?await prior(reuseDir):null;
  const source=await open(model,'r');
  const opened=[];
  try {
    const modelBytes=(await source.stat()).size;
    const src=parseHeader(source.fd,modelBytes);
    const groups=[{file:'spine.gguf'},...owners.map(({blocks,device},i)=>({
      file:(segments?'segment-':'bank-')+i+'.gguf',blocks:[...blocks],device
    }))].map(g=>({...g,rows:[],hash:sha()}));
    for(const t of src.tensors) {
      // Preserve source order in every output while reading each input span
      // once. Only v2 replicates non-expert tensors across the segments.
      t.destinations=compact ? [compactOwner(t.name,groups,chain)] :
        segments && t.block===null ? groups : [groups[selected.get(t.block)??0]];
      for(const g of t.destinations) g.rows.push(t);
    }
    if(compact) {
      const rows=groups.flatMap(g=>g.rows);
      if(rows.length!==src.tensors.length || new Set(rows).size!==rows.length ||
          rows.reduce((n,t)=>n+t.span,src.base)!==modelBytes)
        throw Error('Compact segments must partition the source tensors exactly once');
    }
    if(!groups[0].rows.length) throw Error('Empty spine');
    for(const [b,index] of selected) {
      const rows=groups[index].rows.filter(t=>t.block===b);
      const up=rows.find(t=>t.name.endsWith('ffn_up_exps.weight'))?.dims;
      const down=rows.find(t=>t.name.endsWith('ffn_down_exps.weight'))?.dims;
      if(!up || !down || rows.length!==2 || up[0]!==down[1] || up[1]!==down[0] || up[2]!==down[2] ||
          up[0] !== (src.meta.get('nemochonk.moe_latent_size')??up[0]) ||
          up[2] !== (src.meta.get('nemochonk.expert_count')??up[2]))
        throw Error('Missing or incompatible expert pair at block '+b);
    }
    const license=await readFile(join(dirname(model),notice));
    if(!license.length) throw Error('Missing Mistral license text');
    await mkdir(destDir,{recursive:true});
    const existing=new Set((await readdir(destDir)).map(s=>s.toLowerCase()));
    for(const file of [notice,'manifest.json',...groups.map(g=>g.file)])
      if(existing.has(file.toLowerCase())) throw Error('Destination exists: '+file);
    let needed=license.length;
    for(const g of groups) {
      const infoBytes=src.kvEnd+g.rows.reduce((s,t)=>s+t.end-t.start,0);
      g.bytes=align(infoBytes,src.a)+g.rows.reduce((s,t)=>s+t.span,0);
      if(g.blocks && reuse) {
        const match=reuse.banks.find(b=>order(b.blocks)===order(g.blocks));
        if(!match || !/^bank-\d+\.gguf$/.test(match.file) || match.bytes!==g.bytes || !hashPattern.test(match.sha256))
          throw Error('No matching previous bank for '+g.file);
        g.link=match;
      } else needed+=g.bytes;
    }
    const fs=await statfs(destDir);
    if(fs.bsize*fs.bavail<needed) throw Error('Insufficient disk space for '+needed+' bytes');
    await writeFile(join(destDir,notice),license,{flag:'wx'});
    for(const g of groups) {
      const h=outputHeader(src,g.rows);
      g.hash.update(h);
      if(!g.link) {
        g.handle=await open(join(destDir,g.file),'wx');
        opened.push(g.handle);
        await writeAll(g.handle,h);
      }
    }
    const inputHash=sha().update(src.data.subarray(0,src.base));
    const buffer=Buffer.allocUnsafe(8*1024**2);
    for(const t of src.tensors) {
      for(let cursor=0;cursor<t.span;) {
        const {bytesRead}=await source.read(buffer,0,Math.min(buffer.length,t.span-cursor),src.base+t.offset+cursor);
        if(!bytesRead) throw Error('Truncated source: '+t.name);
        const chunk=buffer.subarray(0,bytesRead);
        inputHash.update(chunk);
        for(const g of t.destinations) {
          g.hash.update(chunk);
          if(g.handle) await writeAll(g.handle,chunk);
        }
        cursor+=bytesRead;
      }
    }
    const modelSha256=inputHash.digest('hex');
    const expected=gpuProfiles.map(gpuModel).find(m=>m.bytes===modelBytes);
    if((reuse && reuse.modelSha256!==modelSha256) || (expected && expected.sha256!==modelSha256))
      throw Error('Source GGUF checksum mismatch');
    for(const g of groups) {
      g.sha256=g.hash.digest('hex');
      if(g.link) {
        if(g.link.sha256!==g.sha256) throw Error('Original bank contents differ: '+g.file);
        await link(join(reuseDir,g.link.file),join(destDir,g.file));
      } else await g.handle.sync();
      await checkFile(join(destDir,g.file),g.bytes,g.sha256,buffer);
    }
    const [spine,...banks]=groups;
    const manifest={
      version:chain?4:compact?3:segments?2:1,
      ...(segments?{segments:true}:{}),...(compact?{compact:true}:{}),...(chain?{chain:true}:{}),
      modelBytes,modelSha256,alignment:src.a,license:notice,
      spine:spine.file,spineBytes:spine.bytes,spineSha256:spine.sha256,spineTensors:spine.rows.length,
      banks:banks.map(({file,blocks,device,bytes,sha256,rows,link})=>
        ({file,blocks,device,bytes,sha256,tensors:rows.length,reused:Boolean(link)}))
    };
    await writeFile(join(destDir,'manifest.json'),JSON.stringify(manifest,null,2)+'\n',{flag:'wx'});
    return manifest;
  } finally {
    await Promise.all([source,...opened].map(h=>h.close()));
  }
}

// Derive a standalone final-stage file without modifying any V4 shard.
// The caller verifies the pinned digest before publishing the private file.
export async function extractGpuTail(spine,handle) {
  const source=await open(spine,'r');
  try {
    const {size}=await source.stat();
    if(!gpuProfiles.some(id=>nativeExperts(id)&&gpuModel(id).files[0][0]===size)) throw Error('Expected an MXFP4 V4 spine');
    const src=parseHeader(source.fd,size);
    const rows=src.tensors.filter(t=>/^(?:blk\.(?:38|39)\.|(?:hc_head_read|output_norm)\.weight$)/.test(t.name));
    if(rows.length!==44) throw Error('Unexpected Nano output stage');
    await writeAll(handle,outputHeader(src,rows));
    const buffer=Buffer.allocUnsafe(4*1024**2);
    for(const row of rows) {
      for(let i=0;i<row.span;) {
        const {bytesRead}=await source.read(buffer,0,Math.min(row.span-i,buffer.length),src.base+row.offset+i);
        if(!bytesRead) throw Error('Short read while exporting '+row.name);
        await writeAll(handle,buffer.subarray(0,bytesRead));
        i+=bytesRead;
      }
    }
    await handle.sync();
  } finally {await source.close();}
}

async function cli() {
  const {values:v}=parseArgs({options:{
    model:{type:'string'},dir:{type:'string'},workers:{type:'string',default:'2'},
    count:{type:'string'},'reuse-dir':{type:'string'},segments:{type:'boolean',default:false},
    'compact-segments':{type:'boolean',default:false},chain:{type:'boolean',default:false}
  }});
  const n=Number(v.workers), count=Number(v.count??routed.length), reuseDir=v['reuse-dir'];
  const chain=v.chain,compact=chain||v['compact-segments'],segments=compact||v.segments;
  if(segments && (n!==4 || count!==28 || v.count===undefined || reuseDir!==undefined))
    throw Error((chain?'--chain':compact?'--compact-segments':'--segments')+' requires --workers 4 --count 28 and cannot use --reuse-dir');
  if(!v.model||!v.dir||!Number.isInteger(count)||count<1||count>routed.length||
      !Number.isInteger(n)||n<1||n>count)
    throw Error('Usage: node runtime/wan/split.mjs --model PATH --dir PATH --workers N --count N [--reuse-dir PATH | --segments | --compact-segments | --chain]');
  const owners=segments ? Array.from({length:4},(_,i)=>({device:'CPU',blocks:segmentBlocks(i)})) :
    reuseDir ? (await prior(reuseDir)).banks.slice(0,n) : assign(Array(n).fill('CPU'),routed.slice(0,count));
  if(owners.length!==n || owners.flatMap(o=>o.blocks).length!==count) throw Error('Requested count must match complete reused banks');
  console.log(JSON.stringify(await split(v.model,resolve(v.dir),owners,{reuseDir,segments,compact,chain}),null,2));
}
if(process.argv[1] && import.meta.url===pathToFileURL(process.argv[1]).href)
  cli().catch(e=>{console.error(e.message);process.exitCode=1;});
