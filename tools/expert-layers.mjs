#!/usr/bin/env node
// Per-layer expert files: split a checkpoint, verify, fetch a subset, and
// measure exact conversions. See docs/expert-layers.md.
import { createHash, randomUUID } from 'node:crypto';
import { link, mkdir, open, readFile, stat, statfs, unlink, writeFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { nano } from './nano.mjs';
import { checkedRange, decodeMXFP4, digest, expertSpec } from '../runtime/weights.mjs';
import { alignment, checkHeader, fileName, indexName, layers, licenseName, mxfp4, openExperts, parseSelection, publishSame, repacks } from '../runtime/expert-store.mjs';
import { InexactError, converters, decodeMatrix, groupFall, groupRise, nvfp4Plan, toInt8, toNVFP4 } from '../runtime/expert-convert.mjs';

// Formats that hold each matrix of an expert exactly, found by converting it.
export function exactFormats(expert) {
  const of=(m,rows)=>['mxfp4',...Object.entries(converters).filter(([,convert])=>{
    try {convert(m,rows);return true;}
    catch(e) {if(!(e instanceof InexactError)) throw e;return false;}
  }).map(([name])=>name)];
  return {w1:of(expert.w1,4096),w2:of(expert.w2,768)};
}

const sha=()=>createHash('sha256');
const shardName=/^consolidated-\d{5}-of-\d{5}\.safetensors$/;

async function pread(handle,n,at,buf=Buffer.allocUnsafe(n)) {
  for(let i=0;i<n;) {
    const {bytesRead}=await handle.read(buf,i,n-i,at+i);
    if(!bytesRead) throw Error('Truncated checkpoint');
    i+=bytesRead;
  }
  return buf;
}
async function writeAll(handle,data) {
  for(let i=0;i<data.length;) i+=(await handle.write(data,i,data.length-i)).bytesWritten;
}
async function hashFile(path) {
  const h=sha(),handle=await open(path,'r');
  try {
    const {size}=await handle.stat(),buf=Buffer.allocUnsafe(4*2**20);
    for(let at=0;at<size;at+=buf.length) h.update(await pread(handle,Math.min(buf.length,size-at),at,buf.subarray(0,Math.min(buf.length,size-at))));
    return h.digest('hex');
  } finally {await handle.close();}
}

// Reads every expert of one layer from the original checkpoint, in file order.
async function openLayer(model,layer) {
  const {weight_map}=JSON.parse(await readFile(join(model,'consolidated.safetensors.index.json'),'utf8'));
  const prefix=`layers.${layer}.experts.`,names=Object.keys(weight_map).filter(k=>k.startsWith(prefix));
  const wanted=new Map(Array.from({length:nano.experts},(_,id)=>Object.entries(expertSpec(id))).flat().map(([k,s])=>[`layers.${layer}.${k}`,s]));
  if(names.length!==wanted.size||!names.every(k=>wanted.has(k))) throw Error('Unexpected expert tensors in layer '+layer);
  const shards=new Map();
  for(const file of new Set(names.map(k=>weight_map[k]))) {
    if(!shardName.test(file)) throw Error('Unexpected shard name '+file);
    const handle=await open(join(model,file),'r');
    const n=Number((await pread(handle,8,0)).readBigUInt64LE());
    if(n<2||n>100000000) throw Error('Invalid safetensors header length');
    shards.set(file,{handle,base:8+n,tensors:JSON.parse(await pread(handle,n,8)),length:(await handle.stat()).size-8-n});
  }
  return {
    async expert(id,buf) {
      let at=0;
      for(const [k,spec] of Object.entries(expertSpec(id))) {
        const key=`layers.${layer}.${k}`,s=shards.get(weight_map[key]);
        const [lo,hi]=checkedRange(s.tensors[key],spec,s.length);
        await pread(s.handle,hi-lo,s.base+lo,buf.subarray(at,at+hi-lo));
        at+=hi-lo;
      }
      if(at!==mxfp4.expertBytes) throw Error('Unexpected expert size');
      return buf;
    },
    async close() {for(const s of shards.values()) await s.handle.close();}
  };
}

const matrices=buf=>{
  const part=name=>{const t=mxfp4.tensors.find(t=>t.name===name);return buf.subarray(t.offset,t.offset+t.length);};
  return Object.fromEntries(['w1','w2'].map(w=>[w,{weight:part(w+'.weight'),scale:part(w+'.weight_scale')}]));
};

export function layerHeader(layer,block,model,experts=nano.experts) {
  const header={__metadata__:{kind:'moenet-expert-layer',format:'mxfp4',layer:String(layer),block:String(block),
    checkpoint:model.checkpoint,revision:model.revision,license:licenseName}};
  for(let id=0;id<experts;id++) for(const t of mxfp4.tensors) {
    const at=id*mxfp4.expertBytes+t.offset;
    header[`layers.${layer}.experts.${id}.${t.name}`]={dtype:t.dtype,shape:t.shape,data_offsets:[at,at+t.length]};
  }
  const json=JSON.stringify(header),n=Math.ceil((8+Buffer.byteLength(json))/alignment)*alignment;
  const raw=Buffer.alloc(n,' ');      // safetensors allows trailing spaces
  raw.writeBigUInt64LE(BigInt(n-8));
  raw.write(json,8);
  return raw;
}

const jobs={
  hash:({path})=>hashFile(path),

  // Writes one layer file, or compares an existing one byte for byte.
  async split({model,out,identity,layer,block}) {
    const source=await openLayer(model,layer),file=fileName(layer,'mxfp4'),path=join(out,file),partial=path+'.'+randomUUID()+'.partial';
    const existing=await open(path,'r').catch(e=>{if(e.code!=='ENOENT') throw e;});
    const target=existing??await open(partial,'wx');
    try {
      const header=layerHeader(layer,block,identity),total=sha(),experts=[];
      let at=0;
      const emit=async data=>{
        total.update(data);
        if(!existing) await writeAll(target,data);
        else if(!(await pread(target,data.length,at)).equals(data)) throw Error('Existing file differs from the checkpoint: '+path);
        at+=data.length;
      };
      await emit(header);
      const buf=Buffer.allocUnsafe(mxfp4.expertBytes);
      for(let id=0;id<nano.experts;id++) {
        await source.expert(id,buf);
        experts.push({id,offset:at,length:buf.length,sha256:digest(buf),exact:exactFormats(matrices(buf))});
        await emit(buf);
      }
      if((await target.stat()).size!==at) throw Error('Wrong output length: '+path);
      if(!existing) {await target.sync();await link(partial,path);}
      return {layer,block,format:'mxfp4',file,bytes:at,sha256:total.digest('hex'),
        header:{bytes:header.length,sha256:digest(header)},experts};
    } finally {
      await target.close();
      if(!existing) await unlink(partial);
      await source.close();
    }
  },

  // Re-reads the published file. With a checkpoint, compares each tensor byte.
  async verify({dir,model,file}) {
    const handle=await open(join(dir,file.file),'r'),source=model&&await openLayer(model,file.layer);
    try {
      if((await handle.stat()).size!==file.bytes) throw Error('Wrong length: '+file.file);
      const total=sha(),header=await pread(handle,file.header.bytes,0);
      checkHeader(header,file);
      total.update(header);
      const buf=Buffer.allocUnsafe(mxfp4.expertBytes),original=Buffer.allocUnsafe(mxfp4.expertBytes);
      for(const e of file.experts) {
        await pread(handle,e.length,e.offset,buf);
        total.update(buf);
        if(digest(buf)!==e.sha256) throw Error(`Checksum mismatch: layer ${file.layer} expert ${e.id}`);
        if(source&&!(await source.expert(e.id,original)).equals(buf)) throw Error(`Source mismatch: layer ${file.layer} expert ${e.id}`);
      }
      if(total.digest('hex')!==file.sha256) throw Error('File checksum mismatch: '+file.file);
      return {layer:file.layer,experts:file.experts.length,comparedWithSource:Boolean(source)};
    } finally {await handle.close();await source?.close();}
  },

  async scan({dir,layer,ids,decode,pin}) {
    const store=await openExperts(dir,{pin}),rows=[];
    for(const id of ids) {
      const expert=await store.load(layer,id);
      for(const [name,n] of [['w1',4096],['w2',768]]) {
        const row=measure(expert[name],n,decode);
        for(const f of Object.keys(converters)) if(row[f].exact!==expert.exact[name].includes(f))
          throw Error(`Index is wrong about ${f} for layer ${layer} expert ${id} ${name}`);
        rows.push({layer,id,name,...row});
      }
    }
    return rows;
  }
};

// Exactness of both targets for one matrix. The error figures describe what a
// rounding converter WOULD do; nothing rounded is ever produced or stored.
const unit=[0,1,2,3,4,6,8,12];
function measure(m,rows,decode) {
  const reference=decode?decodeMXFP4(m.weight,m.scale):null,result={};
  let int8BadRows;
  const attempt=(name,f)=>{
    try {
      const c=f(m,rows);
      if(decode) {
        const values=decodeMatrix(c);
        for(let i=0;i<values.length;i++) if(values[i]!==reference[i]) throw Error('Converted value differs');
      }
      result[name]={exact:true,recoded:c.recoded};
    } catch(e) {
      if(!(e instanceof InexactError)) throw e;
      if(name==='int8') int8BadRows=e.badRowIds;
      result[name]={exact:false,badRows:e.badRows};
    }
  };
  attempt('int8',toInt8);attempt('nvfp4',toNVFP4);
  const plan=nvfp4Plan(m),perRow=plan.sets.length/rows;
  result.span=plan.span;result.need=plan.need;
  let zeros=0;
  for(let i=0;i<m.weight.length;i++) zeros+=((m.weight[i]&15)===8)+(m.weight[i]>>>4===8);
  result.negativeZeros=zeros;
  if(result.int8.exact&&result.nvfp4.exact) return result;
  const values=reference??decodeMXFP4(m.weight,m.scale);
  let power=0,peak=0;
  for(let i=0;i<values.length;i++) {const v=Math.abs(values[i]);power+=v*v;if(v>peak) peak=v;}
  const errors=round=>{
    let err=0,max=0,lost=0;
    round((v,q)=>{const d=Math.abs(v-q);err+=d*d;if(d>max) max=d;if(v&&!q) lost++;});
    return {relativeError:Math.sqrt(err/power),maxErrorOverPeak:max/peak,lostToZero:lost};
  };
  if(!result.int8.exact) {
    const n=values.length/rows;
    Object.assign(result.int8,errors(note=>{
      // A ratio of magnitudes <=127 does not guarantee a common int8 step.
      for(const r of int8BadRows) {
        let top=0;
        for(let i=r*n;i<r*n+n;i++) top=Math.max(top,Math.abs(values[i]));
        for(let i=r*n;i<r*n+n;i++) {const v=Math.abs(values[i]);note(v,Math.round(v/top*127)*top/127);}
      }
    }));
  }
  if(!result.nvfp4.exact) {
    let badRows=0,badGroups=0;
    const bottom=plan.t-9,half=2**(bottom-128);
    const damage=errors(note=>{
      for(let r=0;r<rows;r++) {
        let lo=Infinity,hi=-Infinity;
        for(let g=r*perRow;g<(r+1)*perRow;g++) {
          const s=plan.sets[g],e=m.scale[g>>>1];
          if(!s) continue;
          lo=Math.min(lo,e+groupRise[s]);hi=Math.max(hi,e-groupFall[s]);
          if(e+groupRise[s]>=bottom) continue;
          badGroups++;
          for(let i=g*16;i<g*16+16;i++) {
            const v=Math.abs(values[i])/half;
            let q=0;
            for(const u of unit) if(Math.abs(u-v)<Math.abs(q-v)) q=u;
            note(v*half,q*half);
          }
        }
        if(hi-lo>17) badRows++;
      }
    });
    Object.assign(result.nvfp4,{badGroups,rowsNotExactAlone:badRows},damage);
  }
  return result;
}

async function pool(list,size,onDone) {
  const out=Array(list.length);
  let next=0;
  await Promise.all(Array.from({length:Math.min(size,list.length)},()=>new Promise((done,fail)=>{
    const worker=new Worker(fileURLToPath(import.meta.url),{workerData:'expert-layers'});
    let at;
    const step=()=>{if(next<list.length) worker.postMessage(list[at=next++]);else worker.terminate().then(()=>done());};
    worker.on('message',({value,error})=>{
      if(error) {next=list.length;worker.terminate();fail(Error(error));return;}
      out[at]=value;onDone?.(value,list[at]);step();
    });
    worker.on('error',e=>{next=list.length;fail(e);});
    step();
  })));
  return out;
}

async function split(o) {
  const model=resolve(o.model),out=resolve(o.out);
  const sums=new Map((await readFile(o.sums??join(model,'SHA256SUMS.txt'),'utf8')).trim().split('\n').map(l=>l.trim().split(/\s+/).reverse()));
  const {weight_map}=JSON.parse(await readFile(join(model,'consolidated.safetensors.index.json'),'utf8'));
  const chosen=layers.filter(l=>!o.layers||o.layers.split(',').map(Number).includes(l.layer));
  if(!chosen.length||(o.layers&&chosen.length!==o.layers.split(',').length)) throw Error('Not a routed layer in '+o.layers);
  const files=[...new Set(Object.values(weight_map))].sort();
  if(files.some(f=>!shardName.test(f))) throw Error('Unexpected checkpoint shard name');
  const license=await readFile(o.license);
  if(!license.length||license.length>2**20) throw Error('Invalid license size');
  console.error('Checking checkpoint shards');
  const hashes=await pool(files.map(f=>({kind:'hash',path:join(model,f)})),o.workers);
  files.forEach((f,i)=>{if(sums.get(f)!==hashes[i]) throw Error('Checkpoint checksum mismatch: '+f);});
  const identity={checkpoint:o.checkpoint,revision:o.revision};
  await mkdir(out,{recursive:true});
  const {bsize,bavail}=await statfs(out);
  let missing=0;
  for(const {layer} of chosen) {
    try {await stat(join(out,fileName(layer,'mxfp4')));}
    catch(e) {if(e.code!=='ENOENT') throw e;missing++;}
  }
  if(bsize*bavail<missing*mxfp4.expertBytes*nano.experts*1.05) throw Error('Insufficient disk space');
  await publishSame(join(out,licenseName),license);
  const entries=await pool(chosen.map(l=>({kind:'split',model,out,identity,...l})),o.workers,r=>console.error('Wrote or matched',r.file));
  const index={kind:'moenet-expert-index',version:1,
    model:{...identity,experts:nano.experts,topK:nano.topK,shards:Object.fromEntries(files.map((f,i)=>[f,hashes[i]]))},
    license:licenseName,licenseSha256:digest(license),formats:{mxfp4},repacks,calibrations:{},files:entries};
  // One expert per line keeps the index readable and diffs small.
  const text=JSON.stringify(index).replaceAll('{"id":','\n{"id":').replaceAll('{"layer":','\n{"layer":')+'\n';
  await publishSame(join(out,indexName),Buffer.from(text));
  console.log(JSON.stringify({layers:entries.length,bytes:entries.reduce((n,e)=>n+e.bytes,0),indexSha256:digest(Buffer.from(text))}));
}

const usage=`Usage: expert-layers.mjs
  split  --model CKPT --out DIR --license FILE --checkpoint NAME --revision REV [--sums FILE] [--layers 5,7]
  verify --dir DIR [--pin SHA256] [--model CKPT]
  fetch  --from DIR|URL --dir DEST --select "5:0-99 7" | --select-file F.json [--pin SHA256] [--concurrency 4]
  scan   --dir DIR [--layers 5,7] [--decode] [--out FILE.json]
  All but fetch take --workers N (default 4).`;

async function main() {
  const text=['model','out','license','checkpoint','revision','sums','layers','dir','pin','from','select','select-file','concurrency','workers'];
  const {values:o,positionals:[command]}=parseArgs({allowPositionals:true,
    options:{decode:{type:'boolean'},...Object.fromEntries(text.map(k=>[k,{type:'string'}]))}});
  const need=(...keys)=>{for(const k of keys) if(!o[k]) throw Error(`Missing --${k}\n${usage}`);};
  o.workers=Number(o.workers??4);
  if(!Number.isInteger(o.workers)||o.workers<1||o.workers>64) throw Error('Invalid --workers');
  if(command==='split') {need('model','out','license','checkpoint','revision');return split(o);}
  if(command==='verify') {
    need('dir');
    const {index,sha256,readLicense}=await openExperts(o.dir,{pin:o.pin}),list=index.files.filter(f=>f.format==='mxfp4');
    await readLicense();
    const done=await pool(list.map(file=>({kind:'verify',dir:o.dir,model:o.model,file})),o.workers);
    console.log(JSON.stringify({layers:done.length,experts:done.reduce((n,d)=>n+d.experts,0),
      comparedWithSource:done.every(d=>d.comparedWithSource),indexSha256:sha256}));
    return;
  }
  if(command==='fetch') {
    need('from','dir');
    if(!o.select===!o['select-file']) throw Error('Give either --select or --select-file');
    const store=await openExperts(o.from,{pin:o.pin});
    if(!o.pin) console.error('Warning: index not pinned; got '+store.sha256);
    const selection=parseSelection(o.select??JSON.parse(await readFile(o['select-file'],'utf8')),store);
    let last=0;
    console.log(JSON.stringify(await store.fetch(selection,o.dir,{concurrency:Number(o.concurrency??4),onProgress:p=>{
      if(Date.now()-last>2000) {last=Date.now();console.error(`${p.transferred+p.reused} bytes`);}
    }})));
    return;
  }
  if(command==='scan') {
    need('dir');
    const store=await openExperts(o.dir,{pin:o.pin}),wanted=o.layers?.split(',').map(Number)??store.layers;
    if(new Set(wanted).size!==wanted.length||wanted.some(layer=>!store.layers.includes(layer)))
      throw Error('Unknown or repeated layer in '+o.layers);
    // Sixteen experts per job keeps all workers busy to the end.
    const list=wanted.flatMap(layer=>{const ids=store.ids(layer);return Array.from({length:Math.ceil(ids.length/16)},(_,i)=>
      ({kind:'scan',dir:o.dir,layer,ids:ids.slice(i*16,i*16+16),decode:o.decode,pin:store.sha256}));});
    const rows=(await pool(list,o.workers)).flat();
    if(o.out) await writeFile(o.out,JSON.stringify(rows).replaceAll('{"layer":','\n{"layer":'));
    console.log(JSON.stringify(summarize(rows,o.decode),null,2));
    return;
  }
  throw Error(usage);
}

export function summarize(rows,decode=false) {
  const of=(name,list)=>({matrices:list.length,int8Exact:list.filter(r=>r.int8.exact).length,
    nvfp4Exact:list.filter(r=>r.nvfp4.exact).length,nvfp4NeededRecoding:list.filter(r=>r.nvfp4.recoded).length});
  const bad=rows.filter(r=>!r.nvfp4.exact),badInt8=rows.filter(r=>!r.int8.exact);
  const both=new Map();
  for(const r of rows) {const k=r.layer+':'+r.id;both.set(k,(both.get(k)??true)&&r.nvfp4.exact);}
  const list=f=>bad.map(f).sort((a,b)=>a-b),at=(a,q)=>a[Math.min(a.length-1,Math.floor(a.length*q))]??null;
  const rel=list(r=>r.nvfp4.relativeError),peak=list(r=>r.nvfp4.maxErrorOverPeak),groups=list(r=>r.nvfp4.badGroups);
  return {decodedValuesCompared:Boolean(decode),all:of('all',rows),w1:of('w1',rows.filter(r=>r.name==='w1')),w2:of('w2',rows.filter(r=>r.name==='w2')),
    expertsWithBothMatricesNvfp4Exact:[...both.values()].filter(Boolean).length,experts:both.size,
    int8Inexact:{matrices:badInt8.length,rows:badInt8.reduce((n,r)=>n+r.int8.badRows,0),
      relativeErrorIfRoundedMax:Math.max(0,...badInt8.map(r=>r.int8.relativeError)),
      maxErrorOverPeakIfRounded:Math.max(0,...badInt8.map(r=>r.int8.maxErrorOverPeak)),
      valuesLostToZero:badInt8.reduce((n,r)=>n+r.int8.lostToZero,0)},
    matricesExactInNeither:rows.filter(r=>!r.int8.exact&&!r.nvfp4.exact).length,
    nvfp4Inexact:{matrices:bad.length,neededRange:{median:at(list(r=>r.need),.5),max:at(list(r=>r.need),1)},
      groupsBelowRange:{median:at(groups,.5),max:at(groups,1),ofPerMatrix:196608},
      relativeErrorIfRounded:{median:at(rel,.5),max:at(rel,1)},maxErrorOverPeakIfRounded:at(peak,1),
      valuesLostToZero:bad.reduce((n,r)=>n+r.nvfp4.lostToZero,0),
      matricesExactWithOneScalePerRow:bad.filter(r=>!r.nvfp4.rowsNotExactAlone).length},
    spanHistogram:Object.fromEntries(Object.entries(Object.groupBy(rows,r=>r.span)).map(([k,v])=>[k,v.length])),
    negativeZeroCodes:rows.reduce((n,r)=>n+r.negativeZeros,0)};
}

if(!isMainThread&&workerData==='expert-layers') {
  parentPort.on('message',async({kind,...job})=>{
    try {parentPort.postMessage({value:await jobs[kind](job)});}
    catch(e) {parentPort.postMessage({error:e.stack});}
  });
} else if(process.argv[1]&&import.meta.url===pathToFileURL(resolve(process.argv[1])).href) {
  main().catch(e=>{console.error(e.message);process.exitCode=1;});
}
