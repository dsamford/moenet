// Internal, public-fixture experiment. Never fetch routes for private inputs.
// Only range reads of exact tensor extents are allowed on the large shards.
import { mkdir, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { nano } from '../tools/nano.mjs';
import { defaultLayer as layer, fixtureDir, spine, expertSpec, checkedRange,
         loadSpine, routeNano, digest, verifyFixture } from './weights.mjs';

const root='https://huggingface.co/'+nano.checkpoint+'/resolve/'+nano.revision+'/';
const path=name=>join(fixtureDir,name);
async function download(file, start, n=8_000_000) {
  const partial=start!==undefined;
  const end=start+n-1;
  const response=await fetch(root+file,{
    headers:partial?{Range:`bytes=${start}-${end}`,'Accept-Encoding':'identity'}:{},
    signal:AbortSignal.timeout(90000)
  });
  const expected='bytes '+start+'-'+end+'/';
  const cr=response.headers.get('Content-Range')??'';
  if (response.status!==(partial?206:200) ||
      (partial && (!cr.startsWith(expected)||!(Number(cr.slice(expected.length))>end))) ||
      Number(response.headers.get('Content-Length'))>n) {
    await response.body?.cancel();
    throw Error(`Refused ${file} response: HTTP ${response.status}, Content-Range ${cr}`);
  }
  let count=0;
  const chunks=[];
  for await (const chunk of response.body) {
    count+=chunk.length;
    if(count>n) throw Error('Exceeded requested byte limit: '+file);
    chunks.push(chunk);
  }
  if(partial && count!==n) throw Error('Truncated byte range: '+file);
  return {data:Buffer.concat(chunks),length:Number(cr.slice(expected.length))};
}

const {weight_map}=JSON.parse((await download('consolidated.safetensors.index.json')).data);
const headers=new Map();
const sha256={};
const tensorsToWrite=new Map();
async function fetchTensors(specs) {
  const entries=[];
  for(const [name,spec] of Object.entries(specs)) {
    const key=`layers.${layer}.${name}`;
    const file=weight_map[key];
    if(!/^consolidated-0000[1-4]-of-00004\.safetensors$/.test(file)) throw Error('Missing '+key);
    if(!headers.has(file)) {
      const {data,length}=await download(file,0,8);
      const n=Number(data.readBigUInt64LE());
      if(n<2 || n>10000000) throw Error('Unexpected header length');
      const tensors=JSON.parse((await download(file,8,n)).data);
      headers.set(file,{tensors,base:n+8,length:length-n-8});
    }
    const {tensors,base,length}=headers.get(file);
    const [lo,hi]=checkedRange(tensors[key],spec,length);
    entries.push({file,name,lo:lo+base,hi:hi+base});
  }
  // Coalesce adjacent tensors only. No unselected expert data crosses the wire.
  const ranges=[];
  for (const e of entries.sort((a,b)=>a.file.localeCompare(b.file)||a.lo-b.lo)){
    const prev=ranges.at(-1);
    if(prev?.file===e.file && prev.hi===e.lo && e.hi-prev.lo<=32*1024*1024) {
      prev.hi=e.hi;
      prev.entries.push(e);
    } else ranges.push({...e,entries:[e]});
  }
  const tensors={};
  for (const r of ranges) {
    console.log('Fetching',r.name,r.hi-r.lo,'bytes');
    const {data}=await download(r.file,r.lo,r.hi-r.lo);
    for (const e of r.entries) {
      const buf=data.subarray(e.lo-r.lo,e.hi-r.lo);
      sha256[e.name]=digest(buf);
      tensors[e.name]=buf;
      tensorsToWrite.set(e.name,buf);
    }
  }
  return tensors;
}
await mkdir(fixtureDir,{recursive:true});
const license=(await download('LICENSE.md')).data;
if (digest(license)!=='6fe2ba6703c7530629e338d7e6cbb5e31a3bce8140872798fd75f21f2f70d38b')
  throw Error('Unexpected Nano license');
const raw=await fetchTensors(spine);
const {ids}=routeNano(await loadSpine(async name=>raw[name]));
console.log('Synthetic shortcut selected',ids);
await fetchTensors(Object.assign({},...ids.map(expertSpec)));
const manifest={checkpoint:nano.checkpoint,revision:nano.revision,layer,ids,sha256};
verifyFixture(manifest);
// Refuse incomplete or mismatched downloads before touching existing data.
await writeFile(path('LICENSE.md'),license);
for (const [name,buf] of tensorsToWrite) await writeFile(path(name+'.bin'),buf);
await writeFile(path('fixture.json'),JSON.stringify(manifest,null,2)+'\n');
console.log('Fixture saved to',fixtureDir);
