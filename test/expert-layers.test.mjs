import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { createServer } from 'node:http';
import { mkdir, mkdtemp, open, readFile, readdir, rm, truncate, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, before, test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { decodeMXFP4, digest } from '../runtime/weights.mjs';
import { alignment, fileName, layers, licenseName, mxfp4, openExperts, parseSelection } from '../runtime/expert-store.mjs';
import { InexactError, convertExpert, decodeE4M3, decodeMatrix, toInt8, toNVFP4 } from '../runtime/expert-convert.mjs';
import { exactFormats, layerHeader } from '../tools/expert-layers.mjs';

// Three deterministic experts of layer 5 in the real layout, no model needed.
const size=mxfp4.expertBytes,license=Buffer.from('license text');
let root,good,index,server,base,behave,requests;
const data=[0,1,2].map(id=>{
  const b=Buffer.alloc(size);
  let x=id+1;
  for(let i=0;i<size;i+=4) {x=Math.imul(x,1664525)+1013904223|0;b.writeInt32LE(x,i);}
  for(const t of mxfp4.tensors) if(t.name.endsWith('_scale'))
    for(let i=t.offset;i<t.offset+t.length;i++) b[i]=118+(b[i]&3);
  return b;
});
async function save(dir,change=()=>{}) {
  const value=structuredClone(index);
  change(value.files[0],value);
  await mkdir(dir,{recursive:true});
  await writeFile(join(dir,licenseName),license);
  await writeFile(join(dir,'index.json'),JSON.stringify(value));
  return dir;
}
const scratch=async()=>mkdtemp(join(root,'t-'));
const blob=id=>join('experts',digest(data[id])+'.mxfp4');
const fast={attempts:3,backoffMs:1,idleMs:500};

before(async()=>{
  root=await mkdtemp(join(tmpdir(),'moenet-experts-'));
  good=join(root,'good');
  const header=layerHeader(5,3,{checkpoint:'test',revision:'r'},3),file=Buffer.concat([header,...data]);
  index={kind:'moenet-expert-index',version:1,model:{checkpoint:'test',experts:512},
    license:licenseName,licenseSha256:digest(license),formats:{mxfp4},
    files:[{layer:5,block:3,format:'mxfp4',file:fileName(5,'mxfp4'),bytes:file.length,sha256:digest(file),
      header:{bytes:header.length,sha256:digest(header)},
      experts:data.map((d,id)=>({id,offset:header.length+id*size,length:size,sha256:digest(d),
        exact:{w1:['mxfp4','int8','nvfp4'],w2:['mxfp4','int8','nvfp4']}}))}]};
  await save(good);
  await writeFile(join(good,index.files[0].file),file);
  server=createServer(async(q,r)=>{
    const body=await readFile(join(good,q.url.slice(1))).catch(()=>null);
    if(!body) {r.writeHead(404).end();return;}
    const m=/^bytes=(\d+)-(\d+)$/.exec(q.headers.range??'');
    requests.push(q.headers.range??q.url);
    if(!m) {r.writeHead(200,{'Content-Length':body.length}).end(body);return;}
    const [lo,hi]=[Number(m[1]),Number(m[2])],part=Buffer.from(body.subarray(lo,hi+1));
    if(behave?.(r,part,lo,hi,body)) return;
    r.writeHead(206,{'Content-Range':`bytes ${lo}-${hi}/${body.length}`,'Content-Length':part.length}).end(part);
  });
  await new Promise(done=>server.listen(0,'127.0.0.1',done));
  base=`http://127.0.0.1:${server.address().port}`;
});
after(async()=>{server.close();server.closeAllConnections();await rm(root,{recursive:true});});
function serve(f) {behave=f;requests=[];}

test('layer numbers pair with moenet blocks, and experts are whole aligned pages',()=>{
  assert.equal(layers.length,28);
  assert.deepEqual(layers.slice(0,4),[{layer:5,block:3},{layer:7,block:4},{layer:9,block:5},{layer:12,block:7}]);
  assert.deepEqual(layers.at(-1),{layer:66,block:37});
  assert.equal(size%alignment,0);
  assert.ok(mxfp4.tensors.every(t=>t.offset%alignment===0));
  assert.equal(layerHeader(5,3,{checkpoint:'c',revision:'r'}).length%alignment,0);
});

test('one expert over HTTP is one range request besides index and header',async()=>{
  serve();
  const store=await openExperts(base),e=await store.load(5,1);
  assert.ok(Buffer.concat([e.w1.weight,e.w1.scale,e.w2.weight,e.w2.scale]).equals(data[1]));
  const at=index.files[0].experts[1].offset;
  assert.deepEqual(requests,['/index.json',`bytes=0-${index.files[0].header.bytes-1}`,`bytes=${at}-${at+size-1}`]);
  await assert.rejects(store.load(5,3),/not in this index/);
  await assert.rejects(store.load(7,0),/not in this index/);
});

test('a fetched subset is itself a source, and a second fetch transfers nothing',async()=>{
  serve();
  const dir=await scratch(),store=await openExperts(base+'/');
  const selection=parseSelection('5:0,2',store);
  assert.deepEqual(await store.fetch(selection,dir),{experts:2,reused:0,transferred:2*size});
  assert.deepEqual((await readdir(join(dir,'experts'))).sort(),[0,2].map(i=>digest(data[i])+'.mxfp4').sort());
  serve();
  assert.deepEqual(await store.fetch(selection,dir),{experts:2,reused:2*size,transferred:0});
  assert.deepEqual(requests,['/'+licenseName]);
  const local=await openExperts(dir);
  assert.ok((await local.readExpert(5,2)).equals(data[2]));
  await assert.rejects(local.readExpert(5,1),/ENOENT/);
  const next=await scratch();
  assert.deepEqual(await local.fetch(parseSelection('5:2',local),next),{experts:1,reused:0,transferred:size});
  assert.ok((await (await openExperts(next)).readExpert(5,2)).equals(data[2]));
  await writeFile(join(dir,blob(0)),data[1]);
  await assert.rejects(local.fetch(selection,next),/Checksum mismatch/);
  await assert.rejects(readFile(join(next,blob(0))),/ENOENT/);
});

test('CLI verifies the license and measures the actual rows that fail int8',async()=>{
  const cli=fileURLToPath(new URL('../tools/expert-layers.mjs',import.meta.url));
  const run=(...args)=>promisify(execFile)(process.execPath,[cli,...args]);
  // This row has a 64:1.5 ratio, but its largest common step of 0.5
  // still requires a code of 128. It must contribute to the error estimate.
  const expert=Buffer.alloc(size),scales=mxfp4.tensors[1].offset;
  expert.fill(0x33,0,16);expert.fill(0x22,16,32);
  expert[scales]=127;expert[scales+1]=133;
  const header=layerHeader(5,3,{checkpoint:'test',revision:'r'},1),file=Buffer.concat([header,expert]);
  const dir=await save(await scratch(),f=>{
    f.header={bytes:header.length,sha256:digest(header)};
    f.bytes=file.length;f.sha256=digest(file);
    const [e]=f.experts;
    e.offset=header.length;e.sha256=digest(expert);e.exact.w1=['mxfp4','nvfp4'];
    f.experts=[e];
  });
  await writeFile(join(dir,index.files[0].file),file);
  const pin=digest(await readFile(join(dir,'index.json')));
  assert.equal(JSON.parse((await run('verify','--dir',dir,'--pin',pin)).stdout).experts,1);
  const scan=JSON.parse((await run('scan','--dir',dir,'--pin',pin,'--decode')).stdout);
  assert.equal(scan.int8Inexact.rows,1);
  assert.ok(scan.int8Inexact.relativeErrorIfRoundedMax>0);
  await assert.rejects(run('scan','--dir',dir,'--layers','5,7'),/Unknown or repeated layer/);
  await writeFile(join(dir,licenseName),'changed');
  await assert.rejects(run('verify','--dir',dir),/Unexpected license text/);
});

test('an interrupted fetch resumes from the bytes already on disk',async()=>{
  const dir=await scratch();
  serve((r,part,lo,hi,body)=>{   // every expert response dies after 1 MiB
    if(!lo) return false;
    r.writeHead(206,{'Content-Range':`bytes ${lo}-${hi}/${body.length}`,'Content-Length':part.length});
    r.write(part.subarray(0,2**20),()=>setTimeout(()=>r.destroy(),20));
    return true;
  });
  const store=await openExperts(base,{...fast,attempts:1}),selection=parseSelection('5:1',store);
  await assert.rejects(store.fetch(selection,dir),/connection lost|Truncated/);
  const kept=(await readFile(join(dir,blob(1)+'.partial'))).length;
  assert.ok(kept>0&&kept<size);
  serve();
  const again=await openExperts(base);
  assert.deepEqual(await again.fetch(selection,dir),{experts:1,reused:kept,transferred:size-kept});
  const at=index.files[0].experts[1].offset;
  assert.equal(requests.at(-1),`bytes=${at+kept}-${at+size-1}`);
  assert.ok((await readFile(join(dir,blob(1)))).equals(data[1]));
});

test('dropped connections are retried within one run; damaged leftovers are replaced',async()=>{
  const dir=await scratch();
  let failures=2;
  serve((r,part,lo,hi,body)=>{
    if(!lo||!failures) return false;
    failures--;
    r.writeHead(206,{'Content-Range':`bytes ${lo}-${hi}/${body.length}`,'Content-Length':part.length});
    r.write(part.subarray(0,100000),()=>setTimeout(()=>r.destroy(),20));
    return true;
  });
  const store=await openExperts(base,fast);
  assert.equal((await store.fetch(parseSelection('5:0',store),dir)).transferred,size);
  await writeFile(join(dir,blob(2)+'.partial'),Buffer.alloc(5000,7));
  assert.deepEqual(await store.fetch(parseSelection('5:2',store),dir),{experts:1,reused:0,transferred:2*size-5000});
  assert.ok((await readFile(join(dir,blob(2)))).equals(data[2]));
});

test('bad servers are refused: no range support, wrong range, corrupt or short data',async()=>{
  const attempt=async f=>{
    serve(f);
    const dir=await scratch(),store=await openExperts(base,fast);
    return store.fetch(parseSelection('5:0',store),dir);
  };
  await assert.rejects(attempt((r,p,lo,hi,body)=>{r.writeHead(200).end(body);return true;}),/HTTP 200/);
  await assert.rejects(attempt((r,p,lo,hi,body)=>{r.writeHead(206,{'Content-Range':`bytes ${lo+1}-${hi+1}/${body.length}`}).end(p);return true;}),/Refused/);
  await assert.rejects(attempt((r,p,lo,hi,body)=>{r.writeHead(206,{'Content-Range':`bytes ${lo}-${hi}/${body.length+1}`}).end(p);return true;}),/Refused/);
  await assert.rejects(attempt((r,p,lo)=>{if(lo) p[1000]^=1;}),/Checksum mismatch/);
  await assert.rejects(attempt((r,p,lo)=>{if(!lo) p[1000]^=1;}),/header mismatch/);
  await assert.rejects(attempt((r,p,lo,hi,body)=>{r.writeHead(206,{'Content-Range':`bytes ${lo}-${hi}/${body.length}`}).end(p.subarray(0,-1));return true;}),/Truncated/);
  await assert.rejects(attempt(r=>{r.writeHead(503).end();return true;}),/HTTP 503/);
  await assert.rejects(attempt(()=>true),/abort|connection/i);   // silent server hits the idle limit
});

test('corrupted and truncated local files are refused',async()=>{
  const dir=await save(join(root,'damaged')),file=join(dir,index.files[0].file),bytes=await readFile(join(good,index.files[0].file));
  bytes[index.files[0].experts[1].offset+5]^=16;
  await writeFile(file,bytes);
  const store=await openExperts(dir);
  assert.ok((await store.readExpert(5,0)).equals(data[0]));
  await assert.rejects(store.readExpert(5,1),/Checksum mismatch/);
  await truncate(file,bytes.length-1);
  await assert.rejects(store.readExpert(5,0),/Wrong length/);
  const cache=await scratch();
  await (await openExperts(good)).fetch([{layer:5,ids:[0]}],cache);
  const h=await open(join(cache,blob(0)),'r+');await h.write(Buffer.from([1,2,3,4]),0,4,9);await h.close();
  await assert.rejects((await openExperts(cache)).readExpert(5,0),/Checksum mismatch/);
});

test('wrong indexes are refused, including a self-consistent swap of two experts',async()=>{
  let n=0;
  const attempt=async change=>openExperts(await save(join(root,'index'+n++),change));
  await assert.rejects(openExperts(good,{pin:'0'.repeat(64)}),/pinned/);
  assert.ok(await openExperts(good,{pin:digest(await readFile(join(good,'index.json')))}));
  for(const change of [(f,i)=>{i.version=2;},(f,i)=>{i.kind='x';},(f,i)=>{i.formats.mxfp4.expertBytes--;},
      f=>{f.layer=6;},f=>{f.block=4;},f=>{f.file='../'+f.file;},f=>{f.experts[1].offset+=1;},
      f=>{f.experts[1].offset=f.experts[0].offset;},f=>{f.experts[2].length*=2;},f=>{f.experts[2].id=1;},
      f=>{f.experts[2].id=512;},f=>{f.bytes-=alignment;},f=>{f.experts[0].sha256='';},(f,i)=>{i.files.push(f);}])
    await assert.rejects(attempt(change),/Expert index/,change.toString());

  // Right data and right checksum, but filed under the other expert's number.
  const dir=await save(join(root,'swap'),({experts:e})=>{e[0].id=1;e[1].id=2;e[2].id=3;});
  await writeFile(join(dir,index.files[0].file),await readFile(join(good,index.files[0].file)));
  await assert.rejects((await openExperts(dir)).readExpert(5,1),/does not hold expert/);
});

test('readers ignore formats and fields they do not know',async()=>{
  const dir=await save(join(root,'future'),(f,i)=>{
    i.formats.nvfp4={container:'new'};i.note='x';f.experts[0].extra=1;
    i.files.push({layer:5,block:3,format:'nvfp4',file:'whatever',experts:[]});
  });
  await writeFile(join(dir,index.files[0].file),await readFile(join(good,index.files[0].file)));
  assert.ok((await (await openExperts(dir)).readExpert(5,2)).equals(data[2]));
});

test('a stored matrix that is neither exact nor calibrated is refused, in any format',async()=>{
  let n=0;
  const attempt=async change=>openExperts(await save(join(root,'provenance'+n++),change));
  const calibration={method:'solver',data:'calibration set',dataSha256:'a'.repeat(64),sourceIndexSha256:'b'.repeat(64)};
  const changed=(f,i,use,record=calibration)=>{
    f.experts[1].exact.w2=[];f.experts[1].calibration=use;i.calibrations={run:record};
  };
  for(const change of [f=>{delete f.experts[0].exact;},f=>{f.experts[1].exact.w2=['int8'];},
      (f,i)=>changed(f,i,{w1:'run'}),(f,i)=>changed(f,i,{w2:'other'}),(f,i)=>changed(f,i,{w2:'constructor'}),
      ...Object.keys(calibration).map(k=>(f,i)=>changed(f,i,{w2:'run'},{...calibration,[k]:''})),
      (f,i)=>{i.files.push({layer:5,block:3,format:'nvfp4',file:'x',experts:[{id:0,exact:{w1:['nvfp4'],w2:[]}}]});}])
    await assert.rejects(attempt(change),/neither an exact repack nor calibrated|no exactness record/,change.toString());

  const dir=await save(join(root,'calibrated'),(f,i)=>changed(f,i,{w2:'run'}));
  await writeFile(join(dir,index.files[0].file),await readFile(join(good,index.files[0].file)));
  const e=await (await openExperts(dir)).load(5,1);
  assert.deepEqual(e.w2.calibration,calibration);
  assert.equal(e.w1.calibration,undefined);
  assert.deepEqual(convertExpert(e,'int8').w2.calibration,calibration);
});

test('selections accept ranges, lists and JSON, and refuse anything absent',async()=>{
  const store=await openExperts(good);
  assert.deepEqual(parseSelection('5',store),[{layer:5,ids:[0,1,2]}]);
  assert.deepEqual(parseSelection('5:0-1,1',store),[{layer:5,ids:[0,1]}]);
  assert.deepEqual(parseSelection({5:'all'},store),[{layer:5,ids:[0,1,2]}]);
  assert.deepEqual(parseSelection({5:[2]},store),[{layer:5,ids:[2]}]);
  for(const bad of ['7','5:3','5:2-1','x']) assert.throws(()=>parseSelection(bad,store));
});

// Small matrices from explicit codes, 32 per scale byte.
const pack=(codes,...scale)=>({weight:Uint8Array.from({length:codes.length/2},(_,i)=>codes[2*i]|codes[2*i+1]<<4),scale:Uint8Array.from(scale)});
const fill=(...codes)=>Array.from({length:32},(_,i)=>codes[i%codes.length]);
const every=fill(...Array(16).keys());

test('both conversions reproduce every decoded value of ordinary experts',async()=>{
  const e=await (await openExperts(good)).load(5,0);
  for(const target of ['int8','nvfp4','mxfp4']) {
    const c=convertExpert(e,target);
    for(const w of ['w1','w2']) {
      assert.equal(c[w].format,target);
      assert.deepEqual(decodeMatrix(c[w]).map(v=>v+0),decodeMXFP4(e[w].weight,e[w].scale).map(v=>v+0));
    }
  }
});

test('int8 is exact when the largest code fits in 127 steps',()=>{
  // 6*2^3 over .5 = 96 steps fits; 6*2^4 = 192 steps does not; coarser codes regain room.
  const exact=m=>{const c=toInt8(m,1);assert.deepEqual([...decodeMatrix(c)].map(v=>v+0),[...decodeMXFP4(m.weight,m.scale)].map(v=>v+0));return c;};
  assert.equal(exact(pack([...every,...every],120,123)).scale[0],2**-8);
  assert.throws(()=>toInt8(pack([...every,...every],120,124),1),InexactError);
  exact(pack([...fill(7,2,10),...fill(7,15)],120,124));
  assert.deepEqual([...exact(pack(fill(0,8),0)).scale],[1]);
  assert.throws(()=>toInt8(pack(every,255),1),/E8M0/);
  assert.throws(()=>toInt8(pack(every,120),3),/Bad MXFP4/);
});

test('conversions preserve tiny values and reject MXFP4 values outside float32',()=>{
  for(const convert of [toInt8,toNVFP4]) {
    for(const m of [pack(every,0),pack(fill(1,2,3),254)]) {
      const converted=convert(m,1);
      assert.deepEqual(decodeMatrix(converted).map(v=>v+0),decodeMXFP4(m.weight,m.scale).map(v=>v+0));
    }
    for(const m of [pack(fill(4),254),pack(fill(6),253)])
      assert.throws(()=>convert(m,1),/Nonfinite MXFP4/);
  }
  const m=pack(every,127);
  m.weight=Buffer.from(m.weight);
  const first=m.weight[0];
  toNVFP4(m,1).weight[0]^=1;
  assert.equal(m.weight[0],first);
});

test('NVFP4 is exact over 18 powers of two, more by moving codes, never by rounding',()=>{
  const exact=m=>{const c=toNVFP4(m,1);assert.deepEqual([...decodeMatrix(c)].map(v=>v+0),[...decodeMXFP4(m.weight,m.scale)].map(v=>v+0));return c;};
  const same=exact(pack([...every,...every],100,117));
  assert.deepEqual([...same.weight],[...pack([...every,...every],0,0).weight]);
  assert.throws(()=>toNVFP4(pack([...every,...every],100,118),1),InexactError);
  assert.ok(exact(pack([...fill(6,7),...fill(1,9)],100,121)).recoded>0);
  assert.throws(()=>toNVFP4(pack([...fill(6,7),...fill(1,9)],100,124),1),InexactError);
  exact(pack([...every,...fill(0,8)],100,250));     // a zero group constrains nothing
  assert.equal(decodeE4M3(0x01),2**-9);assert.equal(decodeE4M3(0x78),2**8);
});

test('an inexact matrix throws, or stays MXFP4 and says so',()=>{
  const e={layer:5,id:0,w1:{weight:new Uint8Array(1572864),scale:new Uint8Array(98304).fill(120)},
    w2:{weight:new Uint8Array(1572864).fill(0x71),scale:new Uint8Array(98304).fill(120)}};
  e.w2.scale[0]=140;
  assert.throws(()=>convertExpert(e,'nvfp4'),InexactError);
  const c=convertExpert(e,'nvfp4',{fallback:'mxfp4'});
  assert.equal(c.w1.format,'nvfp4');
  assert.equal(c.w2.format,'mxfp4');assert.match(c.w2.reason,/2\^17/);
  assert.equal(c.w2.weight,e.w2.weight);
  assert.throws(()=>convertExpert(e,'fp8'),/Unknown target/);
  for(const fallback of ['nvfp4','round','int8']) assert.throws(()=>convertExpert(e,'nvfp4',{fallback}),/only exact fallback/);
  assert.deepEqual(exactFormats(e),{w1:['mxfp4','int8','nvfp4'],w2:['mxfp4']});
});

test('one tiny value beside normal ones is refused, never flushed to zero',()=>{
  const m={weight:new Uint8Array(1572864).fill(0x22),scale:new Uint8Array(98304).fill(120)};
  m.weight.fill(0,0,16);m.weight[0]=1;m.scale[0]=70;      // a single 2^-58 in a matrix of 2^-7
  const before=[digest(m.weight),digest(m.scale)];
  for(const [convert,rows] of [[toInt8,768],[toNVFP4,768]]) assert.throws(()=>convert(m,rows),InexactError);
  const kept=convertExpert({layer:5,id:0,w1:m,w2:m},'nvfp4',{fallback:'mxfp4'}).w2;
  assert.equal(kept.format,'mxfp4');
  assert.equal(decodeMatrix(kept)[0],2**-58);
  assert.deepEqual([digest(m.weight),digest(m.scale)],before);
});
