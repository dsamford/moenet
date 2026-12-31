import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdtemp,readFile,readdir,writeFile,mkdir,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {flashFiles,flashId,flashRepo,flashRevision} from '../runtime/wan/flash-model.mjs';
import {flashLayerSources} from '../runtime/wan/flash-split.mjs';
import {ensureFlashLayers,flashFetchBudget,flashFetchLayoutSha256} from '../runtime/wan/flash-fetch.mjs';
import {flashFetchMetadata} from '../runtime/wan/flash-fetch-pins.mjs';
import {fetchFlashRange,flashRangeBytes} from '../runtime/wan/flash-fetch-http.mjs';
import {populateFlashCache} from '../runtime/wan/flash-fetch-cache.mjs';

const sha=b=>createHash('sha256').update(b).digest('hex');
const session={manifestSha256:flashFetchLayoutSha256,model:flashId,revision:flashRevision,
  sites:[{cards:[{first:1,last:1}]},{cards:[{first:2,last:2}]},{cards:[{first:3,last:36}]}]};
const src=flashFiles[0],url='https://huggingface.co/'+flashRepo+'/resolve/'+flashRevision+'/'+src.file;

async function temp(t) {
  const dir=await mkdtemp(join(tmpdir(),'moenet-flash-fetch-'));
  t.after(()=>rm(dir,{recursive:true,force:true,maxRetries:3}));
  return dir;
}

test('a single-device cache advertises file capacity and reuse without exposing paths or disk size',async t=>{
  const dir=await temp(t),{manifest}=flashFetchMetadata();
  const space=async()=>({bavail:7*1024**2,bsize:1024});
  assert.deepEqual(await flashFetchBudget(dir,{space}),{groups:1,cached:[]});
  const full=async()=>({bavail:0,bsize:4096});
  await assert.rejects(flashFetchBudget(dir,{space:full}),/Insufficient space/);
  const inspect=async file=>({size:manifest.layers[2].bytes,isFile:()=>file.endsWith(manifest.layers[2].file)});
  assert.deepEqual(await flashFetchBudget(dir,{space:full,inspect}),{groups:0,cached:[3]});
});

test('selective fetch reproduces the approved layout and license without weight data',()=>{
  const {layout,text,manifest}=flashFetchMetadata();
  assert.equal(sha(layout),'77f18527a223e373a93b3a8cf8c90fe5cc2a625545c573fa041f38d14537924a');
  assert.equal(sha(text),'6fe2ba6703c7530629e338d7e6cbb5e31a3bce8140872798fd75f21f2f70d38b');
  assert.deepEqual(JSON.parse(layout),manifest);
  assert.equal(manifest.layers[1].sha256,'94ac6542d0bdeea4d25dfed6b587dfb3cac14ccebeee816bc68114351098f389');
  assert.throws(()=>flashLayerSources([Buffer.alloc(0),Buffer.alloc(0),Buffer.alloc(0)]),/GGUF header/);
});

test('no cache or network access on changed pins, endpoint roles, invalid assignments or cancellation',async t=>{
  const root=await temp(t),dir=join(root,'new');
  const mock=t.mock.method(globalThis,'fetch',()=>new Response(''));
  const stage=(index,patch={},signal)=>ensureFlashLayers({dir,index,session:{...session,...patch},signal});
  for(const index of [-1,0,2,3,1.5]) await assert.rejects(stage(index),/intermediate/);
  for(const key of ['manifestSha256','model','revision'])
    await assert.rejects(stage(1,{[key]:'untrusted'}),/pinned/);
  for(const cards of [[],[{first:1,last:2}],[{first:2,last:3}],[{first:2,last:1}],
    [{first:2,last:36}],[{first:2,last:2},{first:4,last:4}]])
    await assert.rejects(stage(1,{sites:[session.sites[0],{cards},session.sites[2]]}),/Flash layer/);
  await assert.rejects(stage(1,{},AbortSignal.abort()),{name:'AbortError'});
  assert.equal(mock.mock.callCount(),0);
  assert.deepEqual(await readdir(root),[]);
});

test('cache integrity checks precede any provisioning and never replace existing entries',async t=>{
  const root=await temp(t);
  const mock=t.mock.method(globalThis,'fetch',()=>new Response(''));
  const {layout,text,manifest:m}=flashFetchMetadata();
  for(const [file,b] of [['flash-layout.json',layout],[m.license.file,text],[m.layers[1].file,Buffer.alloc(5)]]) {
    const dir=join(root,file),bad=Buffer.from(b);
    bad[0]^=1;
    await mkdir(dir);
    await writeFile(join(dir,file),bad);
    await assert.rejects(ensureFlashLayers({dir,session,index:1}),/mismatch/);
    assert.deepEqual(await readFile(join(dir,file)),bad);
    assert.deepEqual(await readdir(dir),[file]);
  }
  const folder=join(root,'directory');
  await mkdir(join(folder,m.layers[1].file),{recursive:true});
  await assert.rejects(ensureFlashLayers({dir:folder,session,index:1}),/regular cache file/);
  // The first machine of a border layer also needs that layer's file. The second one doesn't, and nobody
  // does without a border: then the damaged file isn't even looked at.
  const next=join(root,'next'),file=m.layers[2].file,sites=[...session.sites.slice(0,2),{cards:[{first:3,last:3}]},{cards:[{first:4,last:36}]}];
  await mkdir(next);
  await writeFile(join(next,file),'damaged');
  const stage=borders=>ensureFlashLayers({dir:next,index:1,session:{...session,sites,borders}});
  await assert.rejects(stage([{first:1,second:2,layer:3}]),e=>/mismatch/.test(e.message)&&e.message.includes(file));
  assert.equal(mock.mock.callCount(),0);
  for(const borders of [undefined,[{first:0,second:1,layer:2}]])
    await assert.rejects(stage(borders),e=>!e.message.includes(file));
});

test('retry incomplete provisioning, preserve verified layers and never overwrite a racing writer',async t=>{
  const dir=await temp(t);
  const pins=['flash-layer-01.gguf','flash-layer-02.gguf'].map(file=>({file,
    bytes:file.length,sha256:sha(file)}));
  const [first,second]=pins;
  const write=(p,emit)=>emit(Buffer.from(p.file));
  await assert.rejects(populateFlashCache(dir,pins,async (pin,emit)=>{
    if(pin===first) return write(pin,emit);
    await emit(Buffer.from('abc'));
    throw Error('interrupted');
  }),/interrupted/);
  assert.deepEqual(await readdir(dir),[first.file]);
  await assert.rejects(populateFlashCache(dir,pins,(pin,emit)=>emit(Buffer.alloc(pin.bytes))),/checksum/);
  assert.deepEqual(await readdir(dir),[first.file]);
  const produced=[];
  await populateFlashCache(dir,pins,(pin,emit)=>{
    produced.push(pin);
    return write(pin,emit);
  });
  assert.deepEqual(produced,[second]);
  assert.deepEqual(await populateFlashCache(dir,pins,()=>assert.fail('fetch on hit')),[]);
  const other=join(dir,'race');
  await assert.rejects(populateFlashCache(other,[first],async (pin,emit)=>{
    await writeFile(join(other,pin.file),'keep');
    await write(pin,emit);
  }),/mismatch/);
  assert.equal(await readFile(join(other,first.file),'utf8'),'keep');
  assert.deepEqual(await readdir(other),[first.file]);
});

test('cancellation cannot publish a partially written file or change an existing file',async t=>{
  const dir=await temp(t),ctrl=new AbortController();
  const pin={file:'flash-layout.json',bytes:3,sha256:sha('abc')};
  await assert.rejects(populateFlashCache(dir,[pin],async (_,emit)=>{
    await emit(Buffer.from('abc'));
    ctrl.abort();
  },ctrl.signal),{name:'AbortError'});
  assert.deepEqual(await readdir(dir),[]);
  await assert.rejects(populateFlashCache(dir,[{...pin,file:'../flash-layout.json'}],()=>{}),/filename/);
});

test('requests are bounded to approved text sources and follow pinned HTTPS redirects',async t=>{
  const request=t.mock.method(globalThis,'fetch',async (u,{headers,redirect,credentials})=>{
    assert.equal(headers.Range,'bytes=17-19');
    assert.equal(headers['Accept-Encoding'],'identity');
    assert.equal(redirect,'manual');
    assert.equal(credentials,'omit');
    if(u.href===url) return Response.redirect('https://cas-bridge.xethub.hf.co/example',302);
    assert.equal(u.hostname,'cas-bridge.xethub.hf.co');
    return new Response('abc',{status:206,headers:{'content-length':'3','content-range':'bytes 17-19/'+src.bytes}});
  });
  for(const args of [[3,0,1],[0,src.bytes,1],[0,0,flashRangeBytes+1],[0,-1,1],[1,0,0],[0,0,1.5]])
    await assert.rejects(fetchFlashRange(...args),/Invalid Flash source/);
  assert.equal(request.mock.callCount(),0);
  assert.equal(String(await fetchFlashRange(0,17,3)),'abc');
  assert.equal(request.mock.callCount(),2);
});

test('a bad response cannot turn a Flash range request into a full or untrusted download',async t=>{
  const range='bytes 17-19/'+src.bytes;
  const request=t.mock.method(globalThis,'fetch');
  for(const location of ['http://huggingface.co/file','https://user@huggingface.co/file',
    'https://hf.co.invalid/file','https://example.hf.co:8443/file','https://127.0.0.1/file']) {
    request.mock.mockImplementation(()=>Response.redirect(location,302));
    await assert.rejects(fetchFlashRange(0,17,3),/redirect/);
  }
  request.mock.mockImplementation(()=>new Response('ignored'));
  await assert.rejects(fetchFlashRange(0,17,3),/HTTP 200/);
  for(const headers of [{'content-range':'bytes 17-19/20'},{'content-range':'bytes 16-18/'+src.bytes},
    {'content-range':range,'content-encoding':'gzip'},{'content-range':range,'content-length':'300'}]) {
    request.mock.mockImplementation(()=>new Response('abc',{status:206,headers}));
    await assert.rejects(fetchFlashRange(0,17,3),/HTTP 206/);
  }
  request.mock.mockImplementation(()=>new Response('abcd',{status:206,headers:{'content-range':range}}));
  await assert.rejects(fetchFlashRange(0,17,3),/exceeded/);
});

test('retry an interrupted range without duplicating bytes and cancel in-flight work',async t=>{
  let attempts=0;
  const request=t.mock.method(globalThis,'fetch',async (_,options)=>{
    assert.equal(options.headers.Range,'bytes=17-19');
    return new Response(++attempts===1?'a':'abc',{status:206,headers:{'content-range':'bytes 17-19/'+src.bytes}});
  });
  assert.equal(String(await fetchFlashRange(0,17,3)),'abc');
  assert.equal(attempts,2);
  const ctrl=new AbortController();
  request.mock.mockImplementation(async (_,{signal})=>{
    ctrl.abort(Error('operator cancelled'));
    signal.throwIfAborted();
  });
  await assert.rejects(fetchFlashRange(0,17,3,ctrl.signal),/operator cancelled/);
  assert.equal(request.mock.callCount(),3);
});
