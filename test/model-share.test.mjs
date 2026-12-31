// Fetching model files from an enrolled worker, over live TLS with a tiny layout.
import test from 'node:test';
import assert from 'node:assert/strict';
import {once} from 'node:events';
import {createHash,randomBytes} from 'node:crypto';
import {appendFile,mkdir,mkdtemp,readFile,readdir,rm,stat,symlink,writeFile} from 'node:fs/promises';
import {connect,createServer} from 'node:net';
import {connect as tlsConnect,createServer as createTls} from 'node:tls';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {setTimeout as pause} from 'node:timers/promises';
import {control,joinServer,shareFolder,startServer} from '../tools/gpu-registration.mjs';
import {createAuthority} from '../tools/gpu-setup.mjs';
import {reader} from '../runtime/wan/transport.mjs';
import {askedLayout,chooseParts,endShare,fetchFiles,openLayout,pacer,pieceBytes,planFetch,serveShare,sharedLayouts,speedLimit,window} from '../runtime/wan/model-share.mjs';
import {layerIndex} from '../runtime/wan/layer-files.mjs';
import {send} from '../runtime/wan/peer.mjs';
import {fetchDesk} from '../tools/gpu-share.mjs';

const host='127.0.0.1',MiB=1024*1024;
const sha=b=>createHash('sha256').update(b).digest('hex');

async function temp(t) {
  const root=await mkdtemp(join(tmpdir(),'moenet-share-'));
  t.after(()=>rm(root,{recursive:true,force:true,maxRetries:3}));
  return root;
}
async function model(dir,{sizes=[3*MiB+17,2*MiB,5*MiB+1,20*MiB,MiB-1],change=m=>m}={}) {
  await mkdir(dir,{recursive:true});
  const names=['flash-spine.gguf','mtp.gguf','flash-layer-01.gguf','flash-layer-02.gguf','flash-tail.gguf'],files={};
  for(const [i,name] of names.entries()) files[name]=randomBytes(sizes[i]);
  files['MISTRAL-LICENSE.md']=Buffer.from('license');
  const entry=(file,rest)=>({file,...rest,bytes:files[file].length,sha256:sha(files[file])});
  const text=JSON.stringify(change({kind:'moenet-flash-layout-v1',profile:'p',license:entry('MISTRAL-LICENSE.md'),spine:entry(names[0]),
    layers:[entry(names[2],{layer:1}),entry(names[3],{layer:2})],tail:entry(names[4]),mtp:entry(names[1])}));
  files['flash-layout.json']=Buffer.from(text);
  for(const [name,data] of Object.entries(files)) await writeFile(join(dir,name),data);
  return {files,pin:sha(text),text};
}
async function until(check,ms=60000) {
  for(const end=Date.now()+ms;Date.now()<end;await pause(20)) {
    const value=await check();
    if(value) return value;
  }
  throw Error('Timed out');
}

test('layouts name only plain files that mean the same on both systems',()=>{
  const digest='a'.repeat(64),f=(file,x={})=>({file,bytes:5,sha256:digest,...x});
  const make=x=>JSON.stringify({kind:'moenet-flash-layout-v1',license:f('L.md'),spine:f('s.gguf'),mtp:f('m.gguf'),tail:f('t.gguf'),layers:[f('1.gguf',{layer:1})],...x});
  const open=text=>openLayout({id:'flash',sha256:sha(text)},text);
  assert.deepEqual(open(make()).files.map(x=>x.part),['license','spine','mtp',1,'tail']);
  for(const bad of ['../s','a/b','a\\b','C:x','nul','NUL.gguf','com1.gguf','x.','.x','a b','x.partial','','M.gguf','flash-layout.json'])
    assert.throws(()=>open(make({spine:f(bad)})),undefined,bad);
  for(const bad of [{bytes:0},{bytes:1.5},{bytes:-1},{sha256:'x'}]) assert.throws(()=>open(make({tail:f('t.gguf',bad)})));
  for(const bad of [{layers:[]},{layers:[f('1.gguf',{layer:2})]},{kind:'other'},{tail:undefined}]) assert.throws(()=>open(make(bad)));
  assert.throws(()=>openLayout({id:'flash',sha256:digest},make()),/another model layout/);
  assert.throws(()=>askedLayout('gpt'),/--model/);
  assert.throws(()=>askedLayout('mxfp4',digest),/--layout-sha256/);
});

test('parts select files in a useful order and refuse unknown names',()=>{
  const nano=askedLayout('mxfp4'),parts=v=>chooseParts(nano,v).map(f=>f.part);
  assert.deepEqual(parts('tail,2-3,spine'),['license','spine',2,3,'tail']);
  assert.deepEqual(parts('spine, mtp, layers 1-2'),['license','spine','mtp',1,2]);
  assert.equal(parts('all').length,28+4);
  assert.equal(parts().length,28+4);
  assert.equal(chooseParts(askedLayout('iq2'),'all').length,28+3);
  assert.equal(nano.files.find(f=>f.part===28).sha256,layerIndex('mxfp4').layers[27].sha256);
  for(const bad of ['','0','3-1','29','1-29','head','1,,2']) assert.throws(()=>chooseParts(nano,bad),undefined,bad);
  assert.throws(()=>chooseParts(askedLayout('iq2'),'tail'),/no part tail/);
});

test('a speed limit spaces the requests and saves up no unused time',()=>{
  let now=0;
  const pace=pacer(8,()=>now);
  assert.equal(pace.wait(),0);
  pace.spend(1e6);
  assert.equal(pace.wait(),1000);
  now=5000;
  pace.spend(1e6);
  assert.equal(pace.wait(),1000);
  assert.equal(pacer().wait(),0);
  for(const bad of ['0','x','-1','1e9']) assert.throws(()=>speedLimit(bad));
});

test('a folder offers only complete files of a pinned layout',async t=>{
  const root=await temp(t),dir=join(root,'m'),{pin,files}=await model(dir);
  await assert.rejects(sharedLayouts(dir),/--layout-sha256/);
  assert.equal((await sharedLayouts(dir,pin)).shared[0].have.length,6);
  await writeFile(join(dir,'flash-tail.gguf'),files['flash-tail.gguf'].subarray(1));
  assert.deepEqual((await sharedLayouts(dir,pin)).shared[0].have,[0,1,2,3,4]);
  await rm(join(dir,'flash-spine.gguf'));
  await symlink('/etc/passwd',join(dir,'flash-spine.gguf'));
  await assert.rejects(sharedLayouts(dir,pin),/regular file/);
  await mkdir(join(root,'empty'));
  await assert.rejects(sharedLayouts(join(root,'empty')),/No complete file/);
});

test('the plan refuses foreign files and too little space before anything moves',async t=>{
  const root=await temp(t),{pin,text}=await model(join(root,'m')),layout=openLayout({id:'flash',sha256:pin},text),files=chooseParts(layout);
  const huge=[{...files[1],bytes:2**52}];
  await assert.rejects(planFetch(join(root,'a'),layout,huge),/Not enough space/);
  assert.deepEqual(await readdir(join(root,'a')),[]);
  await writeFile(join(root,'a','flash-spine.gguf'),'x');
  await assert.rejects(planFetch(join(root,'a'),layout,files),/Wrong size for flash-spine/);
  await mkdir(join(root,'b'));
  await writeFile(join(root,'b','flash-layout.json'),'{}');
  await assert.rejects(planFetch(join(root,'b'),layout,files),/Another flash-layout/);
  assert.equal((await planFetch(join(root,'c'),layout,files)).need,files.reduce((n,f)=>n+f.bytes,0));
  assert.deepEqual(await readdir(join(root,'c')),[]);
});

test('a conflicting layout created while fetching prevents completion',async t=>{
  const root=await temp(t),{pin,text}=await model(join(root,'m'),{sizes:[2,2,2,2,2]});
  const layout=openLayout(askedLayout('flash',pin),text),plan=await planFetch(root,layout,[]);
  const path=join(root,layout.name);
  await writeFile(path,'{}');
  await assert.rejects(fetchFiles({},layout,plan),/appeared during the transfer/);
  assert.equal(await readFile(path,'utf8'),'{}');
});

test('a saved request fails once if a worker returns sharing a different layout',async t=>{
  const state=await temp(t),path=join(state,'fetch.local.json'),sent=[];
  await writeFile(path,JSON.stringify({id:'w',model:'flash',dir:state,parts:'all',pin:'a'.repeat(64)}));
  const desk=await fetchDesk({state,put:async(_,message)=>sent.push(message),log:()=>{}});
  await assert.rejects(desk.session('w',{},null,{share:1,models:[]}),/Invalid offer/);
  await assert.rejects(desk.session('w',{},null,{share:1,models:[{model:'flash',files:6,sha256:'b'.repeat(64)}]}),/different layout/);
  assert.deepEqual(sent,[{accepted:true}]);
  assert.match(desk.describe().error,/different layout/);
  await assert.rejects(readFile(path),/ENOENT/);
});

// Both ends of a local socket with the framing of the registration. The first
// one dials. With keys the connection is TLS.
async function pair(t,keys) {
  const server=(keys?createTls(keys):createServer()).listen(0,host);
  await once(server,'listening');
  const at={port:server.address().port,host};
  const a=keys?tlsConnect({...at,rejectUnauthorized:false}):connect(at),[b]=await once(server,keys?'secureConnection':'connection');
  t.after(()=>{a.destroy();b.destroy();server.close();});
  const put=async(s,m)=>{const body=Buffer.from(JSON.stringify(m)),n=Buffer.alloc(4);n.writeUInt32BE(body.length);await send(s,Buffer.concat([n,body]));};
  const get=async read=>JSON.parse(await read((await read(4)).readUInt32BE()));
  for(const s of [a,b]) s.on('error',()=>{});
  return [a,b].map(socket=>({socket,read:reader(socket,true),put,get}));
}

test('a session stops new requests at once and the transfer goes on after it',async t=>{
  const root=await temp(t),{pin,text,files}=await model(join(root,'m'),{sizes:[MiB,MiB,MiB,64*MiB,MiB]}),[here,there]=await pair(t);
  const worker=serveShare(there,await sharedLayouts(join(root,'m'),pin)).catch(e=>e);
  await here.put(here.socket,{open:pin});
  await here.get(here.read);
  const layout=openLayout({id:'flash',sha256:pin},text),plan=await planFetch(join(root,'to'),layout,chooseParts(layout));
  let busy=false,during=0,pauses=0;
  await fetchFiles(here,layout,plan,{busy:()=>busy,progress(p) {
    if(p.paused) {if(++pauses===3) busy=false;return;}
    if(busy) during+=p.bytes??0;
    if(p.entry?.part===2&&p.received===10*MiB) busy=true;
  },pause:()=>pause(1)});
  assert.equal(pauses,3);
  assert.ok(during<=window*pieceBytes,'at most one window arrives during the session');
  for(const [name,data] of Object.entries(files)) assert.ok(data.equals(await readFile(join(root,'to',name))),name);
  here.socket.destroy();
  assert.match(String(await worker),/EOF/);
});

test('either end of the TLS connection can ask for the files',async t=>{
  const root=await temp(t),{pin,text,files}=await model(join(root,'m')),tls=join(root,'tls');
  await createAuthority(tls);
  const [key,cert]=await Promise.all(['key','crt'].map(x=>readFile(join(tls,'coordinator.'+x))));
  for(const swap of [false,true]) {
    const ends=await pair(t,{key,cert,minVersion:'TLSv1.3'}),[here,there]=swap?ends.reverse():ends,to=join(root,'to'+swap);
    const worker=serveShare(there,await sharedLayouts(join(root,'m'),pin));
    await here.put(here.socket,{open:pin});
    const layout=openLayout({id:'flash',sha256:pin},(await here.get(here.read)).layout);
    assert.equal(layout.text,text);
    await fetchFiles(here,layout,await planFetch(to,layout,chooseParts(layout)));
    for(const [name,data] of Object.entries(files)) assert.ok(data.equals(await readFile(join(to,name))),name);
    // A clean end leaves the connection open for whatever comes next.
    await endShare(here);
    await worker;
    await here.put(here.socket,{next:1});
    assert.deepEqual(await there.get(there.read),{next:1});
  }
});

test('the same index after another open is a file of the new layout',async t=>{
  const root=await temp(t),dir=join(root,'m'),{pin,files}=await model(dir),{root:folder,shared:[one]}=await sharedLayouts(dir,pin);
  const other={have:one.have,layout:{...one.layout,sha256:'b'.repeat(64),files:one.layout.files.toReversed()}},[here,there]=await pair(t);
  const worker=serveShare(there,{root:folder,shared:[one,other]});
  for(const {layout} of [one,other,one]) {
    await here.put(here.socket,{open:layout.sha256});
    await here.get(here.read);
    await here.put(here.socket,{file:1,from:3,bytes:1000});
    assert.ok(files[layout.files[1].file].subarray(3,1003).equals(await here.read(1000)),layout.files[1].file);
  }
  await endShare(here);
  await worker;
});

test('a worker answers only bounded requests for files of the opened layout',async t=>{
  const root=await temp(t),{pin}=await model(join(root,'m')),shared=await sharedLayouts(join(root,'m'),pin);
  for(const bad of [[{file:0,from:0,bytes:1}],[{open:'b'.repeat(64)}],...[{file:9,from:0,bytes:1},{file:'../x',from:0,bytes:1},{file:'files',from:0,bytes:1},{file:1,from:-1,bytes:1},
      {file:1,from:0,bytes:pieceBytes+1},{file:1,from:3*MiB,bytes:18},{file:1,from:0,bytes:0},{file:1,from:.5,bytes:1}].map(m=>[{open:pin},m])]) {
    const [here,there]=await pair(t),worker=serveShare(there,shared);
    const failed=assert.rejects(worker,/Invalid request|not shared/,JSON.stringify(bad));
    for(const m of bad) await here.put(here.socket,m);
    await failed;
  }
});

test('an enrolled worker shares a folder, and a fetch survives lost connections and restarts',async t=>{
  const root=await temp(t),state=join(root,'server'),worker=join(root,'worker'),dir=join(root,'m'),to=join(root,'to');
  const {files,pin}=await model(dir),lines=[],log=l=>lines.push(l);
  const spare=createServer().listen(0,host);
  await once(spare,'listening');
  const {port}=spare.address();
  await new Promise(r=>spare.close(r));
  const computed=Promise.withResolvers(),probe=async cfg=>(cfg.site==='windows'?[cfg.windowsDevice]:cfg.linuxDevices).map(id=>({id,freeBytes:32*2**30}));
  const receiveFiles=async(socket,read)=>{await read(4);return {transferredBytes:0,reusedBytes:0};};
  const hooks={log,probe,run:async(args,{socket})=>{await computed.promise;await send(socket,Buffer.from('done'));},sendFiles:async socket=>{await send(socket,Buffer.from('test'));return {transferredBytes:0,reusedBytes:0};}};
  const options={state,bind:host,port,'model-dir':join(root,'server models')};
  let server=await startServer(options,hooks);
  const stops=[];
  t.after(async()=>{for(const s of stops) s.abort();await server.close();});
  const share={state:worker,'share-model':dir,'layout-sha256':pin};
  await assert.rejects(shareFolder(share,{log}),/approved enrollment/);
  const joined=joinServer({state:worker,join:host,port,pin:server.pin,hostname:'w','linux-devices':'Vulkan0','sync-only':true,'model-dir':join(root,'worker models')},
    {log,receiveFiles});
  const {id}=await until(async()=>(await control(state,{command:'list'})).pending[0]);
  await control(state,{command:'approve',id});
  await joined;

  const fetch=(x={})=>control(state,{command:'fetch',id,model:'flash',pin,dir:to,...x});
  const list=()=>control(state,{command:'list'});
  await assert.rejects(fetch(),/does not share a folder/);
  const begin=opts=>{const stop=new AbortController();stops.push(stop);const done=shareFolder({...share,...opts},{log,signal:stop.signal,sleep:()=>pause(20)});done.catch(()=>{});return {stop,done};};
  const shared=()=>until(async()=>(await list()).shares);
  let sharing=begin({'max-mbps':'200'});
  assert.deepEqual((await shared()).map(s=>s.models),[[{model:'flash',files:6}]]);
  await assert.rejects(fetch({pin:'a'.repeat(64)}),/different layout/);
  assert.equal((await list()).fetch,undefined);
  await assert.rejects(fetch({model:'mxfp4',pin:undefined}),/shares only flash/);
  await assert.rejects(fetch({parts:'9-10'}).then(()=>until(async()=>{const {error}=(await list()).fetch;if(error) throw Error(error);})),/no part 9, 10/);
  await shared();

  // The worker goes away in the middle of the largest file.
  await fetch();
  await assert.rejects(fetch(),/not finished/);
  await until(async()=>(await list()).fetch.file==='flash-layer-02.gguf'&&(await stat(join(to,'flash-layer-02.gguf.partial')).catch(()=>null))?.size>2*MiB);
  sharing.stop.abort();
  await sharing.done;
  await until(async()=>/waiting/.test((await list()).fetch.state));
  assert.equal((await readdir(to)).includes('flash-layer-02.gguf'),false);
  // The coordinator restarts too. The saved job continues by itself.
  await server.close();
  server=await startServer(options,hooks);
  assert.match((await list()).fetch.state,/waiting/);
  const before=await stat(join(to,'flash-spine.gguf'),{bigint:true});
  sharing=begin();
  const done=await until(async()=>{const {fetch:f}=await list();return f.finished&&f;});
  assert.equal(done.doneBytes,done.totalBytes);
  for(const [name,data] of Object.entries(files)) assert.ok(data.equals(await readFile(join(to,name))),name);
  assert.equal((await readdir(to)).length,7);
  assert.equal((await stat(join(to,'flash-spine.gguf'),{bigint:true})).ino,before.ino);
  await assert.rejects(readFile(join(state,'fetch.local.json')),/ENOENT/);

  // Receipts spare a second look at unchanged files.
  await fetch();
  await until(async()=>(await list()).fetch.finished);
  assert.ok(lines.some(l=>/^Fetching 0 of 6 files/.test(l)));

  // A damaged partial file is fetched again, a damaged source is refused.
  const spine=files['flash-spine.gguf'],damaged=Buffer.from(spine);
  damaged[5]^=1;
  await rm(join(to,'flash-spine.gguf'));
  await writeFile(join(to,'flash-spine.gguf.partial'),damaged);
  await fetch({parts:'spine'});
  await until(async()=>(await list()).fetch.finished);
  assert.ok(spine.equals(await readFile(join(to,'flash-spine.gguf'))));
  await rm(join(to,'flash-spine.gguf'));
  await writeFile(join(dir,'flash-spine.gguf'),damaged);
  await fetch({parts:'spine'});
  assert.match(await until(async()=>(await list()).fetch.error),/damaged flash-spine/);
  assert.deepEqual((await readdir(to)).filter(n=>/spine/.test(n)),[]);
  await writeFile(join(dir,'flash-spine.gguf'),spine);

  // A run on the same worker takes the link, and the transfer waits for its end.
  await shared();
  await fetch({parts:'2',dir:join(root,'second'),maxMbps:'100'});
  await until(async()=>(await list()).fetch.state==='receiving');
  const trial=joinServer({state:worker,'allow-inference':true},{log,probe,receiveFiles,run:async(args,{read})=>{await read(4);}});
  await until(async()=>(await list()).workers[0].status==='ready');
  await control(state,{command:'run',id,tokens:16384,out:join(root,'out.json')});
  await until(async()=>/paused/.test((await list()).fetch.state));
  const held=(await list()).fetch.doneBytes;
  await pause(400);
  assert.equal((await list()).fetch.doneBytes,held);
  assert.ok(held<files['flash-layer-02.gguf'].length);
  computed.resolve();
  await trial;
  await until(async()=>(await list()).fetch.finished);
  assert.ok(files['flash-layer-02.gguf'].equals(await readFile(join(root,'second','flash-layer-02.gguf'))));

  // Cancel, and revoke the worker.
  await shared();
  await fetch({parts:'spine',maxMbps:'1'});
  await until(async()=>(await list()).fetch.state==='receiving');
  assert.match(await fetch({cancel:true}),/Cancelled/);
  assert.equal((await list()).fetch,undefined);
  // The connection stays, so the same fetch can continue at once.
  await fetch({parts:'spine'});
  await until(async()=>(await list()).fetch.finished);
  assert.ok(spine.equals(await readFile(join(to,'flash-spine.gguf'))));
  // A transfer from a revoked worker must not occupy the only slot forever.
  const saved=join(state,'fetch.local.json');
  await fetch({parts:'2',dir:join(root,'revoked'),maxMbps:'1'});
  await until(async()=>(await list()).fetch.state==='receiving');
  const pending=await readFile(saved);
  await control(state,{command:'revoke',id});
  await until(async()=>!(await list()).shares);
  assert.equal((await list()).fetch,undefined);
  await assert.rejects(readFile(saved),/ENOENT/);
  await assert.rejects(fetch(),/Unknown worker/);
  // Also release an orphan left by an older server or an interrupted revoke.
  await server.close();
  await writeFile(saved,pending);
  server=await startServer(options,hooks);
  assert.equal((await list()).fetch,undefined);
  await assert.rejects(readFile(saved),/ENOENT/);
});
