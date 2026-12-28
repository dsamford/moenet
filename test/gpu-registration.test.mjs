// Live TLS and local approval IPC, with a four-byte fixture replacing the
// model transfer. Neither the test nor its endpoints require model weights.
import test from 'node:test';
import assert from 'node:assert/strict';
import {once} from 'node:events';
import {mkdir,mkdtemp,lstat,rm} from 'node:fs/promises';
import {createServer} from 'node:net';
import {tmpdir} from 'node:os';
import {dirname,join,resolve} from 'node:path';
import {setTimeout as pause} from 'node:timers/promises';
import {startServer,joinServer,control} from '../tools/gpu-registration.mjs';
import {limit,send} from '../runtime/wan/peer.mjs';

const host='127.0.0.1',deadline=15000;
async function freePort() {
  const listener=createServer();
  listener.listen(0,host);
  await once(listener,'listening');
  const {port}=listener.address();
  await new Promise(resolve=>listener.close(resolve));
  return port;
}

async function pending(state,job,hostname) {
  // Fail immediately if a client disconnects or bypasses the approval step.
  let ended;
  job.then(()=>{ended=Error('Client finished before approval');},e=>{ended=e;});
  const until=Date.now()+deadline;
  while(Date.now()<until) {
    if(ended) throw ended;
    const list=await control(state,{command:'list'});
    const item=list.pending.find(w=>w.hostname===hostname);
    if(item) return item;
    await pause(30);
  }
  throw Error('Missing registration for '+hostname);
}

test('only a pinned, approved worker can sync and revocation blocks subsequent sessions',async t=>{
  const tmp=resolve(tmpdir()),root=await mkdtemp(join(tmp,'moenet-approval-'));
  const state=join(root,'server'),worker=join(root,'worker');
  const source=join(root,'server models'),target=join(root,'worker models');
  let server;
  t.after(async()=>{
    await server?.close();
    assert.equal(dirname(root),tmp);
    assert.ok(root.startsWith(join(tmp,'moenet-approval-')));
    assert.ok((await lstat(root)).isDirectory());
    await rm(root,{recursive:true,maxRetries:3});
  });
  await mkdir(source);
  await mkdir(target);

  const port=await freePort(),sent=[],received=[],log=()=>{};
  const marker=Buffer.from('test');
  server=await startServer({state,bind:host,port,'model-dir':source},{
    log,
    async sendFiles(socket,read,dir) {
      sent.push(dir);
      assert.equal(socket.authorized,true);
      await send(socket,marker);
      return {transferredBytes:0,reusedBytes:0};
    }
  });
  const hooks={
    log,
    async receiveFiles(socket,read,dir) {
      received.push(dir);
      assert.equal(socket.authorized,true);
      assert.deepEqual(await limit(read(4),deadline),marker);
      return {transferredBytes:0,reusedBytes:0};
    }
  };
  const options={state:worker,join:host,port,pin:server.pin,hostname:'gpu-host',
    'model-dir':target,'linux-devices':'Vulkan0,Vulkan1','sync-only':true};

  const bad=server.pin.slice(0,-1)+(server.pin.endsWith('0')?'1':'0');
  await assert.rejects(limit(joinServer({...options,state:join(root,'bad-pin'),pin:bad},hooks),deadline),/pin|fingerprint/i);
  assert.deepEqual((await control(state,{command:'list'})).pending,[]);

  const denied=joinServer({...options,state:join(root,'denied'),hostname:'denied-host'},hooks);
  const refusal=await pending(state,denied,'denied-host');
  await control(state,{command:'deny',id:refusal.id});
  await assert.rejects(limit(denied,deadline),/denied|reject/i);

  const job=joinServer(options,hooks);
  const request=await pending(state,job,options.hostname);
  assert.ok(request.id);
  assert.deepEqual(sent,[]);
  assert.deepEqual(received,[]);
  await control(state,{command:'approve',id:request.id});
  await limit(job,deadline);
  assert.deepEqual(sent,[source]);
  assert.deepEqual(received,[target]);
  const list=await control(state,{command:'list'});
  assert.deepEqual(list.pending,[]);
  assert.equal(list.workers.length,1);
  const {id}=list.workers[0];
  assert.equal(id,request.id);
  assert.equal(list.workers[0].hostname,options.hostname);
  assert.deepEqual(list.workers[0].devices,['Vulkan0','Vulkan1']);

  const reconnect=()=>limit(joinServer({state:worker,'sync-only':true},hooks),deadline);
  await reconnect();
  assert.deepEqual(sent,[source,source]);
  assert.deepEqual(received,[target,target]);
  await control(state,{command:'revoke',id});
  assert.deepEqual((await control(state,{command:'list'})).workers,[]);
  await assert.rejects(reconnect(),/revoke|denied|reject|untrusted|EOF|ECONNRESET|closed/i);
  assert.deepEqual(sent,[source,source]);
  assert.deepEqual(received,[target,target]);
});

test('an approved registration transfers just the two shards then hands the same TLS stream to one trial',async t=>{
  const {sendLayers,receiveLayers}=await import('../runtime/wan/gpu-transfer.mjs');
  const {siteConfig}=await import('../tools/gpu-plan.mjs');
  const {writeFile,readFile,readdir}=await import('node:fs/promises');
  const {createHash}=await import('node:crypto');
  const tmp=resolve(tmpdir()),root=await mkdtemp(join(tmp,'moenet-handoff-'));
  const state=join(root,'server'),client=join(root,'client'),source=join(root,'source'),target=join(root,'worker');
  let server;
  t.after(async()=>{
    await server?.close();
    assert.equal(dirname(root),tmp);
    assert.ok(root.startsWith(join(tmp,'moenet-handoff-')));
    await rm(root,{recursive:true,maxRetries:3});
  });
  await mkdir(source);
  const manifest={version:4,license:'MISTRAL-LICENSE.md',banks:[{},{}]};
  for(const i of [2,3]) {
    const file='segment-'+i+'.gguf',data=Buffer.alloc(1024*1024+i,i);
    await writeFile(join(source,file),data);
    manifest.banks.push({file,sha256:createHash('sha256').update(data).digest('hex'),bytes:data.length});
  }
  await writeFile(join(source,'manifest.json'),JSON.stringify(manifest));
  await writeFile(join(source,manifest.license),'synthetic notice');
  const check=m=>assert.deepEqual(m,manifest);
  const port=await freePort(),log=()=>{};
  let upstream,downstream;
  const end=Promise.withResolvers();
  const options={state,bind:host,port,'model-dir':source};
  const serverHooks={log,async sendFiles(socket,read,dir){
    upstream=socket;
    return sendLayers(socket,read,dir,check);
  },async run(args,{socket,read}){
    assert.equal(socket,upstream);
    assert.equal(args.tokens,16384);
    assert.equal(args.out,join(root,'out.json'));
    const config=siteConfig(JSON.parse(await readFile(args.config)),args.tokens);
    assert.equal(config.workers.length,1);
    assert.equal(config.endpoint.clientName,'linux.moenet.test');
    await send(socket,Buffer.from('MNG1'));
    assert.equal(String(await read(4)),'done');
    end.resolve();
  }};
  server=await startServer(options,serverHooks);
  const workerHooks={log,async receiveFiles(socket,read,dir){
    downstream=socket;
    return receiveLayers(socket,read,dir,check);
  },async run(args,{socket,read}){
    assert.equal(socket,downstream);
    const config=siteConfig(JSON.parse(await readFile(args.config)),args.tokens);
    assert.equal(config.workers.length,2);
    assert.equal(config.endpoint.servername,'coordinator.moenet.test');
    assert.equal(String(await read(4)),'MNG1');
    await send(socket,Buffer.from('done'));
  }};
  const job=joinServer({state:client,join:host,port,pin:server.pin,hostname:'lab-pair',
    'linux-devices':'Vulkan0,Vulkan1','model-dir':target,'sync-only':true},workerHooks);
  const {id}=await pending(state,job,'lab-pair');
  await control(state,{command:'approve',id});
  assert.equal((await limit(job,deadline)).transferredBytes,2*1024*1024+5);
  assert.deepEqual((await readdir(target)).sort(),['MISTRAL-LICENSE.md','manifest.json','segment-2.gguf','segment-3.gguf']);
  const pin=server.pin;
  await server.close();
  server=await startServer(options,serverHooks);
  assert.equal(server.pin,pin);
  const task={command:'run',id,tokens:16384,out:join(root,'out.json')};
  await assert.rejects(control(state,task),/idle worker/);
  const trial=joinServer({state:client,'allow-inference':true},workerHooks);
  const until=Date.now()+deadline;
  while((await control(state,{command:'list'})).workers[0]?.status!=='ready') {
    assert.ok(Date.now()<until,'worker did not become ready');
    await pause(30);
  }
  await control(state,task);
  await limit(Promise.all([trial,end.promise]),deadline);
});
