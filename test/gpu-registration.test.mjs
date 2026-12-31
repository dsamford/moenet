// Live TLS and local approval IPC, with a four-byte fixture replacing the
// model transfer. Neither the test nor its endpoints require model weights.
import test from 'node:test';
import assert from 'node:assert/strict';
import {once} from 'node:events';
import {mkdir,mkdtemp,lstat,readFile,rm,writeFile} from 'node:fs/promises';
import {createServer} from 'node:net';
import {tmpdir} from 'node:os';
import {dirname,join,resolve} from 'node:path';
import {setTimeout as pause} from 'node:timers/promises';
import {startServer,joinServer,control,parseVramLimit,layerCosts} from '../tools/gpu-registration.mjs';
import {limit,send} from '../runtime/wan/peer.mjs';

import {warmupEnabled} from '../tools/gpu-sites.mjs';

const probe=async cfg=>(cfg.site==='windows'?[cfg.windowsDevice]:cfg.linuxDevices)
  .map(id=>({id,freeBytes:32*2**30}));

test('warm-up is on by default, with explicit cold-start and loaded cost controls',()=>{
  assert.equal(warmupEnabled({}),true);
  assert.equal(warmupEnabled({'warm-up':true}),true);
  assert.equal(warmupEnabled({'no-warm-up':true}),false);
  assert.throws(()=>warmupEnabled({'warm-up':true,'no-warm-up':true}));
  const devices=['Vulkan0','Vulkan1'];
  assert.deepEqual(layerCosts('Vulkan1=2,Vulkan0=1.5',devices),{Vulkan0:1.5,Vulkan1:2});
  assert.deepEqual(layerCosts('Vulkan1=2:3,Vulkan0=1.5:2',devices),{Vulkan0:1.5,Vulkan1:2});
  assert.deepEqual(layerCosts('Vulkan1=2:3,Vulkan0=1.5:2',devices,16),{Vulkan0:2,Vulkan1:3});
  assert.deepEqual(layerCosts('Vulkan1=2:3,Vulkan0=1.5',devices,16),{});
  for(const bad of ['Vulkan1=1:0,Vulkan0=1','Vulkan1=1:,Vulkan0=1','Vulkan0=1','Vulkan2=1,Vulkan0=1','Vulkan1=0,Vulkan0=1','Vulkan1=1,Vulkan1=2'])
    assert.throws(()=>layerCosts(bad,devices));
});

const host='127.0.0.1',deadline=15000;
test('CLI VRAM limits are device specific with exact decimal, binary or raw byte values',()=>{
  assert.deepEqual(parseVramLimit('auto'),{});
  assert.deepEqual(parseVramLimit('Vulkan0=23GB,Vulkan2=24.5GiB'),{Vulkan0:23000000000,Vulkan2:24.5*2**30});
  assert.deepEqual(parseVramLimit('Vulkan3=1024'),{Vulkan3:1024});
  for(const bad of ['0','Vulkan1=1.3B','Vulkan0=20GB,Vulkan0=18GB','CPU=12GiB','Vulkan0=0','Vulkan2=9007199254740992'])
    assert.throws(()=>parseVramLimit(bad));
});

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

test('an approved IQ2 worker can opt into MXFP4 without replacing its credentials or cached IQ2 files',async t=>{
  const tmp=resolve(tmpdir()),root=await mkdtemp(join(tmp,'moenet-profiles-'));
  const state=join(root,'server'),worker=join(root,'worker'),iq2=join(root,'original split');
  let server;
  t.after(async()=>{
    await server?.close();
    assert.equal(dirname(root),tmp);
    assert.ok(root.startsWith(join(tmp,'moenet-profiles-')));
    await rm(root,{recursive:true,maxRetries:3});
  });
  const port=await freePort(),sent=[],received=[],log=()=>{};
  const start=async (profile,limit)=>{
    await server?.close();
    server=await startServer({state,bind:host,port,profile,'vram-limit':limit},{modelRoot:join(root,'phase0'),
      log,async sendFiles(socket,read,dir,verify,progress,options) {
        sent.push({dir,options});
        return {transferredBytes:0,reusedBytes:0};
      }
    });
    return control(state,{command:'list'});
  };
  const sync=(opts={})=>limit(joinServer({state:worker,'sync-only':true,...opts},{
    log,async receiveFiles(socket,read,dir,verify,progress,options) {
      received.push({dir,options});
      return {transferredBytes:0,reusedBytes:0};
    }
  }),deadline);
  const initial=await start();
  assert.equal(initial.profile,'iq2');
  assert.ok(initial.dir.endsWith(join('phase0','chain4')));
  const job=sync({join:host,port,pin:initial.pin,hostname:'pair','linux-devices':'Vulkan0,Vulkan1','model-dir':iq2});
  const {id}=await pending(state,job,'pair');
  await control(state,{command:'approve',id});
  await job;
  assert.deepEqual(received,[{dir:iq2,options:{profile:'iq2',linuxCount:2}}]);
  const enrollment=join(worker,'enrollment.json'),site=join(worker,'site.local.json');
  const original=await readFile(enrollment,'utf8');
  const config=JSON.parse(await readFile(site));
  // Simulate an enrollment saved by alpha.3.
  delete config.profile;
  await writeFile(site,JSON.stringify(config));
  await assert.rejects(sync({profile:'mxfp4'}),/profile mismatch/i);
  const next=await start('mxfp4','Vulkan0=23GB');
  assert.deepEqual(next.vramLimitBytes,{Vulkan0:23000000000});
  assert.equal(next.profile,'mxfp4');
  assert.equal(next.pin,initial.pin);
  assert.equal(next.dir,initial.dir+'-mxfp4');
  assert.equal(next.workers[0].id,id);
  await assert.rejects(sync(),/profile mismatch/i);
  await assert.rejects(sync({profile:'mxfp4','model-dir':iq2}),/separate --model-dir/);
  assert.equal(sent.length,1);
  assert.equal(received.length,1);
  await sync({profile:'mxfp4'});
  const options={profile:'mxfp4',linuxCount:2};
  assert.deepEqual(sent[1],{dir:next.dir,options});
  assert.deepEqual(received[1],{dir:iq2+'-mxfp4',options});
  assert.deepEqual(JSON.parse(await readFile(site)),{...config,profile:'mxfp4',dir:iq2+'-mxfp4'});
  const win=JSON.parse(await readFile(join(state,'workers',id+'.local.json')));
  assert.equal(win.profile,'mxfp4');
  assert.equal(win.dir,next.dir);
  const local=join(state,'workers',id+'.local.json');
  assert.deepEqual(JSON.parse(await readFile(local)).vramLimitBytes,{Vulkan0:23000000000});
  const custom=join(root,'temporary split');
  await sync({profile:'mxfp4','model-dir':custom,'vram-limit':'Vulkan1=27GiB'});
  assert.deepEqual(JSON.parse(await readFile(site)).vramLimitBytes,{Vulkan1:27*2**30});
  assert.deepEqual(received[2],{dir:custom,options});
  await sync({profile:'mxfp4'});
  assert.deepEqual(received[3],received[1]);
  assert.deepEqual(JSON.parse(await readFile(site)).vramLimitBytes,{Vulkan1:27*2**30});
  await assert.rejects(sync({profile:'mxfp4','vram-limit':'Vulkan2=1GB'}),/vramLimitBytes/);

  const fresh=join(root,'fresh'),mx=join(root,'first MXFP4 split');
  const joining=sync({state:fresh,join:host,port,pin:next.pin,hostname:'single',profile:'mxfp4','model-dir':mx});
  const single=await pending(state,joining,'single');
  await control(state,{command:'approve',id:single.id});
  await joining;
  await sync({state:fresh,profile:'mxfp4'});
  const singleOptions={profile:'mxfp4',linuxCount:1};
  assert.deepEqual(sent.at(-1),{dir:next.dir,options:singleOptions});
  assert.deepEqual(received.slice(-2),Array(2).fill({dir:mx,options:singleOptions}));

  const again=await start();
  assert.deepEqual(again.vramLimitBytes,{Vulkan0:23000000000});
  await sync({'vram-limit':'auto'});
  assert.equal((await start('iq2','auto')).vramLimitBytes,undefined);
  assert.deepEqual(received.at(-1),received[0]);
  assert.deepEqual(JSON.parse(await readFile(site)),{...config,profile:'iq2'});
  assert.equal(await readFile(enrollment,'utf8'),original);
  await sync({state:fresh});
  assert.deepEqual(received.at(-1),{dir:join(fresh,'chain4'),options:{profile:'iq2',linuxCount:1}});
});

test('an approved registration transfers just the two shards then hands the same TLS stream to one trial',async t=>{
  const {sendLayers,receiveLayers}=await import('../runtime/wan/gpu-transfer.mjs');
  const {siteConfig}=await import('../tools/gpu-plan.mjs');
  const {readdir}=await import('node:fs/promises');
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
  const serverHooks={log,probe,async sendFiles(socket,read,dir){
    upstream=socket;
    return sendLayers(socket,read,dir,check);
  },async run(args,{socket,read}){
    assert.equal(socket,upstream);
    assert.equal(args.tokens,16384);
    assert.equal(args.pipeline,5);
    assert.equal(args['warm-up'],true);
    assert.equal(args.out,join(root,'out.json'));
    const config=siteConfig(JSON.parse(await readFile(args.config)),args.tokens);
    assert.equal(config.workers.length,1);
    assert.equal(config.endpoint.clientName,'linux.moenet.test');
    await send(socket,Buffer.from('MNG1'));
    assert.equal(String(await read(4)),'done');
    end.resolve();
  }};
  server=await startServer(options,serverHooks);
  const workerHooks={log,probe,async receiveFiles(socket,read,dir){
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
  await assert.rejects(control(state,{...task,pipeline:'17'}),/depth/);
  await assert.rejects(control(state,{...task,rows:'12'}),/8 or 16/);
  await control(state,task);
  await limit(Promise.all([trial,end.promise]),deadline);
});

test('cache-only mTLS sessions negotiate per-card budgets without model transfer or fallback',async t=>{
  const root=await mkdtemp(join(tmpdir(),'moenet-cached-')),state=join(root,'server'),client=join(root,'worker');
  const port=await freePort(),log=()=>{},profile='mxfp4',trials=[],checks=[];
  const prepare=async cfg=>{
    checks.push(cfg.site);
    return {reusedBytes:38292870976,verifyMs:15};
  };
  let transfers=0;
  const transfer=async()=>{transfers++;return {transferredBytes:0,reusedBytes:0};};
  const server=await startServer({state,bind:host,port,profile,'model-dir':join(root,'source')},{log,prepare,probe,sendFiles:transfer,
    async run(args,channel){
      trials.push({site:'windows',counts:channel.layerCounts,warmup:warmupEnabled(args)});
      if(args.tokens===1048560) assert.equal(channel.warmPrefix,args.draftMode==='adaptive'?1048536:1048560);
      assert.equal(channel.transfer.mode,'cache-only');
      assert.equal(channel.transfer.transferredBytes,0);
      assert.equal(channel.transfer.linuxVerifyMs,15);
      await send(channel.socket,Buffer.from('ok'));
      assert.equal(String(await channel.read(2)),'ok');
    }});
  t.after(async()=>{await server.close();await rm(root,{recursive:true,maxRetries:3});});
  const hooks={log,prepare,probe,receiveFiles:transfer,async run(args,channel){
    trials.push({site:'linux',counts:channel.layerCounts});
    if(args.tokens===1048560) assert.equal(channel.warmPrefix,channel.draftMode==='adaptive'?1048536:1048560);
    assert.equal(String(await channel.read(2)),'ok');
    await send(channel.socket,Buffer.from('ok'));
  }};
  const opts={state:client,profile,'allow-inference':true,'cache-only':true};
  await assert.rejects(joinServer(opts,hooks),/existing enrollment/);
  const signup=joinServer({state:client,profile,join:host,port,pin:server.pin,hostname:'gpu-cache',
    'linux-devices':'Vulkan0,Vulkan1','sync-only':true},hooks);
  const {id}=await pending(state,signup,'gpu-cache');
  await control(state,{command:'approve',id});
  await limit(signup,deadline);
  assert.equal(transfers,2);
  const waitFor=async status=>{
    for(let n=0;n<200;n++){
      const member=(await control(state,{command:'list'})).workers[0];
      if(member.status===status) return member;
      await pause(20);
    }
    assert.fail('Did not reach '+status);
  };
  await waitFor('offline');
  await assert.rejects(joinServer(opts,{...hooks,prepare:async()=>{throw Error('cache miss');}}),/cache miss/);
  await waitFor('offline');
  assert.equal(trials.length,0);
  for(const timed of [false,true]) {
    const job=joinServer({...opts,...(timed&&{'layer-ms':'Vulkan0=2:1,Vulkan1=1:2'})},hooks);
    const ready=await waitFor('ready');
    assert.equal(ready.cacheOnly,true);
    await assert.rejects(control(state,{id,command:'run',returnMode:'head',pipeline:12,tokens:16384,out:join(root,'blocked.json')}),/--tail/);
    assert.equal(ready.transfer.transferredBytes,0);
    await control(state,{id,command:'run',tokens:16384,out:join(root,'result.json'),...(timed&&{warmup:false})});
    await limit(job,deadline);
    await waitFor('offline');
    const counts=timed?[9,13,6]:[9,9,10];
    assert.deepEqual(trials.splice(0),[{site:'windows',counts,warmup:!timed},{site:'linux',counts}]);
  }
  assert.equal(transfers,2);
  assert.equal(checks.filter(s=>s==='linux').length,2);

  for(const draftMode of ['adaptive','fixed']) await t.test('full window reserves warm-up space for '+draftMode,async()=>{
    const job=joinServer(opts,hooks);
    await waitFor('ready');
    await control(state,{id,command:'run',tokens:1048560,draftMode,out:join(root,draftMode+'.json')});
    await limit(job,deadline);
    await waitFor('offline');
    const counts=[9,9,10];
    assert.deepEqual(trials.splice(0),[{site:'windows',counts,warmup:true},{site:'linux',counts}]);
    assert.equal(transfers,2);
  });

  for(const [version,batch,rows,depth] of [
    ['alpha.8',undefined,8,8],['alpha.9',{rows:16,depth:16},16,16]
  ]) await t.test(version+' negotiates fixed drafts and its own batch limits',async t=>{
    // Speak the old wire protocol directly so joinServer cannot advertise newer capabilities.
    const {connect}=await import('node:tls');
    const {reader}=await import('../runtime/wan/transport.mjs');
    const load=file=>readFile(join(client,'worker-tls',file));
    const socket=connect({host,port,servername:'coordinator.moenet.test',ALPNProtocols:['moenet-cache/1'],
      ca:await load('ca.crt'),cert:await load('linux.crt'),key:await load('linux.key')});
    t.after(()=>socket.destroy());
    await limit(once(socket,'secureConnect'),deadline);
    const read=reader(socket);
    const get=async()=>JSON.parse(await limit(read((await limit(read(4),deadline)).readUInt32BE()),deadline));
    const put=async msg=>{
      const body=Buffer.from(JSON.stringify(msg)),length=Buffer.alloc(4);
      length.writeUInt32BE(body.length);
      await send(socket,Buffer.concat([length,body]));
    };
    await put({id,profile,allowInference:true,routing:1,sessionVersion:2,batch});
    assert.equal((await get()).accepted,true);
    await put({cached:true,reusedBytes:38292870976,verifyMs:15});
    assert.equal((await get()).ready,true);
    assert.equal((await waitFor('ready')).limits.drafts,3);
    const task={id,command:'run',tokens:16384,pipeline:'auto',out:join(root,'legacy.json')};
    await assert.rejects(control(state,{...task,draftMode:'adaptive'}),/upgraded worker/);
    await assert.rejects(control(state,{...task,draftMode:'ahead'}),/upgraded worker/);
    // An older worker reads float32 only. Asking for more never falls back.
    await assert.rejects(control(state,{...task,wanFormat:'int8'}),/cannot use link format int8.*--wan-format float32/);
    await assert.rejects(control(state,{...task,wanFormat:'float32:bf16'}),/cannot use link format bf16/);
    await assert.rejects(control(state,{...task,wanFormat:'fp8'}),/Unknown link format/);
    assert.deepEqual([(await waitFor('ready')).link.class,(await waitFor('ready')).link.reason],['internet','older-peer']);
    await control(state,task);
    assert.deepEqual(await get(),{tokens:16384,capacity:16,warmPrefix:16384,...(batch&&{rows,pipeline:depth})});
    const {session}=await waitFor('running');
    assert.deepEqual([session.rows,session.pipeline,session.draftMode],[rows,depth,'fixed']);
    await put({devices:await probe({site:'linux',linuxDevices:['Vulkan0','Vulkan1']})});
    assert.deepEqual((await get()).layerCounts,[9,9,10]);
    assert.equal(String(await limit(read(2),deadline)),'ok');
    await send(socket,Buffer.from('ok'));
    await waitFor('offline');
  });
});

for(const {name,rows,depth,options,counts,extended=false,offeredRows=1024} of [
  {name:'resident Nano sends a small negotiated eight-row window explicitly and reuses the capped depth',
    rows:8,depth:4,options:{rows:'8',pipeline:12,draftMode:'fixed'},counts:[9,9,10],extended:true,offeredRows:32},
  {name:'resident Nano negotiates 2048 pending rows with a capable decoder and keeps it across requests',
    rows:16,depth:128,options:{pipeline:'auto'},counts:[9,13,6],extended:true,offeredRows:2048},
  {name:'resident worker reuses one authenticated route for 256 and 1024 and releases it explicitly',
    rows:8,depth:8,options:{rows:'8',pipeline:8,draftMode:'fixed'},counts:[9,9,10]},
  {name:'resident MXFP4 defaults to fixed-4, reuses seven slots across policies and places by 16-row timings',
    rows:16,depth:16,options:{pipeline:'auto'},counts:[9,13,6]},
  {name:'a resident session that sends ahead changes its pattern or runs another policy between requests',
    rows:16,depth:16,options:{pipeline:'auto',draftMode:'ahead'},counts:[9,13,6]}
]) test(name,async t=>{
  const mode=options.draftMode??'adaptive';
  const policies=mode==='adaptive'?['fixed-4','marginal',undefined,'fixed-4']:mode==='ahead'?['ahead-1-4','fixed-3','cost','extend',undefined]:[undefined,undefined];
  const root=await mkdtemp(join(tmpdir(),'moenet-resident-')),state=join(root,'server'),client=join(root,'worker');
  const port=await freePort(),log=()=>{},profile='mxfp4',trials=[],opens=[],checks=[];
  const prepare=async (cfg,head,flexible)=>{
    checks.push(cfg.site);
    if(cfg.site==='windows') assert.equal(flexible,true);
    return {reusedBytes:38292870976,verifyMs:15};
  };
  const transfer=async()=>({transferredBytes:0,reusedBytes:0});
  const server=await startServer({state,bind:host,port,profile,'model-dir':join(root,'source')},{log,prepare,probe,sendFiles:transfer,
    pipelineLimit:async()=>extended?128:16,offerWindow:()=>({v:1,rows:2048}),
    async run(args,c){
      assert.equal(c.prefill,extended?1:undefined);
      assert.equal(c.report.joinedBatches,extended?true:undefined);
      opens.push('windows');
      assert.equal(c.warmPrefix,16384);
      assert.deepEqual(c.layerCounts,counts);
      assert.deepEqual([c.rows,c.pipeline,c.draftMode],[rows,depth,mode]);
      if(rows===16) assert.deepEqual(c.placement.devices.slice(1).map(d=>d.layerMs),[1,2]);
      assert.equal(c.capacity,4096);
      for(let task=args;task;task=await c.nextRequest(task.out)){
        trials.push(task['output-tokens']);
        assert.equal(task.policy,policies[trials.length-1]);
        const quality=mode==='ahead'&&trials.length>=3;
        assert.equal(task.extendedHandover,rows===16&&!quality);
        if(quality) {
          assert.equal(task.qualityCase,'ledger');
          assert.equal(task.linkFormat,'int8:bf16');
        }
        assert.deepEqual([task.rows,task.pipeline,task.draftMode],[rows,depth,mode]);
        await send(c.socket,Buffer.from('go'));
        assert.equal(String(await c.read(2)),'ok');
      }
    }});
  t.after(async()=>{await server.close();await rm(root,{recursive:true,maxRetries:3});});
  const hooks={log,prepare,probe,receiveFiles:transfer,offerWindow:()=>({v:1,rows:offeredRows}),async run(args,c){
    opens.push('linux');
    assert.equal(c.prefill,extended?1:undefined);
    assert.equal(c.report.joinedBatches,extended?true:undefined);
    assert.equal(c.warmPrefix,16384);
    assert.deepEqual([c.rows,c.pipeline,c.draftMode],[rows,depth,mode]);
    assert.deepEqual(c.layerCounts,counts);
    assert.equal(c.capacity,4096);
    assert.equal(c.resident,true);
    for(let i=0;i<policies.length;i++){
      assert.equal(String(await c.read(2)),'go');
      await send(c.socket,Buffer.from('ok'));
    }
    assert.equal(await c.read(2,true),null);
  }};
  const signup=joinServer({state:client,profile,join:host,port,pin:server.pin,hostname:'resident-lab',
    'linux-devices':'Vulkan0,Vulkan1','sync-only':true},hooks);
  const {id}=await pending(state,signup,'resident-lab');
  await control(state,{command:'approve',id});
  await limit(signup,deadline);
  const waitFor=async(status,n)=>{
    for(let i=0;i<200;i++){
      const m=(await control(state,{command:'list'})).workers[0];
      if(m.status===status&&(n===undefined||m.requests===n)) return m;
      await pause(20);
    }
    assert.fail('Did not reach '+status);
  };
  await waitFor('offline');
  const opts={state:client,profile,resident:true,'allow-inference':true};
  await assert.rejects(joinServer(opts,hooks),/cache-only/);
  // Reverse the two cards' speeds between batch sizes so stale costs give a different cut.
  const job=joinServer({...opts,'cache-only':true,...(rows===16&&{'layer-ms':'Vulkan0=2:1,Vulkan1=1:2'})},hooks);
  assert.equal((await waitFor('ready')).limits.drafts,7);
  const task={command:'run',tokens:16384,id,outputTokens:256,extendedHandover:rows===16,out:join(root,'a.json')};
  await assert.rejects(control(state,{...task,extendedHandover:true,outputTokens:16}),/more than 16/);
  await assert.rejects(control(state,{...task,outputTokens:4097}),/output/);
  await assert.rejects(control(state,{...task,draftMode:'wrong'}),/adaptive|fixed/);
  await assert.rejects(control(state,{...task,...options,policy:'fixed-8'}),/experiment|seven-slot/);
  await assert.rejects(control(state,{...task,draftMode:'fixed',policy:'fixed-4'}),/seven-slot/);
  await assert.rejects(control(state,{...task,draftMode:'adaptive',policy:'prefix-replay'}),/replay input/);
  const start=await control(state,{...task,...options,...(mode==='ahead'&&{policy:policies[0]})});
  assert.ok(start.endsWith((policies[0]??'fixed')+' drafting'));
  const live=await waitFor('resident',1);
  assert.ok(live.idleUntil>Date.now());
  assert.deepEqual([live.session.rows,live.session.pipeline,live.session.draftMode],[rows,depth,mode]);
  assert.equal(live.session.draftPolicy,policies[0]??'fixed');
  for(const bad of [{tokens:8192},{pipeline:depth===4?2:5},{rows:rows===16?8:16},{warmup:false},{draftMode:mode==='fixed'?'adaptive':'fixed'}])
    await assert.rejects(control(state,{...task,...bad}),/Resident/);
  await control(state,{...task,...(offeredRows===32&&{pipeline:12}),out:join(root,'b.json'),outputTokens:1024,...(policies[1]&&{policy:policies[1]}),...(mode==='ahead'&&{draftMode:'adaptive'})});
  await waitFor('resident',2);
  if(mode==='adaptive') {
    await control(state,{...task,out:join(root,'c.json'),draftMode:'adaptive'});
    assert.equal((await waitFor('resident',3)).session.draftPolicy,'wan-v1');
    await control(state,{...task,out:join(root,'d.json')});
    assert.equal((await waitFor('resident',4)).session.draftPolicy,'fixed-4');
  } else if(mode==='ahead') {
    // Reuse one route for cost, fused extension, then true send-ahead.
    const quality={...task,qualityCase:'ledger',extendedHandover:false,wanFormat:'int8:bf16',lanFormat:'int8:bf16'};
    for(const [index,policy] of policies.entries()) {
      if(index<2) continue;
      await control(state,{...quality,out:join(root,'case-'+index+'.json'),draftMode:policy?'adaptive':'ahead',policy});
      assert.equal((await waitFor('resident',index+1)).session.draftPolicy,policy??'ahead');
    }
  }
  await control(state,{command:'release',id});
  await limit(job,deadline);
  await waitFor('offline');
  assert.deepEqual(trials,policies.map((_,i)=>i===1?1024:256));
  assert.deepEqual(opens.sort(),['linux','windows']);
  assert.deepEqual(checks.sort(),['linux','windows']);
});

for(const tail of [false,true]) test(tail?'a separate tail sync enables resident return changes without changing placement':'residency rechecks memory between requests, moves the split twice and keeps an unchanged cut',async t=>{
  const root=await mkdtemp(join(tmpdir(),'moenet-rebalance-')),state=join(root,'server'),client=join(root,'worker');
  const port=await freePort(),log=()=>{},profile='mxfp4',trials=[],loads=[],seen=[],checks=[],transfers=[];
  const prepare=async (cfg,head,flexible,hasTail)=>{
    if(cfg.site==='linux') assert.equal(hasTail,tail);
    assert.equal(flexible,true);
    const fullCache=cfg.site==='linux';
    return {fullCache,reusedBytes:38292870976+(fullCache?12786216512:0),verifyMs:3,
      async recheck(){checks.push(cfg.site);}};
  };
  const transfer=async(socket,read,dir,verify,progress,options)=>{
    transfers.push(options);
    return {transferredBytes:options.fullCache?12786216512:0,reusedBytes:38292870976};
  };
  // Fresh -> low headroom -> raw unloaded -> stable -> free again -> raw.
  const available=tail?Array(6).fill(25e9):[25e9,100e6,16e9,700e6,10e9,25e9];
  const measure=async cfg=>{
    const freeBytes=available.shift();
    assert.ok(freeBytes);
    return [{id:cfg.windowsDevice,freeBytes,totalBytes:32e9}];
  };
  const serverModes=[],workerModes=[];
  const server=await startServer({state,bind:host,port,profile,'model-dir':join(root,'source')},{log,prepare,probe:measure,sendFiles:transfer,
    async run(args,c){
      serverModes.push(c.returnMode);
      loads.push([c.completed,c.layerCounts,c.transfer?.transferredBytes]);
      for(let task=args;task;){
        trials.push(c.layerCounts);
        await send(c.socket,Buffer.from('ok'));
        assert.equal(String(await c.read(2)),'ok');
        task=await c.nextRequest(task.out);
        if(!task) break;
        await send(c.socket,Buffer.from('re'));
        if(await c.rebalance()) return {reload:true,next:task};
      }
    }});
  t.after(async()=>{await server.close();await rm(root,{recursive:true,maxRetries:3});});
  const hooks={log,prepare,probe,receiveFiles:transfer,async run(args,c){
    workerModes.push(c.returnMode);
    seen.push(c.layerCounts);
    for(;;) {
      const msg=await c.read(2,true);
      if(!msg) return;
      if(String(msg)==='re') {
        if(await c.rebalance()) return {reload:true};
      } else {
        assert.equal(String(msg),'ok');
        await send(c.socket,Buffer.from('ok'));
      }
    }
  }};
  const signup=joinServer({state:client,profile,join:host,port,pin:server.pin,hostname:'movable-lab',
    'linux-devices':'Vulkan0,Vulkan1','sync-only':true},hooks);
  const {id}=await pending(state,signup,'movable-lab');
  await control(state,{command:'approve',id});
  await limit(signup,deadline);
  const waitFor=async(status,n)=>{
    for(let i=0;i<200;i++){
      const m=(await control(state,{command:'list'})).workers[0];
      if(m.status===status&&(n===undefined||m.requests===n)) return m;
      if(m.status==='offline'&&m.last&&!m.last.startsWith('Synchronized')&&status!=='offline')
        assert.fail(m.last);
      await pause(20);
    }
    assert.fail('Did not reach '+status);
  };
  await waitFor('offline');
  const sync={state:client,profile,'sync-only':true,'full-cache':true};
  for(const patch of [{'sync-only':false},{profile:'iq2'},{'cache-only':true},{join:host},{resident:true}])
    await assert.rejects(joinServer({...sync,...patch},hooks),/full-cache/);
  await limit(joinServer(sync,hooks),deadline);
  await waitFor('offline');
  assert.equal(transfers.length,4);
  assert.ok(transfers.slice(0,2).every(opt=>!opt.fullCache));
  assert.ok(transfers.slice(2).every(opt=>opt.fullCache===true&&opt.linuxCount===2&&opt.profile===profile));
  if(tail) {
    await assert.rejects(joinServer({...sync,tail:true},hooks),/--tail/);
    await limit(joinServer({state:client,profile,'sync-only':true,tail:true},hooks),deadline);
    await waitFor('offline');
    assert.equal(transfers.length,6);
    assert.ok(transfers.slice(-2).every(o=>o.tailSync===true&&!o.fullCache));
  }
  const job=joinServer({state:client,profile,resident:true,tail,'allow-inference':true,'cache-only':true},hooks);
  const ready=await waitFor('ready');
  assert.equal(ready.transfer.fullCache,true);
  assert.equal(ready.transfer.transferredBytes,0);
  assert.equal(ready.tail,tail);
  const high=[9,9,10],low=tail?high:[5,11,12];
  const modes=['full','head','head','full'];
  if(tail) await assert.rejects(control(state,{command:'run',tokens:16384,id,pipeline:1,returnMode:'head',out:join(root,'bad.json')}),/pipeline/);
  const expected=[high,low,low,high];
  for(const [i,counts] of expected.entries()) {
    await control(state,{command:'run',tokens:16384,id,outputTokens:256,pipeline:12,...(tail&&{returnMode:modes[i],policy:i===2?'history':'marginal'}),out:join(root,i+'.json')});
    const live=await waitFor('resident',i+1);
    assert.deepEqual(live.layerCounts,counts);
    if(i>0) assert.equal(live.rebalance.reload,i!==2);
    if(tail&&[1,3].includes(i)) assert.equal(live.rebalance.reason,'return-mode');
  }
  await control(state,{command:'release',id});
  await limit(job,deadline);
  await waitFor('offline');
  assert.equal(transfers.length,tail?6:4);
  assert.deepEqual(serverModes,workerModes);
  if(tail) assert.deepEqual(serverModes,['full','head','full']);
  assert.deepEqual(available,[]);
  assert.deepEqual(trials,expected);
  assert.deepEqual(loads,[[0,high,0],[1,low,undefined],[3,high,undefined]]);
  assert.deepEqual(seen,[high,low,high]);
  assert.equal(checks.length,6);
});
