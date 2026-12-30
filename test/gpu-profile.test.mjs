import test from 'node:test';
import assert from 'node:assert/strict';
import {once} from 'node:events';
import {mkdtemp,readFile,rm} from 'node:fs/promises';
import {createServer} from 'node:net';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {setTimeout as pause} from 'node:timers/promises';
import {gpuHello,verifyGpuHello,validateGroups} from '../runtime/wan/chain-protocol.mjs';
import {mtp} from '../runtime/wan/decoder.mjs';
import {gpuModel,gpuProfiles,headByModel,nativeExperts,targetByHash} from '../runtime/wan/gpu-model.mjs';
import {checkLayout} from '../runtime/wan/gpu-transfer.mjs';
import {limit,send} from '../runtime/wan/peer.mjs';
import {chooseGpuLayout,gpuPlan,siteConfig} from '../tools/gpu-plan.mjs';
import {control,joinServer,startServer} from '../tools/gpu-registration.mjs';

const [iq2,mxfp4,q8]=['iq2','mxfp4','mxfp4-q8'].map(gpuModel);
const example=async name=>JSON.parse(await readFile(new URL('../examples/gpu-'+name+'.json',import.meta.url)));

test('every profile pins its own files, head and tail',()=>{
  assert.deepEqual(gpuProfiles,['iq2','mxfp4','mxfp4-q8']);
  assert.equal(gpuModel().id,'iq2');
  assert.throws(()=>gpuModel('mxfp4q8'),/Expected model profile iq2, mxfp4, mxfp4-q8/);
  assert.deepEqual(gpuProfiles.map(nativeExperts),[false,true,true]);
  // No two targets share a pin, except the head of the two public ones.
  const pins=[iq2,mxfp4,q8].flatMap(m=>[m.sha256,...m.files.map(f=>f[1]),...(m.tail?[m.tail.sha256]:[])]);
  assert.equal(new Set(pins).size,pins.length);
  assert.ok(pins.every(p=>/^[a-f0-9]{64}$/.test(p)));
  assert.equal(iq2.head,mxfp4.head);
  assert.deepEqual([mtp.sha256,mtp.bytes],[mxfp4.head.sha256,mxfp4.head.bytes]);
  assert.notEqual(q8.head.sha256,mxfp4.head.sha256);
  assert.notEqual(q8.tail.file,mxfp4.tail.file);
  for(const m of [iq2,mxfp4,q8]) {
    assert.equal(targetByHash(m.sha256),m);
    assert.equal(headByModel(m.sha256),m.head);
  }
  assert.deepEqual(q8.files.slice(1).map(f=>f[0]),mxfp4.files.slice(1).map(f=>f[0]),'routed layers have the same sizes');
});

test('the planner charges the larger spine and head to the coordinator only',()=>{
  const plan=(profile,head)=>gpuPlan(16384,2,profile,[9,9,10],16,16,'adaptive',head);
  for(const head of [false,true]) {
    const a=plan('mxfp4',head).sites,b=plan('mxfp4-q8',head).sites;
    // token_embd stays BF16 in the target and in the head: 2 x 754,974,720 bytes.
    assert.equal(b.windows.weightFileBytes-a.windows.weightFileBytes,1509949440);
    assert.deepEqual(b.linux,a.linux);
    assert.ok(b.windows.files.includes('mtp.gguf')&&!a.windows.files.includes('mtp.gguf'));
  }
  assert.equal(plan('mxfp4-q8',true).modelSha256,q8.sha256);
  assert.throws(()=>gpuPlan(16384,2,'iq2',undefined,16,16,'adaptive',true),/Head return requires MXFP4/);
  const choose=(profile,freeBytes)=>chooseGpuLayout({tokens:16384,profile,flexible:true,
    devices:[{id:'Vulkan0',freeBytes},...['Vulkan0','Vulkan1'].map(id=>({id,freeBytes:32*2**30}))]});
  const need=choose('mxfp4',32*2**30).devices[0].estimatedVramBytes;
  assert.deepEqual(choose('mxfp4',need).layerCounts,[9,9,10]);
  // The same free memory leaves less room for routed layers.
  assert.ok(choose('mxfp4-q8',need).layerCounts[0]<9);
  assert.deepEqual(choose('mxfp4-q8',need+1509949440).layerCounts,[9,9,10]);
});

test('sites with different profiles cannot open a session',async()=>{
  const [w,l]=[await example('windows-2gpu'),await example('linux-2gpu')];
  const {layout}=JSON.parse(await readFile(new URL('../results/paired-direct.json',import.meta.url)));
  const manifest=m=>({...layout,modelSha256:m.sha256,modelBytes:m.bytes});
  const owners=(site,profile)=>siteConfig({...site,profile},16384,16,{returnHead:true,depth:5}).owners;
  const hello=gpuHello(manifest(q8),owners(w,'mxfp4-q8'));
  verifyGpuHello(hello,manifest(q8),owners(l,'mxfp4-q8'));
  assert.throws(()=>verifyGpuHello(hello,manifest(mxfp4),owners(l,'mxfp4')));
  validateGroups(owners(w,'mxfp4-q8'),'mxfp4-q8');
  assert.throws(()=>validateGroups(owners(w,'mxfp4-q8'),'iq2'));
});

test('model files of another profile are named in the refusal',()=>{
  const files={modelSha256:q8.sha256,modelBytes:q8.bytes};
  assert.throws(()=>checkLayout(files,undefined,'mxfp4'),/belong to --profile mxfp4-q8, not mxfp4/);
  assert.throws(()=>checkLayout({...files,modelSha256:mxfp4.sha256},undefined,'mxfp4-q8'),/belong to --profile mxfp4, not/);
  assert.throws(()=>checkLayout({...files,modelSha256:'0'.repeat(64)},undefined,'mxfp4'),/Unknown layout/);
});

test('registration keeps one cache per profile and names both sides of a mismatch',async t=>{
  const root=await mkdtemp(join(tmpdir(),'moenet-profile-')),state=join(root,'server'),client=join(root,'worker');
  let server;
  t.after(async()=>{await server?.close();await rm(root,{recursive:true,maxRetries:3});});
  const s=createServer().listen(0,'127.0.0.1');
  await once(s,'listening');
  const {port}=s.address();
  await new Promise(done=>s.close(done));
  const devices='Vulkan0,Vulkan1',heads=[],dirs=[],tails=[];
  const transfer=async(...args)=>{const o=args.at(-1);if(o?.tailSync) tails.push(o.profile);return {transferredBytes:0,reusedBytes:0};};
  const start=async profile=>{
    await server?.close();
    server=await startServer({state,bind:'127.0.0.1',port,profile},{modelRoot:join(root,'phase0'),log(){},sendFiles:transfer,
      prepare:async(cfg,head)=>{heads.push([cfg.head,head.sha256]);return {reusedBytes:38292870976,verifyMs:1};},
      probe:async()=>[{id:'Vulkan0',freeBytes:32*2**30}],
      async run(args,c) {await send(c.socket,Buffer.from('ok'));await c.read(2);}});
  };
  const hooks={log(){},receiveFiles:transfer,resolveLocal:async c=>c.linuxDevices.map(id=>({id,backend:'vulkan'})),
    prepare:async cfg=>{dirs.push(cfg.dir);return {reusedBytes:38292870976,verifyMs:1};},
    probe:async()=>['Vulkan0','Vulkan1'].map(id=>({id,freeBytes:32*2**30})),
    async run(args,c) {await c.read(2);await send(c.socket,Buffer.from('ok'));}};
  const poll=async check=>{
    for(let i=0;i<300;i++) {
      const list=await control(state,{command:'list'});
      if(check(list)) return list;
      await pause(20);
    }
    assert.fail('Timed out');
  };
  await start('mxfp4');
  const signup=joinServer({state:client,profile:'mxfp4',join:'127.0.0.1',port,pin:server.pin,'linux-devices':devices,'sync-only':true},hooks);
  const {pending:[{id}]}=await poll(l=>l.pending.length);
  await control(state,{command:'approve',id});
  await limit(signup,15000);
  const offline=()=>poll(l=>l.workers[0].status==='offline');
  await offline();

  const worker=(profile,extra={})=>joinServer({state:client,profile,'allow-inference':true,'cache-only':true,...extra},hooks);
  await assert.rejects(worker('mxfp4-q8'),/Profile mismatch/);
  assert.match((await offline()).workers[0].last,/--profile mxfp4$/);
  await start('mxfp4-q8');
  await assert.rejects(worker('mxfp4'),/Profile mismatch/);
  await offline();

  for(const [i,profile] of ['mxfp4-q8','mxfp4'].entries()) {
    if(i) await start(profile);
    await limit(joinServer({state:client,profile,'sync-only':true,tail:true},hooks),15000);
    await offline();
    const job=worker(profile);
    await poll(l=>l.workers[0].status==='ready');
    await control(state,{command:'run',id,tokens:16384,out:join(root,i+'.json')});
    await limit(job,15000);
    await offline();
  }
  // Both ends of each tail sync used the session's own profile.
  assert.deepEqual(tails,['mxfp4-q8','mxfp4-q8','mxfp4','mxfp4']);
  assert.deepEqual(dirs,[join(client,'chain4-mxfp4-q8'),join(client,'chain4-mxfp4')]);
  assert.deepEqual(heads.map(h=>h[1]),[q8.head.sha256,mxfp4.head.sha256]);
  assert.match(heads[0][0],/chain4-mxfp4-q8.mtp\.gguf$/);
  assert.match(heads[1][0],/models.mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4\.gguf$/);
  for(const other of ['chain4','chain4-mxfp4'])
    await assert.rejects(worker('mxfp4-q8',{'model-dir':join(client,other)}),/requires a separate --model-dir/);
});
