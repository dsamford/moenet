import test from 'node:test';
import assert from 'node:assert/strict';
import childProcess from 'node:child_process';
import {createHash} from 'node:crypto';
import {EventEmitter,once} from 'node:events';
import {mkdtemp,readdir,readFile,rm,writeFile} from 'node:fs/promises';
import {createServer} from 'node:net';
import {tmpdir} from 'node:os';
import {basename,join} from 'node:path';
import {PassThrough} from 'node:stream';
import {setTimeout as pause} from 'node:timers/promises';
import {gpuHello,verifyGpuHello} from '../runtime/wan/chain-protocol.mjs';
import {nativeEnvironment} from '../runtime/wan/gpu-env.mjs';
import {gpuModel} from '../runtime/wan/gpu-model.mjs';
import {confirmNative,isNative,matchNative,nativeFiles,nativeVariables,peerWorkers,resolveWorkers,
  workerChoice,workerLabel,workerSummary} from '../runtime/wan/gpu-native.mjs';
import {routed} from '../runtime/wan/network.mjs';
import {limit,send} from '../runtime/wan/peer.mjs';
import {launch} from '../runtime/wan/transport.mjs';
import {chooseGpuLayout,gpuPlan,siteConfig} from '../tools/gpu-plan.mjs';
import {control,joinServer,startServer} from '../tools/gpu-registration.mjs';
import {describeSite,sessionWorkers} from '../tools/gpu-sites.mjs';

const example=async name=>JSON.parse(await readFile(new URL('../examples/gpu-'+name+'.json',import.meta.url)));
const windows=await example('windows-2gpu'),linux=await example('linux-2gpu');
const both=['Vulkan0','Vulkan1'],hash=c=>c.repeat(64);
const files=async()=>({worker:hash('a'),library:hash('b')});

const amd=(id,deviceId)=>({id,name:'AMD Radeon AI PRO R9700',type:'GPU',deviceId});
const hipCard=(index,deviceId)=>({index,name:'AMD Radeon AI PRO R9700',arch:'gfx1201',driver:'7',paths:['matrix','dot','baseline'],deviceId});
const inventory=(...list)=>({kind:'moenet-native-info-v1',backends:list});
const hip=(...devices)=>({backend:'hip',error:null,devices});
const cuda=(arch,paths,deviceId='00000000:01:00.0')=>
  ({backend:'cuda',error:null,devices:[{index:0,name:'NVIDIA GeForce',arch,driver:'610.10',paths,deviceId}]});
const rtx=[{id:'Vulkan0',name:'NVIDIA GeForce RTX 5090',type:'GPU',deviceId:'0000:01:00.0'}];
const int8Paths=['matrix','dot','baseline'];

test('each site chooses its workers for all local GPUs or card by card',()=>{
  const choose=(backend,experts)=>workerChoice({backend,experts},both);
  const vulkan=both.map(id=>({id,backend:'vulkan'}));
  assert.deepEqual(choose(),vulkan);
  assert.deepEqual(choose('vulkan'),vulkan);
  assert.deepEqual(choose('native'),both.map(id=>({id,backend:'native',experts:'int8'})));
  assert.deepEqual(choose('Vulkan1=native'),[vulkan[0],{id:'Vulkan1',backend:'native',experts:'int8'}]);
  assert.deepEqual(choose('Vulkan0=vulkan,Vulkan1=native','nvfp4'),[vulkan[0],{id:'Vulkan1',backend:'native',experts:'nvfp4'}]);
  assert.deepEqual(choose('native','Vulkan1=nvfp4').map(w=>w.experts),['int8','nvfp4']);
  for(const bad of ['','cuda','Native','Vulkan0','Vulkan2=native','Vulkan0=native,Vulkan0=vulkan','Vulkan0=native=1',true])
    assert.throws(()=>choose(bad),/Expected --backend/);
  for(const bad of ['fp8','','Vulkan0=fp8']) assert.throws(()=>choose('native',bad),/Expected --experts/);
  for(const backend of [undefined,'vulkan']) assert.throws(()=>choose(backend,'int8'),/requires --backend native/);
  assert.throws(()=>choose('Vulkan1=native','Vulkan0=int8'),/on Vulkan0/);
});

test('an old NVIDIA card uses its own library file, and peers see an ordinary CUDA worker',async()=>{
  const cards=[rtx[0],{id:'Vulkan1',name:'Tesla P40',type:'GPU',deviceId:'0000:02:00.0',pciId:'10de:1b38'}];
  const device=(index,arch,paths,deviceId,more)=>({index,name:'NVIDIA',arch,driver:'CUDA 13.0',paths,deviceId,...more});
  const list=(library='cuda_legacy',paths=['dot','baseline'])=>inventory({backend:'cuda',error:null,devices:[
    device(0,'sm_120',int8Paths,'0000:01:00.0'),device(1,'sm_61',paths,'0000:02:00.0',{library})]});
  const choice=workerChoice({backend:'native'},both);
  const workers=matchNative(choice,cards,list());
  assert.deepEqual(workers.map(w=>[w.backend,w.library,w.index,w.path,w.arch]),
    [['cuda',undefined,0,'matrix','sm_120'],['cuda','cuda_legacy',1,'dot','sm_61']]);
  assert.deepEqual(nativeVariables(workers[1]),{MNB_BACKEND:'cuda',MNB_PATH:'dot',MNB_DEVICE:'65535,1'});
  for(const bad of ['cuda','hip','','../cuda',null]) assert.throws(()=>matchNative(choice,cards,list(bad)),/Invalid native GPU inventory for Vulkan1/);
  assert.throws(()=>matchNative(workerChoice({backend:'native',experts:'nvfp4'},both),cards,list()));
  const read=[],resolved=await resolveWorkers({...linux,profile:'mxfp4',backend:'native'},async()=>cards,
    {inventory:async()=>list(),files:async name=>(read.push(name),{worker:hash('a'),library:hash(name==='cuda'?'b':'c')})});
  assert.deepEqual(read,['cuda','cuda_legacy']);
  assert.deepEqual(resolved.map(w=>w.sha256.library),[hash('b'),hash('c')]);
  assert.ok(!JSON.stringify(workerSummary(resolved)).includes('legacy'));
});

test('native devices are joined by PCI address, also for identical cards in another order',()=>{
  const vulkan=[amd('Vulkan0','0000:03:00.0'),amd('Vulkan1','0000:07:00.0')];
  const choice=workerChoice({backend:'native'},both);
  const swapped=inventory(hip(hipCard(0,'0000:07:00.0'),hipCard(1,'0000:03:00.0')));
  const workers=matchNative(choice,vulkan,swapped);
  assert.deepEqual(workers.map(w=>[w.id,w.backend,w.index,w.path]),[['Vulkan0','hip',1,'matrix'],['Vulkan1','hip',0,'matrix']]);
  assert.deepEqual(workers.map(w=>nativeVariables(w)),[
    {MNB_BACKEND:'hip',MNB_PATH:'matrix',MNB_DEVICE:'1'},{MNB_BACKEND:'hip',MNB_PATH:'matrix',MNB_DEVICE:'65535,0'}]);
  // Only a Mac times its paths itself, unless one is fixed.
  const mac={backend:'metal',path:'simd',slots:'0'},fixed={MNB_BACKEND:'metal',MNB_PATH:'simd',MNB_DEVICE:'0'};
  assert.deepEqual(nativeVariables(mac,{}),{...fixed,MNB_OPTIONS:'kernels=measure'});
  assert.deepEqual(nativeVariables(mac,{MOENET_GPU_FIXED_PATH:'1'}),fixed);
  // A card may be missing from the native runtime, or its library may not load.
  const match=info=>()=>matchNative(choice,vulkan,info);
  assert.throws(match(inventory(hip(hipCard(0,'0000:03:00.0')))),/Vulkan1 .*visible to Vulkan but not to a native backend/);
  assert.throws(match(inventory({backend:'hip',error:'library missing, or its GPU runtime is not installed',devices:[]})),
    /hip: library missing/);
  assert.throws(match(inventory(hip())),/hip: no supported device/);
  assert.throws(match(inventory(hip(hipCard(0,null),hipCard(1,null)))),/no PCI address/);
  assert.throws(match(inventory(hip(hipCard(0,'0000:03:00.0'),hipCard(1,'0000:03:00.0')))),/More than one native device/);
  assert.throws(match(inventory({...hip(hipCard(0,'0000:03:00.0'),hipCard(1,'0000:07:00.0')),backend:'cpu'})),/not to a native/);
  assert.throws(()=>matchNative(choice,[amd('Vulkan0',null),vulkan[1]],swapped),/no PCI address for Vulkan0/);
  assert.throws(()=>matchNative(choice,vulkan.slice(1),swapped),/does not list Vulkan0/);
  // The card that stays on Vulkan needs no native device.
  assert.deepEqual(matchNative(workerChoice({backend:'Vulkan0=native'},both),vulkan,
    inventory(hip(hipCard(0,'0000:03:00.0'))))[1],{id:'Vulkan1',backend:'vulkan'});
});

test('NVFP4 needs a device that lists the FP4 path and int8 never selects it',()=>{
  const pick=(experts,...backend)=>matchNative(workerChoice({backend:'native',experts},['Vulkan0']),rtx,inventory(...backend))[0];
  const blackwell=cuda('sm_120',[...int8Paths,'fp4','fp4-mx16','fp4-mx32']);
  assert.equal(pick('nvfp4',blackwell).path,'fp4');
  assert.equal(pick(undefined,blackwell).path,'matrix');
  assert.equal(pick('int8',cuda('sm_120',['fp4','fp4-mx16','dot'])).path,'dot');
  for(const older of [cuda('sm_89',int8Paths),cuda('sm_120',[...int8Paths,'fp4-decoded'])])
    assert.throws(()=>pick('nvfp4',older),/Blackwell GPU with FP4.*--experts int8/);
  assert.throws(()=>matchNative(workerChoice({backend:'native',experts:'nvfp4'},['Vulkan0']),
    [amd('Vulkan0','0000:03:00.0')],inventory(hip(hipCard(0,'0000:03:00.0')))),/gfx1201\) has none/);
  assert.throws(()=>pick('int8',cuda('sm_120',['fp4'])),/No int8 kernel path/);
});

test('a Vulkan site starts no extra program and native files are hashed once per library',async()=>{
  const never=()=>assert.fail('unexpected probe');
  assert.deepEqual(await resolveWorkers(linux,never,{inventory:never,files:never}),both.map(id=>({id,backend:'vulkan'})));
  let hashed=0;
  const workers=await resolveWorkers({...linux,profile:'mxfp4',backend:'native'},async()=>[amd('Vulkan0','0000:03:00.0'),amd('Vulkan1','0000:07:00.0')],
    {inventory:async()=>inventory(hip(hipCard(0,'0000:03:00.0'),hipCard(1,'0000:07:00.0'))),files:async name=>{
      assert.equal(name,'hip');hashed++;return files();}});
  assert.equal(hashed,1);
  assert.deepEqual(workers.map(w=>w.sha256),[await files(),await files()]);
  assert.match(workerLabel(workers[0]),new RegExp('Vulkan0 native hip worker .*path matrix, int8 .*'+hash('b')));
});

test('native workers refuse implicit or explicit IQ2 before GPU probes and enrollment',async t=>{
  const state=await mkdtemp(join(tmpdir(),'moenet-native-profile-'));
  t.after(()=>rm(state,{recursive:true,maxRetries:3}));
  const never=()=>assert.fail('unexpected GPU probe');
  const error=/Native workers require --profile mxfp4/;
  for(const profile of [undefined,'iq2']) {
    const win={...windows,profile,backend:'native'};
    const lin={...linux,profile,backend:'Vulkan1=native'};
    assert.throws(()=>siteConfig(win,16384),error);
    await assert.rejects(resolveWorkers(lin,never,{inventory:never,files:never}),error);
    await assert.rejects(startServer({state,profile,backend:'native'},{resolveLocal:never}),error);
    await assert.rejects(joinServer({state,profile,backend:lin.backend,'linux-devices':both.join(','),
      join:'127.0.0.1',pin:hash('a'),'allow-inference':true},{resolveLocal:never}),error);
    assert.deepEqual(await readdir(state),[]);
    assert.doesNotThrow(()=>siteConfig({...win,backend:'vulkan'},16384));
  }
  assert.doesNotThrow(()=>siteConfig({...linux,profile:'mxfp4-q8',backend:'Vulkan1=native'},16384));
});

test('a release accepts only the native files that its manifest pins',async t=>{
  const bin=await mkdtemp(join(tmpdir(),'moenet-native-files-'));
  t.after(()=>rm(bin,{recursive:true,maxRetries:3}));
  const sha=s=>createHash('sha256').update(s).digest('hex');
  const options={bin,bundle:join(bin,'bundle.json')};
  for(const [platform,worker,library] of [['linux','moenet-segment-native','libmoenet_cuda.so'],
    ['win32','moenet-segment-native.exe','moenet_cuda.dll']]) {
    await assert.rejects(nativeFiles('cuda',{...options,platform}),/Missing native GPU file moenet-segment-native/);
    await writeFile(join(bin,worker),'w');
    await assert.rejects(nativeFiles('cuda',{...options,platform}),new RegExp('Missing native GPU file '+library));
    await writeFile(join(bin,library),'l');
    // A source checkout has no manifest. The report still names the files.
    assert.deepEqual(await nativeFiles('cuda',{...options,platform}),{worker:sha('w'),library:sha('l')});
    const pinned={['bin/'+worker]:sha('w'),['bin/'+library]:sha('l')};
    for(const [changes,error] of [[{}],[{['bin/'+library]:hash('0')},/mismatch/],[{['bin/'+worker]:undefined},/mismatch/]]) {
      await writeFile(options.bundle,JSON.stringify({sha256:{...pinned,...changes}}));
      if(error) await assert.rejects(nativeFiles('cuda',{...options,platform}),error);
      else await nativeFiles('cuda',{...options,platform});
    }
    await rm(options.bundle);
  }
});

const native={id:'Vulkan1',backend:'hip',path:'matrix',experts:'int8',arch:'gfx1201',driver:'7',index:0,slots:'65535,0',
  sha256:{worker:hash('a'),library:hash('b')}};
const announcement='MOENET_GPU_DEVICE Vulkan1 AMD Radeon AI PRO R9700 (native hip 0, path matrix)';

test('the launcher sets the native variables itself and requires the worker to confirm them',async t=>{
  const owner={index:2,device:'Vulkan1',strictGpu:true,blocks:routed.slice(17),segment:true,compact:true,chain:true,
    context:32768,layerCounts:[7,10,11],rows:16,maxDraft:7};
  const logs=[];
  t.mock.method(console,'error',(...x)=>logs.push(x.join(' ')));
  let child,call;
  t.mock.method(childProcess,'spawn',(exe,args,options)=>{
    call={exe,args,env:options.env};
    const proc=Object.assign(new EventEmitter(),{pid:1,stdin:new PassThrough(),stdout:new PassThrough(),stderr:new PassThrough()});
    proc.stdin.on('finish',()=>{proc.stderr.end();proc.emit('close');});
    return child=proc;
  });
  const ready=Buffer.alloc(24);
  ready.write('RDG3');
  ready.writeUInt32LE(owner.blocks.length,4);
  ready.writeUInt32LE(owner.context,8);
  ready[13]=16;ready[14]=7;
  ready.writeBigUInt64LE(1024n,16);
  const old=process.env.MNB_BACKEND;
  process.env.MNB_BACKEND='cpu';
  t.after(()=>{if(old===undefined) delete process.env.MNB_BACKEND;else process.env.MNB_BACKEND=old;});
  const open=options=>launch(owner,'part-3',2,{secondModel:'part-4',...options});

  const worker=open({native});
  assert.match(basename(call.exe),/^moenet-segment-native(\.exe)?$/);
  assert.deepEqual([call.env.MNB_BACKEND,call.env.MNB_PATH,call.env.MNB_DEVICE,call.env.MOENET_STRICT_GPU],
    ['hip','matrix','65535,0','Vulkan1']);
  child.stdout.write(ready);
  await pause(5); // The ready frame may overtake standard error.
  child.stderr.write(announcement+'\n');
  await worker.ready();
  assert.equal(worker.cpuProfile,'native-hip-v1');
  assert.ok(logs.some(l=>l.startsWith('MOENET_GPU_WORKER')&&l.includes(hash('b'))));
  await worker.close();

  for(const line of [undefined,announcement.replace('matrix','baseline'),announcement.replace('hip 0','hip 1'),
    'MOENET_GPU_DEVICE Vulkan1 AMD Radeon AI PRO R9700']) {
    const wrong=open({native});
    if(line) child.stderr.write(line+'\n');
    else child.stderr.end();
    child.stdout.write(ready);
    await assert.rejects(wrong.ready(),/did not confirm native hip device 0 with path matrix/);
    await wrong.close();
  }

  // The worker counts only the cards that it sees, so it reports its own as 0.
  const second=open({native:{...native,index:1,slots:'65535,1',pci:'0000:07:00.0'},view:{visible:'GPU-0a',index:new Map([['0000:07:00.0',0]])}});
  assert.deepEqual([call.env.HIP_VISIBLE_DEVICES,call.env.MNB_DEVICE],['GPU-0a','65535,0']);
  child.stderr.write(announcement+'\n');
  child.stdout.write(ready);
  await second.ready();
  await second.close();

  // Without a native choice nothing about the Vulkan worker changes.
  const plain=open({});
  assert.match(basename(call.exe),/^moenet-segment(\.exe)?$/);
  assert.ok(!Object.keys(call.env).some(k=>k.startsWith('MNB_')));
  child.stdout.write(ready);
  await plain.ready();
  assert.equal(plain.cpuProfile,'vulkan-strict-v1');
  await plain.close();
  assert.throws(()=>confirmNative(announcement,'Vulkan0',native));
  assert.ok(!('MNB_PATH' in nativeEnvironment('Vulkan0',{MNB_PATH:'baseline'},'linux')));
});

test('the planner reserves the larger native state on exactly the native cards',()=>{
  const plan=(natives,returnHead)=>{
    const {sites}=gpuPlan(16384,2,'mxfp4',[9,9,10],16,16,'adaptive',returnHead,natives);
    return [...sites.windows.gpus,...sites.linux.gpus];
  };
  const base=plan();
  assert.deepEqual(plan([false,false,false]),base);
  assert.ok(base.every(g=>!('runtimeBytes' in g)));
  // 7 rollback positions and 16 rows: 8,902,656 instead of 2,910,720 bytes per recurrent block.
  const extra=8902656-2910720;
  const attention=new Set([3,7,12,17,22,27,32,36]);
  for(const [i,g] of plan([true,true,true]).entries()) {
    const first=g.routedBlocks[0],end=routed[routed.indexOf(g.routedBlocks.at(-1))+1]??38;
    const recurrent=end-first-g.routedBlocks.filter(b=>attention.has(b)).length;
    assert.equal(g.targetStateBytes-base[i].targetStateBytes,recurrent*extra);
    assert.equal(g.weightFileBytes,base[i].weightFileBytes);
    // The runtime reserve counts toward the card's need, not toward the weights.
    assert.equal(g.runtimeBytes,805306368);
    assert.equal(g.estimatedVramBytes-base[i].estimatedVramBytes,recurrent*extra+805306368);
  }
  assert.equal(plan([false,true,false]).filter((g,i)=>g.targetStateBytes===base[i].targetStateBytes).length,2);
  const tail=plan(undefined,true),nativeTail=plan([false,false,true],true);
  assert.equal(nativeTail[2].targetStateBytes-tail[2].targetStateBytes,
    plan([false,false,true])[2].targetStateBytes-base[2].targetStateBytes+2*extra);

  const layout=worker=>chooseGpuLayout({tokens:16384,profile:'mxfp4',flexible:true,
    devices:['Vulkan0',...both].map(id=>({id,freeBytes:30e9,...(worker&&{worker:{id,...worker}})}))});
  const hipLayout=layout({backend:'hip'}),vulkan=layout({backend:'vulkan'});
  assert.deepEqual(hipLayout.devices.map(d=>d.worker.backend),['hip','hip','hip']);
  assert.deepEqual(hipLayout.layerCounts,vulkan.layerCounts);
  const need=l=>l.devices.map(d=>d.estimatedVramBytes);
  assert.ok(need(hipLayout).every((n,i)=>n>need(vulkan)[i]));
  assert.deepEqual(need(layout()),need(vulkan));
});

test('site files carry the local choice only and the handshake does not depend on it',async()=>{
  const {layout}=JSON.parse(await readFile(new URL('../results/paired-direct.json',import.meta.url)));
  const profile='mxfp4',model=gpuModel(profile),manifest={...layout,modelSha256:model.sha256,modelBytes:model.bytes};
  const plain=siteConfig({...windows,profile},16384).owners;
  const chosen=siteConfig({...windows,profile,backend:'native',experts:'nvfp4'},16384).owners;
  assert.deepEqual(chosen,plain);
  verifyGpuHello(gpuHello(manifest,chosen),manifest,siteConfig({...linux,profile},16384).owners);
  verifyGpuHello(gpuHello(manifest,plain),manifest,siteConfig({...linux,profile,backend:'Vulkan1=native'},16384).owners);
  assert.throws(()=>siteConfig({...linux,backend:'Vulkan2=native'},16384),/--backend/);
  assert.throws(()=>siteConfig({...windows,experts:'nvfp4'},16384),/requires --backend native/);
  const roles=describeSite({...linux,profile,backend:'Vulkan1=native'},16384).roles;
  assert.deepEqual(roles.map(r=>[r.worker,r.backend,r.experts]),[['w0',undefined,undefined],['w1',undefined,undefined],['w2','native','int8']]);
});

test('peer announcements are optional, ordered and limited to known fields',()=>{
  const summary=workerSummary(native);
  assert.deepEqual(Object.keys(summary).sort(),['arch','backend','driver','experts','id','path','sha256']);
  assert.deepEqual(peerWorkers(undefined,both).map(w=>w.backend),['unreported','unreported']);
  const list=[{id:'Vulkan0',backend:'vulkan',extra:'dropped'},{...summary,extra:'dropped'}];
  assert.throws(()=>peerWorkers(list,both,'iq2'),/Native workers require --profile mxfp4/);
  const parsed=peerWorkers(list,both,'mxfp4');
  assert.deepEqual(parsed,[{id:'Vulkan0',backend:'vulkan'},summary]);
  assert.deepEqual(parsed.map(isNative),[false,true]);
  for(const patch of [{id:'Vulkan0'},{backend:'cpu'},{backend:'native'},{path:''},{path:'a\nb'},{experts:'fp8'},{arch:1},
    {sha256:{worker:hash('a')}},{sha256:undefined},{driver:undefined}])
    assert.throws(()=>peerWorkers([list[0],{...summary,...patch}],both,'mxfp4'));
  for(const bad of [[],list.slice(1),list.toReversed(),'native',null]) assert.throws(()=>peerWorkers(bad,both,'mxfp4'));
  assert.deepEqual(sessionWorkers([{id:'Vulkan0',backend:'vulkan'}],parsed).map(w=>[w.index,w.site,w.device,w.backend]),
    [[0,'windows','Vulkan0','vulkan'],[1,'linux','Vulkan0','vulkan'],[2,'linux','Vulkan1','hip']]);
});

const host='127.0.0.1',deadline=15000;
async function freePort() {
  const s=createServer().listen(0,host);
  await once(s,'listening');
  const {port}=s.address();
  await new Promise(done=>s.close(done));
  return port;
}

// Real mTLS sessions with the model work replaced. Each side sees its own
// choice, the coordinator records both, and older peers keep working.
test('registered sites run any mix of workers and announce what runs',async t=>{
  const root=await mkdtemp(join(tmpdir(),'moenet-mixed-')),state=join(root,'server'),client=join(root,'worker');
  let server;
  t.after(async()=>{await server?.close();await rm(root,{recursive:true,maxRetries:3});});
  const profile='mxfp4',port=await freePort(),sessions=[],workerLog=[],resolved=[],tested=[];
  const probe=async cfg=>(cfg.site==='windows'?[cfg.windowsDevice]:cfg.linuxDevices).map(id=>({id,freeBytes:32*2**30}));
  const prepare=async()=>({reusedBytes:38292870976,verifyMs:1});
  const transfer=async()=>({transferredBytes:0,reusedBytes:0});
  const resolveLocal=config=>{
    resolved.push(config.site);
    const win=config.site==='windows';
    return resolveWorkers(config,async()=>win?rtx:[amd('Vulkan0','0000:03:00.0'),amd('Vulkan1','0000:07:00.0')],{files,
      inventory:async()=>inventory(win?cuda('sm_120',[...int8Paths,'fp4']):hip(hipCard(0,'0000:07:00.0'),hipCard(1,'0000:03:00.0')))});
  };
  const testLocal=async(workers,file)=>{
    tested.push(file.startsWith(state)?'server':'worker');
    return workers.map(w=>isNative(w)?{...w,tested:'here'}:w);
  };
  const timed=[];
  const time=async w=>{
    timed.push([w.backend,w.path,w.pci]);
    return w.backend==='cuda'?{ms8:0.8,ms16:1}:{ms8:1.3,ms16:1.6};
  };
  const start=async(opts={})=>{
    await server?.close();
    server=await startServer({state,bind:host,port,profile,'model-dir':join(root,'source'),...opts},{log(){},prepare,probe,resolveLocal,testLocal,time,sendFiles:transfer,
      async run(args,c){
        sessions.push(c);
        assert.ok(!/backend|experts/.test(await readFile(args.config,'utf8')),'the choice is not saved');
        await send(c.socket,Buffer.from('ok'));
        assert.equal(String(await c.read(2)),'ok');
      }});
  };
  const hooks={log:line=>workerLog.push(line),prepare,probe,resolveLocal,testLocal,time,receiveFiles:transfer,async run(args,c){
    sessions.push(c);
    assert.ok(!/backend|experts/.test(await readFile(args.config,'utf8')));
    assert.equal(String(await c.read(2)),'ok');
    await send(c.socket,Buffer.from('ok'));
  }};
  const poll=async check=>{
    for(let i=0;i<300;i++) {
      const list=await control(state,{command:'list'});
      if(check(list)) return list;
      await pause(20);
    }
    assert.fail('Timed out');
  };
  await start();
  const signup=joinServer({state:client,profile,join:host,port,pin:server.pin,hostname:'mixed-lab','linux-devices':both.join(','),'sync-only':true},hooks);
  const {pending:[{id}]}=await poll(l=>l.pending.length);
  await control(state,{command:'approve',id});
  await limit(signup,deadline);
  assert.deepEqual(resolved,['windows'],'syncing needs no GPU');
  assert.deepEqual(tested.splice(0),['server']);
  await poll(l=>l.workers[0].status==='offline');

  let n=0;
  for(const [win,lin,expected] of [
    [{},{backend:'native'},['vulkan','hip','hip']],
    [{backend:'native',experts:'nvfp4'},{},['cuda','vulkan','vulkan']],
    [{backend:'native'},{backend:'Vulkan1=native'},['cuda','vulkan','hip']],
    [{backend:'native'},{backend:'native'},['cuda','hip','hip']]
  ]) {
    await start(win);
    const job=joinServer({state:client,profile,'allow-inference':true,'cache-only':true,...lin},hooks);
    const list=await poll(l=>l.workers[0].status==='ready');
    assert.deepEqual([...list.gpuWorkers,...list.workers[0].gpuWorkers].map(w=>w.backend),expected);
    assert.deepEqual([...list.gpuWorkers,...list.workers[0].gpuWorkers].map(w=>w.tested),expected.map(b=>b==='vulkan'?undefined:'here'));
    assert.deepEqual(tested.splice(0),['server','worker']);
    await control(state,{command:'run',id,tokens:16384,out:join(root,n+++'.json')});
    await limit(job,deadline);
    await poll(l=>l.workers[0].status==='offline');
    const found=sessions.splice(0);
    const windowsSide=found.find(c=>c.peerWorkers),linuxSide=found.find(c=>!c.peerWorkers);
    assert.deepEqual(windowsSide.choice,win);
    assert.deepEqual(linuxSide.choice,lin);
    assert.deepEqual(windowsSide.peerWorkers,linuxSide.workers);
    assert.deepEqual(windowsSide.placement.devices.map(d=>d.worker.backend),expected);
    if(expected.join()==='cuda,hip,hip') {
      assert.deepEqual(list.layerTiming,{source:'auto',value:'Vulkan0=0.8:1'});
      assert.deepEqual(windowsSide.placement.devices.map(d=>d.layerMs),[1,1.6,1.6]);
      assert.equal(timed.length,4,'two HIP devices and two CUDA paths are each timed once');
    }
    if(win.experts) assert.deepEqual([windowsSide.workers[0].path,windowsSide.workers[0].experts],['fp4','nvfp4']);
    assert.equal(workerLog.some(l=>l.includes('Vulkan1 native hip worker')&&l.includes(hash('b'))),expected[2]==='hip');
    workerLog.length=0;
  }

  await start({backend:'native','layer-ms':'Vulkan0=2:3'});
  assert.deepEqual((await control(state,{command:'list'})).layerTiming,{source:'override',value:'Vulkan0=2:3'});
  assert.equal(timed.length,4);

  // A refused choice stops the site before it connects.
  await assert.rejects(joinServer({state:client,profile,'allow-inference':true,'cache-only':true,backend:'native',experts:'nvfp4'},hooks),/Blackwell/);
  await assert.rejects(joinServer({state:client,profile,'sync-only':true,backend:'cuda'},hooks),/Expected --backend/);
  // So does a failed self-test, on either site.
  const failing={testLocal:async()=>{throw Error('Self-test failed on Vulkan0');}};
  await assert.rejects(joinServer({state:client,profile,'allow-inference':true,'cache-only':true,backend:'native'},{...hooks,...failing}),/Self-test failed/);
  assert.equal((await control(state,{command:'list'})).workers[0].status,'offline');
  await assert.rejects(startServer({state:join(root,'other'),bind:host,port:await freePort(),profile,backend:'native'},{log(){},resolveLocal,...failing}),/Self-test failed/);

  await t.test('a worker that announces nothing is recorded as unreported',async t=>{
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
    // The same fields as alpha.11 sends.
    await put({id,allowInference:true,syncOnly:false,profile,routing:1,sessionVersion:2,resident:false,rebalance:0,
      fullSync:false,tail:false,batch:{rows:16,depth:16,drafts:7}});
    assert.equal((await get()).accepted,true);
    await put({cached:true,reusedBytes:38292870976,verifyMs:1,fullCache:false,tail:false});
    assert.equal((await get()).ready,true);
    await poll(l=>l.workers[0].status==='ready');
    await control(state,{command:'run',id,tokens:16384,out:join(root,'old.json')});
    assert.equal((await get()).tokens,16384);
    await put({devices:await probe(linux)});
    // The assignment for an older worker has no new field.
    assert.deepEqual(Object.keys(await get()),['layerCounts']);
    assert.equal(String(await limit(read(2),deadline)),'ok');
    await send(socket,Buffer.from('ok'));
    await poll(l=>l.workers[0].status==='offline');
    assert.deepEqual(sessions.splice(0)[0].peerWorkers.map(w=>w.backend),['unreported','unreported']);
  });
});
