import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,readFile,rm,stat,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {nativeLaunchGuard,sameWorkers} from '../tools/gpu-sites.mjs';
import {hasPassed} from '../runtime/wan/gpu-cards.mjs';
import {peerWorkers,resolveWorkers,workerLabel,workerSummary} from '../runtime/wan/gpu-native.mjs';
import {selfTest,systemDriver,testCards,testVulkan} from '../runtime/wan/gpu-selftest.mjs';

const hash=c=>c.repeat(64),files=async()=>({worker:hash('a'),library:hash('b')});
const site=linuxDevices=>({site:'linux',profile:'mxfp4',linuxDevices,backend:'native'});
// Cards that nobody has entered anywhere, one for each library.
const unknown=[
  {id:'Vulkan0',name:'AMD Radeon RX 9999',type:'GPU',pciId:'1002:9999',deviceId:'0000:01:00.0',native:['hip','gfx1200','HIP 7.20',['dot','baseline']]},
  {id:'Vulkan1',name:'NVIDIA GeForce RTX 3099 Laptop GPU',type:'GPU',pciId:'10de:9999',deviceId:'0000:02:00.0',driverVersion:'610.57.04',native:['cuda','sm_86','CUDA 13.3',['matrix','dot','baseline']]},
  {id:'Vulkan2',name:'Intel(R) Arc(TM) A999',type:'GPU',pciId:'8086:9999',deviceId:'0000:03:00.0',native:['sycl','intel_gpu_dg2_g10','1.18.1',['matrix','baseline']]}];
const inventory=async()=>({kind:'moenet-native-info-v1',backends:unknown.map(({name,deviceId,native:[backend,arch,driver,paths]})=>
  ({backend,error:null,devices:[{index:0,name,arch,driver,paths,deviceId}]}))});
const resolve=()=>resolveWorkers(site(unknown.map(g=>g.id)),async()=>unknown,{inventory,files});

async function store(t) {
  const dir=await mkdtemp(join(tmpdir(),'moenet-selftest-'));
  t.after(()=>rm(dir,{recursive:true,maxRetries:3}));
  return join(dir,'self-test.local.json');
}

test('an unknown card of every library is accepted after one self-test, and timed',async t=>{
  const file=await store(t),workers=await resolve(),tested=[],lines=[];
  assert.deepEqual(workers.map(w=>[w.backend,w.arch,w.path]),[['hip','gfx1200','dot'],['cuda','sm_86','matrix'],['sycl','intel_gpu_dg2_g10','matrix']]);
  const hooks={test:async w=>{tested.push(w.id);return 146;},files:async()=>({check:hash('c'),reference:hash('d')}),driver:async()=>'linux 7',log:l=>lines.push(l)};
  const first=await testCards(workers,file,hooks);
  assert.deepEqual([tested.length,...first.map(w=>w.tested)],[3,'here','here','here']);
  assert.match(lines[0],/Testing Vulkan0 \(AMD Radeon RX 9999, hip gfx1200\).*at full size.*once for each card, driver and library.*stops after 30 minutes/);
  assert.match(workerLabel(first[1]),/, self-tested here$/);
  // Windows inherits ACLs from the private state directory, not POSIX mode bits.
  if(process.platform!=='win32') assert.equal((await stat(file)).mode&0o077,0);
  const again=async(change={},patch={})=>{
    tested.length=0;
    await testCards(workers.map(w=>w.id==='Vulkan1'?{...w,...change}:w),file,{...hooks,...patch});
    return tested.join();
  };
  assert.equal(await again(),'');
  // Each part of the combination counts, and an older pass never comes back.
  for(const change of [{driver:'CUDA 13.4'},{path:'dot'},{pciId:'10de:9998'},{sha256:{worker:hash('a'),library:hash('e')}},{sha256:{worker:hash('e'),library:hash('b')}},
    {driver:'CUDA 13.3',arch:'sm_89'}]) {
    assert.equal(await again(change),'Vulkan1',JSON.stringify(change));
    assert.equal(await again(change),'');
  }
  assert.equal(await again(),'Vulkan1');
  assert.equal(await again({},{driver:async()=>'linux 8'}),'Vulkan0,Vulkan1,Vulkan2');
  assert.equal(await again({},{files:async()=>({check:hash('c'),reference:hash('f')})}),'Vulkan0,Vulkan1,Vulkan2');
  // Without time for the test an unknown card is only named. A small model never counts.
  await again();
  const {passed}=JSON.parse(await readFile(file,'utf8'));
  await writeFile(file,JSON.stringify({passed:passed.map(p=>p.identity.path==='dot'?{...p,size:'small'}:p)}));
  tested.length=0;
  await assert.rejects(testCards(workers,file,{...hooks,mayTest:false}),/Vulkan0 \(AMD Radeon RX 9999, hip gfx1200\) has not passed.*start it again/);
  assert.equal((await testCards(workers.slice(1),file,{...hooks,mayTest:false})).length,2);
  assert.equal(tested.length,0);
  assert.equal(await again(),'Vulkan0');
  for(const broken of ['','{}','{"passed":[null,1,{}]}']) {
    await writeFile(file,broken);
    assert.equal(await again(),'Vulkan0,Vulkan1,Vulkan2');
    assert.equal(await again(),'');
  }
});

test('a native launch rechecks the private binding and cached proof without retesting',async t=>{
  const file=await store(t),[,w]=await resolve();
  const hooks={test:async()=>146,files:async()=>({check:hash('c'),reference:hash('d')}),log(){}};
  const registered=await testCards([w],file,hooks);
  const guard=(start,current=w)=>nativeLaunchGuard(start,file,async()=>[current],(workers,path,options)=>{
    assert.equal(options.mayTest,false);
    return testCards(workers,path,{...hooks,...options,test:async()=>assert.fail('must not rerun a live GPU test')});
  });
  const natives={[w.id]:w};
  await guard(registered)({},natives);
  for(const change of [{pci:'0000:09:00.0'},{pciId:'10de:9998'},{driverVersion:'611.00'},{index:2,slots:'65535,2'}]) {
    const other={...w,...change};
    assert.deepEqual(workerSummary(other),workerSummary(w));
    await assert.rejects(guard(registered,other)({},{[w.id]:other}),/changed since this site connected/);
    await assert.rejects(guard(registered,other)({},natives),/changed since preflight/);
  }
  // A pool has no fixed registration. Its current card still needs a local pass.
  await guard(undefined)({},natives);
  await writeFile(file,'{}');
  for(const start of [registered,undefined]) await assert.rejects(guard(start)({},natives),/has not passed/);
});

test('a failed self-test refuses the card and is never kept',async t=>{
  const file=await store(t),workers=(await resolve()).slice(1,2);
  const hooks={files:async()=>({check:hash('c'),reference:hash('d')}),driver:async()=>'x',log(){}};
  for(let i=0;i<2;i++) await assert.rejects(testCards(workers,file,{...hooks,test:async()=>{throw Error('Self-test failed on Vulkan1');}}),/Self-test failed/);
  await assert.rejects(readFile(file),/ENOENT/);
  const calls=[],small='path matrix\nPASSED: 0 of 146 checks failed\n',full='path matrix\nPASSED: 0 of 143 checks failed\n';
  // `size` is the run that gives this output. The small model passes before it.
  const run=(stdout,error,size='small')=>{
    calls.length=0;
    return selfTest(workers[0],{bin:'/x',platform:'linux',run:async(_exe,a,{timeout})=>{
      calls.push(a);
      assert.ok(timeout>0&&timeout<=1800000);
      if(size==='full'&&a.includes('--small')) return {stdout:small};
      if(error) throw Object.assign(Error('exit'),error,{stdout});
      return {stdout};
    }});
  };
  assert.equal(await run(full,undefined,'full'),289);
  const args=['--backend','cuda','--path','matrix','--device','0'];
  assert.deepEqual(calls,[[...args,'--small','--no-speed'],[...args,'--no-speed']]);
  await assert.rejects(run('path matrix\n  block 3: 1.2e-01, limit 1e-03 FAIL\nFAILED: 1 of 146 checks failed\n',{code:2}),
    /Self-test failed on Vulkan1 \(NVIDIA.*small model.*not used. block 3: 1.2e-01, limit 1e-03 FAIL \| FAILED: 1 of 146.*Repeat it with moenet-native-check --backend cuda.*--small/);
  assert.equal(calls.length,1,'the full size is not needed any more');
  // An error in a part that the small model never runs.
  await assert.rejects(run('  step select 2.0e-01 FAIL\nFAILED: 1 of 143 checks failed\n',{code:2},'full'),/model of full size.*not used. step select.*--device 0 --no-speed$/);
  // Only the exact last line of a clean exit is a pass.
  for(const size of ['small','full']) for(const [out,error] of [['',undefined],['PASSED: 0 of 0 checks failed\n',undefined],['PASSED: 0 of 146 checks failed\nmore\n',undefined],
    ['PASSED: 0 of 146 checks failed\n',{code:'SIGSEGV'}],['',{code:'ENOENT'}],['path\n',{killed:true}]])
    await assert.rejects(run(out,error,size),error?.killed?/no result after 1800 s/:/Self-test failed/);
});

test('a self-test that never ends is given up',async()=>{
  const [w]=await resolve(),started=Date.now();
  await assert.rejects(selfTest(w,{bin:'/x',limitMs:1,run:()=>new Promise(()=>{})}),/no result after 0.001 s/);
  assert.ok(Date.now()-started<10000);
});

test('only the chip, driver version and library that ran sessions skip the self-test',async t=>{
  const gpu={id:'Vulkan0',name:'NVIDIA GeForce RTX 4090',type:'GPU',pciId:'10de:2684',backend:'cuda',arch:'sm_89',driver:'CUDA 13.3',path:'matrix',experts:'int8',
    sha256:{worker:hash('a'),library:'a4c3e338c9978f1fbde679ebf5e9d45a66e1089804893c6bad7efc58ad267bc2'}};
  assert.equal(hasPassed(gpu,gpu),true);
  const never=async()=>assert.fail('unexpected test');
  assert.equal((await testCards([gpu],await store(t),{test:never,files:never}))[0].tested,'known');
  for(const change of [{driver:'CUDA 14.0'},{driver:'CUDA 130.1'},{driver:''},{sha256:{library:hash('b')}},{arch:'sm_90'},{backend:'hip'},
    {pciId:'10de:2685'},{pciId:'10de:2c02',arch:'sm_120'}])
    assert.equal(hasPassed({...gpu,...change},{...gpu,...change}),false,JSON.stringify(change));
  // A Vulkan worker and the MI50, which no session has used, get no such mark.
  assert.deepEqual(await testCards([{id:'Vulkan0',backend:'vulkan'}],'/none',{test:never,files:never}),[{id:'Vulkan0',backend:'vulkan'}]);
  assert.equal(hasPassed({pciId:'1002:66a1'},{backend:'hip',arch:'gfx906',driver:'HIP 7.16',sha256:{library:hash('a')}}),false);
});

test('peers exchange the result as an optional word, and nothing else about the test',async()=>{
  const [,w]=await resolve(),sent=workerSummary({...w,tested:'here'});
  assert.deepEqual(Object.keys(sent).sort(),['arch','backend','driver','experts','id','path','sha256','tested']);
  assert.equal(peerWorkers([sent],['Vulkan1'],'mxfp4')[0].tested,'here');
  const {tested,...older}=sent;
  assert.deepEqual(peerWorkers([older],['Vulkan1'],'mxfp4'),[older]);
  for(const bad of ['yes',1,null,'toString',['here'],['known']]) assert.deepEqual(peerWorkers([{...sent,tested:bad}],['Vulkan1'],'mxfp4').map(({tested:t,...x})=>[t,x]),[[undefined,older]]);
});

test('the system driver is named without running a program',async()=>{
  const nv={name:'NVIDIA GeForce'},system=()=>'7.0.0',missing=async()=>{throw Error();};
  assert.equal(await systemDriver({...nv,driverVersion:'610.57'},{platform:'win32',system}),'610.57');
  assert.equal(await systemDriver(nv,{platform:'linux',read:async()=>'610.57.04\n',system}),'module 610.57.04');
  assert.equal(await systemDriver(nv,{platform:'linux',read:missing,system}),'linux 7.0.0');
  assert.equal(await systemDriver({name:'AMD Radeon'},{platform:'linux',read:missing,system}),'linux 7.0.0');
});

test('only a Linux NVIDIA coordinator uses its Vulkan mapping policy for qualification and cache reuse',async t=>{
  const file=await store(t),seen=[],card={id:'Vulkan0',name:'RTX 4090',pciId:'10de:2684'};
  const site={dir:'/m',profile:'mxfp4',file,verify:async()=>true};
  const hooks={find:async()=>({file:'block',block:3}),files:async()=>({segment:hash('e')}),
    test:async(c,b,o)=>{seen.push(!!o.disableHostVisibleVidmem);return .01;},
    driver:async()=>'linux 7',platform:'linux',source:{},log:()=>{}};
  for(const coordinator of [undefined,'Vulkan1','Vulkan0','Vulkan0',undefined])
    await testVulkan([card],{...site,coordinator},hooks);
  assert.deepEqual(seen,[false,true]);
});

test('an unknown Vulkan card runs one block against the CPU reference, once per driver and program',async t=>{
  const file=await store(t),lines=[],seen=[],card={id:'Vulkan0',name:'AMD Radeon RX 7999',type:'GPU',pciId:'1002:7999',deviceId:'0000:01:00.0',vulkanDriver:'radv 26.1'};
  const site={dir:'/m',profile:'mxfp4',file,verify:async()=>true},hooks={find:async()=>({file:'/m/layer-01.gguf',block:3,layered:true}),files:async()=>({segment:hash('e')}),
    test:async(c,b)=>{seen.push([c.vulkanDriver,b.block]);return .01;},driver:async()=>'linux 7',log:l=>lines.push(l)};
  assert.deepEqual(await testVulkan([card],site,hooks),{Vulkan0:'here'});
  assert.deepEqual(await testVulkan([card],site,hooks),{Vulkan0:'here'});
  assert.equal(seen.length,1);
  assert.match(lines.join(),/Testing Vulkan0.*passed.*1\.00%/);
  await testVulkan([{...card,vulkanDriver:'radv 26.2'}],site,hooks);
  await testVulkan([card],site,{...hooks,files:async()=>({segment:hash('f')})});
  assert.equal(seen.length,3);
  // A failure is not kept and names the card.
  const bad={...card,name:'Other'},broken={...hooks,test:async()=>{seen.push(0);throw Error('block 3 differs');}};
  for(let i=0;i<2;i++) await assert.rejects(testVulkan([bad],site,broken),/Self-test failed on Vulkan0 \(Other, Vulkan\).*not used.*block 3 differs/);
  assert.equal(seen.length,5);
  assert.deepEqual(await testVulkan([],site,{find:()=>assert.fail()}),{});
});

test('Vulkan tests verify one assigned file before use and reject an invalid cached pass',async t=>{
  const file=await store(t),calls=[];
  const site={dir:'/m',profile:'mxfp4',file,part:12,layered:true,verify:async(path,bytes,hash)=>{
    assert.equal(path,join('/m','layer-13.gguf'));
    assert.ok(bytes>0);
    assert.match(hash,/^[0-9a-f]{64}$/);
    calls.push('verified');
    return true;
  }};
  const cards=[0,1].map(i=>({id:'Vulkan'+i,name:'Card '+i,type:'GPU'}));
  const hooks={files:async()=>({segment:hash('a')}),log(){},driver:async()=>'same',
    test:async c=>{calls.push(c.id);return .01;}};
  await assert.rejects(testVulkan(cards,{...site,verify:async()=>false},hooks),/Unverified/);
  assert.deepEqual(calls,[]);
  await testVulkan(cards,site,hooks);
  await testVulkan(cards,site,hooks);
  assert.deepEqual(calls,['verified','Vulkan0','Vulkan1']);
  const cached=JSON.parse(await readFile(file,'utf8'));
  cached.passed[0].error=null;
  await writeFile(file,JSON.stringify(cached));
  await testVulkan(cards,site,hooks);
  assert.deepEqual(calls,['verified','Vulkan0','Vulkan1','verified','Vulkan0']);
});

test('without a CPU reference only a Vulkan card that ran complete sessions is accepted',async t=>{
  const file=await store(t),never=async()=>assert.fail('no test possible'),log=()=>{};
  const known={id:'Vulkan0',name:'AMD Radeon AI PRO R9700 (RADV GFX1201)'},other={id:'Vulkan1',name:'NVIDIA GeForce RTX 4090',pciId:'10de:2684'};
  for(const [profile,find,files,why] of [['iq2',async()=>undefined,never,/profile iq2 has no CPU reference/],
    ['mxfp4',async()=>({block:3}),async()=>undefined,/installation lacks the CPU reference/]]) {
    const run=cards=>testVulkan(cards,{dir:'/m',profile,file},{find,files,test:never,log});
    assert.deepEqual(await run([known]),{Vulkan0:'known'});
    await assert.rejects(run([known,other]),why);
  }
});

test('a request keeps both results: native cards tested before connecting, Vulkan cards afterwards',()=>{
  const native={id:'Vulkan0',backend:'hip',path:'dot'},vulkan={id:'Vulkan1',backend:'vulkan'};
  assert.deepEqual(sameWorkers([{...native,tested:'known'},vulkan],[native,{...vulkan,tested:'here'}]),
    [{...native,tested:'known'},{...vulkan,tested:'here'}]);
  assert.throws(()=>sameWorkers([native],[{...native,path:'matrix'}]),/changed since/);
});

test('every start names a card of the second CUDA library as never tested, on Windows as only theoretically supported',async t=>{
  const file=await store(t),card={id:'Vulkan0',name:'Tesla P40',pci:'0000:01:00.0',pciId:'10de:1b38',backend:'cuda',library:'cuda_legacy',arch:'sm_61',path:'dot',
    driver:'CUDA 13.0',sha256:{worker:hash('a'),library:hash('b')}};
  const start=async(platform,w=card)=>{
    const lines=[];
    await testCards([w],file,{platform,test:async()=>146,files:async()=>({check:hash('c'),reference:hash('d')}),driver:async()=>'system',log:l=>lines.push(l)});
    return lines;
  };
  assert.match((await start('win32'))[0],/^Vulkan0 \(Tesla P40\): .*theoretically supported on Windows, but untested/);
  const again=await start('win32'); // passed here before, so only the note is left
  assert.deepEqual([again.length,/theoretically/.test(again[0])],[1,true]);
  assert.match((await start('linux'))[0],/compiled, but never run on a real one/);
  const {library,...ordinary}=card;
  assert.deepEqual(await start('win32',ordinary),[]);
});
