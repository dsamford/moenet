import {test} from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,readFile,rm,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {flashInventory,flashRoute} from '../runtime/wan/flash-runtime.mjs';
import {checkFlashQualification,qualifyFlashSite} from '../runtime/wan/flash-qualification.mjs';
import {flashQualify} from '../tools/flash-qualify.mjs';
import {joinFlash} from '../tools/gpu-registration.mjs';
import {lockWorker} from '../runtime/wan/worker-lock.mjs';

const files=['moenet-segment-native','libmoenet_hip.so','moenet-native-check','libmoenet_cpu.so'];
async function fixture(t) {
  const bin=await mkdtemp(join(tmpdir(),'moenet-qualification-'));
  t.after(()=>rm(bin,{recursive:true,maxRetries:3}));
  for(const name of files) await writeFile(join(bin,name),name);
  // Two identical cards, reversed HIP indices. Only Vulkan1 is available for testing.
  const gpus=[0,1].map(i=>({id:'Vulkan'+i,type:'GPU',name:'AMD Instinct MI50',deviceId:'0000:0'+(i+1)+':00.0',
    freeBytes:14*2**30,totalBytes:16*2**30,pciId:'1002:66a1',vulkanDriver:'mesa 1'}));
  const devices=gpus.map(({deviceId,freeBytes},i)=>({index:1-i,deviceId,freeBytes,arch:'gfx906',
    paths:['dot','dot-wave','baseline'],driver:'HIP 7.2'}));
  const inventory={backends:[{backend:'hip',devices}]};
  const config={site:'third',bin,devices:['Vulkan1']};
  const probe=local=>flashInventory(local,false,gpus,inventory,'linux');
  const {workers}=probe(config);
  const plan={devices:[
    {site:'lab',deviceId:'Vulkan0',worker:{arch:'gfx1201',backend:'hip'}},
    {site:'third',deviceId:'Vulkan1',pci:gpus[1].deviceId,worker:{arch:'gfx906',backend:'hip'}}
  ]};
  const calls=[],log=()=>{};
  const hooks={platform:'linux',log,run:async(exe,args)=>{
    assert.equal(exe,join(bin,'moenet-native-check'));
    calls.push(args);
    const flash=args.includes('--flash')?'Flash logit router v1, synthetic layers\n':'';
    return {stdout:'hip device 0 (used): MI50, gfx906, driver HIP 7.2, 16.0 GB, paths dot,baseline\n'+
      'hip device 1: MI50, gfx906, driver HIP 7.2, 16.0 GB, paths dot,baseline\n'+flash+
      'features 0x705, subgroup sizes 0x40, int8 tile 0x0x0\npath dot\nPASSED: 0 of 143 checks failed\n'};
  }};
  const start=(args={},deps={})=>qualifyFlashSite({config,plan,probe,state:bin,log,...args},{...hooks,...deps});
  const launch=(qualification,args={})=>checkFlashQualification({config,workers,gpus,qualification,...args},hooks);
  return {start,launch,bin,config,plan,workers,gpus,probe,calls,hooks};
}

test('Flash tests only the assigned Vega 20 by PCI, caches full Nano and Flash checks, and rechecks without loading',async t=>{
  const {start,launch,config,plan,probe,calls}=await fixture(t);
  assert.equal(probe(config).snapshot.devices.length,1);
  assert.equal(await start({config:{site:'lab'},probe:()=>assert.fail()}),undefined);
  assert.equal(calls.length,0);
  const pass=await start();
  assert.deepEqual(calls.map(a=>[a.includes('--flash'),a.includes('--small')]),[[false,true],[false,false],[true,true],[true,false]]);
  for(const a of calls) {
    assert.deepEqual(a.slice(0,6),['--backend','hip','--path','dot','--device','0']);
    assert.ok(a.includes('--no-speed')&&!a.includes('--gguf'));
  }
  assert.equal(pass.cards[0].pci,plan.devices[1].pci);
  const saved=JSON.parse(await readFile(pass.file,'utf8')).passed;
  assert.equal(saved.length,1);
  assert.equal(saved[0].checks,572);
  await launch(pass);
  await launch(await start());
  assert.equal(calls.length,4);
  await launch(undefined); // no enrollment in an offline allocation check
  assert.equal(calls.length,8);
});

test('a changed driver, ordinal, path, binary or missing local proof blocks launch without testing again',async t=>{
  const {start,launch,workers,gpus,bin,calls}=await fixture(t);
  const [w]=workers;
  let pass=await start();
  for(const patch of [{index:1},{path:'baseline'},{driver:'HIP 7.3'},{experts:'nvfp4'},{pci:gpus[0].deviceId}])
    await assert.rejects(launch(pass,{workers:[{...w,...patch}]}),/changed|assignment/);
  await assert.rejects(launch(pass,{gpus:[gpus[0],{...gpus[1],vulkanDriver:'mesa 2'}]}),/changed/);
  assert.equal(calls.length,4);
  for(const name of files) {
    const before=calls.length;
    await writeFile(join(bin,name),'changed '+name);
    await assert.rejects(launch(pass),/has not passed/);
    assert.equal(calls.length,before);
    pass=await start();
    assert.equal(calls.length,before+4);
  }
  await writeFile(pass.file,'{}');
  await assert.rejects(launch(pass),/has not passed/);
});

test('refuse wrong local device, non-Linux host and missing reference before the checker runs',async t=>{
  const {start,config,plan,calls,bin}=await fixture(t);
  await assert.rejects(start({config:{...config,devices:['Vulkan0']}}),/Unapproved/);
  await assert.rejects(start({}, {platform:'win32'}),/Linux HIP/);
  plan.devices[1].pci='0000:09:00.0';
  await assert.rejects(start(),/approved route/);
  plan.devices[1].pci='0000:02:00.0';
  await rm(join(bin,'libmoenet_cpu.so'));
  await assert.rejects(start(),/Missing native GPU file libmoenet_cpu/);
  assert.equal(calls.length,0);
});

test('a passing Nano-only Vega check stops before the full-size run when the router feature bit is missing',async t=>{
  const {start,calls,hooks,bin}=await fixture(t);
  const run=async(...args)=>({stdout:(await hooks.run(...args)).stdout.replace('0x705','0x305')});
  await assert.rejects(start({},{run}),/Missing Flash logit router.*0x400/);
  assert.equal(calls.length,1);
  await assert.rejects(readFile(join(bin,'flash-self-test.local.json')),/ENOENT/);
});

test('an aborted check, a failed full-size Flash check or a misleading success line cannot qualify',async t=>{
  const {start,calls,hooks,bin}=await fixture(t);
  for(const change of [s=>s.replace('PASSED: 0','FAILED: 1'),s=>s.replace('Flash logit router','unrecognized'),
    s=>s.replace('path dot','path baseline'),s=>s.replace('gfx906','gfx1201'),s=>s.replace('0 (used)','1 (used)')]) {
    const run=async(exe,args)=>{
      const {stdout}=await hooks.run(exe,args);
      return {stdout:args.includes('--flash')&&!args.includes('--small')?change(stdout):stdout};
    };
    calls.length=0;
    await assert.rejects(start({},{run}),/Self-test failed|did not confirm/);
    assert.equal(calls.length,4);
  }
  const abort=new AbortController();
  const run=async(exe,args,opts)=>{
    assert.equal(opts.signal,abort.signal);
    abort.abort();
    return hooks.run(exe,args);
  };
  await assert.rejects(start({signal:abort.signal},{run}),{name:'AbortError'});
  await assert.rejects(readFile(join(bin,'flash-self-test.local.json')),/ENOENT/);
});

test('offline qualification needs one independently selected idle card and uses the enrollment lock and pass cache',async t=>{
  const {bin,config,probe,hooks,start,calls}=await fixture(t);
  const settings=join(bin,'local.json'),local={...config,coordinator:false};
  const run=(pci='0000:02:00.0')=>flashQualify([settings,'--state',bin,'--pci',pci],{...hooks,probe});
  for(const devices of [undefined,[],['Vulkan0','Vulkan1']]) {
    await writeFile(settings,JSON.stringify({...local,devices}));
    await assert.rejects(run(),/exactly one idle/);
  }
  await writeFile(settings,JSON.stringify(local));
  await assert.rejects(run('0000:01:00.0'),/approved route/);
  const unlock=await lockWorker(bin,'Nano');
  try {await assert.rejects(run(),/already runs a Nano/);}
  finally {await unlock();}
  assert.equal(calls.length,0);
  assert.deepEqual(JSON.parse(await run()),{passed:true,deviceId:'Vulkan1',backend:'hip',arch:'gfx906',path:'dot',
    profiles:['nano','flash'],synthetic:true});
  assert.equal(calls.length,4);
  await start();
  assert.equal(calls.length,4);
  await assert.rejects(readFile(join(bin,'worker.lock')),/ENOENT/);
  await assert.rejects(readFile(join(bin,'enrollment.json')),/ENOENT/);
});

test('an approved relay route cannot test an excluded MI50 or dial before local qualification',async t=>{
  const {bin}=await fixture(t);
  const snapshot=JSON.parse(await readFile(new URL('../examples/flash-mi50.json',import.meta.url)));
  const options={epoch:1,manifestSha256:'1'.repeat(64),relay:true};
  const {session}=flashRoute(snapshot,options);
  assert.deepEqual(session.sites.map(s=>s.id),['coordinator','p620','lab']);
  await writeFile(join(bin,'enrollment.json'),'{}');
  const config={site:'p620',coordinator:false,approvedFingerprint:session.fingerprint,devices:['Vulkan1']};
  await assert.rejects(joinFlash({state:bin,config,snapshot,options}),/Unapproved Flash gfx906 device/);
  await assert.rejects(readFile(join(bin,'worker.lock')),/ENOENT/);
});

test('a Tesla P40 on Linux passes the same local tests with the file hash of its own library',async t=>{
  const bin=await mkdtemp(join(tmpdir(),'moenet-qualification-'));
  t.after(()=>rm(bin,{recursive:true,maxRetries:3}));
  for(const name of ['moenet-segment-native','libmoenet_cuda_legacy.so','moenet-native-check','libmoenet_cpu.so']) await writeFile(join(bin,name),name);
  const gpus=[{id:'Vulkan0',type:'GPU',name:'Tesla P40',deviceId:'0000:01:00.0',freeBytes:22*2**30,totalBytes:22*2**30,pciId:'10de:1b38',vulkanDriver:'580'}];
  const inventory={backends:[{backend:'cuda',devices:[{index:0,library:'cuda_legacy',deviceId:'0000:01:00.0',freeBytes:22*2**30,
    arch:'sm_61',paths:['dot','baseline'],driver:'CUDA 13.0'}]}]};
  const config={site:'old',bin,devices:['Vulkan0']},calls=[];
  const plan={devices:[{site:'old',deviceId:'Vulkan0',pci:'0000:01:00.0',worker:{arch:'sm_61',backend:'cuda'}}]};
  const probe=async local=>flashInventory(local,false,gpus,inventory,'linux');
  const pass=await qualifyFlashSite({config,plan,probe,state:bin,log:()=>{}},{platform:'linux',run:async(exe,args)=>{
    calls.push(args);
    return {stdout:'cuda device 0 (used): Tesla P40, sm_61, driver CUDA 13.0, 24.0 GB, paths dot,baseline\n'+
      (args.includes('--flash')?'Flash logit router v1, synthetic layers\n':'')+
      'features 0x705, subgroup sizes 0x20, int8 tile 0x0x0\npath dot\nPASSED: 0 of 143 checks failed\n'};
  }});
  assert.deepEqual(calls.map(a=>[a[1],a[3],a.includes('--flash'),a.includes('--small')]),
    [['cuda','dot',false,true],['cuda','dot',false,false],['cuda','dot',true,true],['cuda','dot',true,false]]);
  assert.equal(pass.cards[0].library,'cuda_legacy');
});
