import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtempSync,readFileSync,rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {dirname,join} from 'node:path';
import {fileURLToPath} from 'node:url';
import childProcess from 'node:child_process';
import {closeSegment,expertEnvironment,expertConfirmation,nativeEnvironment} from '../runtime/wan/gpu-env.mjs';
import {launch} from '../runtime/wan/transport.mjs';
import {routed} from '../runtime/wan/network.mjs';
import {flashPins} from '../runtime/wan/flash-expert-pins.mjs';
import {flashRoute,flashStageSpec} from '../runtime/wan/flash-runtime.mjs';

test('expert options are local and off by default, including inherited MNB controls',()=>{
  const env={MOENET_EXPERT_OVERLAP:'1',MOENET_EXPERT_PROFILE:'private',MNB_EXPERT_FILE:'unsafe',MNB_CHECK_CUDA_OVERLAP:'1'};
  for(const backend of ['cuda','hip']) {
    assert.deepEqual(expertEnvironment({backend},{}),{});
    assert.deepEqual(expertEnvironment({backend},{MOENET_EXPERT_OVERLAP:'0',MNB_EXPERT_FILE:'x'}),{});
    assert.deepEqual(expertEnvironment({backend},{MOENET_EXPERT_OVERLAP:'1'}),{MOENET_EXPERT_OVERLAP:'1'});
    assert.throws(()=>expertEnvironment({backend},{MOENET_EXPERT_OVERLAP:'on'}),/OVERLAP/);
    for(const bad of ['0','-1','1e3','1048577','']) {
      assert.throws(()=>expertEnvironment({backend},{...env,MOENET_EXPERT_PROMPT_TOKENS:bad}),/TOKENS/);
    }
  }
  for(const backend of ['sycl','metal']) {
    assert.deepEqual(expertEnvironment({backend},{}),{});
    assert.throws(()=>expertEnvironment({backend},env),/OVERLAP requires CUDA or HIP/);
  }
  for(const backend of ['vulkan','cpu']) assert.deepEqual(expertEnvironment({backend},env),{});
  for(const id of [undefined,'Vulkan0']) for(const platform of ['linux','win32'])
    assert.ok(!Object.keys(nativeEnvironment(id,env,platform)).some(k=>/EXPERT|MNB_/.test(k)));
});

test('Intel and Metal counts-only settings use a validated pin only when profiling',t=>{
  const dir=mkdtempSync(join(tmpdir(),'moenet-private-'));
  t.after(()=>rmSync(dir,{recursive:true,force:true}));
  const source={MOENET_EXPERT_PROFILE:dir,MNB_MODEL_SHA256:'f'.repeat(64)};
  for(const backend of ['sycl','metal']) {
    const options=(more={},pin)=>expertEnvironment({backend},{...source,...more},undefined,pin);
    const pin='1'.repeat(64);
    assert.deepEqual(options({MOENET_EXPERT_PROFILE:''},pin),{});
    assert.equal(options().MNB_MODEL_SHA256,undefined);
    const {MNB_EXPERT_FILE:file,...env}=options({MOENET_EXPERT_TIMING:'0',MOENET_EXPERT_PAIRS:'0'},pin);
    assert.equal(dirname(file),dir);
    assert.deepEqual(env,{MNB_MODEL_SHA256:pin,MNB_EXPERT_TIMING:'0',MNB_EXPERT_PAIRS:'0',MNB_EXPERT_FRAMES:'1'});
    assert.throws(()=>options({MOENET_EXPERT_PAIRS:'off'}),/PAIRS must be 0 or 1/);
    for(const invalid of [null,'',[],pin.slice(1),'A'.repeat(64)]) assert.throws(()=>options({},invalid),/digest/);
  }
});

test('profile startup failure does not disclose the operator path',()=>{
  const file=fileURLToPath(import.meta.url);
  assert.throws(()=>expertEnvironment({backend:'cuda'},{MOENET_EXPERT_PROFILE:file}),
    {message:'Cannot create private expert profile directory'});
});

test('Nano and Flash assign separate private profiles without changing the model or routing',t=>{
  const dir=mkdtempSync(join(tmpdir(),'moenet-private-'));
  const policy={MOENET_EXPERT_PROFILE:dir,MOENET_EXPERT_PROMPT_TOKENS:'16384',MOENET_EXPERT_OVERLAP:'1',
    MNB_EXPERT_FILE:'untrusted',MNB_CHECK_CUDA_OVERLAP:'1',MNB_MODEL_SHA256:'a'.repeat(64)};
  const prior={...process.env};
  t.after(()=>{
    for(const k in policy) if(prior[k]===undefined) delete process.env[k]; else process.env[k]=prior[k];
    rmSync(dir,{recursive:true,force:true});
  });
  Object.assign(process.env,policy);
  const snapshot=JSON.parse(readFileSync(new URL('../examples/flash-workers.json',import.meta.url)));
  const {plan,session}=flashRoute(snapshot,{epoch:8,manifestSha256:'f'.repeat(64)});
  const d=plan.devices.at(-1);
  const worker={id:d.deviceId,backend:'cuda',path:'matrix',slots:'0'};
  const {env:flash}=flashStageSpec(plan,session,d,[worker],flashPins,'local');
  assert.equal(flash.MNB_MODEL,plan.model);
  assert.equal(flash.MNB_BACKEND,'cuda');
  assert.equal(flash.MNB_MODEL_SHA256,'f'.repeat(64));
  const owner={device:'Vulkan0',index:0,strictGpu:true,segment:true,compact:true,chain:true,
    blocks:routed.slice(0,7),context:32768,rows:16};
  let nano;
  t.mock.method(childProcess,'spawn',(_exe,_args,{env})=>{ nano=env;throw Error('mock launch'); });
  assert.throws(()=>launch(owner,'test.gguf',2,{native:{backend:'hip',index:0,slots:'0',path:'dot'},modelSha256:'e'.repeat(64)}),/mock launch/);
  assert.equal(nano.MNB_MODEL_SHA256,'e'.repeat(64));
  assert.equal(nano.MNB_BACKEND,'hip');
  assert.equal(nano.MNB_MODEL,undefined);
  assert.notEqual(nano.MNB_EXPERT_FILE,flash.MNB_EXPERT_FILE);
  for(const env of [nano,flash]) {
    assert.equal(dirname(env.MNB_EXPERT_FILE),dir);
    assert.equal(env.MNB_EXPERT_PROMPT_TOKENS,'16384');
    assert.equal(env.MOENET_EXPERT_OVERLAP,'1');
    assert.equal(env.MOENET_EXPERT_PROFILE,undefined);
    assert.equal(env.MNB_CHECK_CUDA_OVERLAP,undefined);
  }
  // Nano enforces the same prompt length for every resident request. Flash
  // can serve different lengths and needs an explicit fixed workload hint.
  owner.promptTokens=8192;
  const launchNano=()=>launch(owner,'test.gguf',2,{native:{backend:'hip',index:0,slots:'0',path:'dot'}});
  assert.throws(launchNano,/differs from the fixed Nano prompt/);
  delete process.env.MOENET_EXPERT_PROMPT_TOKENS;
  assert.throws(launchNano,/mock launch/);
  assert.equal(nano.MNB_EXPERT_PROMPT_TOKENS,'8192');
  assert.equal(nano.MNB_MODEL_SHA256,undefined);
  assert.equal(flashStageSpec(plan,session,d,[worker],flashPins,'local').env.MNB_EXPERT_PROMPT_TOKENS,undefined);
  delete process.env.MOENET_EXPERT_PROFILE;
  assert.throws(launchNano,/mock launch/);
  assert.equal(nano.MNB_EXPERT_PROMPT_TOKENS,undefined);
});

test('shutdown orders EOF after the last queued marker without disabling the stop deadline',async t=>{
  const timers=new Set();
  t.mock.method(globalThis,'setTimeout',(fn,ms)=>{
    const timer={fn,ms};
    timers.add(timer);
    return timer;
  });
  t.mock.method(globalThis,'clearTimeout',timer=>timers.delete(timer));
  for(const stuck of [false,true]) {
    const exited=Promise.withResolvers(),marker=Promise.withResolvers(),events=[];
    const child={stdin:{end(){events.push('EOF');exited.resolve(0);}},
      kill(){events.push('stop');child.stdin.destroyed=true;exited.resolve(0);}};
    const closed=closeSegment(child,exited.promise,2000,true,marker.promise);
    assert.deepEqual(events,[]);
    const [timer]=timers;
    assert.equal(timer.ms,30000);
    if(stuck) {timers.delete(timer);timer.fn();}
    else marker.resolve();
    assert.equal(await closed,0);
    assert.deepEqual(events,[stuck?'stop':'EOF']);
    assert.equal(timers.size,0);
  }
});

test('only an active profile extends clean shutdown and flags a lost snapshot',async t=>{
  const warnings=[],timers=new Set();
  t.mock.method(console,'error',m=>warnings.push(m));
  t.mock.method(globalThis,'setTimeout',(fn,ms)=>{
    const timer={fn,ms};
    timers.add(timer);
    return timer;
  });
  t.mock.method(globalThis,'clearTimeout',timer=>timers.delete(timer));
  for(const normal of [2000,4000]) for(const profiled of [false,true]) for(const hangs of [false,true]) {
    const exited=Promise.withResolvers();
    const signals=[];
    let ends=0;
    const child={stdin:{end(){ends++;}},kill(signal){signals.push(signal);if(signal||!hangs) exited.resolve(null);}};
    const closed=closeSegment(child,exited.promise,normal,profiled);
    assert.equal(ends,1);
    assert.equal(timers.size,1);
    const [timer]=timers;
    assert.equal(timer.ms,profiled?30000:normal);
    timers.delete(timer);
    timer.fn();
    const [last]=timers;
    assert.equal(last.ms,5000);
    if(hangs) {timers.delete(last); last.fn();}
    assert.equal(await closed,null);
    assert.deepEqual(signals,hangs?[undefined,'SIGKILL']:[undefined]);
    assert.equal(timers.size,0);
    assert.equal(warnings.length,Number(profiled));
    if(profiled) assert.match(warnings.pop(),/profile may be incomplete/);
    assert.equal(await closeSegment(child,Promise.resolve(0),normal,profiled),0);
    assert.equal(timers.size,0);
    assert.equal(warnings.length,0);
  }
});

test('requested native modes must be confirmed before processing requests',async()=>{
  assert.equal(expertConfirmation({}),undefined);
  const limit=p=>p;
  for(const [p,o] of [[1,0],[0,1],[1,1]]) {
    const env={...(p&&{MNB_EXPERT_FILE:'secret'}),...(o&&{MOENET_EXPERT_OVERLAP:'1'})};
    const proof=expertConfirmation(env);
    proof.observe('MOENET_GPU_DEVICE Vulkan0');
    proof.observe('MOENET_GPU_EXPERT_OPTIONS PROFILE '+p+' OVERLAP '+o);
    proof.observe('MOENET_GPU_MEMORY WEIGHTS 1');
    await proof.check(limit);
    for(const line of ['MOENET_GPU_EXPERT_OPTIONS PROFILE 0 OVERLAP 0','MOENET_GPU_MEMORY WEIGHTS 1']) {
      const old=expertConfirmation(env);
      old.observe(line);
      await assert.rejects(old.check(limit),/Rebuild/);
    }
  }
});

test('the ordered sample of selections needs its own switch beside the profile',t=>{
  const dir=mkdtempSync(join(tmpdir(),'moenet-expert-rows-'));
  t.after(()=>rmSync(dir,{recursive:true,force:true}));
  const profile={MOENET_EXPERT_PROFILE:dir};
  assert.equal(expertEnvironment({backend:'hip'},profile).MNB_EXPERT_ROWS,undefined);
  assert.equal(expertEnvironment({backend:'hip'},{...profile,MNB_EXPERT_ROWS:'1'}).MNB_EXPERT_ROWS,undefined);
  assert.equal(expertEnvironment({backend:'hip'},{...profile,MOENET_EXPERT_ROWS:'1'}).MNB_EXPERT_ROWS,'1');
  assert.ok(expertEnvironment({backend:'sycl'},profile).MNB_EXPERT_FILE);
  assert.deepEqual(expertEnvironment({backend:'hip'},{MOENET_EXPERT_ROWS:'1'}),{});
});
