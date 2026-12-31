import test from 'node:test';
import assert from 'node:assert/strict';
import {cardEnvironment,coordinatorEnvironment,nativeEnvironment} from '../runtime/wan/gpu-env.mjs';

const inherited=Object.freeze({
  Path:'tools',MOENET_KEY:'private',LLAMA_ARG_THREADS:'2',GGML_RPC_PORT:'1000',
  GGML_SCHED_DEBUG:'1',GGML_VK_VISIBLE_DEVICES:'1,0',OMP_WAIT_POLICY:'ACTIVE',KMP_BLOCKTIME:'99',
  ggml_vk_enable_memory_priority:'0',GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM:'0',
  GGML_VK_ALLOW_SYSMEM_FALLBACK:'0',Ggml_Vk_Prefer_Host_Memory:'1'
});

test('strict Windows GPU children default to the trial VRAM settings and timing',()=>{
  for(const device of ['Vulkan0','Vulkan1']) {
    assert.deepEqual(nativeEnvironment(device,inherited,'win32'),{
      Path:'tools',GGML_VK_VISIBLE_DEVICES:'1,0',OMP_WAIT_POLICY:'PASSIVE',KMP_BLOCKTIME:'0',
      MOENET_STRICT_GPU:device,MOENET_GPU_TIMING:'1',
      GGML_VK_ENABLE_MEMORY_PRIORITY:'1',GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM:'1'
    });
  }
  const clean=nativeEnvironment('Vulkan0',{},'win32');
  assert.equal(clean.GGML_VK_ENABLE_MEMORY_PRIORITY,'1');
  assert.equal(clean.GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM,'1');
});

test('timing and Windows Vulkan policy can be disabled independently',()=>{
  const quiet=nativeEnvironment('Vulkan0',{MOENET_GPU_TIMING:'0'},'win32');
  assert.ok(!('MOENET_GPU_TIMING' in quiet)); // The native reader uses getenv.
  assert.equal(quiet.GGML_VK_ENABLE_MEMORY_PRIORITY,'1');
  const manual=nativeEnvironment('Vulkan0',{...inherited,MOENET_GPU_VRAM:'0'},'win32');
  assert.equal(manual.MOENET_GPU_TIMING,'1');
  assert.equal(manual.GGML_VK_ALLOW_SYSMEM_FALLBACK,'0');
  assert.equal(manual.Ggml_Vk_Prefer_Host_Memory,'1');
  assert.equal(manual.ggml_vk_enable_memory_priority,'0');
  assert.ok(!('MOENET_GPU_VRAM' in manual));
});

test('non-strict and Linux launches retain their inherited Vulkan policy',()=>{
  for(const [platform,device] of [['win32',undefined],['linux',undefined],['linux','Vulkan1']]) {
    const env=nativeEnvironment(device,{...inherited,MOENET_GPU_TIMING:'1'},platform);
    assert.equal(env.MOENET_STRICT_GPU,device);
    assert.ok(!('MOENET_GPU_TIMING' in env));
    assert.ok(!('GGML_VK_ENABLE_MEMORY_PRIORITY' in env));
    assert.equal(env.GGML_VK_ALLOW_SYSMEM_FALLBACK,'0');
    assert.equal(env.GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM,'0');
    assert.equal(env.GGML_VK_VISIBLE_DEVICES,'1,0');
  }
});

test('a llama.cpp program is told which card was checked',()=>{
  assert.deepEqual(cardEnvironment({name:'Card',deviceId:'0000:01:00.0'}),{MOENET_GPU_NAME:'Card',MOENET_GPU_PCI:'0000:01:00.0'});
  assert.deepEqual(cardEnvironment({name:'Card',deviceId:null}),{MOENET_GPU_NAME:'Card'});
  assert.throws(()=>cardEnvironment({}),/Missing GPU name/);
});

test('on Linux AMD buffers belong to the driver unless the user chose otherwise',()=>{
  const at=(source,platform='linux')=>{
    const {HSA_USE_SVM,HSA_USERPTR_FOR_PAGED_MEM}=nativeEnvironment(undefined,source,platform);
    return [HSA_USE_SVM,HSA_USERPTR_FOR_PAGED_MEM];
  };
  assert.deepEqual(at({}),['0','0']);
  // One of them alone would move more memory to the kind that stops the queues.
  assert.deepEqual(at({HSA_USE_SVM:'1'}),['1',undefined]);
  assert.deepEqual(at({HSA_USERPTR_FOR_PAGED_MEM:'1'}),[undefined,'1']);
  assert.deepEqual(at({},'win32'),[undefined,undefined]);
});

test('a Linux coordinator on an NVIDIA card does not map card memory directly',()=>{
  const nvidia={name:'NVIDIA GeForce RTX 4090'},key='GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM';
  assert.deepEqual(coordinatorEnvironment(nvidia,{},'linux'),{[key]:'1'});
  assert.deepEqual(coordinatorEnvironment({name:'RTX 4090',pciId:'10DE:2684'},{},'linux'),{[key]:'1'});
  assert.deepEqual(coordinatorEnvironment({...nvidia,pciId:'1002:7551'},{},'linux'),{});
  const explicit={[key]:'0'};
  assert.equal({...nativeEnvironment('Vulkan0',explicit,'linux'),...coordinatorEnvironment(nvidia,explicit,'linux')}[key],'0');
  assert.deepEqual(coordinatorEnvironment(nvidia,{MOENET_GPU_VRAM:'0'},'linux'),{});
  assert.deepEqual(coordinatorEnvironment(nvidia,{[key]:'1'},'linux'),{});
  assert.deepEqual(coordinatorEnvironment(nvidia,{},'win32'),{});
  assert.deepEqual(coordinatorEnvironment({name:'AMD Radeon AI PRO R9700'},{},'linux'),{});
});
