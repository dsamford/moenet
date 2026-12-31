import test from 'node:test';
import assert from 'node:assert/strict';
import {cardEnvironment,coordinatorEnvironment,nativeEnvironment,ownCards} from '../runtime/wan/gpu-env.mjs';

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

test('a HIP worker on Linux sees only its own card and the helper of its split',()=>{
  const own=(env,backend,index,platform='linux')=>ownCards({PATH:'x',MNB_DEVICE:'65535,'+index,...env},{backend,index},[],platform);
  assert.deepEqual(own({},'hip',3),{index:0,env:{PATH:'x',MNB_DEVICE:'65535,0',HIP_VISIBLE_DEVICES:'3'}});
  // Owner and helper keep their order, and the helper keeps its PCI address.
  assert.deepEqual(own({MNB_HIP_EXPERT_MOVE:'9,384,1,0000:01:00.0'},'hip',4),
    {index:1,env:{PATH:'x',MNB_DEVICE:'65535,1',HIP_VISIBLE_DEVICES:'1,4',MNB_HIP_EXPERT_MOVE:'9,384,0,0000:01:00.0'}});
  assert.deepEqual(own({MNB_HIP_EXPERT_MOVE:'9,384,12,0000:01:00.0'},'hip',4).env.MNB_HIP_EXPERT_MOVE,'9,384,1,0000:01:00.0');
  // Unchanged: other makers, other systems, and cards that somebody has already chosen.
  for(const args of [[{},'cuda',3],[{},'sycl',3],[{},'metal',0],[{},'hip',3,'win32'],[{HIP_VISIBLE_DEVICES:'0,1,2,3'},'hip',3],
    [{CUDA_VISIBLE_DEVICES:'2,3'},'hip',1],[{GPU_DEVICE_ORDINAL:'1'},'hip',0]]) {
    const {env,index}=own(...args);
    assert.deepEqual([env,index],[{PATH:'x',MNB_DEVICE:'65535,'+args[2],...args[0]},args[2]]);
  }
  assert.equal(own({ROCR_VISIBLE_DEVICES:'2,3'},'hip',1).env.HIP_VISIBLE_DEVICES,'1'); // HIP counts within this list
  assert.throws(()=>own({MNB_HIP_EXPERT_MOVE:'9,384'},'hip',1),/device number/);
});

test('HIP helpers of expert pools stay visible, for an owner of any maker',()=>{
  const pool=(index,backend)=>({MNB_DEVICE:'2',MNB_EXPERT_POOL_MOVE:'9,256,'+index+',0000:01:00.0,'+backend+',matrix,0000:02:00.0'});
  const own=(env,w,helpers)=>{const r=ownCards(env,w,helpers,'linux');return [r.index,r.env.MNB_DEVICE,r.env.HIP_VISIBLE_DEVICES,r.env.MNB_EXPERT_POOL_MOVE?.split(',')[2]];};
  assert.deepEqual(own(pool(5,'hip'),{backend:'hip',index:2}),[0,'0','2,5','1']);
  assert.deepEqual(own(pool(0,'cuda'),{backend:'hip',index:2}),[0,'0','2','0']);
  assert.deepEqual(own(pool(5,'hip'),{backend:'cuda',index:2}),[2,'2','5','0']);
  assert.deepEqual(own(pool(5,'cuda'),{backend:'sycl',index:2}),[2,'2',undefined,'5']);
  const listed=[{backend:'hip',index:4,pci:'a'},{backend:'hip',index:0,pci:'b'},{backend:'sycl',index:1,pci:'c'},{backend:'hip',index:4,pci:'a'}];
  assert.deepEqual(own({MNB_DEVICE:'2'},{backend:'hip',index:2},listed),[1,'1','0,2,4',undefined]);
  assert.deepEqual(own({MNB_DEVICE:'2'},{backend:'cuda',index:2},listed),[2,'2','0,4',undefined]);
  assert.throws(()=>own({MNB_DEVICE:'2'},{backend:'hip',index:2},[{backend:'hip',pci:'a'}]),/device number/);
});
