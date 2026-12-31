import test from 'node:test';
import assert from 'node:assert/strict';
import {admitCard,checkNative,knownCard,requireTimings,runtimeReserve} from '../runtime/wan/gpu-cards.mjs';
import {deviceMemory} from '../runtime/wan/gpu-memory.mjs';
import {gpuPlan} from '../tools/gpu-plan.mjs';
import {checkInventory} from '../tools/gpu-sites.mjs';
import {layerTime,measuredLayers,resolveWorkers} from '../runtime/wan/gpu-native.mjs';
import {layerCosts} from '../tools/gpu-registration.mjs';

const vega=(id,pciId,name='AMD Radeon Graphics (RADV VEGA20)')=>({id,name,type:'GPU',pciId,deviceId:'0000:0'+(+id.slice(6)+1)+':00.0'});
const r9700={id:'Vulkan1',name:'AMD Radeon AI PRO R9700 (RADV GFX1201)',type:'GPU',pciId:'1002:7551',deviceId:'0000:09:00.0'};

test('a card is known by product name or PCI ID, and any other discrete GPU is admitted under its own name',()=>{
  for(const pci of ['1002:66a0','1002:66a1','1002:66a7','1002:66af'])
    assert.equal(knownCard(vega('Vulkan0',pci)).card,'Vega 20');
  assert.equal(knownCard(r9700).card,'R9700');
  for(const gpu of [vega('Vulkan0','1002:687f'),vega('Vulkan0','10de:66a1'),vega('Vulkan0',undefined),
    vega('Vulkan0',undefined,'AMD Instinct MI60 / MI50'),{...r9700,name:'AMD Radeon AI PRO R97000'},nvidia('RTX 5090 D','10de:2b87'),nvidia('RTX 5090 Laptop GPU')]) {
    assert.equal(knownCard(gpu),undefined);
    assert.deepEqual(admitCard(gpu,gpu.id),{card:gpu.name});
  }
  assert.throws(()=>admitCard({...r9700,type:'IGPU'},'Vulkan1'),/integrated GPU.*free memory/);
  for(const gpu of [undefined,{...r9700,type:'CPU'}]) assert.throws(()=>admitCard(gpu,'Vulkan1'),/Expected a discrete GPU at Vulkan1/);
});

test('a known card must report its own library and chip',()=>{
  const gpu=vega('Vulkan0','1002:66a1');
  assert.throws(()=>checkNative(gpu,{backend:'hip',arch:'gfx900'}),/Expected hip gfx906/);
  assert.throws(()=>checkNative(gpu,{backend:'sycl',arch:'gfx906'}),/Expected hip gfx906/);
  assert.throws(()=>checkNative({...gpu,type:'IGPU'},{backend:'hip',arch:'gfx906'}),/integrated GPU/);
  assert.equal(checkNative(gpu,{backend:'hip',arch:'gfx906'}).card,'Vega 20');
  assert.deepEqual(checkNative({...gpu,pciId:undefined},{backend:'hip',arch:'gfx906'}),{card:gpu.name});
});

test('Linux reads the PCI ID of the listed card, and a hidden one is no error',async()=>{
  const info={devices:[{id:'Vulkan0',name:'AMD Radeon Graphics (RADV VEGA20)',type:'GPU',deviceId:'0000:0a:00.0',freeBytes:3,totalBytes:9}]};
  const read=async()=>{throw Error('hidden');};
  const seen=[];
  const known=await deviceMemory(info,{platform:'linux',read,pciId:async bus=>{seen.push(bus);return '1002:66a1';}});
  assert.deepEqual([seen,known.devices[0].pciId],[['0000:0a:00.0'],'1002:66a1']);
  assert.equal('pciId' in (await deviceMemory(info,{platform:'linux',read,pciId:read})).devices[0],false);
  assert.equal('pciId' in (await deviceMemory(info,{platform:'win32',read,pciId:async()=>'1002:66a1'})).devices[0],false);
});

const site=(linuxDevices,extra={})=>({site:'linux',profile:'mxfp4',windowsDevice:'Vulkan0',linuxDevices,backend:'native',...extra});
const inventory=(...devices)=>({kind:'moenet-vulkan-info-v1',devices});
test('32 GB holds the 14 layers of a single card, 16 GB holds half of them',()=>{
  const native=[true,true,true],gib=2**30;
  const card=(id,free)=>({...vega(id,'1002:66a1'),freeBytes:free*gib,totalBytes:Math.ceil(free)*gib});
  const one=gpuPlan(16384,1,'mxfp4',[14,14],4096,16,'adaptive',true,native),two=gpuPlan(16384,2,'mxfp4',[14,7,7],4096,16,'adaptive',true,native);
  assert.equal(checkInventory(inventory(card('Vulkan0',31.5)),site(['Vulkan0']),one)[0].card,'Vega 20');
  assert.throws(()=>checkInventory(inventory(card('Vulkan0',15.5)),site(['Vulkan0']),one),/Insufficient GPU memory/);
  assert.equal(checkInventory(inventory(card('Vulkan0',15.5),card('Vulkan1',15.5)),site(['Vulkan0','Vulkan1']),two).length,2);
});

const nvidia=(name,pciId)=>({id:'Vulkan0',name:'NVIDIA GeForce '+name,type:'GPU',pciId,deviceId:'0000:01:00.0'});
const rtx5080=nvidia('RTX 5080','10de:2c02'),rtx4090=nvidia('RTX 4090','10de:2684');
test('NVIDIA cards are told apart by PCI ID',()=>{
  for(const [gpu,card] of [[rtx5080,'RTX 5080'],[rtx4090,'RTX 4090'],[nvidia('RTX 5080 Laptop GPU','10de:2c19'),'NVIDIA GeForce RTX 5080 Laptop GPU']])
    assert.equal(admitCard(gpu,'Vulkan0').card,card);
  for(const gpu of [nvidia('RTX 4090 D','10de:2685'),nvidia('RTX 5080',undefined)]) assert.equal(knownCard(gpu),undefined);
  assert.throws(()=>checkNative(rtx5080,{backend:'cuda',arch:'sm_89'}),/Expected cuda sm_120/);
  const p40=nvidia('Tesla P40','10de:1b38');
  assert.equal(admitCard(p40,'Vulkan0').card,'Tesla P40');
  assert.equal(admitCard(p40,'Vulkan0').passed,undefined); // no result from a real card yet
  assert.throws(()=>checkNative(p40,{backend:'cuda',arch:'sm_89'}),/Expected cuda sm_61/);
  assert.equal(runtimeReserve({backend:'cuda',arch:'sm_120'}),768*2**20);
});

test('Windows reads the PCI ID from the NVIDIA utility, and only for its own card',async()=>{
  const {pciId,...listed}=rtx5080,info={kind:'moenet-vulkan-info-v1',devices:[{...listed,freeBytes:15*2**30,totalBytes:16*2**30}]};
  const read=text=>deviceMemory(info,{platform:'win32',smi:async()=>text}).then(i=>i.devices[0]);
  const gpu=await read('00000000:02:00.0, 9, 0x268410DE, 610.57\r\n00000000:01:00.0, 14600, 0x2C0210DE, 610.74\r\n');
  assert.deepEqual([gpu.pciId,gpu.freeBytes,gpu.driverVersion],[pciId,14600*2**20,'610.74']);
  assert.equal('driverVersion' in await read('00000000:01:00.0, 14600, 0x2C0210DE, [N/A]'),false);
  for(const text of ['','00000000:01:00.0, 14600','00000000:01:00.0, 14600, [N/A]','00000000:02:00.0, 14600, 0x2C0210DE'])
    assert.equal('pciId' in await read(text),false);
});

test('a 16 GB card takes eight layers without a desktop, and is refused nine',()=>{
  const native=[false,true,true],check=(free,counts)=>checkInventory(inventory({...rtx5080,freeBytes:free*2**20,totalBytes:16303*2**20},
    {...r9700,freeBytes:31*2**30,totalBytes:32*2**30}),site(['Vulkan0','Vulkan1']),gpuPlan(16384,2,'mxfp4',counts,4096,16,'adaptive',false,native));
  assert.equal(check(15800,[10,8,10])[0].card,'RTX 5080');
  assert.throws(()=>check(15800,[9,9,10]),/Insufficient GPU memory on Vulkan0/);
  assert.equal(check(14600,[9,7,12])[0].card,'RTX 5080');
  assert.throws(()=>check(14600,[10,8,10]),/Insufficient GPU memory on Vulkan0/);
});

test('a missing NVIDIA driver library is named',async()=>{
  const files=async()=>({worker:'a',library:'b'});
  const run=cuda=>resolveWorkers(site(['Vulkan0']),async()=>[rtx5080],{files,inventory:async()=>({backends:[{backend:'cuda',...cuda}]})});
  await assert.rejects(run({error:'library missing, or its GPU runtime is not installed',devices:[]}),/NVIDIA driver 580 or newer/);
  const [worker]=await run({error:null,devices:[{index:0,name:'x',arch:'sm_120',driver:'CUDA 13.3',paths:['matrix','dot','baseline','fp4'],deviceId:rtx5080.deviceId}]});
  assert.deepEqual([worker.backend,worker.path,worker.experts],['cuda','matrix','int8']);
});

test('a mixed site needs times for every card',()=>{
  const cards=[{id:'Vulkan0',card:'Vega 20'},{id:'Vulkan1',card:'R9700'}];
  assert.throws(()=>requireTimings(cards,16),/Vulkan0 Vega 20, Vulkan1 R9700.*--layer-ms.*16-row/);
  assert.throws(()=>requireTimings([{...cards[0],layerMs:3},cards[1]],8),/--layer-ms/);
  requireTimings(cards.map((c,i)=>({...c,layerMs:i+1})),16);
  requireTimings([cards[0],{...cards[0],id:'Vulkan1'}],16);
});

test('a mixed site matches each card to its own native device and chip',async()=>{
  const devices=[vega('Vulkan0','1002:66a1'),r9700];
  const hip=(index,arch,deviceId,paths)=>({index,name:'x',arch,driver:'HIP 7.16',paths,deviceId});
  const list=second=>async()=>({backends:[{backend:'hip',error:null,devices:[hip(0,'gfx1201','0000:09:00.0',['matrix','dot','baseline']),hip(1,second,'0000:01:00.0',['dot','baseline'])]}]});
  const files=async()=>({worker:'a',library:'b'}),run=arch=>resolveWorkers(site(['Vulkan0','Vulkan1']),async()=>devices,{inventory:list(arch),files});
  assert.deepEqual((await run('gfx906')).map(w=>[w.id,w.arch,w.index,w.path]),[['Vulkan0','gfx906',1,'dot'],['Vulkan1','gfx1201',0,'matrix']]);
  await assert.rejects(run('gfx900'),/Expected hip gfx906/);
});

test('native cards are timed once per physical device and kernel, including homogeneous hosts',async()=>{
  const worker=(id,arch,extra)=>({id,backend:'hip',arch,path:'dot',driver:'HIP 7.16',index:0,pci:id,sha256:{library:'ab'},...extra});
  const workers=()=>[worker('Vulkan0','gfx906'),worker('Vulkan1','gfx1201')];
  let runs=0;
  const time=async w=>{runs++;return w.arch==='gfx906'?{ms8:2.5,ms16:4}:{ms8:1,ms16:1.5};};
  const first=await measuredLayers(workers(),{},time);
  assert.equal(first.value,'Vulkan0=2.5:4,Vulkan1=1:1.5');
  assert.deepEqual(layerCosts(first.value,['Vulkan0','Vulkan1'],16),{Vulkan0:4,Vulkan1:1.5});
  assert.equal((await measuredLayers(workers(),first.times,time)).value,first.value);
  assert.equal(runs,2);
  await measuredLayers(workers().map(w=>({...w,sha256:{library:'cd'}})),first.times,time);
  assert.equal(runs,4);
  const same=[worker('Vulkan0','gfx1201'),worker('Vulkan1','gfx1201')];
  const hip=await measuredLayers(same,{},time);
  assert.equal(hip.value,'Vulkan0=1:1.5,Vulkan1=1:1.5');
  assert.equal(runs,6);
  const bad=Object.keys(hip.times)[1];
  hip.times[bad].ms16=0;
  await measuredLayers(same,hip.times,time);
  assert.equal(runs,7,'a corrupt entry triggers only one recheck');
  await assert.rejects(measuredLayers(same,{},async()=>({ms8:1,ms16:Infinity})),/Invalid layer time/);
  assert.equal(await measuredLayers([workers()[0],{id:'Vulkan1',backend:'vulkan'}],{},time),undefined);
  const run=async(exe,args)=>({stdout:args.includes('--layer-time')?'{"kind":"moenet-layer-time-v1","ms8":2,"ms16":0}\n':''});
  await assert.rejects(layerTime(workers()[0],{bin:'/x',platform:'linux',run}),/Invalid layer time/);
});

test('Metal placement times the worker kernel policy and caches fixed and measured paths separately',async t=>{
  const old=process.env.MOENET_GPU_FIXED_PATH;
  t.after(()=>{if(old===undefined) delete process.env.MOENET_GPU_FIXED_PATH;else process.env.MOENET_GPU_FIXED_PATH=old;});
  const card={id:'Vulkan0',backend:'metal',path:'simd',arch:'apple',driver:'Metal',index:0,pci:'0',sha256:{library:'ab'}};
  const calls=[];
  const time=w=>layerTime(w,{platform:'darwin',bin:'/mock',run:async(_,args)=>{
    calls.push(args);
    return {stdout:JSON.stringify({kind:'moenet-layer-time-v1',ms8:2,ms16:args.includes('kernels=measure')?3:5})};
  }});
  process.env.MOENET_GPU_FIXED_PATH='1';
  const fixed=await measuredLayers([card],{},time);
  assert.equal(fixed.value,'Vulkan0=2:5');
  assert.deepEqual(Object.keys(fixed.times),['ab apple Metal simd 0']);
  delete process.env.MOENET_GPU_FIXED_PATH;
  const auto=await measuredLayers([card],fixed.times,time);
  assert.equal(auto.value,'Vulkan0=2:3');
  assert.equal((await measuredLayers([card],auto.times,time)).value,auto.value);
  assert.equal(calls.length,2);
  assert.ok(!calls[0].includes('--options'));
  assert.deepEqual(calls[1],[...calls[0],'--options','kernels=measure']);
  process.env.MOENET_GPU_FIXED_PATH='1';
  assert.equal((await measuredLayers([card],{...auto.times,...fixed.times},time)).value,fixed.value);
  assert.equal(calls.length,2);
});

test('the planner reserves runtime memory for announced native workers only',()=>{
  assert.deepEqual([undefined,{backend:'vulkan'},{backend:'unreported'}].map(w=>runtimeReserve(w)),[0,0,0]);
  for(const w of [{backend:'hip',arch:'gfx906'},{backend:'hip',arch:'gfx1201'},{backend:'cuda',arch:'compute 12.0'},{backend:'sycl',arch:'new'}])
    assert.equal(runtimeReserve(w),768*2**20);
  const plan=native=>gpuPlan(16384,1,'mxfp4',[14,14],4096,16,'adaptive',true,native).sites.linux.gpus[0].estimatedVramBytes;
  assert.equal(plan([false,9])-plan([false,4]),5);
  assert.equal(plan([false,true])-plan([false,4]),768*2**20-4);
  // Sending ahead adds state for llama.cpp's workers and leaves each card's own reserve in place.
  const card=(native,mode)=>gpuPlan(16384,2,'mxfp4',[14,7,7],4096,16,mode,true,native).sites.linux.gpus.map(g=>g.estimatedVramBytes);
  const reserve=[0,768*2**20,512*2**20],none=[0,4,4],own=mode=>card(reserve,mode).map((b,i)=>b-card(none,mode)[i]);
  for(const mode of ['adaptive','ahead']) assert.deepEqual(own(mode),[768*2**20-4,512*2**20-4]);
  assert.deepEqual(card(reserve,'ahead'),card(reserve,'adaptive'));
  card([0,0,0],'ahead').forEach((bytes,i)=>assert.ok(bytes>card([0,0,0],'adaptive')[i]));
});

const b50={id:'Vulkan0',name:'Intel(R) Arc(tm) Pro B50 Graphics (BMG G21)',type:'GPU',pciId:'8086:e212',deviceId:'0000:04:00.0'};
const both=(syclError=null)=>({kind:'moenet-native-info-v1',backends:[
  {backend:'hip',error:null,devices:[{index:0,name:'x',arch:'gfx1201',driver:'HIP 7.16',paths:['matrix','dot','baseline'],deviceId:r9700.deviceId}]},
  {backend:'cuda',error:'library missing, or its GPU runtime is not installed',devices:[]},
  {backend:'sycl',error:syclError,devices:syclError?[]:[{index:0,name:'x',arch:'intel_gpu_bmg_g21',driver:'1.18',paths:['matrix','baseline'],deviceId:b50.deviceId}]}]});
test('an Arc Pro B50 runs the SYCL worker beside a HIP card',async()=>{
  const files=async backend=>({worker:'a',library:backend}),pair=site(['Vulkan0','Vulkan1']);
  const workers=await resolveWorkers(pair,async()=>[b50,r9700],{inventory:async()=>both(),files});
  assert.deepEqual(workers.map(w=>[w.id,w.backend,w.index,w.path,w.sha256.library]),[['Vulkan0','sycl',0,'matrix','sycl'],['Vulkan1','hip',0,'matrix','hip']]);
  const measured=await measuredLayers(workers,{},async w=>w.backend==='sycl'?{ms8:3,ms16:5}:{ms8:1,ms16:1.5});
  assert.equal(measured.value,'Vulkan0=3:5,Vulkan1=1:1.5');
  // A B60 or another Arc card is not taken for one of them.
  for(const pciId of ['8086:e211','8086:e222',undefined]) assert.equal(knownCard({...b50,pciId}),undefined);
});

test('an Arc Pro B70 and a B50 are told apart by PCI address and chip',async()=>{
  const b70={...b50,id:'Vulkan1',name:'Intel(R) Graphics (BMG G31)',pciId:'8086:e223',deviceId:'0000:08:00.0'};
  const native=(index,arch,deviceId)=>({index,name:'x',arch,driver:'1.18',paths:['matrix','baseline'],deviceId});
  const run=(...devices)=>resolveWorkers(site(['Vulkan0','Vulkan1']),async()=>[b50,b70],{files:async backend=>({worker:'a',library:backend}),
    inventory:async()=>({kind:'moenet-native-info-v1',backends:[{backend:'sycl',error:null,devices}]})});
  // The two lists need not have the same order.
  const workers=await run(native(0,'intel_gpu_bmg_g31',b70.deviceId),native(1,'intel_gpu_bmg_g21',b50.deviceId));
  assert.deepEqual(workers.map(w=>[w.id,w.index,w.arch]),[['Vulkan0',1,'intel_gpu_bmg_g21'],['Vulkan1',0,'intel_gpu_bmg_g31']]);
  await assert.rejects(run(native(0,'intel_gpu_bmg_g21',b70.deviceId),native(1,'intel_gpu_bmg_g21',b50.deviceId)),/Expected sycl intel_gpu_bmg_g31/);
});

test('missing native architecture never bypasses chip and backend validation',async()=>{
  const files=async()=>assert.fail('invalid device reached binary selection');
  for(const arch of [undefined,null,'','  ',false,{}]) {
    for(const gpu of [b50,vega('Vulkan0','1002:66a1')]) {
      const inventory=async()=>{
        const info=both();
        Object.assign(info.backends[2].devices[0],{arch,deviceId:gpu.deviceId});
        return info;
      };
      await assert.rejects(resolveWorkers(site(['Vulkan0']),async()=>[gpu],{inventory,files}),
        /Missing native architecture for Vulkan0/);
    }
    // CUDA cards are identified by name but still require a reported architecture.
    assert.throws(()=>checkNative({id:'Vulkan0',type:'GPU',name:'RTX 5090'},
      {backend:'cuda',arch}),/Missing native architecture/);
  }
});

test('a missing Intel runtime is named, and never affects another card',async()=>{
  const files=async()=>({worker:'a',library:'b'}),inventory=async()=>both('library missing, or its GPU runtime is not installed');
  await assert.rejects(resolveWorkers(site(['Vulkan0']),async()=>[b50],{inventory,files}),e=>
    /sycl: library missing.*intel-oneapi-compiler-dpcpp-cpp-runtime-2026\.2/.test(e.message)&&!/cuda/.test(e.message));
  assert.equal((await resolveWorkers(site(['Vulkan1']),async()=>[r9700],{inventory,files}))[0].backend,'hip');
});

test('a Tesla P40, whose name leaves out NVIDIA, gets the driver\'s free memory, PCI ID and driver version',async()=>{
  const listed={id:'Vulkan0',name:'Tesla P40',type:'GPU',deviceId:'0000:03:00.0',freeBytes:24*2**30,totalBytes:24*2**30};
  const smi=async()=>'00000000:03:00.0, 22000, 0x1B3810DE, 582.70\n';
  const {devices:[g]}=await deviceMemory({devices:[listed]},{smi,platform:'win32'});
  assert.deepEqual([g.freeBytes,g.pciId,g.driverVersion,g.memorySource],[22000*2**20,'10de:1b38','582.70','vulkan+nvidia-smi']);
  assert.equal(knownCard(g).card,'Tesla P40');
});
