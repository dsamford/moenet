import test from 'node:test';
import assert from 'node:assert/strict';
import {discoverLinuxGpus,maxLinuxDevices} from '../runtime/wan/gpu-discovery.mjs';
import {measuredLayers,resolveWorkers} from '../runtime/wan/gpu-native.mjs';
import {parseVramLimit} from '../runtime/wan/gpu-memory.mjs';

const gib=2**30;
const vulkan=devices=>({kind:'moenet-vulkan-info-v1',devices});
const native=backends=>({kind:'moenet-native-info-v1',backends});
const memory=async info=>info;
const files=async backend=>({worker:'0'.repeat(64),library:{hip:'a',sycl:'b',cuda:'c'}[backend].repeat(64)});
function gpu(id,bus,name,pciId,free=14) {
  return {id:'Vulkan'+id,name,type:'GPU',deviceId:'0000:'+bus+':00.0',pciId,freeBytes:free*gib,totalBytes:32*gib};
}
const amd=(n,bus)=>gpu(n,bus,'AMD Radeon AI PRO R9700','1002:7551');
const intel=(n,bus)=>gpu(n,bus,'Intel Arc Pro B50','8086:e212');
const nvidia=(n,bus)=>gpu(n,bus,'NVIDIA GeForce RTX 4090','10de:2684');
const arch={hip:'gfx1201',cuda:'sm_89',sycl:'intel_gpu_bmg_g21'};
const device=(gpu,backend,index=0)=>({index,deviceId:gpu.deviceId,driver:'7',paths:['matrix','baseline'],arch:arch[backend],
  totalBytes:gpu.totalBytes,freeBytes:gpu.freeBytes});
const group=(backend,...devices)=>({backend,devices});
function probe(cards,backends,extra={}) {
  return {vulkan:async()=>vulkan(cards),inventory:async()=>native(backends),memory,files,...extra};
}

test('two Arcs, four R9700s and a 4090 keep PCI order across ordinal and backend permutations',async()=>{
  const a=amd(8,'01'),b=amd(1,'02'),c=amd(5,'05'),d=amd(3,'0a'),e=intel(7,'07'),f=intel(2,'03'),g=nvidia(6,'04');
  const cards=[a,b,f,g,c,e,d];
  const backends=[
    group('cuda',{...device(g,'cuda'),deviceId:'00000000:04:00.0'}),
    group('hip',...[d,b,c,a].map((g,i)=>device(g,'hip',i))),
    group('sycl',device(e,'sycl'),device(f,'sycl',1))
  ];
  const checks=[],listing=probe([e,a,g,f,d,b,c],backends,{files:async backend=>{checks.push(backend);return files(backend);}});
  const result=await discoverLinuxGpus({profile:'mxfp4-q8'},listing);
  assert.deepEqual(result.skipped,[]);
  assert.deepEqual(result.linuxDevices,cards.map(c=>c.id));
  assert.deepEqual(result.devices.map(d=>d.pci),cards.map(c=>c.deviceId));
  assert.deepEqual(result.workers.map(w=>w.backend),['hip','hip','sycl','cuda','hip','sycl','hip']);
  assert.deepEqual(result.workers.map(w=>w.index),[3,1,1,0,2,0,0]);
  assert.deepEqual(result.workers.map(w=>w.pci),cards.map(c=>c.deviceId));
  assert.equal(result.workers[0].slots.split(',')[8],'3');
  assert.deepEqual(checks,['hip','sycl','cuda']);
  const same=await resolveWorkers({site:'linux',profile:'mxfp4-q8',linuxDevices:result.linuxDevices,backend:'native'},
    async()=>cards,{inventory:listing.inventory,files});
  assert.deepEqual(same,result.workers);
  let measured=0;
  const times=await measuredLayers(result.workers,{},async()=>({ms8:++measured,ms16:10+measured}));
  assert.equal(measured,7);
  assert.equal(Object.keys(times.times).length,7);
});

test('one bad native device, path or unavailable library cannot suppress healthy cards',async()=>{
  const a=amd(1,'04'),b=intel(3,'01'),c=nvidia(2,'02'),d=amd(0,'03');
  const base=group('hip',{...device(d,'hip'),paths:null},device(a,'hip',1));
  const cuda=group('cuda',{...device(c,'cuda'),arch:'sm_120'});
  const other={backend:'sycl',error:'not installed',devices:[]};
  const first=await discoverLinuxGpus({},probe([a,b,c,d],[null,base,cuda,other]));
  assert.deepEqual(first.linuxDevices,[a.id]);
  assert.match(first.skipped.find(x=>x.id===c.id).reason,/sm_89/);
  assert.match(first.skipped.find(x=>x.id===b.id).reason,/not installed/);
  const second=await discoverLinuxGpus({},probe([a,b,c],[base,group('cuda',device(c,'cuda')),
    group('sycl',device(b,'sycl'))],{files:async k=>{if(k==='sycl')throw Error('File checksum mismatch');return files(k);}}));
  assert.deepEqual(second.linuxDevices,[c.id,a.id]);
  assert.match(second.skipped[0].reason,/checksum/);
});

test('duplicate PCI aliases cannot duplicate a GPU or escape the tightest limit',async()=>{
  const a=amd(9,'09'),alias={...a,id:'Vulkan2',deviceId:'00000000:09:00.0'},b=amd(3,'02');
  const listing=probe([a,alias,b],[group('hip',device(a,'hip'),device(b,'hip',1))]);
  const ok=await discoverLinuxGpus({vramLimit:'Vulkan9=5GiB,Vulkan2=11GB'},listing);
  assert.deepEqual(ok.linuxDevices,[b.id,alias.id]);
  assert.equal(ok.devices[1].budgetBytes,5*gib);
  assert.equal(ok.devices[1].deviceId,a.deviceId);
  assert.match(ok.skipped[0].reason,/Duplicate PCI/);
  const low=await discoverLinuxGpus({vramLimitBytes:{Vulkan9:2*gib}},listing);
  assert.deepEqual(low.linuxDevices,[b.id]);
  assert.deepEqual(parseVramLimit('auto'),{});
  assert.deepEqual(parseVramLimit('Vulkan9=12.5GB,Vulkan3=1.5GiB'),{Vulkan9:12500000000,Vulkan3:1.5*gib});
  assert.throws(()=>parseVramLimit('Vulkan0=4GB,Vulkan0=3GB'),/Repeated/);
});

test('eligibility follows current free VRAM and recovers without stale reservations',async()=>{
  const a=amd(1,'01'),b=intel(3,'03'),d=device(a,'hip'),s={...device(b,'sycl'),freeBytes:0};
  const listing=probe([a,b],[group('hip',d),group('sycl',s)]);
  d.freeBytes=2*gib;
  assert.deepEqual((await discoverLinuxGpus({},listing)).linuxDevices,[b.id]);
  d.freeBytes=7*gib;
  const result=await discoverLinuxGpus({minFreeBytes:6*gib},listing);
  assert.deepEqual(result.linuxDevices,[a.id,b.id]);
  assert.equal(result.devices[0].freeBytes,7*gib);
  a.freeBytes=2*gib;
  assert.deepEqual((await discoverLinuxGpus({},listing)).linuxDevices,[b.id]);
  b.freeBytes=0;
  assert.deepEqual((await discoverLinuxGpus({},listing)).workers,[]);
});

test('wrong architecture, duplicate native ordinals and unresolvable PCI matches fail closed',async()=>{
  const a=amd(1,'01'),b=amd(3,'03');
  for(const backends of [
    [group('cuda',device(a,'cuda'))],
    [group('hip',device(a,'hip'),device(b,'hip'))],
    [group('hip',device(a,'hip'),device(a,'hip',1))],
    [group('hip',{...device(a,'hip'),paths:['unknown']})],
    [group('hip',{...device(a,'hip'),arch:''})],
    [group('hip',{...device(a,'hip'),deviceId:null})],
  ]) {
    const result=await discoverLinuxGpus({},probe([a],backends));
    assert.equal(result.workers.length,0);
    assert.equal(result.skipped.length,1);
  }
});

test('any discrete card with native kernels is eligible, with or without an entry in the table',async()=>{
  const cards=[gpu(0,'01','NVIDIA GeForce RTX 4090 Laptop GPU','10de:2757'),gpu(1,'02','AMD Radeon RX 9070','1002:7550'),
    gpu(2,'03','Intel(R) Arc(tm) B580 Graphics','8086:e20b'),gpu(3,'04','NVIDIA GeForce GTX 1080','10de:1b80')];
  const found=await discoverLinuxGpus({},probe(cards,[group('cuda',device(cards[0],'cuda')),group('hip',{...device(cards[1],'hip'),arch:'gfx1201'}),
    group('sycl',device(cards[2],'sycl'))]));
  assert.deepEqual(found.linuxDevices,cards.slice(0,3).map(c=>c.id));
  assert.ok(found.workers.every((w,i)=>w.name===cards[i].name&&w.pciId===cards[i].pciId),'the self-test needs both');
  // No library has kernels for the last one.
  assert.match(found.skipped[0].reason,/Vulkan3 .*not to a native backend/);
});

test('no integrated, invalid or duplicate Vulkan devices are launched',async()=>{
  const a=amd(1,'01'),b=nvidia(2,'02'),c=intel(3,'03');
  const listing=probe([a,a,{...b,type:'CPU'},{...c,freeBytes:gib},null,
    {...amd(4,'04'),type:'IGPU'},{...amd(5,'05'),deviceId:'no-PCI'}],
    [],{inventory:async()=>assert.fail('unexpected native probe')});
  const result=await discoverLinuxGpus({},listing);
  assert.deepEqual(result.workers,[]);
  assert.equal(result.skipped.length,7);
  assert.equal((await discoverLinuxGpus({},probe([],[]))).skipped.length,0);
});

test('device cap is applied to eligible cards only and invalid profiles fail before probing',async()=>{
  const cards=Array.from({length:maxLinuxDevices+2},(_,i)=>amd(i,i.toString(16).padStart(2,'0')));
  cards[0].freeBytes=0;
  const listing=probe(cards,[group('hip',...cards.map((g,i)=>device(g,'hip',i)))]);
  const r=await discoverLinuxGpus({},listing);
  assert.ok(maxLinuxDevices>8);
  assert.deepEqual(r.linuxDevices,cards.slice(1,maxLinuxDevices+1).map(g=>g.id));
  assert.ok(r.skipped.some(s=>s.id===cards.at(-1).id&&s.reason==='Site device limit'));
  assert.deepEqual((await discoverLinuxGpus({maxDevices:2},listing)).linuxDevices,cards.slice(1,3).map(g=>g.id));
  for(const invalid of [{maxDevices:maxLinuxDevices+1},{maxDevices:0},{minFreeBytes:-1},{profile:'iq2'},
    {vramLimitBytes:{Vulkan0:0}},{vramLimit:'auto',vramLimitBytes:{}},{experts:'bad'}])
    await assert.rejects(discoverLinuxGpus(invalid,{vulkan:async()=>assert.fail('unexpected probe')}),/discovery|VRAM/);
});
test('a failed native inventory runs at most once per scan and can recover',async()=>{
  const a=amd(1,'01'),b=amd(3,'03');
  let calls=0;
  const listing=probe([a,b],[],{inventory:async()=>{
    if(++calls===1) throw Error('native probe unavailable');
    return native([group('hip',device(a,'hip'),device(b,'hip',1))]);
  }});
  const first=await discoverLinuxGpus({},listing);
  assert.equal(calls,1);
  assert.equal(first.linuxDevices.length,0);
  assert.deepEqual(first.skipped.map(s=>s.reason),Array(2).fill('native probe unavailable'));
  const second=await discoverLinuxGpus({},listing);
  assert.deepEqual(second.linuxDevices,[a.id,b.id]);
  assert.equal(calls,2);
});
