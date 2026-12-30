// The macOS worker with a stand-in for the Mac: no GPU, no vm_stat, no Metal library.
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {mkdir,mkdtemp,readFile,rm,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {dirname,join} from 'node:path';
import {gpuInventory,gpuMemory,listGpus,metalDevices,reclaimable,systemReserve} from '../runtime/wan/gpu-list.mjs';
import {gpuBin} from '../runtime/wan/gpu-bin.mjs';
import {pciAddress} from '../runtime/wan/gpu-memory.mjs';
import {chosenWorkers,libraryName,matchNative,peerWorkers,resolveWorkers,workerChoice,workerSummary} from '../runtime/wan/gpu-native.mjs';
import {discoverLinuxGpus} from '../runtime/wan/gpu-discovery.mjs';
import {flashInventory} from '../runtime/wan/flash-runtime.mjs';
import {checkFlashQualification,qualifyFlashSite} from '../runtime/wan/flash-qualification.mjs';
import {flashQualify} from '../tools/flash-qualify.mjs';
import {requireSpace} from '../runtime/wan/gpu-transfer.mjs';
import {stayAwake} from '../runtime/wan/awake.mjs';
import {packageMac,programs} from '../tools/package-macos.mjs';

const gib=2**30,total=128*gib;
const pages={free:10*gib/16384,file:30*gib/16384,purgeable:gib/16384};
const vm=(p=pages)=>'Mach Virtual Memory Statistics: (page size of 16384 bytes)\n'+
  'Pages free:                               '+p.free+'.\nPages active:                             999999.\n'+
  'Pages purgeable:                            '+p.purgeable+'.\n"Translation faults":                    1234567.\n'+
  'File-backed pages:                        '+p.file+'.\nAnonymous pages:                         888888.\n';
const device={index:0,name:'Apple M5 Max',deviceId:'metal:0',arch:'applegpu_test',driver:'macOS 27.0.1 (test)',
  freeBytes:107*gib,totalBytes:107*gib,paths:['matrix','simd','baseline']};
const inventory=(change={})=>({kind:'moenet-native-info-v1',backends:[{backend:'cpu',devices:[]},{backend:'metal',devices:[{...device,...change}]}]});
const list=(p,change)=>metalDevices(inventory(change),{stat:async()=>vm(p),total});

test('unified memory counts only what macOS can free, less a reserve, and never more than Metal allows',async()=>{
  assert.equal(reclaimable(vm()),41*gib);
  assert.equal(systemReserve(total),8*gib);
  assert.equal(systemReserve(16*gib),4*gib);
  const [gpu]=(await list()).devices;
  assert.deepEqual([gpu.id,gpu.type,gpu.deviceId,gpu.freeBytes,gpu.totalBytes],['Vulkan0','GPU','metal:0',33*gib,107*gib]);
  assert.equal((await list({...pages,file:200*gib/16384})).devices[0].freeBytes,107*gib);
  assert.equal((await list({free:1,file:1,purgeable:1})).devices[0].freeBytes,0);
  assert.equal((await list(pages,{freeBytes:5*gib})).devices[0].freeBytes,5*gib);
  for(const text of ['',vm().replace('Pages free','Pages idle'),vm().replace('16384 bytes','? bytes')])
    assert.throws(()=>reclaimable(text),/vm_stat/);
  await assert.rejects(list(pages,{totalBytes:0}),/Metal memory/);
  await assert.rejects(list(pages,{freeBytes:device.totalBytes+1}),/Metal memory/);
  const duplicate=inventory();
  duplicate.backends[1].devices.push({...device,index:1,deviceId:'metal:1'});
  await assert.rejects(metalDevices(duplicate),/one unified/);
  await assert.rejects(list(pages,{deviceId:'metal:1'}),/one unified/);
  await assert.rejects(metalDevices({backends:[{backend:'metal',error:'no library',devices:[]}]}),/no library.*build-macos/);
  await assert.rejects(metalDevices({backends:[{backend:'metal',devices:[]}]}),/Apple Silicon/);
  const table=await listGpus({platform:'darwin'},{native:async()=>inventory(),stat:async()=>vm(),total});
  assert.equal(gpuMemory(table,'darwin'),table);
  let scans=0;
  const both=await gpuInventory({platform:'darwin'},{native:async()=>{scans++;return inventory();},stat:async()=>vm(),total});
  assert.deepEqual(both,{...table,native:inventory()});
  assert.equal(scans,1);
});

test('a Mac selects its Metal worker without Vulkan, by device number and file names of macOS',async()=>{
  assert.equal(pciAddress('metal:0'),'metal:0');
  for(const bad of ['metal:','metal:00','metal:100','metal:0 ','Metal:0',['metal:0']]) assert.equal(pciAddress(bad),undefined);
  assert.equal(libraryName('metal','darwin'),'libmoenet_metal.dylib');
  assert.equal(libraryName('hip','linux'),'libmoenet_hip.so');
  assert.match(gpuBin('darwin'),/macos-native$/);
  assert.deepEqual(chosenWorkers({},'darwin'),{backend:'native'});
  assert.deepEqual(chosenWorkers({},'linux'),{});
  assert.throws(()=>chosenWorkers({backend:'vulkan'},'darwin'),/only native Metal/);
  const {devices}=await list(),choice=workerChoice(chosenWorkers({},'darwin'),['Vulkan0']);
  const [w]=matchNative(choice,devices,inventory());
  assert.deepEqual([w.backend,w.path,w.index,w.pci,w.slots],['metal','matrix',0,'metal:0','0']);
  assert.equal(matchNative(choice,devices,inventory({paths:['simd','baseline']}))[0].path,'simd');
  assert.throws(()=>matchNative(choice,devices,inventory({index:1})),/Invalid native GPU inventory/);
  const other=inventory();
  other.backends[1].backend='cuda';
  assert.throws(()=>matchNative(choice,devices,other),/Invalid native GPU inventory/);
  assert.throws(()=>matchNative([{...choice[0],experts:'nvfp4'}],devices,inventory()),/Blackwell/);
});

test('registration, discovery and the peer accept the Metal worker with its self-test pending',async()=>{
  const {devices}=await list(),files=async()=>({worker:'1'.repeat(64),library:'2'.repeat(64)});
  const [w]=await resolveWorkers({site:'linux',profile:'mxfp4',linuxDevices:['Vulkan0'],backend:'native'},async()=>devices,
    {inventory:async()=>inventory(),files});
  assert.equal(w.arch,device.arch);
  const [peer]=peerWorkers([workerSummary(w)],['Vulkan0'],'mxfp4');
  assert.equal(peer.backend,'metal');
  for(const bad of [{path:'dot'},{experts:'nvfp4'}])
    assert.throws(()=>peerWorkers([{...peer,...bad}],['Vulkan0'],'mxfp4'),/Invalid native GPU worker/);
  const found=await discoverLinuxGpus({vramLimit:'Vulkan0=12GiB'},
    {vulkan:async()=>list(),inventory:async()=>inventory(),memory:async t=>t,files});
  assert.deepEqual(found.skipped,[]);
  assert.equal(found.devices[0].budgetBytes,12*gib);
});

async function flashSite(t) {
  const bin=await mkdtemp(join(tmpdir(),'moenet-mac-'));
  t.after(()=>rm(bin,{recursive:true,maxRetries:3}));
  for(const name of programs) await writeFile(join(bin,name),name);
  const {devices:gpus}=await list(),config={site:'mac',bin,devices:['Vulkan0'],coordinator:false};
  const probe=local=>flashInventory(local,false,gpus,inventory(),'darwin');
  const calls=[],run=async(exe,args)=>{
    calls.push(args);
    return {stdout:'metal device 0 (used): '+device.name+', '+device.arch+', driver '+device.driver+', 107.0 GB, paths matrix,simd,baseline\n'+
      (args.includes('--flash')?'Flash logit router v1, synthetic layers\n':'')+
      'features 0x700, subgroup sizes 0x20, int8 tile 0x0x0\npath matrix\nPASSED: 0 of 146 checks failed\n'};
  };
  return {bin,gpus,config,probe,calls,run};
}

test('Flash offers the Mac as a worker only, and tests it before the first connection',async t=>{
  const {bin,gpus,config,probe,calls,run}=await flashSite(t),{snapshot,workers}=probe(config);
  assert.deepEqual(snapshot.devices[0].worker,{backend:'metal',arch:device.arch,expertIpc:false});
  assert.throws(()=>flashInventory(config,true,gpus,inventory(),'darwin'),/Unsupported Flash GPU/);
  const plan={devices:[{site:'mac',deviceId:'Vulkan0',pci:'metal:0',worker:snapshot.devices[0].worker}]},log=()=>{};
  const changed={devices:[{...plan.devices[0],worker:{...plan.devices[0].worker,arch:'other'}}]};
  await assert.rejects(qualifyFlashSite({config,plan:changed,state:bin,probe,log},{platform:'darwin',run}),/probe differs/);
  assert.equal(calls.length,0);
  const pass=await qualifyFlashSite({config,plan,state:bin,probe,log},{platform:'darwin',run});
  assert.deepEqual(calls.map(a=>[a[1],a[3],a.includes('--flash'),a.includes('--small')]),
    [['metal','matrix',false,true],['metal','matrix',false,false],['metal','matrix',true,true],['metal','matrix',true,false]]);
  await checkFlashQualification({config,workers,gpus,qualification:pass},{platform:'darwin',run,log});
  assert.equal(calls.length,4);
  await assert.rejects(checkFlashQualification({config,workers:[{...workers[0],driver:'macOS 28.0 (x)'}],gpus,qualification:pass},
    {platform:'darwin',run,log}),/changed/);
  await writeFile(join(bin,'libmoenet_metal.dylib'),'other');
  await assert.rejects(checkFlashQualification({config,workers,gpus,qualification:pass},{platform:'darwin',run,log}),/not passed the self-test/);
  await assert.rejects(qualifyFlashSite({config,plan,state:bin,probe,log},{platform:'linux',run}),/requires macOS/);
});

test('the offline Flash check takes the Metal device number instead of a PCI address',async t=>{
  const {bin,config,probe,run}=await flashSite(t),file=join(bin,'local.json'),state=join(bin,'state');
  await writeFile(file,JSON.stringify(config));
  const deps={platform:'darwin',probe,run,log:()=>{}};
  const r=JSON.parse(await flashQualify([file,'--state',state,'--pci','metal:0'],deps));
  assert.deepEqual([r.passed,r.backend,r.arch,r.path],[true,'metal',device.arch,'matrix']);
  await assert.rejects(flashQualify([file,'--state',state,'--pci','0000:01:00.0'],deps),/metal:0/);
  await assert.rejects(flashQualify([file,'--state',state,'--pci','metal:0'],{...deps,platform:'linux'}),/Linux HIP/);
});

test('a transfer that cannot fit is refused before its first byte',async t=>{
  const dir=await mkdtemp(join(tmpdir(),'moenet-space-'));
  t.after(()=>rm(dir,{recursive:true,maxRetries:3}));
  const files=[{file:'a',bytes:3e9},{file:'b',bytes:2e9}];
  await assert.rejects(requireSpace(dir,files,async()=>5.5e9),/need 5\.0 GB.*only 5\.5 GB/);
  await requireSpace(dir,files,async()=>6.1e9);
  // Present files need nothing more, and a started one only its rest.
  await writeFile(join(dir,'a'),'x');
  await assert.rejects(requireSpace(dir,files,async()=>6.1e9),/Wrong existing length/);
  files[0].bytes=1;
  await assert.rejects(requireSpace(dir,files,async()=>3e9),/need 2\.0 GB/);
  files[1].bytes=2;
  await writeFile(join(dir,'b.partial'),'x');
  await requireSpace(dir,files,async()=>gib+1);
  await assert.rejects(requireSpace(dir,files,async()=>gib),/Insufficient disk space/);
  await writeFile(join(dir,'b.partial'),'xxx');
  await assert.rejects(requireSpace(dir,files,async()=>gib),/Invalid partial transfer/);
  files[1].bytes=1;
  await writeFile(join(dir,'b'),'x');
  await requireSpace(dir,files,async()=>0);
});

test('only working commands keep a Mac awake, until they end',()=>{
  const calls=[],run=(...a)=>{calls.push(a);return {on() {},unref() {}};},at={platform:'darwin',run,pid:42};
  assert.equal(stayAwake('--worker',[],at)&&stayAwake('flash',['run'],at),true);
  assert.deepEqual(calls[0].slice(0,2),['/usr/bin/caffeinate',['-is','-w','42']]);
  assert.equal(stayAwake('flash',['plan'],at)||stayAwake('verify',[],at)||stayAwake('--worker',[],{...at,platform:'linux'}),false);
  assert.equal(stayAwake('flash',['connect','--site','mac'],at),true);
  assert.equal(stayAwake('flash',['connect','--help'],at),false);
  assert.equal(calls.length,3);
});

test('the Mac package holds committed files, the four programs and Node.js, all with checksums',async t=>{
  const dir=await mkdtemp(join(tmpdir(),'moenet-pack-'));
  t.after(()=>rm(dir,{recursive:true,maxRetries:3}));
  const put=async(p,text)=>{await mkdir(dirname(join(dir,p)),{recursive:true});await writeFile(join(dir,p),text);};
  const tracked=['package.json','LICENSE','tools/gpu-cli.mjs','runtime/wan/gpu-list.mjs','packaging/moenet','test/x.test.mjs','runtime/backend/build.sh'];
  for(const p of tracked) await put(p,p==='package.json'?'{"version":"1.2.3"}':p);
  for(const p of programs) await put('.cache/macos-native/'+p,p);
  await put('.cache/node/bin/node','node');
  await put('.cache/node/LICENSE','terms');
  let status='';
  const git=(...a)=>a[0]==='status'?status:a[0]==='rev-parse'?'a'.repeat(40)+'\n':tracked.join('\n')+'\n';
  const options={root:dir,git,platform:'darwin arm64'},out=join(dir,'out.tar.gz');
  await packageMac(out,options);
  const names=execFileSync('tar',['-tzf',out],{encoding:'utf8'}).split(/\r?\n/).filter(n=>n&&!n.endsWith('/'));
  const top='moenet-1.2.3-macos-arm64/';
  assert.deepEqual(names.sort(),['LICENSE','bin/node',...programs.map(p=>'bin/'+p),'bundle.json','moenet','notices/LICENSE-node','package.json',
    'runtime/wan/gpu-list.mjs','tools/gpu-cli.mjs'].map(n=>top+n).sort());
  const info=JSON.parse(execFileSync('tar',['-xzOf',out,top+'bundle.json'],{encoding:'utf8'}));
  assert.deepEqual([info.platform,info.arch,Object.keys(info.sha256).length],['darwin','arm64',names.length-1]);
  status=' M package.json';
  await assert.rejects(packageMac(out,options),/local changes/);
  await assert.rejects(packageMac(out,{...options,platform:'linux x64'}),/Apple Silicon/);
});

test('the build script pins the same Node.js as the other packages',async()=>{
  const text=await readFile(new URL('../runtime/backend/build-macos.sh',import.meta.url),'utf8');
  const release=await readFile(new URL('../tools/package-binaries.py',import.meta.url),'utf8');
  const version=/^NODE = "node-(v[\d.]+)"/m.exec(release)[1];
  assert.ok(text.includes('name=node-'+version+'-darwin-arm64')&&text.includes('/dist/'+version+'/'));
});
