import {test} from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,writeFile,rm,readFile} from 'node:fs/promises';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {fileURLToPath} from 'node:url';
import {flashPins} from '../runtime/wan/flash-expert-pins.mjs';
import {flashDecoderExit} from '../runtime/wan/decoder.mjs';
import {flashDecoderBinding,flashMemory,flashAllocations,flashInventory,flashRoute,flashStageSpec,checkFlashStage,checkFlashBudget,verifyFlashSite} from '../runtime/wan/flash-runtime.mjs';
const snapshot=JSON.parse(await readFile(new URL('../examples/flash-workers.json',import.meta.url)));
const options={epoch:8,manifestSha256:'f'.repeat(64)};
const {plan,session}=flashRoute(snapshot,options);
const lab=plan.devices.filter(d=>d.site==='lab');
const workers=lab.map((d,i)=>({id:d.deviceId,index:i,backend:d.worker.backend,arch:d.worker.arch,
  path:'matrix',slots:String(i),pci:'0000:0'+i+':00.0'}));

test('Flash decoder failures preserve the assertion and exit code inside the server log limit',()=>{
  const assertion='GGML_ASSERT(n_ubatch > n_keep_tail) failed';
  const stderr='graph setup '.repeat(120)+'\r\nC:/private/build/src/llama-batch.cpp:865: '+assertion+'\r\n';
  assert.equal(flashDecoderExit(stderr,3221226505,null).slice(0,300),'Decoder exited (3221226505): '+assertion);
  assert.equal(flashDecoderExit('setup\nworker stopped\n',null,'SIGTERM'),'Decoder exited (SIGTERM): worker stopped');
  assert.ok(flashDecoderExit('a'.repeat(2000)+' failed',1,null).slice(0,300).endsWith(' failed'));
});

test('automatic Windows budget uses current free memory without a 23 GiB ceiling',()=>{
  const site='coordinator',deviceId='0000:01:00.0',totalBytes=32607*2**20;
  const gpu={id:'Vulkan0',type:'GPU',name:'NVIDIA GeForce RTX 5090',deviceId,totalBytes};
  const native={deviceId,totalBytes,index:0,arch:'sm_120',paths:['matrix']};
  const probe=(mib,other=mib,limit)=>flashInventory({site,vramLimit:limit},true,
    [{...gpu,freeBytes:mib*2**20},{id:'Vulkan1',type:'GPU',name:'unsupported'}],
    {backends:[{backend:'cuda',devices:[{...native,freeBytes:other*2**20}]}]},'win32');
  const input=structuredClone(snapshot);
  for(const s of input.sites.slice(1)) for(const d of s.devices)
    d.freeBytes=d.worker?.backend==='hip'?33664364544:d.freeBytes-2**30;
  for(const [a,b] of [[25437,26054],[26054,26054],[26054,25500]]) {
    const info=probe(a,b);
    input.sites[0]=info.snapshot;
    const placement=flashRoute(input,options).plan;
    const [card]=placement.devices;
    assert.equal(card.budgetBytes,Math.min(a,b)*2**20);
    assert.equal(card.vramLimitBytes,undefined);
    const binding=flashDecoderBinding(card,info.gpus);
    assert.deepEqual(binding,{strictDevice:'Vulkan0',card:{name:gpu.name,deviceId}});
    for(const invalid of [[],[gpu,gpu],[{...gpu,type:'IGPU'}],[{...gpu,deviceId:'0000:02:00.0'}]])
      assert.throws(()=>flashDecoderBinding(card,invalid),/coordinator GPU binding/);
    assert.ok(card.spareBytes>2*2**30);
    assert.equal(placement.expertMoves[0].experts,192);
    const fresh=probe(22000);
    assert.throws(()=>checkFlashBudget([card],fresh.workers,fresh.gpus,fresh.inventory),/memory/);
  }
  input.sites[0]=probe(30000).snapshot;
  const larger=flashRoute(input,options).plan;
  assert.equal(larger.layerCounts[0],2);
  assert.deepEqual(larger.expertMoves,[]);
  assert.equal(probe(26054,26054,'Vulkan0=23GiB').snapshot.devices[0].vramLimitBytes,23*2**30);
});

test('Flash accounts for native state and expert buffers on the correct physical card',()=>{
  const line='MOENET_GPU_MEMORY WEIGHTS 500 STATE 400 SCRATCH 100 HOST 10';
  const m=plan.expertMoves[0],header='MOENET_GPU_EXPERT_MOVE BLOCK 9 FIRST 384 WEIGHTS '+m.bytes+' SCRATCH 300 HOST 400';
  const starter=flashMemory([header,line],400n,m);
  const other=flashMemory([line],400n);
  assert.throws(()=>flashMemory([line],400n,m),/count/);
  assert.throws(()=>flashMemory([header.replace('384','320'),line],400n,m),/expert/);
  assert.throws(()=>flashMemory([line],300n),/allocation/);
  const local=lab.slice(0,2);
  const stages=local.map(({id},i)=>({id,memory:i?other:starter}));
  const budgets=new Map(local.map(d=>[d.id,d.budgetBytes]));
  const result=flashAllocations(local,stages,budgets);
  assert.equal(result[0].allocated,1000);
  assert.equal(result[1].allocated,1300+m.bytes);
  budgets.set(local[1].id,result[1].allocated+result[1].reserve-1);
  assert.throws(()=>flashAllocations(local,stages,budgets),/exceed/);
  const [first]=plan.devices;
  const main=[{id:first.id,memory:other}];
  budgets.set(first.id,first.budgetBytes);
  const decoder={weightBytes:20,headBytes:30,cacheBytes:40,headCacheBytes:50,computeBytes:60};
  assert.equal(flashAllocations([first],main,budgets,decoder)[0].allocated,1200);
  assert.throws(()=>flashAllocations([first],main,budgets,{...decoder,headBytes:NaN}),/decoder/);
});

test('launch binds Flash layers and the moved suffix to the correct HIP peer',()=>{
  const spec=flashStageSpec(plan,session,lab[0],workers,flashPins,'local');
  assert.equal(spec.env.MNB_MODEL,plan.model);
  assert.equal(spec.env.MNB_HIP_EXPERT_MOVE,'9,384,1,0000:01:00.0');
  assert.equal(spec.env.MOENET_CONTEXT,'1048576');
  assert.equal(spec.env.MOENET_GPU_ROWS,'8');
  assert.deepEqual(spec.blocks,[4,5,7,8,9]);
  assert.equal(spec.env.MOENET_RETURN_HEAD,undefined);
  const receiver=flashStageSpec(plan,session,lab[1],workers,flashPins,'local');
  assert.equal(receiver.env.MNB_HIP_EXPERT_MOVE,undefined);
  // On Linux the owner sees itself and its helper. The helper's own worker sees one card.
  if(process.platform==='linux') {
    const seen=s=>[s.env.HIP_VISIBLE_DEVICES,s.env.MNB_DEVICE.split(',').at(-1),s.index];
    assert.deepEqual([seen(spec),seen(receiver)],[['0,1','0',0],['1','0',0]]);
    // HIP often counts the cards in another order than Vulkan.
    const other=workers.map((w,i)=>({...w,index:9-i,slots:String(9-i)}));
    const from=flashStageSpec(plan,session,lab[0],other,flashPins,'local'),to=flashStageSpec(plan,session,lab[1],other,flashPins,'local');
    assert.deepEqual([seen(from),seen(to)],[['8,9','1',1],['8','0',0]]);
    assert.equal(from.env.MNB_HIP_EXPERT_MOVE,'9,384,0,0000:01:00.0');
  }
  const tail=flashStageSpec(plan,session,plan.devices.at(-1),[{id:'Vulkan0',backend:'cuda',slots:'0',path:'matrix'}],flashPins,'local');
  assert.equal(tail.env.MOENET_TAIL_GGUF,join('local','flash-tail.gguf'));
  assert.equal(tail.env.MOENET_RETURN_HEAD,'1');
  assert.deepEqual(tail.blocks,[46,48,49]);
});

test('Flash startup refuses stale workers, insufficient memory, wrong card and rollback state',()=>{
  const d=lab[0],w=workers[0];
  const b=Buffer.alloc(24);
  b.write('RDG4');b.writeUInt32LE(5,4);b.writeUInt32LE(session.context,8);
  b.writeUInt32LE(7<<16,12);b.writeBigUInt64LE(1000n,16);
  checkFlashStage(b,session,d);
  for(const offset of [3,4,8,12,14,23]) {
    const changed=Buffer.from(b);
    changed[offset]^=1;
    assert.throws(()=>checkFlashStage(changed,session,d));
  }
  const card={...d,pci:w.pci};
  const gpu={id:w.id,deviceId:w.pci,freeBytes:d.budgetBytes,totalBytes:d.budgetBytes};
  const inv={backends:[{backend:'hip',devices:[{...gpu,index:0}]}]};
  checkFlashBudget([card],workers,[gpu],inv);
  assert.throws(()=>checkFlashBudget([card],workers,[gpu],inv,{[w.id]:d.estimatedVramBytes-1}),/memory/);
  assert.throws(()=>checkFlashBudget([card],workers,[{...gpu,deviceId:workers[1].pci}],inv),/binding/);
  assert.throws(()=>checkFlashBudget([card],workers,[gpu],{backends:[]}),/Ambiguous/);
});

test('CLI determines which files each site needs and fails before a GPU probe on wrong approval or manifest',async t=>{
  const dir=await mkdtemp(join(tmpdir(),'flash21-'));
  t.after(()=>rm(dir,{recursive:true,force:true}));
  const entry=fileURLToPath(new URL('../tools/flash-trial.mjs',import.meta.url));
  const config=join(dir,'local.json'),route=join(dir,'route.json');
  await writeFile(route,JSON.stringify({snapshot,options}));
  await writeFile(config,JSON.stringify({site:'worker-b',coordinator:false,modelDir:dir}));
  await writeFile(join(dir,'flash-layout.json'),'{}');
  await assert.rejects(verifyFlashSite(dir,session,2),/trusted hash/);
  const run=(...args)=>promisify(execFile)(process.execPath,[entry,...args],{windowsHide:true});
  const result=JSON.parse((await run('plan',route)).stdout);
  assert.equal(result.fingerprint,session.fingerprint);
  assert.equal(result.executionEnabled,false);
  assert.equal(result.shards.length,5);
  assert.equal(result.shards.flatMap(s=>s.files).filter(x=>x.startsWith('flash-layer-')).length,36);
  assert.ok(result.shards[0].files.includes(flashPins.mtp.file));
  assert.ok(result.shards.at(-1).files.includes(flashPins.tail.file));
  for(const mode of ['load','run'])
    await assert.rejects(run(mode,route,config,'--out',join(dir,'result.json')),/not approved/);
  await writeFile(config,JSON.stringify({site:'worker-b',coordinator:false,modelDir:dir,approvedFingerprint:result.fingerprint}));
  await assert.rejects(run('run',route,config,'--out',route),/EEXIST/);
  await assert.rejects(run('load',route,config,'--out',join(dir,'load.json')),/trusted hash/);
  assert.deepEqual(JSON.parse(await readFile(route)),{snapshot,options});
  const probes=[],destination=join(dir,'assembled.json');
  await writeFile(config,JSON.stringify({...options,context:1048576,key:'SECRET'}));
  for(const site of structuredClone(snapshot.sites)) {
    const file=join(dir,site.id+'.json');
    probes.push(file);
    for(const [i,d] of site.devices.entries()) {
      d.pci='0000:0'+i+':00.0';
      d.worker??={backend:'cuda',arch:'sm_89'};
      d.key='SECRET';
    }
    await writeFile(file,JSON.stringify(site));
  }
  const assembled=JSON.parse((await run('assemble',config,...probes,'--out',destination)).stdout);
  assert.doesNotMatch(await readFile(destination,'utf8'),/SECRET/);
  const check=JSON.parse((await run('plan',destination)).stdout);
  assert.equal(check.fingerprint,assembled.fingerprint);
  assert.equal(check.devices.length,11);
  // Five sites: one fixed format, exact unless the settings name another.
  const written=async()=>JSON.parse(await readFile(destination,'utf8')).options;
  assert.equal((await written()).format,'float32');
  await rm(destination);
  await assert.rejects(run('assemble',config,...probes,'--out',destination,'--wan-format','int8'),/need a route of two sites/);
  await writeFile(config,JSON.stringify({...options,context:1048576,format:'bf16'}));
  await run('assemble',config,...probes,'--out',destination);
  assert.equal((await written()).format,'bf16');
  // Two sites: one format for each class of link, unless the settings fix one.
  const lab=JSON.parse(await readFile(new URL('../examples/flash-lab.json',import.meta.url))).sites,two=[];
  for(const [n,site] of lab.entries()) {
    for(const [i,d] of site.devices.entries()) d.pci='0000:'+n+i+':00.0';
    two.push(join(dir,'two-'+site.id+'.json'));
    await writeFile(two.at(-1),JSON.stringify(site));
  }
  const pair=async(extra,...flags)=>{
    await rm(destination,{force:true});
    await writeFile(config,JSON.stringify({...options,context:32768,...extra}));
    await run('assemble',config,...two,'--out',destination,...flags);
    const {format,formats}=await written();
    return format??formats;
  };
  assert.deepEqual(await pair({}),{wan:'int8',lan:'float32'});
  assert.deepEqual(await pair({},'--wan-format','float32'),{wan:'float32',lan:'float32'});
  assert.equal(await pair({format:'float32'}),'float32');
  await assert.rejects(pair({format:'float32'},'--wan-format','int8'),/Remove "format"/);
  const mismatched=JSON.parse(await readFile(probes[1],'utf8'));
  await writeFile(probes[1],JSON.stringify({...mismatched,manifestSha256:'0'.repeat(64)}));
  await assert.rejects(run('assemble',config,...probes,'--out',join(dir,'bad-route.json')),/different Flash split/);
});
