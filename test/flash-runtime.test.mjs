import {test} from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,writeFile,rm,readFile} from 'node:fs/promises';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {fileURLToPath} from 'node:url';
import {flashRouted} from '../runtime/wan/flash-model.mjs';
import {expertRouteRevision} from '../runtime/wan/flash-pools.mjs';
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
  // An expert list may choose others, but never more, of another block or on another card.
  const pci='0000:01:00.0',entry={to:m.to,block:9,backend:'hip',pci,experts:m.experts,bytes:m.bytes},at={moves:[entry]};
  const but=change=>({moves:[{...entry,...change}]});
  const chosen='MOENET_EXPERT_PLACED BLOCK 9 TO hip '+pci+' EXPERTS '+m.experts;
  const pool='MOENET_EXPERT_HELPER_MEMORY hip '+pci+' PAYLOAD '+m.bytes+' WEIGHTS '+m.bytes+' SCRATCH 300 HOST 400';
  const {peer,...own}=starter;
  assert.deepEqual(flashMemory([chosen,pool,line],400n,m,at),{...own,peers:[peer]});
  // A helper's tables are not experts, but they take its memory.
  const tables=pool.replace('WEIGHTS '+m.bytes,'WEIGHTS '+(m.bytes+2048));
  assert.equal(flashMemory([chosen,tables,line],400n,m,at).peers[0].weights,m.bytes+2048);
  for(const [lines,move,where] of [[[chosen,pool,line],m,but({pci:'0000:02:00.0'})],[[chosen,pool.replace('PAYLOAD '+m.bytes,'PAYLOAD '+(m.bytes-1)),line],m,at],
    [[chosen,tables.replace('PAYLOAD '+m.bytes,'PAYLOAD '+(m.bytes+2048)),line],m,at],[[chosen,pool.replace('WEIGHTS '+m.bytes,'WEIGHTS '+(m.bytes-1)),line],m,at],
    [[chosen.replace('BLOCK 9','BLOCK 8'),pool,line],m,at],[[chosen.replace('BLOCK 9','BLOCK 8'),pool,line],m,but({bytes:m.bytes-1})],
    [[chosen.replace('EXPERTS '+m.experts,'EXPERTS '+(m.experts-1)),pool,line],m,at],[[chosen,pool.replace('hip','sycl'),line],m,at],
    [[chosen,pool.replace(pci,'0000:02:00.0'),line],m,at],[[chosen,line],m,at],[[pool,line],m,at],[[chosen,chosen,pool,line],m,at],
    [[header,line],m,at],[[line],m,at]]) assert.throws(()=>flashMemory(lines,400n,move,where),lines.join(' '));
  const local=lab.slice(0,2);
  const stages=local.map(({id},i)=>({id,memory:i?other:starter}));
  const budgets=new Map(local.map(d=>[d.id,d.budgetBytes]));
  const result=flashAllocations(local,stages,budgets);
  assert.equal(result[0].allocated,1000);
  assert.equal(result[1].allocated,1300+m.bytes);
  const wider=flashAllocations(local,[{id:local[0].id,memory:flashMemory([chosen,tables,line],400n,m,at)},stages[1]],budgets);
  assert.equal(wider[1].allocated,result[1].allocated+2048);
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
  const tail=flashStageSpec(plan,session,plan.devices.at(-1),[{id:'Vulkan0',backend:'cuda',slots:'0',path:'matrix'}],flashPins,'local');
  assert.equal(tail.env.MOENET_TAIL_GGUF,join('local','flash-tail.gguf'));
  assert.equal(tail.env.MOENET_RETURN_HEAD,'1');
  assert.deepEqual(tail.blocks,[46,48,49]);
});

test('an expert list only chooses the experts of an approved move, and binds everything else',async t=>{
  const before=process.env.MOENET_EXPERT_PLACEMENT,dir=await mkdtemp(join(tmpdir(),'moenet-list-'));
  t.after(async()=>{
    if(before===undefined) delete process.env.MOENET_EXPERT_PLACEMENT;else process.env.MOENET_EXPERT_PLACEMENT=before;
    await rm(dir,{recursive:true,force:true});
  });
  delete process.env.MOENET_EXPERT_PLACEMENT;
  assert.equal(flashStageSpec(plan,session,lab[0],workers,flashPins,'local').placed,undefined);
  const file=join(dir,'a.list'),pci='0000:01:00.0',[m]=plan.expertMoves;
  assert.deepEqual([plan.expertMoves.length,m.experts,flashRouted[m.layer-1]],[1,128,9]);
  const ids=Array.from({length:m.experts},(_,i)=>i*4),route=expertRouteRevision(plan,session,'lab',workers);
  const text=({model=session.manifestSha256,revision=route,block=9,to='hip/'+pci,list=ids}={})=>
    ['# rarest first','model '+model,'route '+revision,block+' '+to+' '+list.join(',')].join('\n')+'\n';
  const launch=async(content,device=lab[0],p=plan,s=session)=>{
    await writeFile(file,content);
    process.env.MOENET_EXPERT_PLACEMENT=file;
    return flashStageSpec(p,s,device,workers,flashPins,'local');
  };
  const owner=await launch(text());
  assert.equal(owner.env.MNB_HIP_EXPERT_MOVE,undefined);
  assert.equal(owner.env.MOENET_EXPERT_PLACEMENT,file);
  assert.equal(owner.env.MOENET_EXPERT_ADMISSION,
    'moenet-expert-admission-v2 '+session.manifestSha256+' '+route+' hip/0000:00:00.0 9 hip/'+pci+' 128 '+ids.join(','));
  assert.deepEqual(owner.placed.moves.map(({digest,...v})=>v),[{to:m.to,block:9,backend:'hip',pci,experts:128,bytes:m.bytes}]);
  // Times of every exchange, only for the owner of an approved list.
  const timed=process.env.MOENET_EXPERT_TIMES;
  process.env.MOENET_EXPERT_TIMES='1';
  assert.deepEqual([(await launch(text())).env.MOENET_EXPERT_TIMES,(await launch(text(),lab[1])).env.MOENET_EXPERT_TIMES],['1',undefined]);
  if(timed===undefined) delete process.env.MOENET_EXPERT_TIMES;else process.env.MOENET_EXPERT_TIMES=timed;
  assert.equal((await launch(text())).env.MOENET_EXPERT_TIMES,timed==='1'?'1':undefined);
  // The helper and all other workers never see the list.
  for(const d of lab.slice(1)) {
    const other=await launch(text(),d);
    assert.deepEqual([other.placed,other.env.MOENET_EXPERT_PLACEMENT,other.env.MOENET_EXPERT_ADMISSION],[undefined,undefined,undefined]);
  }
  for(const [content,why] of [
    // The same number of bytes from a neighbouring block, or from one this card doesn't hold.
    [text({block:8}),/block 9/],[text({block:4}),/block 9/],[text()+'8 hip/'+pci+' 1\n',/does not split/],
    [text({model:'0'.repeat(64)}),/another model/],[text().replace(/^model.*\n/m,''),/another model/],
    [text({revision:'0'.repeat(64)}),/another route/],[text().replace(/^route.*\n/m,''),/another route/],
    [text({to:'hip/0000:02:00.0'}),/belongs on/],[text({to:'sycl/'+pci}),/belongs on/],[text({to:'hip/0000:00:00.0'}),/belongs on/],
    [text({list:ids.slice(1)}),/not 127/],[text({list:[...ids,511]}),/not 129/],
    [text({list:[0,...ids.slice(0,-1)]}),/ascend/],[text({list:[...ids].reverse()}),/ascend/],[text({list:[...ids.slice(0,-1),512]}),/exist/],
    [text()+'9 hip/'+pci+' 1\n',/named twice/],['',/empty/],['9\n',/expected/]])
    // Refused for every worker of the machine, so none of them starts.
    for(const d of lab.slice(0,2)) await assert.rejects(launch(content,d),why);
  // The roster changed after the list was made: another card, layout, context or split.
  const swapped=workers.map((w,i)=>i===1?{...w,pci:workers[2].pci}:i===2?{...w,pci:workers[1].pci}:w);
  assert.notEqual(expertRouteRevision(plan,session,'lab',swapped),route);
  const fewer=structuredClone(plan);
  Object.assign(fewer.expertMoves[0],{firstExpert:416,experts:96,bytes:m.bytes/128*96});
  await assert.rejects(launch(text(),lab[0],fewer),/another route/);
  await assert.rejects(launch(text(),lab[0],plan,{...session,context:session.context/2}),/another route/);
  // Without an approved move there is nothing to choose.
  const none={...structuredClone(plan),expertMoves:[]};
  await assert.rejects(launch(text({revision:expertRouteRevision(none,session,'lab',workers)}),lab[0],none),/splits no block/);
  // Free memory and times may change between two starts of the same layout.
  const later=structuredClone(plan);
  for(const d of later.devices) d.budgetBytes-=2**20;
  assert.equal(expertRouteRevision(later,session,'lab',workers),route);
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
