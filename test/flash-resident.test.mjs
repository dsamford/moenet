import test from 'node:test';
import assert from 'node:assert/strict';
import {setTimeout as delay} from 'node:timers/promises';
import {duplexPair,PassThrough} from 'node:stream';
import {readFile} from 'node:fs/promises';
import {flashRequestReader,automaticWarmPrefix,flashCoordinatorOptions,runFlashSite} from '../runtime/wan/flash-runtime.mjs';
import {flashReservationKey,flashResident} from '../runtime/wan/flash-resident.mjs';
import {flashPins} from '../runtime/wan/flash-expert-pins.mjs';
import {flashHandshake,flashPipeReader} from '../runtime/wan/flash-chain.mjs';
import {flashAlpn} from '../runtime/wan/flash-enrolled.mjs';

const snapshot=JSON.parse(await readFile(new URL('../examples/flash-lab.json',import.meta.url)));
const options={epoch:1,manifestSha256:'f'.repeat(64)};
const [d]=snapshot.sites[0].devices;
d.pci='0000:02:00.0';
const gpu={...d,totalBytes:32*2**30,type:'GPU',name:'NVIDIA GeForce RTX 5090',deviceId:d.pci};
const worker={...d.worker,id:d.id,index:3,pci:d.pci};
const config={site:snapshot.sites[0].id,coordinator:true,modelDir:'local',outputTokens:32,prompt:'first'};

test('resident boundary is accepted only in the local header position, never on EOF',async()=>{
  const socket=new PassThrough(),read=flashRequestReader(flashPipeReader(socket));
  const marker=Buffer.alloc(16);marker.write('FLE1');
  const head=Buffer.alloc(16);head.write('MSG1');
  socket.end(Buffer.concat([head,marker,marker,head,marker]));
  assert.deepEqual(await read(16,true),head);
  assert.deepEqual(await read(16),marker);
  assert.equal(await read(16,true),null);
  assert.deepEqual(await read(16,true),head);
  assert.equal(await read(16,true),null);
  await assert.rejects(read(16,true),/boundary/);
});

test('Flash uses the shared CUDA selection, explicit MTP mode and independent warm-up',()=>{
  const get=local=>flashCoordinatorOptions(local,{context:32768,rollback:7},{strictDevice:d.id},[worker],[gpu]);
  assert.equal(get({}).cuda,undefined);
  assert.equal(get({}).warmup,true);
  const opts=get({coordinatorBackend:'cuda',warmPrefix:16384});
  assert.equal(opts.cuda.device,'CUDA3');
  assert.equal(opts.cuda.pci,d.pci);
  assert.equal(opts.cuda.draftKernels,'ggml');
  assert.equal(get({coordinatorBackend:'cuda',draftKernels:'native-q8'}).cuda.draftKernels,'native-q8');
  for(const change of [{coordinatorBackend:'other'},{draftKernels:'native-q8'},{warmup:1},
    {warmPrefix:32768},{warmup:false,warmPrefix:16384},{warmPrefix:512}]) assert.throws(()=>get(change));
});

test('resident identity changes with route, operator limits, engine and fill shape but never ordinary text',()=>{
  const key=(changes={},worker='one',fingerprint='f')=>flashReservationKey(worker,{fingerprint},{...config,...changes});
  assert.equal(key(),key({prompt:'second',outputTokens:80}));
  assert.notEqual(key(),key({},'two'));
  assert.notEqual(key(),key({},'one','g'));
  assert.notEqual(key(),flashReservationKey('one',{fingerprint:'f'},config,{devices:[{freeBytes:1}]}));
  assert.notEqual(key({fillContextFromPrefix:true}),key({fillContextFromPrefix:true,outputTokens:80}));
  for(const change of [{bin:'new'},{modelDir:'other'},{vramLimit:'new'},{warmPrefix:12000},
    {coordinatorBackend:'cuda'},{draftKernels:'native-q8'}]) assert.notEqual(key(),key(change));
});

test('Windows keeps a single validated allocation across sockets, retires it on failure or release',async t=>{
  const pool=flashResident();
  t.after(()=>pool.release());
  let loads=0,begins=0,closes=0,exited;
  const run=async(changes={},fail=false)=>{
    const [socket,peer]=duplexPair();
    for(const s of [socket,peer]) Object.assign(s,{authorized:true,alpnProtocol:flashAlpn,getProtocol:()=>'TLSv1.3'});
    return runFlashSite({...config,...changes},snapshot,options,{
    owner:'one',pool,path:{socket,link:{class:'internet'},read:flashPipeReader(socket),leave:()=>socket.destroy()},verify:async()=>flashPins,
    probe:async()=>({gpus:[gpu],workers:[worker],inventory:{backends:[
      {backend:worker.backend,devices:[{...gpu,index:worker.index}]}]}}),
    async open(_bin,_spec,_session,card,_move,_signal,onExit,handoff) {
      // One card has no neighbour, neither when it is loaded nor when it is used again.
      assert.equal(handoff,undefined);
      loads++;
      exited=onExit;
      return {id:card.id,memory:{weights:1,cache:1,scratch:1},canSend:true,canReceive:true,
        join(){assert.fail('No neighbour to join');},begin(){begins++;},close(){closes++;return 0;}};
    },
    async drive(_config,session,_manifest,connect) {
      await Promise.all([connect(),flashHandshake(session,1,peer,null)]);
      if(fail) throw Error('lost drain');
      return {};
    }
    }).finally(()=>peer.destroy());
  };
  const a=await run(),b=await run({prompt:'second',outputTokens:17});
  assert.equal(a.residency.id,b.residency.id);
  assert.equal(b.residency.reused,true);
  assert.deepEqual([loads,begins,closes],[1,2,0]);
  assert.equal(await pool.release('another'),false);
  await assert.rejects(run({},true),/lost drain/);
  assert.equal(pool.occupied,false);
  const c=await run();
  assert.notEqual(c.residency.id,b.residency.id);
  const firstExit=exited;
  await run({warmup:false});
  firstExit();
  assert.equal(pool.occupied,true);
  assert.equal(await pool.release('one'),true);
  assert.deepEqual([loads,begins,closes],[3,5,3]);
  await run();
  exited();
  await pool.release();
  assert.equal(closes,4);
  assert.equal(pool.occupied,false);
});

test('resident lease expires while idle, never in a request',async()=>{
  const pool=flashResident({idleMs:10});
  let closed=false;
  await pool.use('one','key',true,async slot=>{
    slot.cleanup.push(()=>{closed=true;});
    await assert.rejects(pool.use('one','key',true,()=>{}),/running/);
    await assert.rejects(pool.release('one'),/running/);
    await delay(25);
    assert.equal(closed,false);
  });
  await delay(40);
  assert.equal(closed,true);
  assert.equal(pool.occupied,false);
});

test('an automatic Flash session warms up past 2,048 tokens unless the settings decide',()=>{
  const session={context:32768,rollback:7},local={site:'coordinator'};
  assert.equal(automaticWarmPrefix(local,session).warmPrefix,2056);
  assert.equal(local.warmPrefix,undefined);
  for(const own of [{warmPrefix:0},{warmPrefix:16384},{warmup:false},{fillContextFromPrefix:true}])
    assert.deepEqual(automaticWarmPrefix(own,session),own);
  assert.deepEqual(automaticWarmPrefix(local,{context:2048,rollback:3}),local);
  assert.equal(automaticWarmPrefix(local,{context:2071,rollback:3}).warmPrefix,undefined);
  assert.equal(automaticWarmPrefix(local,{context:2072,rollback:3}).warmPrefix,2056);
  const ready=automaticWarmPrefix(local,{context:2096,rollback:7});
  assert.equal(flashCoordinatorOptions(ready,{context:2096,rollback:7},{strictDevice:d.id},[worker],[gpu]).warmPrefix,2056);
  for(const [rows,context] of [[8,4096],[16,4096],[8,1048576]]) {
    const shape={rows,context,rollback:7};
    const cuda=automaticWarmPrefix({...local,coordinatorBackend:'cuda',draftKernels:'native-q8'},shape);
    const binding=flashCoordinatorOptions(cuda,shape,{strictDevice:d.id},[worker],[gpu]);
    assert.equal(binding.warmPrefix-rows,2048);
    assert.equal(binding.cuda.draftKernels,'native-q8');
    assert.equal(automaticWarmPrefix({warmPrefix:0},shape).warmPrefix,0);
    assert.equal(automaticWarmPrefix({warmPrefix:2056},shape).warmPrefix,2056);
    assert.equal(automaticWarmPrefix(local,{...shape,context:2048+rows+39}).warmPrefix,undefined);
  }
});
