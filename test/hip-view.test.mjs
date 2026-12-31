import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,readFile,rm,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {confirmNative,nativeWorker} from '../runtime/wan/gpu-native.mjs';
import {hipHelpers,hipView,ownCards} from '../runtime/wan/hip-view.mjs';
import {confineStage,openStage} from '../runtime/wan/flash-runtime.mjs';

// A made-up host. `cards` is what HIP itself numbers, in its order. The native library
// leaves out the cards without `ok`, so its numbers differ from HIP's after such a card.
const pci=n=>'0000:0'+n+':00.0',uid=n=>String(n).padStart(16,'0');
const card=(n,ok=true)=>({pci:pci(n),uid:uid(n),ok});
function host(cards) {
  const calls=[];
  const list=async(_bin,_signal,env)=>{
    const mask=env.HIP_VISIBLE_DEVICES??env.CUDA_VISIBLE_DEVICES;
    calls.push(mask);
    let seen=cards;
    if(mask!==undefined) {
      seen=[];
      for(const item of mask.split(',')) {
        const c=item.startsWith('GPU-')?cards.find(c=>'GPU-'+c.uid===item):/^\d+$/.test(item)?cards[item]:undefined;
        if(!c) break; // HIP ignores a wrong entry and all that follow.
        seen.push(c);
      }
    }
    return {backends:[{backend:'cuda',error:'no driver',devices:[]},
      {backend:'hip',error:null,devices:seen.filter(c=>c.ok).map((c,index)=>({index,deviceId:c.pci}))}]};
  };
  const id=async address=>{const c=cards.find(c=>c.pci===address);return c?.uid&&'GPU-'+c.uid;};
  const native=cards.filter(c=>c.ok).map(c=>({backend:'hip',pci:c.pci,index:cards.filter(c=>c.ok).indexOf(c)}));
  const view=(worker,helpers=[],{source={},...rest}={})=>hipView(worker,helpers,{source,platform:'linux',id,list,...rest});
  return {calls,native,view,cards};
}
const plain=view=>view&&[view.visible,Object.fromEntries(view.index)];

test('a worker gets its approved card also when the library leaves out one before it',async()=>{
  const {native:[a,b],view,calls}=host([card(1,false),card(2),card(3)]);
  assert.deepEqual([a.index,b.index],[0,1]); // HIP itself counts them as 1 and 2.
  assert.deepEqual(plain(await view(b)),['GPU-'+uid(3),{[pci(3)]:0}]);
  assert.deepEqual(plain(await view(a)),['GPU-'+uid(2),{[pci(2)]:0}]);
  assert.equal(calls.length,2);
  // Owner and helper with a left out card between them. The owner is last.
  const gap=host([card(1),card(2,false),card(3)]);
  for(const [o,h] of [[0,1],[1,0]]) {
    const [owner,helper]=[gap.native[o],gap.native[h]];
    assert.deepEqual([...(await gap.view(owner,[helper])).index],[[helper.pci,0],[owner.pci,1]]);
  }
  // The same without the card in between.
  const both=await view(a,[b]);
  assert.deepEqual(plain(both),['GPU-'+uid(3)+',GPU-'+uid(2),{[pci(3)]:0,[pci(2)]:1}]);
  const env={MNB_DEVICE:'65535,0',MNB_HIP_EXPERT_MOVE:'9,384,1,'+pci(3)};
  assert.deepEqual(hipHelpers(env),[{backend:'hip',index:1,pci:pci(3)}]);
  assert.deepEqual(ownCards(env,a,both),{index:1,env:{MNB_DEVICE:'65535,1',MNB_HIP_EXPERT_MOVE:'9,384,0,'+pci(3),
    HIP_VISIBLE_DEVICES:both.visible}});
});

test('the card that the worker confirms by number is the approved one',async()=>{
  const {native:[,b],cards,view}=host([card(1,false),card(2),card(3)]),worker={...b,path:'matrix'};
  const seen=ownCards({MNB_DEVICE:'1'},worker,await view(worker));
  const child=seen.env.HIP_VISIBLE_DEVICES.split(',').map(i=>cards.find(c=>'GPU-'+c.uid===i)).filter(c=>c.ok);
  confirmNative('MOENET_GPU_DEVICE Vulkan0 AMD Radeon (native hip '+seen.index+', path matrix)','Vulkan0',{...worker,index:seen.index});
  assert.equal(child[seen.index].pci,worker.pci);
});

test('without unique ids a number is used only if the list confirms it',async()=>{
  const none=c=>({...c,uid:undefined});
  const good=host([card(1),card(2),card(3,false)].map(none));
  assert.deepEqual(plain(await good.view(good.native[1],[good.native[0]])),['0,1',{[pci(1)]:0,[pci(2)]:1}]);
  // Number 1 is another card here, and number 0 can't be used at all.
  const bad=host([card(1,false),card(2),card(3)].map(none));
  for(const w of bad.native) await assert.rejects(bad.view(w),/HIP did not confirm .*Nothing was loaded/);
  // A HIP that doesn't know unique ids shows no card. Then the number is tried.
  const old=host([card(1),card(2)]);
  assert.deepEqual(plain(await old.view(old.native[1],[],{id:async()=>'GPU-feed'})),['1',{[pci(2)]:0}]);
  assert.deepEqual(old.calls,['GPU-feed','1']);
});

test('several helpers, one shared helper and workers of other makers',async()=>{
  const {native:[a,b,c,d],view}=host([card(1,false),card(2),card(3),card(4),card(5)]);
  assert.deepEqual((await view(c,[a,d,a])).index,new Map([[pci(5),0],[pci(2),1],[pci(4),2]]));
  // Each owner of a shared helper finds it by its address.
  for(const owner of [a,b]) assert.deepEqual([...(await view(owner,[d])).index],[[pci(5),0],[owner.pci,1]]);
  // An owner of another maker keeps its own number and sees only the HIP helper.
  const cuda={backend:'cuda',pci:'0000:09:00.0',index:2},only=await view(cuda,[d]);
  assert.deepEqual(plain(only),['GPU-'+uid(5),{[pci(5)]:0}]);
  assert.deepEqual(ownCards({MNB_DEVICE:'2'},cuda,only),{index:2,env:{MNB_DEVICE:'2',HIP_VISIBLE_DEVICES:'GPU-'+uid(5)}});
  // A pool names its helper in another variable, together with the maker.
  const pool=(index,n,backend)=>({MNB_DEVICE:'2',MNB_EXPERT_POOL_MOVE:['9,256',index,pci(n),backend,'matrix',pci(9)].join(',')});
  for(const [owner,env,want] of [[a,pool(3,5,'hip'),['1','GPU-'+uid(5)+',GPU-'+uid(2),'0']],[a,pool(0,8,'cuda'),['0','GPU-'+uid(2),'0']],
    [cuda,pool(3,5,'hip'),['2','GPU-'+uid(5),'0']],[cuda,pool(7,8,'sycl'),['2',undefined,'7']]]) {
    const {env:e}=ownCards(env,owner,await view(owner,hipHelpers(env)));
    assert.deepEqual([e.MNB_DEVICE,e.HIP_VISIBLE_DEVICES,e.MNB_EXPERT_POOL_MOVE.split(',')[2]],want);
  }
  assert.deepEqual(hipHelpers({},[d]),[d]);
  // No HIP card, or another system: nothing changes, and nothing is listed.
  const never={list:()=>assert.fail('listed')};
  assert.equal(await view(cuda,[{backend:'sycl',index:0,pci:pci(9)}],never),undefined);
  assert.equal(await view(a,[],{...never,platform:'win32'}),undefined);
  assert.deepEqual(ownCards({MNB_DEVICE:'2'},cuda),{index:2,env:{MNB_DEVICE:'2'}});
  await assert.rejects(view({backend:'hip',index:0},[],never),/Missing PCI address/);
});

test("the operator's choice of cards stays and is checked too",async()=>{
  for(const key of ['HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES']) {
    const {view,calls}=host([card(1,false),card(2),card(3),card(4)]),source={[key]:'0,3,2'};
    // The unrestricted list ran with the same choice: card 4 is 0 and card 3 is 1.
    const owner={backend:'hip',pci:pci(3),index:1},helper={backend:'hip',pci:pci(4),index:0};
    const chosen=await view(owner,[helper],{source});
    assert.deepEqual(plain(chosen),[undefined,{[pci(4)]:0,[pci(3)]:1}]);
    assert.deepEqual(calls,['0,3,2']);
    assert.deepEqual(ownCards({MNB_DEVICE:'1',...source},owner,chosen),{index:1,env:{MNB_DEVICE:'1',...source}});
    await assert.rejects(view({backend:'hip',pci:pci(2),index:0},[],{source}),/Check the cards that HIP_VISIBLE_DEVICES chooses/);
  }
});

test('operator masks still require unique and usable HIP ordinals for owners and helpers',async()=>{
  const {native:[a,b],view}=host([card(1),card(2)]);
  const source={GPU_DEVICE_ORDINAL:'0,1,2'};
  const check=(...devices)=>view(a,[b],{source,list:async()=>({backends:[{backend:'hip',devices}]})});
  const at=(index,n)=>({index,deviceId:pci(n)});
  assert.equal((await check(at(0,1),at(1,2),at(2,3))).index.get(pci(2)),1);
  for(const other of [0,1])
    await assert.rejects(check(at(0,1),at(1,2),at(other,3)),/did not confirm/);
  for(const bad of [2,65535])
    await assert.rejects(check(at(0,1),at(bad,2)),/did not confirm/);
  const hip={backend:'hip',devices:[at(0,1)]};
  await assert.rejects(view(a,[],{source,list:async()=>({backends:[hip,hip]})}),/ambiguous HIP/);
  await assert.rejects(view({...a,pci:'metal:0'}),/Missing PCI/);
});

test('a card that is missing, doubled or not alone stops the launch',async()=>{
  const {native:[a,b],view,cards}=host([card(1),card(2)]);
  cards[1].ok=false; // It fails after the first list.
  await assert.rejects(view(b),/0000:02:00\.0/);
  await assert.rejects(view(a,[b]),/did not confirm the AMD cards/);
  const list=devices=>({list:async()=>({backends:[{backend:'hip',error:null,devices}]})});
  const at=(index,n)=>({index,deviceId:pci(n)});
  assert.equal((await view(a,[],list([at(0,1)]))).index.get(pci(1)),0);
  for(const devices of [[],[at(0,1),at(1,1)],[at(0,1),at(1,2)],[at(1,1)],[{index:0,deviceId:null}]])
    await assert.rejects(view(a,[],list(devices)),/did not confirm/);
  await assert.rejects(view(a,[],{list:async()=>({backends:[{backend:'hip',error:'library missing'}]})}),/library missing/);
  await assert.rejects(view(a,[],{list:async()=>{throw Error('program ended');}}),/program ended/);
  const stop=AbortSignal.abort(Error('stopped'));
  await assert.rejects(view(a,[],{signal:stop}),/stopped/);
  assert.throws(()=>ownCards({MNB_DEVICE:'0'},b,{visible:'0',index:new Map([[pci(1),0]])}),/was not confirmed/);
});

// A program that lists and opens cards as HIP does, with card 1 left out.
const program=`#!${process.execPath}
import {writeFileSync,writeSync} from 'node:fs';
const all=[[1,false],[2,true],[3,true]],mask=process.env.HIP_VISIBLE_DEVICES;
const seen=(mask===undefined?all:mask.split(',').map(i=>all[i]).filter(Boolean)).filter(c=>c[1]).map(c=>c[0]);
if(process.argv[2]==='--devices') {
  console.log(JSON.stringify({kind:'moenet-native-info-v1',backends:[{backend:'hip',error:null,
    devices:seen.map((n,index)=>({index,deviceId:'0000:0'+n+':00.0'}))}]}));
} else {
  const index=process.env.MNB_DEVICE.split(',').at(-1);
  writeFileSync(new URL('opened',import.meta.url),String(seen[index]));
  console.error('MOENET_GPU_DEVICE Vulkan1 card '+seen[index]+' (native hip '+index+', path matrix)');
  console.error('MOENET_GPU_MEMORY WEIGHTS 1 STATE 8 SCRATCH 1 HOST 1');
  const ready=Buffer.alloc(24);
  ready.write('RDG4');[1,4096,7<<16,8].forEach((v,i)=>ready.writeUInt32LE(v,4+4*i));
  writeSync(1,ready);
  process.stdin.resume();
}`;

test('a Flash stage opens the approved card, or nothing',{skip:process.platform!=='linux',timeout:20000},async t=>{
  // The operator's own filters must not reach this test.
  for(const key of ['HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES','GPU_DEVICE_ORDINAL','ROCR_VISIBLE_DEVICES']) {
    const old=process.env[key];
    delete process.env[key];
    if(old!==undefined) t.after(()=>{process.env[key]=old;});
  }
  const bin=await mkdtemp(join(tmpdir(),'moenet-view-'));
  t.after(()=>rm(bin,{recursive:true,force:true}));
  await writeFile(join(bin,nativeWorker()),program,{mode:0o755});
  const spec=(w,env)=>({w:{id:'Vulkan1',backend:'hip',path:'matrix',...w},blocks:[5],args:[],env:{...process.env,MNB_DEVICE:'65535,'+w.index,...env}});
  // These cards have no unique id here, so number 1 is tried, and that is card 2.
  await assert.rejects(confineStage(spec({pci:pci(3),index:1}),{bin}),/HIP did not confirm the AMD card 0000:03:00\.0/);
  // With an operator's choice the numbers of the first list hold.
  process.env.HIP_VISIBLE_DEVICES='1,2';
  try {
    const safe=await confineStage(spec({pci:pci(3),index:1}),{bin});
    assert.deepEqual([safe.index,safe.env.HIP_VISIBLE_DEVICES],[1,'1,2']);
    const stage=await openStage(bin,safe,{context:4096,rows:8,rollback:7},{id:'lab/Vulkan1',firstLayer:3,lastLayer:3,tail:false,budgetBytes:100});
    t.after(()=>stage.close());
    assert.equal(await readFile(join(bin,'opened'),'utf8'),'3');
  } finally {delete process.env.HIP_VISIBLE_DEVICES;}
});
