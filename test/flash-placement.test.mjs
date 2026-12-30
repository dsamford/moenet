import test from 'node:test';
import {readFileSync,mkdtempSync,writeFileSync,rmSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {spawnSync} from 'node:child_process';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import assert from 'node:assert/strict';
import {flashMaxRemote,flashBlocks,flashFiles,flashId,flashLayerBytes,flashSpineBytes,flashTailBytes,flashRouted} from '../runtime/wan/flash-model.mjs';
import {planFlash} from '../runtime/wan/flash-placement.mjs';
import {gpuModel} from '../runtime/wan/gpu-model.mjs';
import {routed} from '../runtime/wan/network.mjs';

const cards=(...sizes)=>sizes.map((gb,i)=>({id:'Vulkan'+Math.max(0,i-1),freeBytes:gb*2**30,layerMs:i?1.2:1}));
test('the pinned Flash GGUF tensor directory covers each trunk block once, outside Nano admission',()=>{
  assert.equal(flashRouted.length,36);
  assert.deepEqual(flashRouted.flatMap((_,i)=>flashBlocks(i)),Array.from({length:47},(_,i)=>i+3));
  assert.equal(flashLayerBytes.reduce((a,b)=>a+b)+flashSpineBytes+flashTailBytes,
    flashFiles.slice(0,3).reduce((a,b)=>a+b.bytes-b.headerBytes,0));
  assert.equal(flashFiles.reduce((a,x)=>a+x.bytes,0),242782041504);
  assert.equal(routed.length,28);
  assert.throws(()=>gpuModel(flashId));
});
test('Flash automatic placement uses whole layers and accounts for unique blocks, head and state',()=>{
  const devices=cards(52,52,52,52,52);
  const p=planFlash({devices});
  assert.ok(p.fits&&!p.executionEnabled);
  assert.deepEqual(p.devices.flatMap(d=>d.blocks),Array.from({length:47},(_,i)=>i+3));
  assert.equal(p.devices.reduce((s,d)=>s+d.weightBytes,0),p.weightBytes);
  assert.equal(p.devices.reduce((s,d)=>s+d.attentionLayers,0),13);
  assert.equal(p.devices.reduce((s,d)=>s+d.recurrentLayers,0),40);
  assert.ok(p.devices.at(-1).tail&&p.devices[0].coordinator);
  assert.ok(p.devices.every(d=>d.spareBytes>=0));
  assert.deepEqual(planFlash({devices,previous:p}).layerCounts,p.layerCounts);
  const next=planFlash({devices:[...devices.slice(0,-1),{id:'Vulkan9',freeBytes:80*2**30}],previous:p,mtp:false,returnHead:false});
  assert.ok(next.fits&&next.devices[0].tail&&next.devices.at(-1).id==='Vulkan9');
  assert.equal(p.weightBytes-next.weightBytes,flashFiles[3].bytes-flashFiles[3].headerBytes);
  assert.equal(planFlash({devices:devices.slice(0,-1),previous:p}).fits,false);
});
test('context and per-card limits constrain assignments even when aggregate space looks sufficient',()=>{
  const devices=cards(52,52,52,52,52);
  assert.ok(!planFlash({devices,context:1048576}).fits);
  const small=planFlash({devices:cards(23,32,32,32,32,24,32,16)});
  assert.ok(!small.fits&&small.closest.shortageBytes>0);
  const capped=planFlash({devices:[{...devices[0],vramLimitBytes:8*2**30},...devices.slice(1)]});
  assert.ok(!capped.fits&&capped.closest.devices[0].spareBytes<0);
  const moved=planFlash({devices:[...devices,{id:'Vulkan8',freeBytes:2**30}]});
  assert.ok(moved.fits&&moved.omitted.some(x=>x.id==='Vulkan8'));
  assert.throws(()=>planFlash({devices,context:1048577}));
  assert.throws(()=>planFlash({devices:[...devices,devices[1]]}));
  assert.throws(()=>planFlash({devices:[...devices,{id:'Vulkan8',freeBytes:-1}]}));
});

test('Flash prices native FP32 state slots and a separate full 16-row convolution ring',()=>{
  const devices=cards(52,52,52,52,52),context=32768;
  for(const rollback of [3,7]) {
    const p=planFlash({devices,context,rollback});
    assert.ok(p.fits);
    const matrix=(rollback+2)*40*128*64;
    const ring=(rollback+16+4)*28160;
    const kv=context*(2*256+128)*2;
    for(const d of p.devices) {
      assert.equal(d.stateBytes,d.recurrentLayers*4*(matrix+ring)+d.attentionLayers*kv);
      assert.equal(d.budgetBytes,d.freeBytes);
    }
  }
});

import {flashCodec} from '../runtime/wan/flash-codec.mjs';
import {openHeader,wireSize} from '../runtime/wan/link-format.mjs';
test('Flash uses the same link encodings with its own geometry, never the Nano byte count',()=>{
  for(const tail of [true,false]) for(const format of ['float32','bf16','int8']) {
    const data=Buffer.alloc(16+5*5632*(tail?1:3)*4);
    data.write('MSG2');
    const floats=new Float32Array(data.buffer,data.byteOffset+16,(data.length-16)/4);
    for(let i=0;i<floats.length;i++) floats[i]=(i%7-3)*(i%3+1);
    const wire=flashCodec.packFrame(data,5,tail,format);
    const {head,format:actual}=openHeader(wire.subarray(0,16));
    assert.equal(actual,format);
    assert.equal(wire.length,flashCodec.wireSize(5,tail,format));
    assert.notEqual(wire.length,wireSize(5,tail,format));
    const decoded=flashCodec.unpackFrame(head,wire.subarray(16),5,tail,format);
    for(let i=0;i<floats.length;i++) assert.ok(Math.abs(floats[i]-decoded.readFloatLE(16+i*4))<0.04);
    assert.throws(()=>flashCodec.unpackFrame(head,wire.subarray(16),4,tail,format));
  }
  assert.equal(wireSize(1,false,'float32'),36880);
  assert.equal(flashCodec.wireSize(1,false,'float32'),67600);
  assert.equal(flashCodec.wireSize(1,true,'int8'),6352);
});

test('one extra GPU sizing includes layer fragmentation and reproduces a valid whole-layer layout',()=>{
  const example=JSON.parse(readFileSync(new URL('../examples/flash-capacity.json',import.meta.url)));
  for(const [context,mtp,minimum] of [[32768,true,33567072704],[1048576,true,69436551776],[1048576,false,61880993152]]) {
    const options={...example,context,mtp};
    const p=planFlash(options);
    assert.equal(p.fits,false);
    assert.equal(p.availableBytes,223*2**30);
    assert.equal(p.extraCard.freeBytes,minimum);
    assert.ok(p.closest.shortageBytes<minimum);
    const {deviceIndices,addedIndex}=p.extraCard;
    assert.equal(deviceIndices[0],0);
    assert.equal(new Set(deviceIndices).size,deviceIndices.length);
    const devices=deviceIndices.map(i=>i===addedIndex?{id:'Vulkan7',freeBytes:minimum}:options.devices[i]);
    const next=planFlash({...options,devices});
    assert.ok(next.fits);
    assert.equal(next.layerCounts.reduce((a,b)=>a+b),36);
    const less=devices.map(d=>d.id==='Vulkan7'?{...d,freeBytes:minimum-1}:d);
    const failed=planFlash({...options,devices:less});
    assert.ok(!failed.fits);
    // A ninth remote GPU is now eligible for the additional-card estimate.
    assert.ok(failed.extraCard.freeBytes>0);
  }
});

test('saved runs supply admission budgets but never import Nano speed, prompts or worker metadata',t=>{
  const dir=mkdtempSync(join(tmpdir(),'moenet-flash-input-'));
  t.after(()=>rmSync(dir,{recursive:true,force:true}));
  const file=join(dir,'fixture.json');
  writeFileSync(file,JSON.stringify({text:'PRIVATE',placement:{devices:cards(32,64).map(d=>({
    ...d,budgetBytes:23*2**30,worker:{backend:'cuda',driver:'PRIVATE'}
  }))}}));
  const result=spawnSync(process.execPath,[fileURLToPath(new URL('../tools/flash-plan.mjs',import.meta.url)),
    file,'--run','--context','1048576','--no-mtp'],{encoding:'utf8'});
  assert.equal(result.status,2,result.stderr);
  assert.doesNotMatch(result.stdout,/PRIVATE|layerMs/);
  const p=JSON.parse(result.stdout);
  assert.equal(p.availableBytes,46*2**30);
  assert.ok(!p.mtp&&!p.executionEnabled);
  assert.equal(p.context,1048576);
});

test('independent workers retain local GPU identities, whole layers and per-site limits',()=>{
  const snapshot=JSON.parse(readFileSync(new URL('../examples/flash-workers.json',import.meta.url)));
  const plan=planFlash(snapshot);
  assert.equal(plan.availableBytes,295*2**30);
  assert.ok(!plan.fits&&!plan.executionEnabled);
  assert.equal(plan.closest.shortageBytes,788320416);
  const move=plan.closest.expertMove;
  assert.equal(move.experts,128);
  assert.equal(move.bytes,128*11698176);
  assert.ok(!move.executionEnabled&&move.from.startsWith('lab/')&&move.to.startsWith('lab/'));
  const noDraft=planFlash({...snapshot,mtp:false});
  assert.ok(noDraft.fits&&!noDraft.executionEnabled);
  assert.deepEqual(noDraft.siteRanges.map(s=>[s.site,s.gpus,s.firstLayer,s.lastLayer]),[
    ['coordinator',1,1,2],['lab',7,3,27],['worker-a',1,28,30],['worker-b',1,31,33],['worker-c',1,34,36]
  ]);
  assert.equal(noDraft.devices.filter(d=>d.deviceId==='Vulkan0').length,5);
  const shorter=planFlash({...snapshot,context:32768});
  assert.ok(shorter.fits);
  const sites=snapshot.sites;
  assert.throws(()=>planFlash({sites,devices:[]}),/devices or sites/);
  assert.throws(()=>planFlash({sites:[...sites,sites[2]]}),/duplicate site/);
  assert.throws(()=>planFlash({sites:[sites[0],{id:'lab',devices:Array(flashMaxRemote+1).fill(sites[2].devices[0])}]}),/per worker/);
  assert.throws(()=>planFlash({sites:[sites[0],{id:'lab',devices:Array(2).fill(sites[2].devices[0])}]}),/duplicate GPU/);
  // Surplus on a different site must never be proposed as local storage.
  const isolated=sites[1].devices.map((d,i)=>({id:'worker'+i,devices:[d]}));
  const separate=planFlash({sites:[sites[0],...isolated,...sites.slice(2)],context:snapshot.context});
  assert.ok(!separate.fits&&!separate.closest.expertMove);
});
