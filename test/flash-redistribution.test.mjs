import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {planFlash,planFlashDistributed} from '../runtime/wan/flash-placement.mjs';

const GiB=2**30,ipc=16*2**20;
const snapshot=()=>JSON.parse(readFileSync(new URL('../examples/flash-workers.json',import.meta.url)));
function small(sizes,other=26) {
  const {sites}=snapshot();
  return {context:1048576,sites:[sites[0],{id:'lab',devices:sizes.map((v,i)=>({
    id:'Vulkan'+i,freeBytes:v*GiB,worker:{backend:'hip',arch:'gfx1201'}
  }))},{id:'extra',devices:[{id:'Vulkan0',freeBytes:other*GiB}]}]};
}

function check(p) {
  assert.ok(p.fits&&!p.executionEnabled);
  assert.ok(p.mtp&&p.returnHead);
  assert.equal(p.context,1048576);
  assert.equal(p.devices.reduce((sum,d)=>sum+d.weightBytes,0),p.weightBytes);
  assert.equal(p.devices.reduce((sum,d)=>sum+d.ipcBytes,0),2*p.expertMoves.length*ipc);
  const participating=new Set();
  for(const m of p.expertMoves) {
    const a=p.devices.find(d=>d.id===m.from),b=p.devices.find(d=>d.id===m.to);
    assert.equal(a.site,m.site);
    assert.equal(b.site,m.site);
    assert.equal(a.worker.backend,b.worker.backend);
    assert.equal(a.worker.arch,b.worker.arch);
    assert.equal(a.lastLayer,m.layer);
    assert.ok(m.firstExpert>0&&m.experts>0&&m.experts%32===0);
    assert.equal(m.firstExpert+m.experts,512);
    assert.equal(m.bytes,m.experts*11698176);
    for(const d of [a,b]) {
      assert.ok(!participating.has(d.id));
      participating.add(d.id);
      assert.equal(d.ipcBytes,ipc);
      assert.ok(d.spareBytes>=512*2**20);
    }
  }
  let end=0;
  for(const d of p.devices) {
    assert.equal(d.firstLayer,end+1);
    end=d.lastLayer;
    assert.equal(d.budgetBytes,Math.min(d.freeBytes,d.vramLimitBytes??Infinity));
    assert.equal(d.estimatedVramBytes,d.weightBytes+d.stateBytes+d.runtimeBytes+d.scratchBytes+d.ipcBytes);
    assert.equal(d.spareBytes,d.budgetBytes-d.estimatedVramBytes);
    assert.ok(d.spareBytes>=0);
  }
  assert.equal(end,36);
  for(const s of p.siteRanges) {
    const devices=p.devices.filter(d=>d.site===s.site);
    assert.equal(s.firstLayer,devices[0].firstLayer);
    assert.equal(s.lastLayer,devices.at(-1).lastLayer);
    assert.equal(s.estimatedVramBytes,devices.reduce((sum,d)=>sum+d.estimatedVramBytes,0));
    assert.equal(s.shortageBytes,0);
  }
}

test('five sites at 1M fit the offline ledger by moving one expert suffix between R9700s',()=>{
  const input=snapshot(),before=structuredClone(input);
  const p=planFlashDistributed(input);
  check(p);
  assert.deepEqual(input,before);
  assert.equal(p.wholeLayerShortageBytes,788320416);
  assert.deepEqual(p.layerCounts,[1,5,4,3,4,2,4,4,3,3,3]);
  assert.deepEqual(p.expertMoves,[{site:'lab',from:'lab/Vulkan3',to:'lab/Vulkan6',layer:6,
    firstExpert:384,experts:128,bytes:1497366528}]);
  assert.equal(p.devices.filter(d=>d.deviceId==='Vulkan0').length,5);
  // The four-R9700 inventory exposed roughly 31.35 GiB per card.
  for(const site of input.sites.slice(1)) for(const d of site.devices) {
    if(d.worker?.backend==='hip') d.vramLimitBytes=33664364544;
    else d.freeBytes-=GiB;
  }
  const q=planFlashDistributed({...input,previous:p});
  check(q);
  assert.equal(q.expertMoves[0].experts,192);
  assert.equal(q.expertMoves[0].firstExpert,320);
  assert.equal(q.expertMoves[0].bytes,2246049792);
});

test('a different site boundary can fit even when the closest whole-layer overflow is isolated',()=>{
  const input=small([101,106]);
  const whole=planFlash(input);
  assert.ok(!whole.fits&&!whole.closest.expertMove);
  assert.ok(whole.closest.devices.at(-1).spareBytes<0);
  const p=planFlashDistributed(input);
  check(p);
  assert.deepEqual(p.layerCounts,[1,16,16,3]);
  assert.deepEqual(p.expertMoves.map(m=>m.experts),[224]);
  const r=planFlashDistributed(small([51,55,51,55]));
  check(r);
  assert.deepEqual(r.expertMoves.map(m=>m.experts),[128,128]);
});

test('IPC is charged at both endpoints and cannot exceed the operator ceiling by one byte',()=>{
  const input=small([95,115]);
  const p=planFlashDistributed(input);
  const b=p.devices.find(d=>d.id===p.expertMoves[0].to);
  const target=input.sites[1].devices.find(d=>d.id===b.deviceId);
  target.vramLimitBytes=b.estimatedVramBytes+512*2**20;
  const tight=planFlashDistributed(input);
  check(tight);
  assert.equal(tight.devices.find(d=>d.id===b.id).spareBytes,512*2**20);
  target.vramLimitBytes--;
  const short=planFlashDistributed(input);
  assert.ok(!short.fits&&!short.executionEnabled);
  assert.deepEqual(short.expertMoves,[]);
});

test('when the recipient cap shrinks, repricing can reverse the transfer instead of exceeding the cap',()=>{
  const input=small([101,106]);
  const previous=planFlashDistributed(input);
  input.sites[1].devices[1].vramLimitBytes=previous.devices[2].estimatedVramBytes+512*2**20-1;
  const p=planFlashDistributed({...input,previous});
  check(p);
  assert.equal(p.expertMoves[0].from,previous.expertMoves[0].to);
  assert.equal(p.expertMoves[0].to,previous.expertMoves[0].from);
});

test('matching GPUs must be distinct and on one explicit site, never just the same ordinal or PCI address',()=>{
  for(const mutate of [
    a=>a.worker.arch='gfx906',a=>a.worker.backend='cuda',a=>a.expertIpc=false,
    a=>a.worker.expertIpc=false,a=>delete a.worker.arch,a=>delete a.worker
  ]) {
    const input=small([101,106]);
    mutate(input.sites[1].devices[1]);
    const p=planFlashDistributed(input);
    assert.ok(!p.fits);
    assert.deepEqual(p.expertMoves,[]);
  }
  const input=small([101,106]);
  const [a,b]=input.sites[1].devices;
  a.pci='0000:ae:00.0';
  b.pci='00000000:AE:00.0';
  assert.throws(()=>planFlashDistributed(input),/duplicate Flash PCI/);
  input.sites[1].devices.pop();
  input.sites.splice(2,0,{id:'second',devices:[{...b,id:a.id}]});
  const separate=planFlashDistributed(input);
  assert.ok(!separate.fits);
  assert.deepEqual(separate.expertMoves,[]);
});

test('whole layouts stay preferred and re-probing a missing peer invalidates prior moves',()=>{
  const input=small([101,106]);
  const prior=planFlashDistributed(input);
  input.sites[1].devices.unshift({id:'tiny',freeBytes:GiB});
  const omitted=planFlashDistributed({...input,previous:prior});
  check(omitted);
  assert.deepEqual(omitted.expertMoves,prior.expertMoves);
  assert.equal(omitted.omitted[0].id,'lab/tiny');
  input.sites[1].devices[1].freeBytes=110*GiB;
  const whole=planFlashDistributed({...input,previous:prior});
  assert.ok(whole.fits&&!whole.executionEnabled);
  assert.deepEqual(whole.expertMoves,[]);
  input.sites[1].devices.pop();
  const missing=planFlashDistributed({...input,previous:prior});
  assert.ok(!missing.fits);
  assert.deepEqual(missing.expertMoves,[]);
});

test('new routes balance same-host headroom without changing the minimum-transfer legacy plan',()=>{
  const input=snapshot(),legacy=planFlashDistributed(input);
  const fresh=planFlashDistributed({...input,balancePeers:true});
  check(fresh);
  assert.deepEqual(fresh.layerCounts,legacy.layerCounts);
  assert.deepEqual(planFlashDistributed(input),legacy);
  const tile=32*11698176;
  for(const m of fresh.expertMoves) {
    const a=fresh.devices.find(d=>d.id===m.from),b=fresh.devices.find(d=>d.id===m.to);
    const floor=Math.min(a.spareBytes,b.spareBytes);
    for(let k=32;k<512;k+=32) {
      const delta=(k-m.experts)/32*tile;
      assert.ok(Math.min(a.spareBytes+delta,b.spareBytes-delta)<=floor);
    }
  }
});
