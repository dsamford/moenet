import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {assembleFlash,sanitizeFlashProbe,validateFlashAssignment} from '../tools/flash-auto.mjs';
import {flashRoute} from '../runtime/wan/flash-runtime.mjs';
import {flashLinkSession} from '../runtime/wan/flash-chain.mjs';
import {flashFormats} from '../runtime/wan/flash-codec.mjs';
import {usualFormat} from '../runtime/wan/link-format.mjs';

const manifestSha256='a7'.repeat(32),GiB=2**30;
const policy={manifestSha256,epoch:1,context:32768,relay:true,include:['p620','lab'],rows:8,pipeline:12};
const config={site:'p620',coordinator:false,manifestSha256};
function probes() {
  const {sites}=JSON.parse(readFileSync(new URL('../examples/flash-mi50.json',import.meta.url)));
  for(const s of sites) {
    s.manifestSha256=manifestSha256;
    s.devices.forEach((d,i)=>{d.pci='0000:'+String(i+1).padStart(2,'0')+':00.0';});
  }
  sites[1].devices[0].flashLayerMs={8:12,16:23};
  sites[1].devices[0].vramLimitBytes=14*GiB;
  return sites;
}

test('the enrolled inventory has a bounded, explicit GPU schema',()=>{
  const [coordinator,p620,lab]=probes();
  assert.deepEqual(sanitizeFlashProbe(coordinator,{coordinator:true}),coordinator);
  assert.deepEqual(sanitizeFlashProbe(lab),lab);
  const raw=structuredClone(p620);
  raw.devices[0].pci='00000000:E3:00.0';
  const clean=sanitizeFlashProbe(raw);
  assert.equal(clean.devices[0].pci,'0000:e3:00.0');
  raw.devices[0].worker.arch='invalid';
  raw.devices[0].flashLayerMs[8]=999;
  assert.equal(clean.devices[0].worker.arch,'gfx906');
  assert.deepEqual(clean.devices[0].flashLayerMs,{8:12,16:23});
  for(const mutation of [
    p=>p.id='../lab',p=>p.host='private',p=>p.devices=[],p=>p.manifestSha256='wrong',
    (p,d)=>p.devices.push({...d,id:'Vulkan1'}),(p,d)=>p.devices.push({...d,pci:'0000:04:00.0'}),
    (p,d)=>d.id='Vulkan01',(p,d)=>delete d.pci,(p,d)=>d.pci='invalid',(p,d)=>d.pci='0000:01:ff.0',
    (p,d)=>d.freeBytes=0,(p,d)=>d.freeBytes=NaN,(p,d)=>d.totalBytes=d.freeBytes-1,
    (p,d)=>d.vramLimitBytes=-1,(p,d)=>d.flashLayerMs={4:1},(p,d)=>d.flashLayerMs={8:Infinity},
    (p,d)=>d.layerMs=1,(p,d)=>d.key='credential',(p,d)=>d.worker.path='local',
    (p,d)=>d.worker.backend='unknown',(p,d)=>d.worker.arch='sm_89',(p,d)=>d.worker.expertIpc='yes'
  ]) {
    const probe=structuredClone(p620);
    mutation(probe,probe.devices[0]);
    assert.throws(()=>sanitizeFlashProbe(probe));
  }
});

test('a Metal intermediate owns real contiguous groups within its disk and memory offer',()=>{
  const [coordinator,p620,lab]=probes();
  const mac={id:'mac',manifestSha256,devices:[{id:'Vulkan0',pci:'metal:0',freeBytes:60*GiB,totalBytes:64*GiB,
    worker:{backend:'metal',arch:'apple_gpu',expertIpc:false},fetchBudget:{groups:1,cached:[]}}]};
  assert.deepEqual(sanitizeFlashProbe(mac),mac);
  assert.throws(()=>sanitizeFlashProbe(mac,{coordinator:true}));
  const wrong=structuredClone(p620);
  wrong.devices[0].pci='metal:0';
  assert.throws(()=>sanitizeFlashProbe(wrong));
  for(const mutate of [
    d=>d.worker.arch='../mac',d=>d.worker.expertIpc=true,d=>d.id='Vulkan1',d=>d.pci='0000:01:00.0',
    d=>d.pci='metal:1',d=>d.fetchBudget.groups=-1,d=>d.fetchBudget.groups=1.5,
    d=>d.fetchBudget.cached=[1],d=>d.fetchBudget.cached=[2,2],d=>d.fetchBudget.cached=[36],
    d=>d.fetchBudget.path='private'
  ]) {
    const bad=structuredClone(mac);
    mutate(bad.devices[0]);
    assert.throws(()=>sanitizeFlashProbe(bad));
  }
  const hosts=[coordinator,p620,mac,lab];
  const plan=()=>assembleFlash({...policy,include:['p620','mac','lab']},hosts);
  const local={...config,site:'mac',fetchLayers:true};
  const route=plan(),r=validateFlashAssignment(local,mac,route);
  assert.deepEqual(r.session.sites.map(s=>s.id),[coordinator.id,'p620','mac','lab']);
  const {first,last}=r.session.sites[2].cards[0];
  assert.equal(first,last);
  assert.equal(r.session.sites[1].cards.at(-1).last+1,first);
  assert.equal(r.session.sites[3].cards[0].first,last+1);
  for(const other of [p620,lab])
    assert.deepEqual(validateFlashAssignment({...config,site:other.id},other,route).session,r.session);
  const changed=structuredClone(route);
  changed.snapshot.sites[2].devices[0].fetchBudget.groups++;
  assert.throws(()=>validateFlashAssignment(local,mac,changed));
  mac.devices[0].fetchBudget={groups:0,cached:[first]};
  const reuse=validateFlashAssignment(local,mac,plan()).session.sites[2].cards[0];
  assert.deepEqual([reuse.first,reuse.last],[first,last]);
});

test('manual and connected Flash plans use the same inventories, timings, caps and formats',()=>{
  const input=probes(),snapshot=structuredClone(input);
  const links={p620:{class:'internet',rttMs:45,upMbps:200,downMbps:1000}};
  const route=assembleFlash({...policy,links},input.map((p,i)=>sanitizeFlashProbe(p,{coordinator:!i})));
  links.p620.rttMs=1;
  assert.equal(route.options.links.p620.rttMs,45);
  assert.deepEqual(input,snapshot);
  assert.deepEqual(JSON.parse(JSON.stringify(route)),route);
  assert.deepEqual(route.options.formats,{wan:'float32',lan:'float32'});
  const old=structuredClone(input);
  old[1].modelDir='private';old[1].devices[0].worker.key='secret';old[1].devices[0].layerMs=99;
  assert.deepEqual(assembleFlash({...policy,links:route.options.links},old),route);
  const gpu=route.snapshot.sites[1].devices[0];
  assert.equal(gpu.vramLimitBytes,14*GiB);
  assert.equal(gpu.layerMs,12);
  assert.equal(assembleFlash({...policy,rows:16},input).snapshot.sites[1].devices[0].layerMs,23);
  const {session}=flashRoute(route.snapshot,route.options);
  const agreed=validateFlashAssignment(config,input[1],{...route,fingerprint:session.fingerprint});
  assert.equal(agreed.session.fingerprint,session.fingerprint);
  assert.deepEqual(agreed.session.sites.map(s=>s.id),['coordinator','p620','lab']);
  const mi50=agreed.plan.devices.find(d=>d.site==='p620');
  assert.equal(mi50.worker.arch,'gfx906');
  assert.equal(mi50.budgetBytes,14*GiB);
  assert.ok(mi50.firstLayer<=mi50.lastLayer);
  assert.throws(()=>assembleFlash({...policy,links:{p620:{host:'private'}}},input),/link estimates/);
});

test('Flash links are exact unless someone chose a format, and Nano keeps its own default',()=>{
  assert.deepEqual(flashFormats,{wan:'float32',lan:'float32'});
  assert.equal(usualFormat('wan','mxfp4',['float32','bf16','int8']),'int8');
  const input=probes(),formats=extra=>assembleFlash({...policy,...extra},input).options;
  const on=(extra,kind)=>{
    const {snapshot,options}=assembleFlash({...policy,...extra},input);
    return flashLinkSession(flashRoute(snapshot,options).session,kind).format;
  };
  for(const [extra,wan,lan] of [[{},'float32','float32'],[{formats:{}},'float32','float32'],
    [{formats:{wan:'int8'}},'int8','float32'],[{formats:{lan:'int8'}},'float32','int8'],
    [{formats:{wan:'bf16',lan:'int8'}},'bf16','int8'],[{format:'int8'},'int8','int8'],[{format:'float32'},'float32','float32']]) {
    assert.equal(on(extra,'wan'),wan);
    assert.equal(on(extra,'lan'),lan);
  }
  // The route names its formats, so a worker of another version never fills in its own.
  assert.deepEqual(formats({}).formats,{wan:'float32',lan:'float32'});
  assert.throws(()=>formats({format:'int8',formats:{wan:'int8'}}),/Remove "format"/);
  assert.throws(()=>formats({formats:{wan:'int4'}}),/Unknown link format/);
});

test('a worker accepts the formats an older coordinator or a saved route names',()=>{
  const input=probes(),was={wan:'int8',lan:'float32'};
  const saved=JSON.parse(JSON.stringify(assembleFlash({...policy,formats:was},input)));
  const {session}=flashRoute(saved.snapshot,saved.options);
  assert.deepEqual(session.format,was);
  const seen=validateFlashAssignment(config,input[1],{...saved,fingerprint:session.fingerprint}).session;
  assert.deepEqual(seen,session);
  const now=assembleFlash(policy,input),next=flashRoute(now.snapshot,now.options).session;
  assert.notEqual(next.fingerprint,session.fingerprint);
  // Nobody can swap the format under an approved fingerprint.
  assert.throws(()=>validateFlashAssignment(config,input[1],{...now,fingerprint:session.fingerprint}),/fingerprint/);
});

test('the Flash estimate counts the bytes of the format that travels',()=>{
  const input=probes(),links=Object.fromEntries(['p620','lab'].map(id=>[id,{class:'internet',rttMs:42,upMbps:35,downMbps:100}]));
  const cost=extra=>{
    const {snapshot,options}=assembleFlash({...policy,links,...extra},input);
    return flashRoute(snapshot,options).plan.networkEstimate;
  };
  const usual=cost({});
  assert.ok(usual);
  assert.deepEqual(usual,cost({formats:{wan:'float32'}}));
  assert.ok(usual.batchMs>cost({formats:{wan:'int8'}}).batchMs);
  // Links in the house don't change with the internet format.
  for(const l of Object.values(links)) l.class='local';
  assert.deepEqual(cost({}),cost({formats:{wan:'int8'}}));
});

test('a remote assignment cannot change the local inventory, policy, role, endpoints or model',()=>{
  const input=probes(),probe=input[1],route=assembleFlash(policy,input);
  for(const mutation of [
    r=>r.options.relay=false,r=>r.options.manifestSha256='0'.repeat(64),
    r=>r.snapshot.sites.reverse(),r=>r.snapshot.sites[1].id='wrong',
    r=>r.snapshot.sites[1].devices=[],r=>r.snapshot.scratchBytes=0,r=>r.snapshot.mtp=false,
    r=>r.snapshot.context=65536,r=>r.snapshot.rollback=3,r=>r.options.next='unexpected',
    r=>r.snapshot.sites[2].listen={},r=>r.options.links={lab:{host:'example.test'}},
    r=>r.options.formats.path='private',r=>r.snapshot.sites[0].devices[0].worker.key='private',
    (r,d)=>d.pci='0000:02:00.0',(r,d)=>d.id='Vulkan1',(r,d)=>d.freeBytes++,
    (r,d)=>delete d.vramLimitBytes,(r,d)=>d.layerMs++,(r,d)=>d.worker.expertIpc=!d.worker.expertIpc,
    (r,d)=>d.worker.arch='gfx1201'
  ]) {
    const modified=structuredClone(route);
    mutation(modified,modified.snapshot.sites[1].devices[0]);
    assert.throws(()=>validateFlashAssignment(config,probe,modified),String(mutation));
  }
  const invalid=extra=>validateFlashAssignment({...config,...extra},probe,route);
  for(const change of [{coordinator:true},{site:'other'},{listen:{}},{next:{}},{manifestSha256:'1'.repeat(64)},{maxContext:'unbounded'}])
    assert.throws(()=>invalid(change));
  assert.throws(()=>validateFlashAssignment(config,{...probe,manifestSha256:undefined},route),/manifest/);
  assert.throws(()=>validateFlashAssignment(config,probe,{...route,fingerprint:'0'.repeat(64)}),/fingerprint/);
  assert.throws(()=>invalid({approvedFingerprint:'1'.repeat(64)}),/fingerprint/);
  assert.throws(()=>invalid({devices:['Vulkan2']}),/disabled GPU/);
  assert.throws(()=>invalid({excludeDevices:['Vulkan0']}),/disabled GPU/);
  assert.throws(()=>invalid({vramLimit:'Vulkan0=1GiB'}),/VRAM limit/);
});

test('the worker must own a stage and opt into contexts beyond 32768',()=>{
  const input=probes();
  const long=assembleFlash({...policy,context:65536},input);
  assert.throws(()=>validateFlashAssignment(config,input[1],long),/context limit/);
  assert.equal(validateFlashAssignment({...config,maxContext:65536},input[1],long).session.context,65536);
  input[1].devices[0].freeBytes=GiB;
  const omitted=assembleFlash({...policy,include:['lab']},input);
  assert.throws(()=>validateFlashAssignment(config,input[1],omitted),/No active Flash assignment/);
});
