import assert from 'node:assert/strict';
import {resolve} from 'node:path';
import test from 'node:test';
import {audit,options,validate} from './r9700-ab.mjs';

const pin='a'.repeat(64),path=resolve('case.json');
const device={backend:'hip',path:'auto',pci:'0000:04:00.0',product:'R9700',index:0,budget_mib:23000};
const plan={family:'nano',tokens:Array(33).fill(1),tile:16,shards:[{file:path,sha256:pin}],
  stages:[{first:0,end:12,device}]};
const args=['--worker','worker','--plan',path,'--out','new'];
const fixture=[
  'HIP 70101 device=0 R9700 target=gfx1201 wave=32 available_bytes=21999806464',
  'rust_gfx1201,dense,reuse','rust_gpu,hip,0,R9700','native_policy,auto,gfx1201,matrix',
  'matrix_path,amd-wmma-s8,64,128','stage_load_ns,40,20,30','admission_and_load_ns,100',
  ...[0,1].flatMap(i=>['segment_ns,'+i+',0,200','segment_ns,'+i+',16,100',
    'segment_ns,'+i+',32,10','pass_sha256,'+i+','+pin]),
  'native_rust_segment,0,11,dispatches,2000,device_bytes,20000000000',
  'verified_replay,33,gpu_residuals'].join('\n');

test('AMD comparison needs the original profile and an unambiguous device',()=>{
  assert.deepEqual(options([...args,'--profiles','experts:off:dense,reuse']).profiles,['off','experts','dense,reuse']);
  for(const flags of ['all','off:reuse','off:off','off:dense,dense','off:bad'])
    assert.throws(()=>options([...args,'--profiles',flags]));
  assert.equal(validate(plan),device);
  for(const d of [{...device,pci:null},{...device,path:'direct'},{...device,backend:'cuda'}])
    assert.throws(()=>validate({...plan,stages:[{...plan.stages[0],device:d}]}));
});

test('paired AMD result separates full-tile statistics and rejects partial or mislabeled runs',()=>{
  const r=audit(fixture,plan,'dense,reuse',pin);
  assert.equal(r.first.fullMedianNs,150);
  assert.equal(r.warm.sumNs,310);
  assert.equal(r.readyNs,100);
  for(const broken of ['segment_ns,0,16,100','pass_sha256,1,','gfx1201 wave=32',
      'verified_replay,33','rust_gfx1201,dense,reuse','native_rust_segment,0,11'])
    assert.throws(()=>audit(fixture.replace(broken,''),plan,'dense,reuse',pin));
});
