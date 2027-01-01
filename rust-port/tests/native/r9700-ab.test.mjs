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

test('opt-in gfx1201 profiles follow the worker dependencies and allow all plus extras',()=>{
  const valid=['all','dense,joined','experts,ahead','ahead,dense','recurrent,scan','vocab,short',
    'experts,pack','pack,experts','all,ahead','all,joined,scan','all,pack','all,short,joined,ahead,scan,pack'];
  const v=options([...args,'--profiles',['off',...valid].join(':'),'--require-pack']);
  assert.deepEqual(v.profiles,['off',...valid]);
  assert.equal(v['require-pack'],true);
  for(const p of ['all,','all,all','all,index','all,experts,pack','all,off','all,pack,pack','pack,all',
    'all,ahead,ahead','all,unknown','short','dense,short','joined','vocab,joined','ahead','router,ahead',
    'dense,scan','scan','pack','dense,pack','experts,pack,pack','off,pack','experts,pack,scan']){
    assert.throws(()=>options([...args,'--profiles','off:'+p]),/Invalid gfx1201 profile/,p);
  }
  assert.throws(()=>options([...args,'--require-pack']),/needs a pack profile/);
});

test('require-pack proves a single dispatch marker on each routed candidate and none on controls',()=>{
  const marker='\nrust_gfx1201_kernel,amd_expert_pack';
  const packed=fixture.replace('dense,reuse','all,pack');
  const run=log=>audit(log,plan,'all,pack',pin,true);
  assert.equal(run(packed+marker).expertPack,true);
  assert.equal(audit(packed,plan,'all,pack',pin).expertPack,false);
  assert.throws(()=>run(packed),/Missing expert pack/);
  assert.throws(()=>run(packed+marker+marker),/Unexpected expert pack/);
  assert.throws(()=>run(packed+marker+',1'),/Invalid expert pack/);
  assert.throws(()=>run(packed+marker+'_other'),/Missing expert pack/);
  const control=fixture.replace('dense,reuse','all');
  assert.equal(audit(control,plan,'all',pin,true).expertPack,false);
  assert.throws(()=>audit(control+marker,plan,'all',pin),/Unexpected expert pack/);
  const flash={...plan,family:'flash',shards:Array(3).fill(plan.shards[0])};
  assert.equal(validate(flash),device);
  assert.equal(audit(packed+marker,flash,'all,pack',pin,true).expertPack,true);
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
