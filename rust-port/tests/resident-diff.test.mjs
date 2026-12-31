import assert from 'node:assert/strict';
import test from 'node:test';
import {compare,contested} from './native/resident-diff.mjs';

test('CPU preflight overrides never qualify a busy or unmeasured run',()=>{
  const idle={whole:12,eager:20,paged:19};
  assert.equal(contested(20,idle),false);
  assert.equal(contested(20.01,idle),true);
  for(const key in idle)for(const n of [null,NaN,21])assert.equal(contested(1,{...idle,[key]:n}),true);
});

for(const family of ['nano','flash']){
  const stage={first:0,end:4,device:{index:0,backend:'cuda',product:'GPU',path:'auto',budget_mib:9000}};
  const eager={family,stages:[stage],tokens:[1,2],tile:2};
  const paged={...eager,stages:[{...stage,expert_slots:11}]};
  const digest='e'.repeat(64),pair=family==='nano'?3342336:11698176;
  function log(mode){
    const bytes=123456789+(mode==='eager'?512:11)*pair;
    const rows=['resident_phase,'+mode,'resident_estimate,0,4,'+bytes,'cuda_image,sm_120,cubin',
      'cuda_device,0,sm_120,GPU','rust_gpu,cuda,0,GPU','native_policy,auto,sm_120,matrix',
      'matrix_path,cuda-imma-s8,64,128','stage_load_ns,1,2,3','admission_and_load_ns,7',
      'segment_ns,0,0,3','pass_sha256,0,'+digest,'segment_ns,1,0,5','pass_sha256,1,'+digest];
    if(mode==='paged')rows.push('expert_residency,block,3,slots,11,waves,6,hits,10,misses,30,upload_bytes,'+pair*30);
    rows.push('cuda_tiles,1,2,3','native_rust_segment,0,3,dispatches,17,device_bytes,'+bytes,
      'verified_replay,2,gpu_residuals');
    return rows;
  }
  const text=['resident_auth_ns,42',...log('eager'),...log('paged'),
    'resident_equal,'+6*(family==='nano'?3072:5632)].join('\r\n');
  test(family+' requires exact replay, measured GPU dispatch and accounted transfers',()=>{
    const check=(s,d=digest)=>compare(s,eager,paged,[digest,d]);
    const result=check(text);
    assert.equal(result.savedBytes,501*pair);
    assert.deepEqual(result.eager.passNs,[3,5]);
    assert.equal(result.paged.residency[0].uploadBytes,30*pair);
    assert.throws(()=>check(text,'f'.repeat(64)));
    for(const [a,b] of [['cuda_tiles,1,2,3','cuda_tiles,0,0,0'],['hits,10','hits,50'],
      ['misses,30','misses,31'],['block,3','block,4'],['expert_residency','other'],
      ['dispatches,17','dispatches,0'],['resident_equal','other'],['stage_load_ns','other'],
      ['verified_replay','other'],['pass_sha256,1','pass_sha256,0'],['cuda_device,0','cuda_device,1']]){
      assert.throws(()=>check(text.replace(a,b)),a);
    }
  });
}
