import test from 'node:test';
import assert from 'node:assert/strict';
import {summarizeKernels} from './native/cuda-profile.mjs';

test('keep one-time packing out of compute time for either backend',()=>{
  const k={name:'matrix_project',grid:128,threads:128,count:3,ns:64500};
  const r=summarizeKernels([k,{...k,grid:1,count:1,ns:1000},
    {...k,name:'matrix_pack',ns:100},{...k,name:'repack_kernel',ns:200}]);
  assert.equal(r.packNs,300);
  assert.equal(r.computeNs,65500);
  assert.equal(r.launches,10);
  assert.equal(r.kernels[0].count,4);
  assert.equal(r.kernels[0].grids.length,2);
  for(const invalid of [[],[{...k,ns:0}],[{...k,name:'not/a/name'}],[{...k,count:0}],[{...k,name:'matrix_pack'}]])
    assert.throws(()=>summarizeKernels(invalid));
});
