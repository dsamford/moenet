import {test} from 'node:test';
import assert from 'node:assert/strict';
import {awaitCudaSlot,dispatch} from './native/dispatch.mjs';

test('operator GPU wait is bounded and never accepts busy or invalid samples',async()=>{
  const idle='4096, 20\r\n8192, 0';
  const samples=['4095, 0','8192, 0\n8192, 21',idle];
  const waits=[];
  assert.equal(await awaitCudaSlot(()=>({status:0,stdout:samples.shift()}),2,ms=>waits.push(ms)),2);
  assert.deepEqual(waits,[1000,1000]);
  const never=()=>assert.fail('unexpected sleep');
  await assert.rejects(awaitCudaSlot(()=>({status:0,stdout:'5000, 21'}),0,never),/busy/);
  for(const stdout of ['','8192,','8192, N/A','8192, 101','8192, 0, 0'])
    await assert.rejects(awaitCudaSlot(()=>({status:0,stdout}),1,never),/Invalid/);
  await assert.rejects(awaitCudaSlot(()=>({status:1,stdout:idle}),1,never),/query failed/);
});

const item={rows:8,used:8,experts:15,dtype:'mxfp4'};
const check=(backend,output,change={},shape=item)=>dispatch(
  {backend,path:'matrix',device:'0',repeats:1,...change},shape,output);

test('backend labels cannot qualify another engine',()=>{
  const cuda='kernel,sm_120,Grouped\r\nNano "matrix" MxFp4 rows=8 used=8 experts=15 device=0 Stats { batches: 2, jobs: 128, uploads: 15, evictions: 0, groups: 30, mma_jobs: 128, grouped_f16_jobs: 0 }';
  assert.equal(check('cuda',cuda).sm,120);
  for(const backend of ['intel','hip','metal'])assert.throws(()=>check(backend,cuda));
  assert.throws(()=>check('cuda',cuda.replace('sm_120','sm_61')));
  assert.throws(()=>check('cuda',cuda,{device:'1'}));
  assert.throws(()=>check('cuda',cuda.replace('mma_jobs: 128','mma_jobs: 0')));
});

test('HIP checks compiled target, actual operation and wave size together',()=>{
  const output='HIP 701 device=0 GPU target=gfx1201 free=1024\nShape wave=32 path=wmma';
  assert.equal(check('hip',output).op,'wmma');
  const mi=output.replace('gfx1201','gfx950').replace('wmma','dot');
  assert.throws(()=>check('hip',mi,{path:'dot'}));
  const wave64=mi.replace('wave=32','wave=64');
  assert.throws(()=>check('hip',wave64));
  assert.equal(check('hip',wave64,{path:'dot'}).wave,64);
  assert.throws(()=>check('hip',output,{}, {...item,dtype:'f16'}));
});

test('DPAS and Metal SIMD paths require their own device and format',()=>{
  const intel='Intel GPU 0 PCI=8086:e223 name=GPU driver=icd\nIntel path=DPAS-S8-N16-K32 M=8 block_bytes=17 rows=8 used=8 experts=15 latent=768';
  assert.equal(check('intel',intel).m,8);
  assert.throws(()=>check('intel',intel.replace('e223','0000')));
  assert.throws(()=>check('intel',intel,{path:'direct'}));
  const metal='GPU Apple M4, Apple10+=false, SIMD-group path\nmetal layout=Matrix weights=MxFp4 rows=8 used=8 experts=15 k=768';
  assert.equal(check('metal',metal).apple10,false);
  assert.throws(()=>check('metal',metal,{device:'1'}));
  assert.throws(()=>check('metal',metal.replace('MxFp4','F16')));
});
