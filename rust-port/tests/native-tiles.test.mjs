import assert from 'node:assert/strict';
import test from 'node:test';
import {checkNativeTile,checkAutomatic} from './native/dispatch.mjs';

test('automatic paths follow the signed-dot and matrix capabilities of each device',()=>{
  for(const [arch,wave,selected] of [['gfx906',64,'direct'],['gfx1030',32,'direct'],
    ['gfx90a',64,'matrix'],['gfx1201',32,'matrix']]){
    const log=` target=${arch} wave=${wave} \nnative_policy,auto,${arch},${selected}`;
    checkAutomatic('hip',arch,selected,log);
    assert.throws(()=>checkAutomatic('hip',arch,selected,log.replace(' target=gfx',' target=bad')));
  }
  for(const [id,arch,width] of [['56a0','xe-hpg-dg2',8],['0bd4','xe-hpc-pvc',0],
    ['e222','xe2-bmg',16],['64a0','xe2-lnl',16]]){
    const selected=width?'matrix':'direct';
    const log=` PCI=8086:${id} \nIntel arch=${arch} xmx=${width?'s8-k32-m1/2/4/8':'off'} dpas_sg=${width} \nnative_policy,auto,${arch},${selected}`;
    checkAutomatic('intel',arch,selected,log);
    assert.throws(()=>checkAutomatic('intel',arch,selected,log.replace('sg=','sg=3')));
    assert.throws(()=>checkAutomatic('intel',arch,selected,log.replace(id,'9999')));
  }
});

test('matrix reports match native device geometry and actual kernel',()=>{
  for(const [backend,label,threads,log] of [
    ['cuda','cuda-imma-s8',128,''],
    ['hip','amd-wmma-s8',128,' target=gfx1201 wave=32 '],
    ['hip','amd-wmma-s8',128,' target=gfx1100 wave=32 '],
    ['hip','amd-mfma-s8',256,' target=gfx908 wave=64 '],
    ['hip','amd-mfma-s8',256,' target=gfx90a wave=64 '],
    ['hip','amd-mfma-s8',256,' target=gfx942 wave=64 '],
    ['hip','amd-mfma-s8',256,' target=gfx950 wave=64 '],
    ['intel','xmx-dpas',64,' PCI=8086:e223 '],
    ['intel','xmx-dpas',64,' PCI=8086:56a1 '],
    ['intel','xmx-dpas',64,' PCI=8086:0bd5 '],
    ['metal','simdgroup-f32',128,'Apple10+=false\nMetal matrix available: simdgroup-f32 columns=64 threads=128'],
    ['metal','tensor-int8',32,'Apple10+=true\nMetal matrix available: tensor-int8 columns=64 threads=32']
  ]){
    checkNativeTile(backend,'matrix_project',[label,64,threads],log);
    for(const wrong of [null,['direct',64,threads],[label,64,2*threads],[label,32,threads]]){
      assert.throws(()=>checkNativeTile(backend,'matrix_project',wrong,log));
    }
    for(const kernel of ['float_project','quant_project']){
      checkNativeTile(backend,kernel,null,log);
      assert.throws(()=>checkNativeTile(backend,kernel,[label,64,threads],log));
    }
  }
});

test('unsupported targets and incorrect waves cannot claim matrix execution',()=>{
  for(const target of ['gfx906 wave=64','gfx908 wave=32','gfx1100 wave=64','gfx1199 wave=32']){
    for(const tile of [['amd-wmma-s8',64,128],['amd-mfma-s8',64,256]])
      assert.throws(()=>checkNativeTile('hip','matrix_project',tile,' target='+target+' '));
  }
  assert.throws(()=>checkNativeTile('intel','matrix_project',['xmx-dpas',64,64],' PCI=8086:ffff '));
});
