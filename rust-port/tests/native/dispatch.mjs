// A matching result alone cannot establish that the requested backend ran.
// These are host-reported paths. Device ISA and trace review remain separate.
import assert from 'node:assert/strict';
import {stats} from '../grouped-bench.mjs';

// After a previous fixture nvidia-smi can still report activity from
// that process. Wait only on valid samples. Never launch on a timeout.
export async function awaitCudaSlot(query,wait,sleep){
  assert(Number.isSafeInteger(wait)&&wait>=0&&wait<=3600);
  for(let i=0;i<=wait;i++){
    const card=query();
    assert.equal(card.status,0,'GPU query failed');
    const readings=card.stdout.trim().split(/\r?\n/).map(line=>{
      assert(/^\d+\s*,\s*\d+$/.test(line),'Invalid GPU reading');
      const [free,busy]=line.split(',').map(Number);
      assert(Number.isSafeInteger(free)&&busy<=100,'Invalid GPU reading');
      return {free,busy};
    });
    if(readings.every(r=>r.free>=4096&&r.busy<=20))return i;
    if(i<wait)await sleep(1000);
  }
  throw Error('GPU busy or insufficient headroom');
}

export function dispatch({backend,path,device,repeats}, item, stderr) {
  const {dtype,rows,used,experts}=item;
  const grouped=path==='matrix', half=dtype==='f16';
  const dims='rows='+rows+' used='+used+' experts='+experts;
  const ordinal=Number(device);
  function match(pattern){
    const result=pattern.exec(stderr);
    assert(result,'Missing device evidence for '+backend+' '+path+' '+dtype);
    return result;
  }
  switch(backend){
    case 'cuda': {
      const [,sm,mode]=match(/^kernel,sm_(\d+),(Grouped|Direct)\r?$/m);
      assert.equal(mode,grouped?'Grouped':'Direct');
      assert(Number(sm)>=(grouped?80:61));
      assert(stderr.includes(dims+' device='+ordinal+' Stats'));
      return {sm:Number(sm),mode,stats:stats(stderr,grouped?'rust':'direct',item,repeats)};
    }
    case 'hip': {
      const [,id,target]=match(/^HIP \d+ device=(\d+) .* target=(gfx950|gfx1201) free=/m);
      const [,wave,op]=match(/ wave=(32|64) path=(wmma|dot|fp16-fma)\r?$/m);
      assert.equal(Number(id),ordinal);
      assert.equal(Number(wave),target==='gfx950'?64:32);
      assert(target!=='gfx950'||!grouped);
      assert.equal(op,half?'fp16-fma':grouped?'wmma':'dot');
      return {target,wave:Number(wave),op};
    }
    case 'intel': {
      const [,id,pci]=match(/^Intel GPU (\d+) PCI=8086:(e211|e212|e223) name=/m);
      const [,op,m,bytes]=match(/^Intel path=([A-Z0-9-]+) M=(1|2|4|8) block_bytes=(\d+) /m);
      assert.equal(Number(id),ordinal);
      assert(stderr.includes(dims+' latent='));
      assert.equal(op,half?'SIMD16-F16-F32-FMA-XOR':'DPAS-S8-N16-K32');
      assert.equal(Number(bytes),half?64:dtype==='mxfp4'?17:34);
      if(!grouped)assert.equal(m,'1');
      return {pci,op,m:Number(m)};
    }
    case 'metal': {
      const [,apple10]=match(/^GPU .*, Apple10\+=(true|false), SIMD-group path\r?$/m);
      const [,mode,weights]=match(/^metal layout=(Matrix|Direct) weights=(MxFp4|Q8|F16) /m);
      assert.equal(ordinal,0);
      assert.equal(mode,grouped?'Matrix':'Direct');
      assert.equal(weights,half?'F16':dtype==='mxfp4'?'MxFp4':'Q8');
      assert(stderr.includes(dims+' k='));
      return {apple10:apple10==='true',mode,weights};
    }
    default: throw Error('Unknown hardware');
  }
}

// Match actual native geometry to the hardware that produced each result.
// Neither a matrix policy nor a successful driver probe proves dispatch.
export function checkAutomatic(backend,arch,selected,stderr){
  assert(['matrix','direct'].includes(selected));
  assert(stderr.split(/\r?\n/).includes(`native_policy,auto,${arch??'unspecified'},${selected}`));
  const matrix=selected==='matrix';
  if(backend==='hip'){
    const card=/ target=(gfx[0-9a-f]+) wave=(32|64) /.exec(stderr);
    assert.equal(card?.[1],arch);
    const dot32=/^gfx(101[12]|103[0124])$/.test(arch);
    assert.equal(matrix,arch!=='gfx906'&&!dot32);
    if(!matrix)assert.equal(card[2],dot32?'32':'64');
  }
  if(backend==='intel'){
    const id=/ PCI=8086:([0-9a-f]{4}) /.exec(stderr)?.[1];
    const expected=/^56a[0-6]$/.test(id)?'xe-hpg-dg2':/^0bd[4-9ab]$/.test(id)?'xe-hpc-pvc':
      /^e2(0[bc]|1[12]|2[23])$/.test(id)?'xe2-bmg':/^64[a2]0$/.test(id)?'xe2-lnl':null;
    assert(expected);
    assert.equal(arch,expected);
    const sg=arch==='xe-hpg-dg2'?8:16;
    assert(stderr.includes('Intel arch='+arch+' '));
    assert(stderr.includes(matrix?' xmx=s8-k32-m1/2/4/8 dpas_sg='+sg+' ':' xmx=off dpas_sg=0 '));
  }
}

export function checkNativeTile(backend,kernel,tile,stderr){
  if(kernel!=='matrix_project'){
    assert.equal(tile,null,'Floating/direct kernel cannot report matrix execution');
    return;
  }
  switch(backend){
    case 'cuda':
      assert.deepEqual(tile,['cuda-imma-s8',64,128]);break;
    case 'hip':
      if(/ target=gfx(110[0-3]|115[0-3]|120[01]) wave=32 /.test(stderr))assert.deepEqual(tile,['amd-wmma-s8',64,128]);
      else{
        assert.match(stderr,/ target=gfx(908|90a|942|950) wave=64 /);
        assert.deepEqual(tile,['amd-mfma-s8',64,256]);
      }
      break;
    case 'intel':
      assert.match(stderr,/ PCI=8086:(56a[0-6]|0bd[4-9ab]|e20[bc]|e21[12]|e22[23]|64[a2]0) /);
      assert.deepEqual(tile,['xmx-dpas',64,64]);break;
    case 'metal':
      if(tile?.[0]==='tensor-int8'){
        assert.match(stderr,/Apple10\+=true/);
        assert.deepEqual(tile,['tensor-int8',64,32]);
      }else assert.deepEqual(tile,['simdgroup-f32',64,128]);
      assert(stderr.includes('Metal matrix available: '+tile[0]+' columns=64 threads='+tile[2]));
      break;
    default:assert.fail('Unknown matrix target');
  }
}
