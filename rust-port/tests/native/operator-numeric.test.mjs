import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdtempSync,readFileSync,rmdirSync,unlinkSync,writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import test from 'node:test';
import {checkPrior,numericalGate} from './operator-check.mjs';

function products(...values){
  const buf=Buffer.alloc(values.length*4);
  values.forEach((n,i)=>buf.writeFloatLE(n,i*4));
  return buf;
}

test('each unweighted expert product must meet both MXFP4 limits',()=>{
  const r=products(1e6,0,1,0), actual=products(1e6,0,1,1e-6);
  const {max_abs,max_relative_l2}=numericalGate(actual,r,2);
  assert.equal(max_abs,Math.fround(1e-6));
  assert.equal(max_relative_l2,max_abs);
  const outlier=products(1e6,0,1,1e-4);
  numericalGate(outlier,r,4);
  assert.throws(()=>numericalGate(outlier,r,2),/max_relative_l2/);
  assert.throws(()=>numericalGate(products(1e6,0.002,1,0),r,2),/max_abs/);
});

test('malformed, nonfinite and changed zero-norm products fail',()=>{
  const zero=products(0,0);
  assert.deepEqual(numericalGate(zero,zero,2),{max_abs:0,max_relative_l2:0});
  for(const bad of [products(0),products(NaN,0),products(0,Infinity),products(1e-12,0)]){
    assert.throws(()=>numericalGate(bad,zero,2));
  }
  assert.throws(()=>numericalGate(zero,products(NaN,0),2));
  assert.throws(()=>numericalGate(zero,zero,3));
});

test('same-card comparison requires matching device, control, digest and raw bytes',t=>{
  const {source,vectors:[item]}=JSON.parse(readFileSync(new URL('vectors.json',import.meta.url)));
  const {family,dtype,rows,used,experts,fixture}=item;
  const label=[family,dtype,rows,used,experts].join('-');
  const bytes=Buffer.alloc(rows*used*768*4);
  const digest=createHash('sha256').update(bytes).digest('hex');
  const execution={backend:'hip',pci:'0000:11:00.0',product:'test',source,fixture,family,dtype,
    rows,used,experts,result:digest,expected:item.result,exact:false};
  const current={label,digest,execution,exact:false};
  const prior={complete:true,rustGpu:true,backend:'hip',expected:1,results:[structuredClone(current)]};
  const dir=mkdtempSync(join(tmpdir(),'operator-numeric-')),file=join(dir,label+'.f32');
  writeFileSync(file,bytes,{flag:'wx'});
  t.after(()=>{unlinkSync(file);rmdirSync(dir);});
  checkPrior(prior,item,current,dir,bytes);
  const changed=Buffer.from(bytes);
  changed.writeFloatLE(-0,0);
  numericalGate(changed,bytes,768);
  assert.throws(()=>checkPrior(prior,item,current,dir,changed),/products differ/);
  for(const patch of [{backend:'intel'},{pci:'0000:12:00.0'},{pci:null},{product:'other'},
    {fixture:'changed'},{result:'changed'},{expected:'changed'}]){
    const modified=structuredClone(prior);
    Object.assign(modified.results[0].execution,patch);
    assert.throws(()=>checkPrior(modified,item,current,dir,bytes));
  }
  assert.throws(()=>checkPrior({...prior,complete:false},item,current,dir,bytes));
  writeFileSync(file,changed);
  assert.throws(()=>checkPrior(prior,item,current,dir,bytes),/digest/);
});
