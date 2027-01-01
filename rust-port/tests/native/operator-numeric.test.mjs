import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdtempSync,readFileSync,rmdirSync,unlinkSync,writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import test from 'node:test';
import {checkPrior,numericalGate,projectionBanks} from './operator-check.mjs';

const hip='HIP 100100 device=0 R9700 target=gfx1201 wave=32 available_bytes=21999806464';
const marker='rust_gfx1201_kernel,amd_expert_pack';
const op={backend:'hip',architecture:'gfx1201',selected:'matrix',family:'nano',
  dtype:'mxfp4',rows:8,batch_rows:16,repeats:3,experts:1,dispatches:20};

test('operator accounting removes one launch per fusion per replay for both model shapes',()=>{
  assert.equal(projectionBanks(op,hip),1);
  for(const family of ['nano','flash'])for(const rows of [8,16,128,512,1024]){
    for(const group of rows<=16?[false,true]:[false])for(const pack of [false,true]){
      const log=pack?hip+'\r\n'+marker:hip;
      const dispatches=(rows<=16?5:7)*4-(group?4:0)-(pack?4:0);
      const record={...op,family,batch_rows:rows,dispatches,group_pack:group,expert_pack:pack};
      assert.equal(projectionBanks(record,log),1);
      assert.equal(projectionBanks({...record,experts:2,dispatches:dispatches+8},log),2);
      for(const delta of [-4,-1,1,4,8])
        assert.throws(()=>projectionBanks({...record,dispatches:dispatches+delta},log),/dispatch count/);
    }
  }
  const q8={...op,backend:'cuda',architecture:'sm_120',dtype:'q8_0',group_pack:true,expert_pack:false,dispatches:16};
  assert.equal(projectionBanks(q8,''),1);
});

test('operator accounting rejects impossible fusions and missing, extra or false markers',()=>{
  const log=hip+'\n'+marker;
  const packed={...op,expert_pack:true,group_pack:false,dispatches:16};
  const grouped={...op,expert_pack:false,group_pack:true,dispatches:16};
  for(const patch of [{group_pack:'false'},{expert_pack:1},{group_pack:undefined}]){
    assert.throws(()=>projectionBanks({...packed,...patch},log),/fusion fields/);
  }
  for(const patch of [{backend:'cuda'},{architecture:'gfx1200'},{selected:'direct'},{dtype:'q8_0'},{dtype:'f16'}])
    assert.throws(()=>projectionBanks({...packed,...patch},log),/expert_pack path/);
  for(const patch of [{selected:'direct'},{dtype:'f16'},{batch_rows:32}])
    assert.throws(()=>projectionBanks({...grouped,...patch},hip),/group_pack path/);
  assert.throws(()=>projectionBanks(packed,log.replace('gfx1201 wave','gfx1200 wave')),/expert_pack path/);
  for(const changed of [hip,log+',1',log+'\n'+marker])
    assert.throws(()=>projectionBanks(packed,changed),/dispatch marker/);
  for(const control of [op,grouped])assert.throws(()=>projectionBanks(control,log),/dispatch marker/);
});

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
