import assert from 'node:assert/strict';
import test from 'node:test';
import {options,expertStage,exchangeAudit,checkCudaPeers} from './native/segment-diff.mjs';

const owner=Object.freeze({backend:'cuda',index:0,product:'A',pci:'0000:0a:00.0',budget_mib:8192,path:'auto'});
const helper=Object.freeze({backend:'cuda',index:1,product:'B',pci:'0000:0b:00.0',budget_mib:4096});
const gpu=['--rust-gpu','auto'],pair=['--helper','card.json'];

test('the paired qualification is opt-in and requires a fresh native run',()=>{
  assert.deepEqual(options(gpu),{parts:[],path:'auto',prior:undefined});
  assert.deepEqual(expertStage(owner,false),{first:3,end:5,device:owner});
  assert.equal(options([...gpu,...pair]).transfer,'auto');
  for(const transfer of ['peer','staged','auto']){
    const args=['--transfer',transfer,...gpu,...pair];
    assert.equal(options(args).transfer,transfer);
    assert.equal(options(['p2','p3',...args],true).helper,'card.json');
    assert.equal(options(['p2','p3','layer01',...args]).helper,'card.json');
  }
  for(const args of [pair,[...gpu,'--helper'],[...gpu,'--transfer','peer'],[...gpu,...pair,...pair],
    [...gpu,...pair,'--transfer','bad'],[...gpu,...pair,'--control-from','prior'],
    [...gpu,...pair,'--transfer','auto','--transfer','peer']])assert.throws(()=>options(args));
});

test('odd experts cover exactly the routed blocks in each fixture',()=>{
  for(const flash of [false,true]){
    const stage=expertStage(owner,flash,helper,'peer');
    assert.equal(stage.device,owner);
    const [{device,blocks,transfer}]=stage.helpers;
    assert.equal(transfer,'peer');
    assert.deepEqual(device,{...helper,path:'auto'});
    assert.deepEqual(Object.keys(blocks),flash?['3']:['3','4']);
    for(const ids of Object.values(blocks))assert.deepEqual(ids,Array.from({length:256},(_,i)=>1+2*i));
  }
});

test('direct requests reject incompatible devices and invalid PCI bindings',()=>{
  for(const patch of [{pci:undefined},{pci:owner.pci},{pci:'0000:0A:00.0'},{pci:'0000:00:20.0'},
    {pci:'0000:0b:00.8'},{index:0},{index:-1},{product:''},{budget_mib:0},
    {path:'emulation'},{library:'fork'},{backend:'hip'}]){
    assert.throws(()=>expertStage(owner,false,{...helper,...patch},'peer'));
  }
  assert.throws(()=>expertStage({...owner,pci:undefined},false,helper,'auto'));
  const mixed={...helper,index:0,backend:'intel',path:'direct'};
  assert.equal(expertStage(owner,false,mixed,'auto').helpers[0].device.path,'direct');
});

test('CUDA load and headroom checks follow PCI identity, independent of inventory order',()=>{
  const readings='00000000:0B:00.0, 6656, 20\r\n0000:0a:00.0, 10752, 0\n';
  checkCudaPeers(readings,[owner,helper]);
  for(const bad of [readings.replace('20','21'),readings.replace('6656','6655'),
    readings.replace('10752','10751'),readings.replace('0B','0A'),readings.replace('0B','01'),
    readings.replace('6656','N/A')])assert.throws(()=>checkCudaPeers(bad,[owner,helper]));
});

// For 33 rows at tile 16 there are 3 tiles per pass plus 3 rewinds.
// A full split processes 33+33+7+7+1 = 81 rows on each routed block.
function evidence(stage,mode){
  const h=stage.helpers[0].device;
  const unit=4*(stage.end===4?1536:768);
  const peer=mode==='peer'?486:mode==='auto'?81:0;
  const reports=Object.keys(stage.helpers[0].blocks).map(id=>
    ['expert_exchange','block',id,'helper',0,'tiles',9,'peer_bytes',peer*unit,
      'staged_bytes',(486-peer)*unit,'product_bytes_saved',405*unit].join(','));
  return ['rust_gpu,cuda,0,A','rust_gpu,'+h.backend+','+h.index+',B',...reports,
    'native_rust_segment,3,'+(stage.end-1)+',dispatches,123,device_bytes,100',
    'native_rust_helper,0,dispatches,75'].join('\r\n');
}

test('exchange counters attest work and exact packet geometry for both models',()=>{
  for(const flash of [false,true]){
    for(const transfer of ['peer','staged','auto']){
      const stage=expertStage(owner,flash,helper,transfer);
      const log=evidence(stage,transfer);
      const reports=exchangeAudit(log,stage,33,16);
      assert.equal(reports.length,flash?1:2);
      for(const r of reports){
        assert.equal(r.activeRows,81);
        assert.equal(r.jobs,405);
        assert.equal(r.peer+r.staged,(flash?1536:768)*4*486);
      }
      if(transfer!=='auto')assert.throws(()=>exchangeAudit(evidence(stage,'auto'),stage,33,16));
      for(const bad of [
        log.replace('cuda,1,B','cuda,0,B'),log.replace('dispatches,75','dispatches,0'),
        log.replace('tiles,9','tiles,10'),log.replace('tiles,9','tiles,0'),
        log.replace('helper,0,tiles','helper,1,tiles'),log.replace('block,3','block,4'),
        log.replace(/product_bytes_saved,\d+/,'product_bytes_saved,1'),
        log.replace(/peer_bytes,\d+,staged_bytes,\d+/,'peer_bytes,0,staged_bytes,0'),
        log.replace(/expert_exchange[^\r\n]+/,''),log+'\n'+log,
      ])assert.throws(()=>exchangeAudit(bad,stage,33,16));
    }
  }
});

test('mixed backend automatic fallback cannot claim a direct path',()=>{
  const mixed=expertStage(owner,false,{...helper,backend:'hip'},'auto');
  exchangeAudit(evidence(mixed,'staged'),mixed,33,16);
  assert.throws(()=>exchangeAudit(evidence(mixed,'peer'),mixed,33,16));
});

test('inactive tiles permit only sums of actual full, tail and rollback rows',()=>{
  const stage=expertStage(owner,true,helper,'peer');
  function audit(rows,tile,tiles,active){
    const log=evidence(stage,'peer').replace('tiles,9','tiles,'+tiles)
      .replace(/peer_bytes,\d+/, 'peer_bytes,'+active*6*1536*4)
      .replace(/product_bytes_saved,\d+/, 'product_bytes_saved,'+active*5*1536*4);
    exchangeAudit(log,stage,rows,tile);
  }
  for(const missing of [1,7,16])audit(33,16,8,81-missing);
  assert.throws(()=>audit(33,16,8,79)); // no two-row tile
  audit(1,16,3,3);
  audit(512,512,3,1031);
  audit(4,2,6,12);
  assert.throws(()=>audit(4,2,6,11));
});
