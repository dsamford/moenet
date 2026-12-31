import assert from 'node:assert/strict';
import test from 'node:test';
import {byAllocation,loadBreakdown,recheckLoad} from './native/bench-report.mjs';

test('alternating load order is accounted separately for each side',()=>{
  const load=loadBreakdown([{}, {block:0,load_ns:[4e9,2e9]}, {block:1,load_ns:[1e9,3e9]}]);
  assert.deepEqual(load,[
    {firstCount:1,firstSeconds:4,secondSeconds:1,totalSeconds:5},
    {firstCount:1,firstSeconds:3,secondSeconds:2,totalSeconds:5},
  ]);
});

test('compare like-sized blocks and preserve their original loading order',()=>{
  const trace=[0,1,2].map(block=>({block,load_ns:[1e9,2e9],
    decode_ns:[[1e9,1e9],...[1,2,3,10].map(ms=>[(block===0?11-ms:ms)*1e6,2e6])]}));
  const log=[64,32,64].map((size,i)=>
    `native_rust_segment,${i},${i},dispatches,50,device_bytes,${size}`).join('\r\n');
  const [big,small]=byAllocation(trace,log);
  assert.deepEqual(big.ids,[0,2]);
  assert.deepEqual(big.load.map(l=>l.firstCount),[2,0]);
  assert.deepEqual(big.warmMedianMs,[11,4]);
  assert.deepEqual(small.warmMedianMs,[2.5,2]);
  assert.throws(()=>byAllocation(trace,log.replace('0,0','0,1')));
  assert.throws(()=>byAllocation(trace,log.split('\n').slice(1).join('\n')));
});

test('a stale quiet flag cannot qualify a busy run, and rejection sticks',()=>{
  const s={busyPct:10,freeMiB:20000},gpu={...s,identity:{index:0}};
  const report={complete:true,exit:0,before:[s,s,s],during:s,after:s,samples:[s],gpu,gpuAfter:gpu,
    quiet:{qualified:true}};
  assert(recheckLoad(report,8192));
  assert(!recheckLoad({...report,quiet:{qualified:false}},8192));
  for(const patch of [{busyPct:null},{busyPct:76},{freeMiB:2047}])
    assert(!recheckLoad({...report,samples:[{...s,...patch}]},8192));
  assert(!recheckLoad({...report,after:{...s,busyPct:23}},8192));
  assert.throws(()=>recheckLoad(report,12000));
});
