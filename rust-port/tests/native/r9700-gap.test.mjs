import assert from 'node:assert/strict';
import test from 'node:test';
import {audit} from './r9700-ab.mjs';
import {summarize} from './r9700-gap.mjs';

// Use the real runner's parser for both passes. The partial last tile is
// intentionally very slow and must never enter a full-tile comparison.
function fixture(starts=3) {
  const device = {backend:'hip',path:'auto',product:'AMD Radeon AI PRO R9700',
    pci:'0000:04:00.0',index:0,budget_mib:12000};
  const sha256 = 'a'.repeat(64), rows=33, runs=[];
  for(let start=1;start<=starts;start++) {
    const profiles = ['off','dense,reuse','all'];
    if(start%2===0) profiles.reverse();
    for(const width of [4,16,128]) for(const profile of profiles) {
      const plan = {tile:width,tokens:Array(rows).fill(1),stages:[{device,first:3,end:10}]};
      const ms = {off:12,'dense,reuse':11,all:8}[profile]*[0,1,3,2][start];
      const lines = ['HIP 70101 device=0 '+device.product+' target=gfx1201 wave=32 available_bytes=20000000000',
        'rust_gpu,hip,0,'+device.product,'native_policy,auto,gfx1201,matrix','matrix_path,amd-wmma-s8,64,128',
        'stage_load_ns,40,20,30','admission_and_load_ns,100'];
      if(profile!=='off') lines.push('rust_gfx1201,'+profile);
      for(const pass of [0,1]) {
        for(let at=0;at<rows;at+=width) {
          const time = at+width>rows ? 900 : ms+(pass?0:2);
          lines.push(['segment_ns',pass,at,time*1e6].join(','));
        }
        lines.push(['pass_sha256',pass,sha256].join(','));
      }
      lines.push('native_rust_segment,3,9,dispatches,100,device_bytes,8920000000',
        'verified_replay,33,gpu_residuals');
      runs.push({start,profile,width,sha256,before:{cpuPct:15,gpuPct:1,free:20000000000},
        cpuPct:18,noise:false,...audit(lines.join('\n'),plan,profile,sha256)});
    }
  }
  return {device,rows,kind:'gpu_residuals',runs,workerSha256:'b'.repeat(64),
    planSha256:'c'.repeat(64),noise:false};
}

test('compare within one run over full tiles, keeping historical lab numbers separate',()=>{
  const result = summarize(fixture());
  assert.equal(result.measured.length,9);
  const row = result.measured.find(r=>r.profile==='all'&&r.width===16);
  assert.deepEqual(row,{width:16,profile:'all',fullTiles:2,firstMs:18,warmMs:16,
    firstVsOff:26/18,warmVsOff:1.5,recommendRetest:true});
  assert.equal(result.measured.find(r=>r.profile==='dense,reuse').recommendRetest,false);
  for(const r of result.measured.filter(r=>r.width===128)) {
    assert.equal(r.warmMs,null);
    assert.equal(r.warmVsOff,null);
    assert.equal(r.recommendRetest,false);
  }
  assert.deepEqual(result.historicalSevenLayerMs.map(t=>[t.width,t.rust,t.hip]),
    [[4,8.7,4.2],[16,21,8.2],[128,66,28.5],[512,198.5,81.3],[1024,374,167]]);
  assert.match(result.historicalStatus,/Unpaired/);
});

test('reject changed bytes, device, HIP runtime, missing starts or malformed tile timings',()=>{
  for(const damage of [
    r=>r.runs[4].sha256='d'.repeat(64),r=>r.device.backend='cuda',r=>r.device.product='unknown',
    r=>r.runs[6].hip='999',r=>r.runs.pop(),r=>r.runs[4].start=3,
    r=>r.runs[0].profile='all',r=>r.runs[1].warm.fullMedianNs=null,r=>r.runs[1].first.fullTiles=1,
  ]) {
    const report = fixture();
    damage(report);
    assert.throws(()=>summarize(report));
  }
});

test('a speed ratio alone cannot authorize a retest recommendation',()=>{
  const recommended = report=>summarize(report).measured.some(r=>r.recommendRetest);
  for(const starts of [1,2]) assert.equal(recommended(fixture(starts)),false);
  for(const change of [
    r=>r.noise=true,r=>r.runs[8].noise=true,r=>r.runs[0].cpuPct=21,
    r=>r.runs[5].before.gpuPct=21,r=>r.runs[0].before.cpuPct=null,
    r=>r.runs[0].before.free=1024,r=>r.kind='cpu_head',
  ]) {
    const report=fixture();
    change(report);
    assert.equal(recommended(report),false);
  }
  const report=fixture();
  // One regressing paired start despite an attractive median.
  report.runs[2].warm.fullMedianNs=13e6;
  const row=summarize(report).measured.find(r=>r.width===4&&r.profile==='all');
  assert.equal(row.warmVsOff,1.5);
  assert.equal(row.recommendRetest,false);
});
