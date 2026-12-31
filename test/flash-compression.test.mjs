import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,writeFile,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {partKind,reportKind} from '../runtime/wan/run-report.mjs';
import {readReport} from '../tools/gpu-report.mjs';
import {benchmark,compressionMain,estimate,route} from '../tools/flash-compression.mjs';

const shapes=benchmark(3);
test('real Flash codecs include 16-byte headers, 32-value INT8 scales and the one-stream tail',()=>{
  assert.deepEqual(shapes.map(s=>s.codecs.map(c=>c.bytes)),[
    [540688,270352,152080],[270352,135184,76048],[180240,90128,50704],[90128,45072,25360]
  ]);
  const errors=all=>all.map(s=>s.codecs.map(c=>[c.relativeL2,c.maxAbs]));
  assert.deepEqual(errors(shapes),errors(benchmark(1)));
  for(const {codecs} of shapes) {
    assert.equal(codecs[0].maxAbs,0);
    for(const c of codecs.slice(1)) assert.ok(c.relativeL2>0&&c.relativeL2<.02);
    for(const c of codecs) assert.ok(c.packMs>=0&&c.unpackMs>=0);
  }
  assert.throws(()=>benchmark(2),/odd/);
});

test('serialization savings pay one codec pair across a relay and can lose at high rates',()=>{
  const shape={rows:8,codecs:[
    {format:'float32',bytes:500000,packMs:0,unpackMs:0},
    {format:'int8',bytes:125000,packMs:2,unpackMs:1}
  ]};
  const relay=estimate(shape,[100,50]);
  assert.equal(relay.trial,'int8');
  assert.equal(relay.options[0].serialMs,120);
  assert.equal(relay.options[0].rowsPerSecond,100);
  assert.equal(relay.options[1].wireSavedMs,90);
  assert.equal(relay.netSavedMs,87);
  assert.equal(estimate(shape,[8000]).trial,'float32');
  assert.equal(estimate(shape,[null,50]),null);
  assert.equal(estimate(shape,[0]),null);
});

function fixture() {
  const sites=[0,1,2,3].map(site=>({kind:partKind,site,role:site?'worker':'coordinator',status:'ok',
    options:{profile:'flash-mxfp4',rows:8}}));
  const links=[];
  function pair(from,to,sentBytes,receivedBytes,upMbps,downMbps,extra={}) {
    const path=from?'direct':null,format='int8';
    links.push({from,to,path,format,sentBytes,receivedBytes,upMbps,downMbps,...extra});
    links.push({from:to,to:from,path,format,sentBytes:receivedBytes,receivedBytes:sentBytes,
      standby:extra.standby,...(from&&{upMbps:downMbps,downMbps:upMbps})});
  }
  pair(0,1,152080,0,100,99);
  pair(1,2,152080,0,35,500,{startup:{upMbps:25,downMbps:900,batchBytes:152080}});
  pair(0,2,0,152080,98,50);
  pair(0,3,152080,50704,10,250);
  links.push({from:2,to:3,path:'relay'});
  pair(1,3,0,0,777,777,{standby:true});
  return {kind:reportKind,sites,links,missing:[],summary:{untrusted:'private'}};
}
const analyze=r=>route(readReport(JSON.stringify(r)),shapes);

test('directional probes exclude standby, mirror records, relay markers and unused directions',()=>{
  const report=fixture(),{hops,sentBytes}=analyze(report);
  assert.deepEqual(hops.map(h=>h.path),['input','direct','relay','tail']);
  assert.deepEqual(hops.map(h=>h.legs.map(l=>l.estimateMbps)),[[100],[25],[50,10],[250]]);
  assert.equal(sentBytes,4*152080+50704);
  assert.equal(hops[1].estimates[0].startup.options[2].serialMs,152080*8/25000);
  assert.equal(hops[1].estimates[0].end.options[2].serialMs,152080*8/35000);
  assert.equal(hops[3].estimates[0].end.options[2].serialMs,50704*8/250000);
  report.links.find(l=>l.from===0&&l.to===2).downMbps=null;
  assert.equal(analyze(report).hops[2].estimates[0].advisory,null);
});

test('report CLI validates parts and exposes all sweep rates without copying private fields',async t=>{
  const dir=await mkdtemp(join(tmpdir(),'flash-compression-'));
  t.after(()=>rm(dir,{recursive:true,force:true}));
  const file=join(dir,'run.json'),args=['--samples','1',file];
  const report=fixture();
  await writeFile(file,JSON.stringify(report));
  const json=await compressionMain(['--json',...args]);
  assert.doesNotMatch(json,/private/);
  assert.deepEqual(JSON.parse(json).shapes[0].sweep.map(s=>s.mbps),[10,25,35,50,100,250,1000,8000]);
  assert.match(await compressionMain(args),/direct 1->2 int8 25\/35/);
  report.links[0].sentBytes=-1;
  await writeFile(file,JSON.stringify(report));
  await assert.rejects(compressionMain(args),/Invalid run report/);
});

test('wrong workload, incomplete route and conflicting traffic are rejected',()=>{
  for(const change of [
    r=>r.sites[1].status='failed',r=>r.sites[0].options.profile='nano',
    r=>{r.sites.pop();r.links=r.links.filter(l=>l.from!==3);r.missing=[{site:3,reason:'timeout'}];},
    r=>r.links[0].sentBytes++,r=>r.links[2].standby=true,r=>r.links[2].path=null
  ]) {
    const report=fixture();
    change(report);
    assert.throws(()=>analyze(report),/Flash/);
  }
});
