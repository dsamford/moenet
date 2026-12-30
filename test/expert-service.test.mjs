import test from 'node:test';
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {mkdtemp,rm,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {RunRecorder} from '../runtime/wan/run-report.mjs';
import {combineParts,readReport} from '../tools/gpu-report.mjs';
import {summarizeService,renderService} from '../tools/expert-service.mjs';

function fixture(profile='mxfp4') {
  const flash=profile==='flash-mxfp4';
  const parts=[0,1].map(site=>{
    const r=new RunRecorder({site,role:site?'worker':'coordinator',slots:16});
    r.set({profile,...(!site&&{promptTokens:16})});
    const backends=!site?['cuda']:flash?['hip','sycl','hip','hip','hip','hip','hip','hip','metal']:['vulkan'];
    const cards=backends.map((backend,k)=>{
      const index=site?k+1:0;
      r.gpu(index,{backend,name:'PRIVATE GPU',layers:2,
        ...(flash&&index===1&&{moved:{to:2,layer:4,firstExpert:32}})});
      return index;
    });
    r.begin();
    for(const [i,[pos,rows,ms]] of [[0,8,2],[8,8,10],[16,8,4],[19,5,5]].entries()) {
      r.batch({seq:i+9,pos,rows,at:performance.now(),workers:cards.map(index=>({index,serviceMs:ms+index}))});
    }
    return r.finish('ok');
  });
  return combineParts(parts);
}
const from=source=>summarizeService(readReport(JSON.stringify(source)));

test('Nano CLI compares reports in order and derives service from the validated parts',async t=>{
  const dir=await mkdtemp(join(tmpdir(),'moenet-service-'));
  t.after(()=>rm(dir,{recursive:true,force:true}));
  const files=[];
  for(const profile of ['iq2','mxfp4']) {
    const data=fixture(profile),file=join(dir,profile+'.json');
    data.summary={note:'PRIVATE'};
    await writeFile(file,JSON.stringify(data));
    files.push(file);
  }
  const script=fileURLToPath(new URL('../tools/expert-service.mjs',import.meta.url));
  const output=execFileSync(process.execPath,[script,'--json',...files],{encoding:'utf8'});
  assert.ok(!output.includes('PRIVATE')&&!output.includes(dir));
  const reports=JSON.parse(output);
  assert.deepEqual(reports.map(r=>r.profile),['iq2','mxfp4']);
  const r=reports[1];
  assert.equal(r.partial,false);
  const card=r.sites[1].cards[0];
  assert.equal(card.backend,'vulkan');
  assert.deepEqual(card.widths.map(w=>[w.phase,w.rows]),[['prefill',8],['verify',8],['verify',5]]);
  assert.deepEqual(card.widths[0].serviceMs,{mean:7,p50:7,p95:11});
  assert.deepEqual(card.widths[0].msPerGroup,{mean:3.5,p50:3.5,p95:5.5});
});

test('Flash uses coordinator prompt, handles extra slots and excludes both sides of a split from normalization',()=>{
  const data=fixture('flash-mxfp4');
  const s=from(data),cards=s.sites[1].cards;
  assert.equal(s.partial,false);
  assert.equal(cards[1].backend,'sycl');
  for(const c of cards.slice(0,2)) {
    assert.equal(c.split,true);
    assert.equal(c.widths[0].msPerGroup,null);
  }
  assert.equal(cards[8].backend,'metal');
  assert.equal(cards[8].widths[1].phase,'verify');
  assert.equal(cards[8].widths[1].msPerGroup.mean,6.5);
  assert.match(renderService(s),/Worker 9  metal/);
  delete data.sites[0].options.promptTokens;
  assert.ok(from(data).sites[1].cards[0].widths.every(w=>w.phase==='inference'));
});

test('Missing timings stay missing, even with native timing columns available',()=>{
  const data=fixture();
  const c=data.sites[1].batches.columns;
  c.service0Ms=[null,0,-1,null];
  c.gpu0Ms=[2,3,4,5];
  const r=from(data),[a,b]=r.sites[1].cards[0].widths;
  assert.equal(r.partial,true);
  assert.equal(a.absent,1);
  assert.equal(a.serviceMs.mean,0);
  assert.equal(a.gpuMs.mean,2.5);
  assert.equal(a.gpuSamples,2);
  assert.equal(a.queueMs,null);
  assert.equal(a.queueSamples,0);
  assert.equal(a.msPerGroup,null);
  assert.equal(b.serviceMs,null);
  assert.equal(b.absent,1);
  delete c.service0Ms;
  assert.equal(from(data).sites[1].cards[0].widths[0].samples,0);
});

test('report GPU and queue observations separately by local slot, phase and width',()=>{
  const data=fixture('flash-mxfp4'),part=data.sites[1],c=part.batches.columns;
  Object.assign(part.gpus[8],{firstLayer:18,lastLayer:19});
  c.gpu8Ms=[null,2,4,0];
  c.queue8Ms=[1,3,null,-2];
  const r=from(data),card=r.sites[1].cards[8];
  assert.deepEqual([card.worker,card.firstLayer,card.lastLayer],[9,18,19]);
  assert.deepEqual(card.widths.map(w=>[w.gpuSamples,w.gpuMs?.mean,w.queueSamples,w.queueMs?.mean]),
    [[1,2,2,2],[1,4,0,undefined],[1,0,0,undefined]]);
  assert.equal(r.sites[1].cards[0].widths[0].gpuMs,null);
  assert.match(renderService(r),/GPU 2\.000.*\(1\/2\)  queue 2\.000.*\(2\/2\)/);
});

test('Detect dropped tables, gaps, omitted batches and incomplete exchanges',()=>{
  const data=fixture();
  data.sites[0].batches.omitted=1;
  data.sites[0].batches.columns.seq[3]++;
  data.sites[1].batches.columns.rows[1]=0;
  data.missing=[{site:2,reason:'timeout'}];
  const r=from(data);
  assert.equal(r.partial,true);
  assert.deepEqual(r.missingSites,[2]);
  assert.equal(r.sites[0].omitted,1);
  assert.equal(r.sites[0].gaps,1);
  assert.equal(r.sites[0].cards[0].widths[0].msPerGroup,null);
  assert.equal(r.sites[1].table,'dropped');
  assert.equal(r.sites[1].matched,false);
  assert.match(renderService(r),/Missing sites  2/);
});
