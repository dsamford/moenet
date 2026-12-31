import test from 'node:test';
import assert from 'node:assert/strict';
import {RunRecorder} from '../runtime/wan/run-report.mjs';
import {combineParts,compare,readReport,render,timingLines} from '../tools/gpu-report.mjs';

function saved(sites,profile,{firstTokenMs=100,path='direct'}={}) {
  const parts=Array.from({length:sites},(_,site)=>{
    const rec=new RunRecorder({site,role:site?'worker':'coordinator',id:'1234567890abcdef'});
    rec.set({profile,rows:16,pipeline:12,...(!site&&{promptTokens:16})});
    rec.begin();
    rec.gpu(site,{device:'Vulkan0',layers:1});
    if(site+1<sites) rec.link(site,site+1,{path,format:'int8',sentBytes:1000+site,receivedBytes:500,
      rttMs:{start:{p50:42+site},end:{p50:45}},upMbps:200,downMbps:800,
      startup:{upMbps:220,downMbps:810,batchBytes:65536}});
    for(const [seq,pos,rows] of [[1,0,16],[2,16,5]]) {
      rec.line(site,'MOENET_GPU_SEGMENT '+[seq,pos,rows,site+.5].join(' '));
      rec.batch({seq,pos,rows,at:100*seq,workers:[{index:site,queueMs:.25,serviceMs:site+1,idleMs:3}],
        ...(site?{heldMs:site+2}:{localMs:2,writeMs:1,replyMs:90,checkMs:.1})});
    }
    return rec.finish('ok',site?{}:{result:{promptTokens:16,outputTokens:5,firstTokenMs,wallMs:200},
      rounds:[{draft:4,accepted:3,committed:4,ms:100,draftMs:5,targetMs:92,commitMs:3}]});
  });
  const report=combineParts(parts);
  report.summary={}; // Reload must derive all measurements from the parts.
  return readReport(JSON.stringify(report));
}

for(const profile of ['mxfp4','flash-mxfp4']) test(profile+' reports compare four to six sites including new links',()=>{
  const a=saved(4,profile,{path:'relay'}),b=saved(6,profile,{firstTokenMs:120});
  assert.equal(a.summary.speed.promptTokensPerSecond,160);
  assert.equal(a.summary.speed.outputTokensPerSecond,40);
  assert.equal(b.summary.speed.outputTokensPerSecond,50);
  assert.match(render(b),/5\.5 \/ 5\.5/);
  const out=compare(a,b);
  assert.match(out,/output tok\/s +40\.0 +50\.0 +\+25\.0%/);
  assert.match(out,/site 5 W5 GPU ms, output +- +5\.5/);
  assert.match(out,/site 2 W2 queue ms, prompt +0\.25 +0\.25/);
  assert.match(out,/link 1 to 2 path +relay +direct/);
  assert.match(out,/link 4 to 5 round trip ms +- +46\.0/);
  assert.match(out,/link 4 to 5 startup up Mb\/s +- +220\.0/);
  assert.match(out,/link 4 to 5 up Mb\/s +- +200\.0/);
  assert.match(out,/link 4 to 5 sent bytes +- +1004/);
  assert.throws(()=>timingLines(a),/complete report of two sites/);
});

test('missing first-token time stays unknown and two-site comparison keeps its labels',()=>{
  const a=saved(2,'mxfp4'),b=saved(2,'mxfp4',{firstTokenMs:null});
  assert.equal(b.summary.speed.outputTokensPerSecond,null);
  const out=compare(a,b);
  assert.match(out,/first token, s +0\.10 +-/);
  assert.match(out,/output tok\/s +40\.0 +-/);
  assert.match(out,/  W1 GPU ms, output +1\.5 +1\.5/);
  assert.doesNotMatch(out,/site 1 W1/);
});
