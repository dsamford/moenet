import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {writeFile,rm,mkdtemp} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {routed} from '../runtime/wan/network.mjs';
import {qualityFixture,qualityCaseIds,validateQualityCase,scoreQualityCase} from '../tools/quality-cases.mjs';
import {qualityOrder,runQuality,scoreDirectory,qualitySummary,validateAnswer,renderQuality} from '../tools/gpu-quality-suite.mjs';

const sha=text=>createHash('sha256').update(text).digest('hex');
const answers={
  ledger:'126',revision:'Willow Pier, 09:15',python:'[16, 4, 64]',catalog:'{"onLoan":false,"year":1893}',
  unknown:'UNKNOWN',meeting:'09:45',route:'BRONZE PLUM NIMBUS',order:'Rui, Ada, Ben, Jia',
  spanish:'Valencia',threshold:'MEDIUM LARGE SMALL MEDIUM',table:'Birch',units:'10'
};
const plan={version:1,tokens:4096,cap:32,draft:'fixed-4',formats:['float32','bf16','int8','int8:bf16'],cases:['ledger','catalog']};
function sample(id,format,text=answers[id]+' [END]'){
  const stage=qualityFixture(id,4096,32),quality=scoreQualityCase(stage,{text});
  return {kind:'moenet-strict-gpu-v2',strictGpu:true,workload:'quality-suite',qualityCase:id,
    promptSha256:sha(stage.inputs.check),promptTokens:4096,outputTokens:32,generatedTokens:32,stop:'cap',
    modelSha256:sha('mx'),headSha256:sha('draft'),linkFormat:format,returnMode:'head',pipeline:12,prefillRows:16,
    draftPolicy:'fixed-4',context:8192,tokens:Array(32).fill(1),logitHashes:Array(32).fill(sha('scores')),
    prefixes:Array.from({length:64},(_,i)=>[(i+1)*64,1,sha('scores')]),residency:{enabled:true},
    ...(format.includes(':')&&{prefillFormat:format.split(':')[0],decodeFormat:format.split(':')[1]}),
    coverage:[{blocks:[...routed]}],text,quality};
}
test('all calibrated prompts are unique, single-line and pinned for both context sizes',()=>{
  const h=createHash('sha256');
  assert.deepEqual(qualityCaseIds,Object.keys(answers));
  for(const n of [4096,16384])for(const id of qualityCaseIds){
    const stage=qualityFixture(id,n,32);
    h.update(stage.inputs.check);
    assert.doesNotMatch(stage.inputs.check,/[\n\r]/);
    assert.equal(stage.promptTokens,n);
    assert.equal(stage.context,2*n);
    assert.equal(scoreQualityCase(stage,{text:answers[id]+' [END]'}).gates.passed,true,id);
  }
  assert.equal(h.digest('hex'),'5c01b5121c6d2fff09495bd0aaab2b39c88b1322a10e2403392a38b413e62519');
});
test('only known public case IDs can reach the native path',()=>{
  validateQualityCase({tokens:1000000});
  const config={tokens:4096,outputTokens:32,qualityCase:'ledger'};
  for(const change of [{qualityCase:'__proto__'},{qualityCase:null},{qualityCase:['ledger']},{qualityCase:'../private'},
    {tokens:512},{outputTokens:2},{outputTokens:999},{reference:'x'},{replay:'y'},{extendedHandover:true}])
    assert.throws(()=>validateQualityCase({...config,...change}),/quality case/);
  for(const format of ['','int8:int8','bogus','../x','int8:bf16:float32','int8\n'])
    assert.throws(()=>qualityOrder(['ledger'],[format]),/formats/);
  assert.throws(()=>qualityOrder(['ledger'],['int8','int8']),/formats/);
  assert.throws(()=>qualityOrder(['ledger','ledger'],['int8']),/cases/);
});
test('value matching separates answer quality from record formatting and continuation',()=>{
  const score=(id,text)=>scoreQualityCase(qualityFixture(id,4096,32),{text});
  const surplus=score('ledger','126 [END] 12 [END]');
  assert.ok(surplus.continuation&&surplus.gates.passed);
  assert.equal(score('ledger','126 or 128 [END]').gates.checks.answer,false);
  assert.equal(score('ledger','1260 [END]').gates.checks.answer,false);
  assert.deepEqual(score('unknown','unknown [END]').gates.failed,['instructions']);
  assert.deepEqual(score('ledger','126').gates.failed,['instructions']);
  assert.equal(score('catalog','{"year":1897,"year":1893,"onLoan":false} [END]').gates.checks.answer,false);
  assert.equal(score('catalog','{"year":"1893","onLoan":false} [END]').gates.checks.answer,false);
  assert.equal(score('python','[16,4,64] ignored [END]').gates.checks.answer,false);
  assert.equal(score('ledger',qualityFixture('ledger',4096,32).inputs.check.slice(0,350)).gates.checks.promptCopy,false);
  assert.equal(score('ledger','repeat '.repeat(12)+'[END]').gates.checks.repetition,false);
});
test('paired scoring recomputes each answer and refuses case, format and prompt substitutions',()=>{
  const order=qualityOrder(plan.cases,plan.formats);
  const rows=order.map(({id,format})=>sample(id,format));
  assert.deepEqual(order.map(o=>o.format),[...plan.formats,'bf16','int8','int8:bf16','float32']);
  rows[2]=sample('ledger','int8','125 [END]');
  const result=qualitySummary(plan,rows);
  assert.deepEqual(result.byFormat[2].regressions,['ledger']);
  assert.equal(result.byFormat[2].matched,1);
  assert.equal(result.byFormat[2].wellFormed,2);
  assert.equal(result.results[2].wellFormed,true);
  const bad=rows.slice();
  bad[2]=sample('ledger','int8','125 or 126 [END]');
  assert.equal(qualitySummary(plan,bad).byFormat[2].wellFormed,1);
  assert.match(renderQuality(result),/ledger-int8-bf16\.json/);
  for(const change of [{promptSha256:sha('wrong')},{qualityCase:'table'},{linkFormat:'bf16'},
    {coverage:[]},{coverage:[{blocks:[...routed,4]}]},{prefillFormat:'bf16'},{draftPolicy:'cost'},{text:'wrong'},{outputTokens:3},{quality:null},{transfer:{transferredBytes:42}}])
    assert.throws(()=>validateAnswer({...rows[0],...change},order[0],plan));
  assert.throws(()=>qualitySummary(plan,rows.slice(1)),/Incomplete/);
});
test('suite drives the expected local controls in order and releases only its completed session',async t=>{
  const root=await mkdtemp(join(tmpdir(),'moenet-quality-'));
  t.after(()=>rm(root,{recursive:true,force:true,maxRetries:5,retryDelay:100}));
  const w={id:'0123456789abcdef',status:'ready',allowInference:true,cacheOnly:true,resident:true,tail:true,
    link:{class:'internet'},linkFormats:['float32','int8','bf16'],requests:0};
  const ids=[];
  const request=async msg=>{
    if(msg.command==='list')return {qualitySuite:1,workers:[w]};
    assert.equal(msg.id,w.id);
    if(msg.command==='release'){w.status='offline';return;}
    ids.push([msg.qualityCase,msg.wanFormat]);
    assert.equal(msg.pipeline,12);
    assert.equal(msg.policy,'fixed-4');
    assert.equal(msg.returnMode,'head');
    assert.ok(!msg.reference&&!msg.prompt&&!msg.layerCounts);
    const row=sample(msg.qualityCase,msg.wanFormat);
    await writeFile(msg.out,JSON.stringify(row),{flag:'wx'});
    w.status='resident';w.requests++;w.last='Report written to '+msg.out;
  };
  const opts={request,worker:w.id,pause:async()=>{},log:()=>{}};
  const dir=join(root,'out');
  await runQuality(dir,plan,opts);
  assert.equal(w.status,'offline');
  assert.deepEqual(ids,qualityOrder(plan.cases,plan.formats).map(x=>[x.id,x.format]));
  assert.equal((await scoreDirectory(dir)).byFormat[3].passed,2);
  w.session={tokens:4096,returnMode:'head'};w.status='resident';
  await assert.rejects(runQuality(join(root,'other'),plan,opts),/ready worker/);
  await runQuality(join(root,'reuse'),plan,{...opts,reuse:true,keep:true});
  assert.equal(w.status,'resident');
  await assert.rejects(runQuality(join(root,'old'),plan,{...opts,request:async()=>({workers:[w]})}),/Upgrade/);
});
