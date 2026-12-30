// Compare warm fixed-4 requests. Text, token, logit and placement differences
// are separate observations. A different GPU backend can change greedy output.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {open,readFile} from 'node:fs/promises';
import {join} from 'node:path';
import {pathToFileURL} from 'node:url';
import {parseArgs} from 'node:util';
import {stageFixture,validatePrefixes} from '../native-long.mjs';
import {scoreHandover} from '../gpu-quality.mjs';
import {gpuLayout,gpuModel} from '../../runtime/wan/gpu-model.mjs';

const model=gpuModel('mxfp4');
const sha=value=>createHash('sha256').update(value).digest('hex');
const digest=value=>sha(JSON.stringify(value));
const validToken=t=>Number.isSafeInteger(t)&&t>=0&&t<262144;
const isSha=h=>typeof h==='string'&&/^[0-9a-f]{64}$/.test(h);

// Read just the vocabulary, never model tensors. This pinned Nano sidecar
// stores GPT-2 byte pieces in token order. IDs 0..999 are control tokens.
// Verify the exact metadata (including token types) before using any offsets.
export async function loadVocabulary(file) {
  const header=Buffer.alloc(19177303);
  const handle=await open(file);
  try {
    assert.equal((await handle.stat()).size,model.head.bytes,'unexpected Nano MTP file size');
    for(let start=0;start<header.length;) {
      const {bytesRead}=await handle.read(header,start,header.length-start,start);
      assert.ok(bytesRead,'short Nano vocabulary header');
      start+=bytesRead;
    }
  } finally {await handle.close();}
  assert.equal(sha(header),'d8d97c3f7ff41cdbeaebeef7e7fb27aa01b1a728a62eca551e5eed57efaf013b',
    'unexpected Nano MTP vocabulary');
  const bytes=new Map();
  for(let i=0,alias=256;i<256;i++) {
    const literal=i>=33&&i<=126||i>=161&&i<=172||i>=174;
    bytes.set(String.fromCodePoint(literal?i:alias++),i);
  }
  const offsets=new Uint32Array(262144);
  let p=header.indexOf('tokenizer.ggml.tokens')+'tokenizer.ggml.tokens'.length+16;
  for(let i=0;i<offsets.length;i++) {
    offsets[i]=p+8;
    p+=8+Number(header.readBigUInt64LE(p));
  }
  return tokens=>{
    const result=[];
    for(const id of tokens) {
      assert.ok(validToken(id)&&id>=1000,'unexpected control or invalid output token');
      const start=offsets[id],length=header.readUInt32LE(start-8);
      for(const ch of header.toString('utf8',start,start+length)) {
        assert.ok(bytes.has(ch),'unknown byte in Nano vocabulary');
        result.push(bytes.get(ch));
      }
    }
    return Buffer.from(result).toString('utf8');
  };
}

function verifySteps(row) {
  const histogram=[0,0,0,0,0];
  let emitted=1,drafted=0,accepted=0,trimmed=0,corrections=0,firstRejected=0;
  for(const s of row.steps) {
    const {proposals,gaps}=s;
    const limit=Math.min(4,4095-emitted);
    assert.equal(s.position,16383+emitted,'draft position after rollback');
    assert.ok(Array.isArray(proposals)&&proposals.every(validToken)&&proposals.length<=limit);
    // A fixed draft can end early at Nano EOS. This trial reached the cap,
    // so EOS proposals must be rejected by the target.
    assert.ok(proposals.length===limit||proposals.at(-1)===2,'unexpected fixed-4 depth');
    assert.ok(!proposals.slice(0,-1).includes(2),'continued after draft EOS');
    assert.ok(Array.isArray(gaps)&&gaps.length===proposals.length&&
      gaps.every(g=>Number.isSafeInteger(g)&&g>=0&&g<=100000),'invalid confidence evidence');
    assert.ok(Number.isSafeInteger(s.accepted)&&s.accepted>=0&&s.accepted<=proposals.length);
    assert.equal(s.committed,s.accepted+1,'missing target correction or bonus');
    assert.deepEqual(proposals.slice(0,s.accepted),row.tokens.slice(emitted,emitted+s.accepted),'accepted draft');
    if(s.accepted<proposals.length) {
      assert.notEqual(proposals[s.accepted],row.tokens[emitted+s.accepted],'rejected draft escaped');
      corrections++;
      if(!s.accepted) firstRejected++;
    }
    emitted+=s.committed;
    assert.equal(s.trimmed,emitted<4096?proposals.length-s.accepted:0,'rollback length');
    histogram[proposals.length]++;
    drafted+=proposals.length;
    accepted+=s.accepted;
    trimmed+=s.trimmed;
  }
  assert.equal(emitted,4096);
  assert.equal(row.decodeSweeps,row.steps.length);
  assert.deepEqual(row.draftHistogram,histogram);
  for(const [key,value] of Object.entries({drafted,accepted,trimmed,decodeTokens:4095}))
    assert.equal(row.rates[key],value,'inconsistent rate field '+key);
  return {drafted,accepted,trimmed,corrections,firstRejected,acceptance:accepted/drafted,
    committedPerSweep:4095/row.steps.length};
}

function placement(row) {
  const counts=row.coverage.map(g=>g.blocks.length);
  assert.equal(counts.length,3);
  assert.deepEqual(row.placement.layerCounts,counts,'reported placement differs from actual layers');
  const groups=gpuLayout(2,'mxfp4',counts);
  assert.deepEqual(row.workers.map(w=>w.backend),['cuda','hip','hip']);
  for(const [i,w] of row.workers.entries()) {
    const g=row.coverage[i];
    assert.equal(w.index,i);
    assert.equal(w.site,i?'linux':'windows');
    assert.equal(w.path,'matrix');
    assert.equal(w.experts,'int8');
    assert.ok(isSha(w.sha256.worker)&&isSha(w.sha256.library));
    for(const key of ['device','site','index']) assert.equal(g[key],w[key],'worker '+key);
    assert.deepEqual(g.blocks,groups[i].blocks,'routed blocks');
    assert.deepEqual(g.segments,groups[i].segments,'expert shards');
    assert.equal(g.calls,1024+row.steps.length);
  }
  assert.notEqual(row.workers[1].device,row.workers[2].device,'expected two distinct remote cards');
  return counts.join('/');
}

export function validateTrial(row,fixture,base,decode) {
  for(const [key,value] of Object.entries({
    kind:'moenet-strict-gpu-v2',strictGpu:true,promptTokens:16384,generatedTokens:4096,outputTokens:4096,
    workload:'extended-handover',stop:'cap',pipeline:12,prefillRows:16,draftPolicy:'fixed-4',maxDraft:4,
    draftMode:'fixed',rollbackWindow:7,returnMode:'head',warmup:true,warmupPrefix:16384,transfer:null,
    context:fixture.context,modelSha256:model.sha256,headSha256:model.head.sha256
  })) assert.equal(row[key],value,key);
  assert.equal(row.promptSha256,sha(fixture.inputs.check));
  assert.equal(row.residency.enabled,true);
  assert.equal(row.residency.reused,true);
  assert.equal(row.timings.startupBatches,0);
  assert.equal(row.timings.warmupMs,0);
  assert.ok(Array.isArray(row.tokens)&&row.tokens.length===4096&&row.tokens.every(t=>validToken(t)&&t>=1000));
  assert.ok(Array.isArray(row.logitHashes)&&row.logitHashes.length===4096&&row.logitHashes.every(isSha));
  validatePrefixes(row,16384);
  assert.ok(typeof row.text==='string'&&row.text.trim(),'no generated text');
  const tokenSha256=digest(row.tokens),textSha256=sha(row.text);
  if(row.tokenHash!==undefined) assert.equal(row.tokenHash,tokenSha256,'token digest');
  if(decode) assert.equal(sha(decode(row.tokens)),textSha256,'decoded text and output tokens disagree');
  const split=placement(row);
  if(base) assert.deepEqual(row.workers,base.workers,'different workers or binary versions');
  const drafts=verifySteps(row);
  if(row.coordinator?.draftKernels==='native-q8') {
    const committed=row.tokens.length-1-row.steps.at(-1).committed;
    assert.equal(row.cudaDraftStats?.outputRows,drafts.drafted,'native draft output rows');
    assert.equal(row.cudaDraftStats?.inputRows,row.promptTokens+committed+drafts.drafted,'native draft input rows');
  }
  const {nativeMs,firstTokenMs}=row.timings,decodeMs=nativeMs-firstTokenMs;
  assert.ok(Number.isFinite(nativeMs)&&Number.isFinite(firstTokenMs)&&firstTokenMs>0&&decodeMs>0);
  assert.ok(Math.abs(row.rates.decodeMs-decodeMs)<.01);
  const q=scoreHandover(fixture,row);
  const {instructionCompliance:instructions,contradictions,repetition,promptCopy}=q.gates.checks;
  const firstDifference=base?row.tokens.findIndex((id,i)=>id!==base.tokens[i]):-1;
  const firstPrompt=base?row.prefixes.find((p,i)=>p[1]!==base.prefixes[i][1]):null;
  return {coordinator:row.coordinator??{backend:'vulkan'},cudaDraftStats:row.cudaDraftStats,
    split,placementPolicy:row.placement.policy,decodeMs,firstTokenMs,rounds:row.steps.length,drafts,
    decodeTokensPerSecond:4095000/decodeMs,prefillTokensPerSecond:16384000/firstTokenMs,
    coverage:q.coverage.fullyCorrect,expected:q.coverage.expected,recovery:q.recovery.exact,failed:q.gates.failed,
    readbacks:instructions.readbacks,instructions,unexpected:q.coverage.unexpected,
    correctFields:Object.fromEntries(Object.entries(q.fields).map(([k,v])=>[k,v.correct])),
    conflicts:[...contradictions.fieldConflicts,...contradictions.readbackConflicts],
    promptCopy:!promptCopy.passed,repeated16Fraction:repetition.repeated16Fraction,
    longestRepeatedSpanTokens:repetition.longestRepeatedSpanTokens,
    textSha256,tokenSha256,logitHashesSha256:digest(row.logitHashes),textVerified:Boolean(decode),
    firstOutputTokenDifference:firstDifference<0?null:firstDifference+1,
    matchingOutputPrefix:firstDifference<0?row.tokens.length:firstDifference,
    firstPromptChoiceDifference:firstPrompt?.[0]??null,
    promptChoicesMatching:base?row.prefixes.filter((p,j)=>base.prefixes[j][1]===p[1]).length:256};
}

export function summarize(rows,fixture,base,decode) {
  assert.ok(rows.length>=2,'use at least two warm requests');
  assert.equal(new Set(rows.map(r=>digest([r.residency.decoderPid,r.residency.request,r.timings]))).size,
    rows.length,'duplicate run report');
  const runs=rows.map(row=>validateTrial(row,fixture,base,decode));
  const same=k=>runs.every(r=>JSON.stringify(r[k])===JSON.stringify(runs[0][k]));
  assert.ok(same('coordinator'),'do not pool different coordinator settings');
  const bySplit={};
  for(const [split,batch] of Map.groupBy(runs,r=>r.split)) {
    const sum=k=>batch.reduce((s,v)=>s+v[k],0);
    bySplit[split]={requests:batch.length,prefillTokensPerSecond:16384000*batch.length/sum('firstTokenMs'),
      decodeTokensPerSecond:4095000*batch.length/sum('decodeMs')};
  }
  const pooled=same('split')?bySplit[runs[0].split]:null;
  return {prefillTokensPerSecond:pooled?.prefillTokensPerSecond??null,
    decodeTokensPerSecond:pooled?.decodeTokensPerSecond??null,bySplit,
    repeatText:same('textSha256'),repeatTokens:same('tokenSha256'),repeatHashes:same('logitHashesSha256'),runs};
}

// The controls themselves can fail an instruction. Report absolute status
// alongside changes in the individual checks so a second failure cannot hide
// behind an already-failing aggregate gate.
export function qualityChanges(control,run) {
  const min=f=>Math.min(...control.runs.map(f));
  const reasons=[];
  if(!run.recovery) reasons.push('recovery words');
  if(run.coverage<min(c=>c.coverage)) reasons.push('fact-complete dispatches');
  if(run.conflicts.length) reasons.push('contradictions');
  if(run.promptCopy) reasons.push('prompt copying');
  if(run.unexpected.length) reasons.push('unknown dispatch');
  if(!run.instructions.ordered) reasons.push('dispatch order');
  for(const name of ['labeled','readbacks','paragraphs','inWordRange']) {
    const value=run.instructions[name],checked=run.instructions.checked;
    if(!checked||value<min(c=>c.instructions[name])||
       value/checked<min(c=>c.instructions[name]/Math.max(1,c.instructions.checked))) reasons.push(name);
  }
  if(run.instructions.unsupportedNoAction.some(id=>!control.runs.every(c=>c.instructions.unsupportedNoAction.includes(id))))
    reasons.push('new unsupported no-action claim');
  for(const name of run.failed)
    if(!control.runs.every(c=>c.failed.includes(name))) reasons.push(name);
  return reasons;
}

export function compare(control,candidate) {
  for(const run of control.runs) assert.equal(run.coordinator.backend,'vulkan','expected Vulkan coordinator control');
  for(const run of candidate.runs) {
    assert.equal(run.coordinator.backend,'cuda','CUDA reports required');
    assert.equal(run.coordinator.draftKernels,'native-q8','native CUDA draft kernels required');
    assert.equal(run.coordinator.overlap,true,'overlapped prefill required');
  }
  const placementMatched=control.runs.concat(candidate.runs).every(r=>r.split===control.runs[0].split);
  const regressions=candidate.runs.map(r=>qualityChanges(control,r));
  const qualityRegressed=regressions.some(list=>list.length);
  return {control,candidate,placementMatched,
    decodeChangePct:placementMatched?100*(candidate.decodeTokensPerSecond/control.decodeTokensPerSecond-1):null,
    prefillChangePct:placementMatched?100*(candidate.prefillTokensPerSecond/control.prefillTokensPerSecond-1):null,
    controlsPassAllGates:control.runs.every(r=>!r.failed.length),
    candidatesPassAllGates:candidate.runs.every(r=>!r.failed.length),
    regressions,qualityRegressed};
}

async function main(args) {
  const {values,positionals:[dir,...files]}=parseArgs({args,allowPositionals:true,options:{head:{type:'string'}}});
  if(!dir||files.length===1) throw Error('Pass an alpha.12 fixed34-abba directory and optionally at least two CUDA reports');
  const head=values.head??(process.env.LOCALAPPDATA&&join(process.env.LOCALAPPDATA,'Moenet','models',model.head.file));
  if(!head&&files.length) throw Error('Pass --head FILE for Nano vocabulary verification');
  const decode=head?await loadVocabulary(head).catch(error=>{
    if(error.code==='ENOENT'&&!files.length&&!values.head) return undefined;
    throw error;
  }):undefined;
  const read=async file=>JSON.parse(await readFile(file,'utf8'));
  const fixture=await stageFixture(16384,4096,true);
  const baseline=await Promise.all(['four-a','four-b'].map(n=>read(join(dir,n+'.json'))));
  const control=summarize(baseline,fixture,baseline[0],decode);
  let result={control};
  if(files.length) {
    const rows=await Promise.all(files.map(read));
    result=compare(control,summarize(rows,fixture,baseline[0],decode));
    if(result.qualityRegressed) process.exitCode=2;
  }
  console.log(JSON.stringify(result,null,2));
}

if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href) await main(process.argv.slice(2));
