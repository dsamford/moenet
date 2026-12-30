// Opt-in diagnostic only. All requests use the automatic planner. If its cut
// changes, checkReplay rejects the tape rather than pinning a stale placement.
import assert from 'node:assert/strict';
import {mkdtemp,readFile,writeFile} from 'node:fs/promises';
import {dirname,join,resolve} from 'node:path';
import {control,defaultState} from '../gpu-registration.mjs';
import {makeReplay,experiment} from '../../runtime/wan/gpu-experiment.mjs';
import {compareReplays} from './replay-compare.mjs';
import {checkSession,waitForReport} from './trial.mjs';

const [sourcePath,id]=process.argv.slice(2);
if(!sourcePath||!/^[0-9a-f]{16}$/.test(id)) throw Error('Expected SOURCE_FREE_JSON WORKER_ID');
const read=async path=>JSON.parse(await readFile(path,'utf8'));
const admin=msg=>control(defaultState,msg);
const status=()=>admin({command:'list'});
const save=(path,data)=>writeFile(path,JSON.stringify(data,null,2)+'\n',{flag:'wx',mode:0o600});
const source=await read(sourcePath);
assert.equal(source.coordinator?.draftKernels,'native-q8');
assert.equal(source.workload,'extended-handover');
assert.equal(source.draftPolicy,'fixed-4');
assert.equal(source.promptTokens,16384);
assert.equal(source.tokens.length,4096);
assert.equal(source.returnMode,'head');
assert.equal(source.pipeline,12);
assert.equal(source.prefillRows,16);
const tape=makeReplay(source,source,4095);
const initial=await status();
checkSession(initial,id,source,0);
const dir=await mkdtemp(join(dirname(resolve(sourcePath)),'replay-'));
const log=(event,data)=>console.log(JSON.stringify({at:new Date().toISOString(),event,...data}));
log('start',{dir,batches:tape.batches.length});
let first;
for(const [i,labBackend] of ['native-q8','ggml','vulkan'].entries()) {
  const file=join(dir,labBackend+'-tape.json'),out=join(dir,labBackend+'.json');
  await save(file,{...tape,labBackend,shadowDraft:true});
  const server=await status();
  const worker=server.workers.find(w=>w.id===id);
  assert.equal(server.pin,initial.pin);
  assert.equal(worker.requests,i);
  assert.equal(worker.status,i?'resident':'ready');
  if(i) assert.equal(worker.session?.draftPolicy,'prefix-replay');
  log('submitted',{labBackend,result:await admin({command:'run',id,out,tokens:16384,outputTokens:4096,
    extendedHandover:true,pipeline:12,rows:16,returnMode:'head',warmup:true,...experiment(undefined,file)})});
  await waitForReport(id,i+1,out);
  const result=await read(out);
  assert.equal(result.coordinator.backend,labBackend==='vulkan'?'vulkan':'cuda');
  if(labBackend!=='vulkan') assert.equal(result.coordinator.draftKernels,labBackend);
  assert.equal(result.diagnostic.shadowProposals.length,tape.batches.length);
  assert.ok(result.diagnostic.shadowProposals.flat().length);
  assert.ok(result.replayDecoderSha256);
  assert.equal(result.residency.decoderReused,false);
  assert.equal(result.rates,null);
  const report=first?compareReplays(source,first,result):compareReplays(source,result);
  await save(join(dir,labBackend+'-comparison.json'),report);
  log('checked',{labBackend,layerCounts:report.layerCounts,comparison:report.comparisons[first?'A:B':'source:A']});
  first??=result;
}
