// Offline qualification of a single CUDA Nano target. One REQUEST RESULT LOG
// triple per audited generate run. Include target, DFlash2 and MTP at 16,
// 256, 512 and automatic 512. Supply extra 64/128 runs or repeats as needed.
// Use MOENET_PREFIX_CHECK=<exact prompt tokens> and return_completion:true.
// The caller records the worker build and hardware load separately. These
// audited runs include expensive readbacks and cannot qualify throughput.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {isDeepStrictEqual} from 'node:util';
import {audit} from './round-audit.mjs';

const widths = [16,64,128,256,512];
const modes = ['target','dflash2','mtp'];
const positive = n => Number.isSafeInteger(n) && n > 0;

function checkRun({request,result,log}) {
  const {draft,plan,...options} = request;
  const {tile,...target} = plan;
  const auto = tile === undefined || tile === 0;
  const width = result.batchRows;
  assert.equal(target.family,'nano');
  assert(target.logits === true && target.tokens.length === 0 && request.return_completion === true);
  assert(request.pipeline === undefined && !request.remote?.length && !target.input,'local generate required');
  assert(target.shards.length === 1 && /^[0-9a-f]{64}$/i.test(target.shards[0].sha256),'target pin required');
  const [stage] = target.stages;
  assert(target.stages.length === 1 && stage.first === 0 && stage.end === 40 && !stage.helpers?.length,
    'expected one complete Nano stage');
  const card = stage.device;
  assert(card.backend === 'cuda' && Number.isSafeInteger(card.index) && card.index >= 0 && card.product);
  assert(widths.includes(width) && width === (auto ? 512 : tile),'unexpected target width');
  assert(result.prompt_tokens >= width,'prompt shorter than selected tile');
  assert.equal(result.coordinatorRows,width,'coordinator-only widening');
  assert.equal(result.pipeline,1);
  // Older explicit controls predate the optional per-tile timer.
  if (result.prefill_tiles_ns !== undefined) {
    const tiles = result.prefill_tiles_ns;
    assert(Array.isArray(tiles) && tiles.length === Math.ceil(result.prompt_tokens/width),
      'missing prefill tiles');
    let end = result.setup_ms*1e6;
    for (const [i,entry] of tiles.entries()) {
      const [position,rows,start,ns] = entry;
      assert(entry.length===4 && position===i*width &&
        rows===Math.min(width,result.prompt_tokens-position),'wrong prefill tile');
      assert(positive(start) && positive(ns) && start>=end && start+ns<=result.ttft_ns,
        'invalid prefill timing');
      end = start+ns;
    }
  }
  // Explicit controls from before automatic selection have no mode field.
  assert(result.batchRowsAutomatic === auto || (!auto && result.batchRowsAutomatic === undefined),
    'wrong automatic mode');
  const lines = log.trim().split(/\r?\n/);
  const entries = name => lines.filter(s => s.startsWith(name+','));
  assert.deepEqual(entries('prompt_rows'),auto ? ['prompt_rows,512,automatic'] : []);
  assert.equal(entries('prompt_rows_refused').length,0,'unexpected width refusal');
  const segments = entries('native_rust_segment');
  assert.equal(segments.length,1);
  assert.match(segments[0],/^native_rust_segment,0,39,dispatches,[1-9]\d*,device_bytes,[1-9]\d*$/);
  assert.deepEqual(entries('rust_gpu'),Array(draft ? 2 : 1).fill(`rust_gpu,cuda,${card.index},${card.product}`));
  const [bytes] = result.device_bytes;
  assert(result.device_bytes.length === 1 && positive(bytes) && bytes <= card.budget_mib * 2**20);
  assert.deepEqual(entries('generation_allocations'),[`generation_allocations,[${bytes}]`]);
  // Normalize the resolved auto width for the common audit only after
  // checking the request, report and worker diagnostics independently.
  const evidence = audit({...request,plan:{...target,tile:width}},result,log);
  assert.equal(evidence.prefixes.at(-1)[1],result.completion.ids[0],'prompt and first pick differ');
  const s = result.speculation;
  const mode = s?.drafter ?? 'target';
  assert(modes.includes(mode));
  assert.deepEqual(entries('draft_prefill'),mode === 'mtp' && width > 16
    ? [`draft_prefill,rows,${width},frame,16`] : []);
  if (s) {
    const d = draft.device;
    assert(d.backend === card.backend && d.index === card.index && d.product === card.product &&
      (!d.pci || !card.pci || d.pci === card.pci),'draft must use the target card');
    assert(mode === 'dflash2' ? draft.dflash2 : draft.checkpoint,'draft checkpoint missing');
    assert(positive(s.rounds) && positive(s.guesses) && positive(s.depth) && s.depth <= 7,'draft not exercised');
    assert(positive(s.draft_device_bytes_upper_bound) && s.draft_device_bytes_upper_bound <= d.budget_mib * 2**20);
    const tag = mode === 'dflash2'
      ? `native_draft,dflash2,device_bytes_upper_bound,${s.draft_device_bytes_upper_bound},confirmed_window,2048`
      : `native_draft,block,40,device_bytes,${s.draft_device_bytes_upper_bound}`;
    assert.deepEqual(entries('native_draft'),[tag]);
  } else {
    assert.equal(entries('native_draft').length,0);
  }
  const counters = s && {rounds:s.rounds,guesses:s.guesses,accepted:s.accepted,rewound:s.rewound};
  const profile = ['cuda_image','native_policy','matrix_path','kernel_fusion'].map(k=>entries(k)[0]);
  assert(profile[0] && profile[1] && profile[3],'missing CUDA profile');
  return {target,options,profile,draft,evidence,mode,width,auto,bytes,counters};
}

export function qualify(runs) {
  const rows = runs.map(checkRun);
  const base = rows.find(r=>r.mode === 'target' && r.width === 16);
  assert(base,'missing target 16 control');
  const drafters = new Map();
  const seen = new Set();
  const cases = rows.map((r,i)=>{
    const {mode,width,auto,bytes,counters} = r;
    const label = mode + '/' + (auto ? 'auto' : width);
    assert(isDeepStrictEqual(base.options,r.options) && isDeepStrictEqual(base.target,r.target),
      'unmatched target, prompt or workload at run '+i);
    assert(isDeepStrictEqual(base.profile,r.profile),'different CUDA path at run '+i);
    assert(isDeepStrictEqual(base.evidence,r.evidence),'target token or logit mismatch at '+label);
    if (!drafters.has(mode)) drafters.set(mode,r.draft);
    assert(isDeepStrictEqual(drafters.get(mode),r.draft),'unmatched draft at run '+i);
    seen.add(label);
    return {mode,width,auto,bytes,counters};
  });
  for (const mode of modes) {
    for (const width of [16,256,512,'auto']) {
      assert(seen.has(mode+'/'+width),'missing '+mode+'/'+width);
    }
  }
  const {promptTokens,generated,tokenSha,logitSha,prefixes} = base.evidence;
  return {promptTokens,generated,tokenSha,logitSha,checkpoints:prefixes.length,cases};
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const args = process.argv.slice(2);
  assert(args.length && args.length % 3 === 0,'Give REQUEST RESULT LOG triples');
  const text = path => readFileSync(path,'utf8').replace(/^\uFEFF/,'');
  const runs = [];
  for (let i=0;i<args.length;i+=3) {
    runs.push({request:JSON.parse(text(args[i])),result:JSON.parse(text(args[i+1])),log:text(args[i+2])});
  }
  console.log(JSON.stringify(qualify(runs),null,2));
}
