// Node 22+, from the checkout root. Supply independently verified target files.
// node rust-port/tests/bench.mjs --rust .cache/run/release/moenet-reference.exe --oracle .cache/run/llama_oracle.exe --engine .cache/wan-engine --family nano --threads 8 --cache-mib 4096 --budget-mib 16384 --ids 1,21424 --rounds 2 --out results/local/paired-nano --compare .cache/run/release/examples/compare.exe -- D:/models/nano.gguf
// Optional --native uses native-worker arithmetic, --prefetch adds one read-ahead pair.
// --exact requires every bit of the oracle logits to match in every pass.
// --mapped requires the optional Windows mapping feature and immutable files.
// --page-mib N sets the Rust paging allowance per batch (default 0, requires --mapped if nonzero).
// --page-control compares with and without hints, rotating all arms every two rounds.
// --quiet-wait N waits for three <=35% CPU windows per run, up to N samples.
// Unless --allow-loaded is set, timeout stops before starting a busy run.
// --overlap schedules routed and shared branches concurrently in the Rust pool.
// --rust-first reverses the alternating schedule for a second input sequence.
// --passes N (default 2) repeats the trace in each process. "Cold" means a fresh
// process and empty expert cache. OS file cache is uncontrolled. Per-pass CPU busy
// includes the engine. External host load is measured separately before and after.
// Ratios are raw Rust / fork latency. Values below one favor Rust. Paired flags
// describe possible confounds, never filter rounds or adjust timings.
import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { once } from 'node:events';
import { closeSync, mkdirSync, openSync, readSync, realpathSync, statSync, statfsSync, writeFileSync } from 'node:fs';
import { cpus, freemem, totalmem } from 'node:os';
import { delimiter, dirname, join, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { setTimeout as sleep } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { quiet, quietStart, trialOrder } from './contention.mjs';

assert(Number(process.versions.node.split('.')[0]) >= 22, 'Requires Node 22+');
const MiB = 2 ** 20;
const strings = ['rust', 'oracle', 'engine', 'family', 'threads', 'cache-mib', 'budget-mib', 'ids', 'rounds', 'out'];
const { values: opt, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    ...Object.fromEntries([...strings, 'compare'].map(k => [k, { type: 'string' }])),
    native: { type: 'boolean', default: false }, prefetch: { type: 'boolean', default: false },
    exact: { type: 'boolean', default: false },
    mapped: { type: 'boolean', default: false },
    'page-mib': { type: 'string', default: '0' },
    'page-control': { type: 'boolean', default: false },
    'quiet-wait': { type: 'string' },
    'allow-loaded': { type: 'boolean', default: false },
    overlap: { type: 'boolean', default: false },
    'rust-first': { type: 'boolean', default: false },
    passes: { type: 'string', default: '2' }
  }
});
for (const name of strings) assert(opt[name], 'Missing --' + name);
function integer(text, min = 0, max = Number.MAX_SAFE_INTEGER) {
  assert(/^(0|[1-9]\d*)$/.test(text) && Number(text) >= min && Number(text) <= max, 'Invalid unsigned integer');
  return Number(text);
}
const { family, ids } = opt;
assert(family === 'nano' || family === 'flash', 'Specify nano or flash');
const files = positionals.map(path => realpathSync(path));
assert.equal(files.length, family === 'flash' ? 3 : 1, 'Use all target parts in order');
const rows = ids.split(',').map(t => integer(t, 0, 262143)).length;
assert(rows <= 4096, 'Context overflow');
const rounds = integer(opt.rounds, 1);
const repeats = integer(opt.passes, 1, 16);
const logicalCPUs = cpus().length;
const threads = integer(opt.threads, 1, logicalCPUs);
const cacheMiB = integer(opt['cache-mib']);
const budgetMiB = integer(opt['budget-mib'], 1);
const pageMiB = integer(opt['page-mib'], 0, Math.floor(Number.MAX_SAFE_INTEGER / MiB));
assert(pageMiB === 0 || opt.mapped, '--page-mib requires --mapped');
const control = opt['page-control'];
const quietWait = opt['quiet-wait'] === undefined ? 0 : integer(opt['quiet-wait'],3,3600);
assert(!control || (pageMiB && opt.exact && repeats >= 2), 'A paging control requires nonzero hints, exact mode and replay');
assert(!opt['allow-loaded'] || quietWait, 'Specify --quiet-wait for loaded fallback');
assert(cacheMiB < budgetMiB, 'Cache must fit inside total budget');
const rust = realpathSync(opt.rust);
const oracle = realpathSync(opt.oracle);
const engine = realpathSync(opt.engine);
const compare = opt.compare && realpathSync(opt.compare);
const cpu = join(engine, 'moenet-cpu.dll');
assert(statSync(cpu).isFile());
assert(statSync(join(engine, 'llama.dll')).isFile());
for (const file of [rust, oracle, ...files, ...(compare ? [compare] : [])]) assert(statSync(file).isFile());
const out = resolve(opt.out);
const root = fileURLToPath(new URL('../../results/local/', import.meta.url));
mkdirSync(root, {recursive:true});
assert.equal(realpathSync(dirname(out)), realpathSync(root), 'Use a new subdirectory directly under results/local');
const fs = statfsSync(root, { bigint: true });
assert(fs.bavail * fs.bsize >= ((control ? 3n : 2n) * BigInt(repeats) * BigInt(rounds) * BigInt(rows) + 64n) * BigInt(MiB),
       'Insufficient disk space for raw traces');
// Windows folds environment names case-insensitively. Remove conflicting
// variants before adding our own, including capture, thread and loader flags.
const inherited = Object.fromEntries(Object.entries(process.env).filter(([name]) =>
  !/^(PATH$|MOENET_|RAYON_NUM_THREADS$|OMP_NUM_THREADS$|OMP_THREAD_LIMIT$|OMP_DYNAMIC$)/i.test(name)));
const env = {
  ...inherited, PATH: engine + delimiter + process.env.PATH,
  MOENET_PROFILE_TRACE: '1', MOENET_TRACE_PASSES: opt.passes, MOENET_CPU_THREADS: opt.threads,
  MOENET_MAPPED: opt.mapped ? '1' : '0',
  MOENET_PAGE_MIB: opt['page-mib'],
  MOENET_CPU_OVERLAP: opt.overlap ? '1' : '0',
  OMP_NUM_THREADS: opt.threads, OMP_DYNAMIC: 'FALSE',
  MOENET_EXPERT_CACHE_MIB: opt['cache-mib'], MOENET_PREFETCH_EXPERTS: opt.prefetch ? '1' : '0',
  MOENET_GGML: opt.native ? '0' : '1', MOENET_DEMAND_MMAP: '1'
};
const mode = opt.native ? 'trace' : 'trace-ggml';
const preflight = spawnSync(rust, ['stream-estimate', family, opt['budget-mib'], ...files],
                            { env, windowsHide: true, encoding: 'utf8' });
assert.equal(preflight.status, 0, 'Rust preflight failed. Check model order, build and budget');
const plannedMiB = Math.ceil(integer(preflight.stdout.trim(), 1) / MiB);
assert(plannedMiB <= budgetMiB, 'Over budget');
mkdirSync(out, { mode: 0o700 });

function sample() {
  let idle = 0, total = 0;
  const processors = cpus();
  for (const { times } of processors) {
    idle += times.idle;
    // On Windows the kernel time exposed as sys already includes interrupt
    // time. Including irq a second time biases busy percentage upward.
    total += times.user + times.nice + times.sys + times.idle;
    if (process.platform !== 'win32') total += times.irq;
  }
  return { idle, total, count:processors.length, freeMiB: Math.floor(freemem() / MiB), ms: performance.now() };
}
function windowStats(first, last) {
  const cpuMs = last.total - first.total;
  const idleMs = last.idle - first.idle;
  const windowMs = last.ms - first.ms;
  const coverage = cpuMs / (windowMs * logicalCPUs);
  const valid = last.count === logicalCPUs && first.count === logicalCPUs &&
    idleMs >= 0 && idleMs <= cpuMs && coverage >= 0.8 && coverage <= 1.2;
  return { busyPct: valid ? +(100 * (1 - idleMs / cpuMs)).toFixed(2) : null,
           windowMs, cpuMs, idleMs, startFreeMiB:first.freeMiB, endFreeMiB:last.freeMiB };
}
async function background() {
  const first = sample();
  await sleep(1000);
  const last = sample();
  return { ...windowStats(first,last), freeMiB:last.freeMiB };
}
async function beforeRun() {
  const samples = [];
  for (let attempt = 0; attempt < (quietWait || 3); ++attempt) {
    const measurement = await background();
    samples.push(measurement);
    const { busyPct } = measurement;
    if (quietWait ? quietStart(samples) : busyPct !== null && busyPct <= 85) break;
  }
  if (quietWait && !quietStart(samples) && !opt['allow-loaded']) {
    writeFileSync(join(out,'timeout.json'),JSON.stringify({samples}),{mode:0o600});
    throw Error('No quiet start window. No further process was launched.');
  }
  return samples;
}
function stats(ns) {
  const ms = ns.map(x => x / 1e6).sort((a,b) => a-b);
  const medianMs = (ms[Math.floor((ms.length - 1)/2)] + ms[Math.floor(ms.length/2)]) / 2;
  return { medianMs, meanMs: ms.reduce((a,b) => a+b, 0) / ms.length,
    p95Ms:ms[Math.ceil(ms.length*0.95)-1],maxMs:ms.at(-1) };
}

const base = (round, side) => join(out, round + '-' + side);
async function run(round, side) {
  const isRust = side !== 'oracle';
  const hints = side === 'rust' ? pageMiB : 0;
  const prefix = base(round,side);
  const args = isRust ? [mode, family, ids, opt['budget-mib'], ...files]
    : [family === 'flash' ? 'flash-logits' : 'logits', ...files, ids, prefix+'.f32', cpu, opt.threads];
  const before = await beforeRun();
  const first = sample();
  // Encoded bytes plus 2 GiB scratch/OS headroom. Mapped oracle uses OS paging.
  const required = plannedMiB - (isRust ? 0 : cacheMiB) + 2048;
  assert(first.freeMiB >= required, 'Insufficient free RAM before ' + side + ', require ' + required + ' MiB');
  const log = openSync(prefix+'.stderr.log', 'wx', 0o600);
  const passes = [];
  let current, output;
  try {
    output = isRust ? openSync(prefix+'.f32', 'wx', 0o600) : 'ignore';
    const child = spawn(isRust ? rust : oracle, args, { env:{...env,MOENET_PAGE_MIB:String(hints)}, cwd:out, windowsHide:true, stdio:['ignore',output,'pipe'] });
    const exit = once(child, 'close');
    const lines = createInterface({ input: child.stderr, crlfDelay: Infinity });
    const collect = async () => {
      for await (const line of lines) {
        writeFileSync(log, line+'\n');
        const [tag, ...fields] = line.split(',');
        if (!['pass','decode_ns','cache','components','mapped','paging'].includes(tag)) continue;
        const [pos,...v] = fields.map(x => integer(x));
        if (tag === 'pass') {
          assert(v.length === 0 && pos < repeats && (!current || current.end), 'Malformed pass boundary');
          assert.equal(pos, passes.length);
          const start = sample();
          current = { start, minFreeMiB:start.freeMiB, ns:[], cache:[], components:[], mapped:new Map(), paging:[] };
          passes.push(current);
        } else if (tag === 'decode_ns') {
          assert(current && pos < rows, 'Unexpected decode position');
          assert.equal(current.ns.length, pos);
          assert(v.length === 1 && v[0] > 0);
          current.ns.push(v[0]);
          if (current.ns.length === rows) current.end = sample();
          // Sample available host RAM at decode markers. File-backed pages
          // can be reclaimed. This is neither a process RSS nor a page-fault count.
          current.minFreeMiB = Math.min(current.minFreeMiB, current.end?.freeMiB ?? Math.floor(freemem()/MiB));
        } else if (tag === 'paging') {
          assert(isRust && opt.mapped && current && pos === current.ns.length-1, 'Unexpected paging counters');
          assert.equal(current.paging.length, pos);
          assert.equal(v.length,3);
          assert(hints > 0 || v.every(x => x === 0), 'Paging active without an allowance');
          current.paging.push(v);
        } else if (tag === 'mapped') {
          assert(isRust && opt.mapped && current && pos === current.ns.length-1);
          assert(v.length===2 && !current.mapped.has(pos));
          current.mapped.set(pos,v);
        } else {
          assert(isRust && current && pos === current.ns.length-1, 'Unexpected profile component');
          assert.equal(current[tag].length, pos);
          assert.equal(v.length,5);
          current[tag].push(v);
        }
      }
    };
    const parsing = collect();
    try {
      const [[code]] = await Promise.all([exit, parsing]);
      assert.equal(code,0,side+' failed. See private stderr log');
    } catch (e) {
      if (child.pid && child.exitCode === null) child.kill();
      await Promise.allSettled([exit,parsing]);
      throw e;
    }
  } finally {
    if (typeof output === 'number') closeSync(output);
    closeSync(log);
  }
  assert.equal(statSync(prefix+'.f32').size, repeats * rows * MiB, 'Unexpected trace size');
  assert.equal(passes.length,repeats);
  const after = await background();
  const summary = passes.map(({ start, end, minFreeMiB, ns, cache, components, mapped, paging }, i) => {
    assert.equal(ns.length, rows);
    const result = { index:i, pass:i ? 'warm' : 'cold', firstDecodeMs:ns[0]/1e6,
                     decodeMs:ns.reduce((s,v)=>s+v,0)/1e6, minFreeMiB, ...stats(ns), ...windowStats(start,end) };
    if (isRust) {
      assert.equal(cache.length,rows);
      assert.equal(components.length,rows);
      const sum = (array,k) => array.reduce((total,a) => total+a[k],0);
      result.cache = { hits:sum(cache,0), misses:sum(cache,1), evictions:sum(cache,2),
        retainedBytes:cache.at(-1)[3], savedBytes:sum(cache,4), readBytes:sum(components,1) };
      result.components = { matrices:sum(components,0), readMs:sum(components,2)/1e6,
        expertProductMs:sum(components,3)/1e6, headMs:sum(components,4)/1e6 };
      if (opt.mapped) {
        if (hints > 0 || paging.length) assert.equal(paging.length,rows,'Missing Rust paging counters');
        // Charges are cumulative hints over all batches, not physical disk reads.
        result.paging = { issuedRanges:sum(paging,0), chargedBytes:sum(paging,1), failedCalls:sum(paging,2) };
        const views = [...mapped.values()];
        result.components.mappedMatrices=sum(views,0);
        result.components.mappedBytes=sum(views,1);
        assert.equal(result.cache.readBytes,0,'Copying on the mapped path');
        assert.equal(result.components.matrices,0);
        if (cacheMiB > 0) assert.equal(result.components.mappedMatrices,2*result.cache.misses);
        if (i===0) assert(result.components.mappedBytes>0,'No mapped expert views');
      }
      assert(cache.every(a => a[3] <= cacheMiB * MiB), 'Cache exceeded requested capacity');
    }
    console.log(round,side,result.pass,'median ms',result.medianMs.toFixed(2),'busy %',result.busyPct);
    return result;
  });
  const load = windowStats(first,passes[0].start);
  const external = [before.at(-1).busyPct,after.busyPct];
  return { side, pageMiB:hints, before, after, externalBeforePct:external[0], externalAfterPct:external[1],
           startFreeMiB:first.freeMiB, minFreeMiB:Math.min(first.freeMiB,...summary.map(p=>p.minFreeMiB)),
           contended:external.some(value => value === null || value > 85),
           loadBusyPct:load.busyPct, loadMs:load.windowMs,
           firstTokenMs:load.windowMs+summary[0].firstDecodeMs,
           coldTraceMs:load.windowMs+summary[0].decodeMs,
           coldWallMs:passes[0].end.ms-first.ms, passes:summary };
}

// Heuristics for reading paired trials. Background windows bracket the whole
// process, so check both cross-engine differences and within-run drift.
function paired(runs) {
  const rust = runs.find(r=>r.side==='rust');
  const fork = runs.find(r=>r.side==='oracle');
  const flags = new Set();
  function gap(a,b) {
    if (a === null || b === null) {
      flags.add('missing-cpu-sample');
      return null;
    }
    return +Math.abs(a-b).toFixed(2);
  }
  const beforeGapPp = gap(rust.externalBeforePct,fork.externalBeforePct);
  const afterGapPp = gap(rust.externalAfterPct,fork.externalAfterPct);
  if (beforeGapPp > 15 || afterGapPp > 15) flags.add('background-skew');
  for (const r of runs) {
    if (r.externalBeforePct > 85 || r.externalAfterPct > 85) flags.add('busy-background');
    if (gap(r.externalBeforePct,r.externalAfterPct) > 15) flags.add('background-drift');
    if (r.minFreeMiB < 2048) flags.add('low-free-memory');
  }
  const passes = rust.passes.map((r,i)=>{
    const f = fork.passes[i];
    const busyGapPp = gap(r.busyPct,f.busyPct);
    if (busyGapPp > 15) flags.add(r.pass+'-load-skew');
    if (r.busyPct >= 95 || f.busyPct >= 95) flags.add(r.pass+'-saturated');
    return { index:i, pass:r.pass, busyGapPp, medianRatio:r.medianMs/f.medianMs, decodeRatio:r.decodeMs/f.decodeMs };
  });
  return { beforeGapPp, afterGapPp, flags:[...flags], startFreeGapMiB:Math.abs(rust.startFreeMiB-fork.startFreeMiB),
           coldTraceRatio:rust.coldTraceMs/fork.coldTraceMs, firstTokenRatio:rust.firstTokenMs/fork.firstTokenMs,
           warmMedianRatio:passes[1]?.medianRatio ?? null, passes };
}

// Read one vocabulary row per side. Keep scores, IDs and private paths out of summary.json.
function match(a,b,aPass,bPass) {
  const left = openSync(a,'r'), right = openSync(b,'r');
  const x = Buffer.alloc(MiB), y = Buffer.alloc(MiB);
  let equalRows = 0, equalValues = 0;
  try {
    for (let i=0;i<rows;i++) {
      assert.equal(readSync(left,x,0,MiB,(aPass*rows+i)*MiB),MiB);
      assert.equal(readSync(right,y,0,MiB,(bPass*rows+i)*MiB),MiB);
      if (x.equals(y)) { equalRows++; equalValues += MiB/4; }
      else for (let j=0;j<MiB;j+=4) equalValues += Number(x.readUInt32LE(j) === y.readUInt32LE(j));
    }
  } finally { closeSync(left); closeSync(right); }
  return { equalRows, equalValues, totalValues:rows*MiB/4 };
}
const results = { family, mode, threads, cacheMiB, budgetMiB, plannedMiB, pageMiB, rows, prefetch:opt.prefetch, mapped:opt.mapped,
                  requireExact:opt.exact, exactMatch:true, overlap:opt.overlap, rustFirst:opt['rust-first'],
                  logicalCPUs, totalMiB:Math.floor(totalmem()/MiB), passes:repeats, rounds:[],
                  control, quietWait, allowLoaded: opt['allow-loaded'],
                  requestedRounds:rounds, complete:false, replayMatched:true, crossRoundMatched:true };
function save() {
  writeFileSync(join(out,'summary.json'),JSON.stringify(results,null,2)+'\n',{mode:0o600});
}
save();
for (let round=1;round<=rounds;round++) {
  const runs = [];
  for (const side of trialOrder(round,control,opt['rust-first'])) runs.push(await run(round,side));
  const ref = base(round,'oracle')+'.f32', test = base(round,'rust')+'.f32';
  const byPass = Array.from({length:repeats},(_,i) => ({
    index:i, betweenEngines:match(ref,test,i,i),
    oracleReplay:i ? match(ref,ref,0,i) : null, rustReplay:i ? match(test,test,0,i) : null
  }));
  if (byPass.slice(1).some(p => p.oracleReplay.equalRows !== rows || p.rustReplay.equalRows !== rows)) {
    results.replayMatched = false;
  }
  const bits = { cold:byPass[0].betweenEngines, warm:byPass[1]?.betweenEngines,
                 oracleReplay:byPass[1]?.oracleReplay, rustReplay:byPass[1]?.rustReplay, byPass };
  if (round > 1) {
    bits.oracleFirstRound = match(base(1,'oracle')+'.f32',ref,0,0);
    bits.rustFirstRound = match(base(1,'rust')+'.f32',test,0,0);
    if (bits.oracleFirstRound.equalRows !== rows || bits.rustFirstRound.equalRows !== rows) {
      results.crossRoundMatched = false;
    }
  }
  const record = { round, runs, bits, paired:paired(runs.filter(r=>r.side!=='demand')), quiet:quiet(runs) };
  if (control) {
    const demand = runs.find(r=>r.side==='demand');
    const on = runs.find(r=>r.side==='rust');
    const off = base(round,'demand')+'.f32';
    bits.demand = byPass.map(({index})=>match(ref,off,index,index));
    bits.demandReplay = byPass.map(({index})=>match(off,off,0,index));
    if (round > 1) {
      bits.demandFirstRound = match(base(1,'demand')+'.f32',off,0,0);
      if (bits.demandFirstRound.equalRows !== rows) results.crossRoundMatched=false;
    }
    if (bits.demand.some(p=>p.equalRows!==rows)) results.exactMatch=false;
    if (bits.demandReplay.some(p=>p.equalRows!==rows)) results.replayMatched=false;
    record.pagingRatio = {cold:on.coldTraceMs/demand.coldTraceMs,
      first:on.firstTokenMs/demand.firstTokenMs, warm:on.passes[1].medianMs/demand.passes[1].medianMs};
  }
  if (byPass.some(p=>p.betweenEngines.equalRows!==rows)) results.exactMatch=false;
  if (opt.exact && !results.exactMatch) process.exitCode=2;
  results.rounds.push(record);
  if (compare) {
    const report = spawnSync(compare,[ref,test],{env,windowsHide:true,maxBuffer:16*MiB});
    assert([0,2].includes(report.status),'Logit comparison failed');
    const csv = round === 1 ? 'compare.csv' : 'compare-'+round+'.csv';
    writeFileSync(join(out,csv),report.stdout,{mode:0o600});
    record.greedyMatched = report.status === 0;
    if (round === 1) results.greedyMatchFirstRound = record.greedyMatched;
    if (report.status === 2) process.exitCode = 2;
  }
  if (!results.replayMatched || !results.crossRoundMatched) process.exitCode = 2;
  results.complete = round === rounds;
  save();
  console.log('Round',round,'bit-identical rows by pass',byPass.map(p=>p.betweenEngines.equalRows),'of',rows);
}
