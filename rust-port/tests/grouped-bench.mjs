// Node 22+. Each round brackets three resident-call trials with its own
// quiet-host checks. --edges exercises partial and full groups for correctness
// only. GPU memory and activity are checked before every device process.
// node rust-port/tests/grouped-bench.mjs --rust EXE --oracle EXE --out results/local/NEW
//   [--device 0] [--dtype all|mxfp4|q8_0|f16] [--rounds 2] [--repeats 20]
//   [--wait 30] [--allow-loaded] [--edges] [--worker MOENET_GPU_EXE]
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import {
  closeSync, mkdirSync, openSync, readFileSync, readSync, realpathSync, statfsSync,
  statSync, unlinkSync, writeFileSync,
} from 'node:fs';
import { cpus, freemem } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { quietStart, quiet, trialOrder } from './contention.mjs';

const MiB = 1 << 20;
const formats = { mxfp4:17, q8_0:34, f16:64 };
const logicalCPUs = cpus().length;

function integer(text, low = 0, high = Number.MAX_SAFE_INTEGER) {
  const n = Number(text);
  assert(/^\d+$/.test(text) && Number.isSafeInteger(n) && n >= low && n <= high, 'Invalid integer');
  return n;
}

function digest(path) {
  const hash = createHash('sha256'), buffer = Buffer.allocUnsafe(MiB);
  const fd = openSync(path, 'r');
  try {
    let n;
    while ((n = readSync(fd, buffer))) hash.update(buffer.subarray(0,n));
    return hash.digest('hex');
  } finally { closeSync(fd); }
}

// The fork filters unsupported devices. Pin both binaries to one physical
// GPU and use ordinal 0 so the monitored card is also the one they open.
export function card(csv, device, mask) {
  const cards = csv.trim().split(/\r?\n/).map(line => line.split(',').map(t => t.trim()))
    .sort((a,b) => a[1].localeCompare(b[1]));
  let chosen = cards[device];
  if (mask !== undefined) {
    const visible = mask.split(',').map(id => {
      if (!id.trim().startsWith('GPU-')) return cards[integer(id.trim())];
      const matches = cards.filter(c => c[2].startsWith(id.trim()));
      assert.equal(matches.length, 1, 'Ambiguous GPU mask');
      return matches[0];
    });
    assert(visible.every(Boolean) && new Set(visible).size === visible.length, 'Invalid GPU mask');
    chosen = visible[device];
  }
  assert(chosen?.length === 7, 'GPU is missing or not visible');
  const [index,pci,uuid,name,driver,free,busy] = chosen;
  assert(uuid.startsWith('GPU-') && pci && name && driver, 'Unidentified GPU');
  return { identity:{index,pci,uuid,name,driver}, freeMiB:integer(free), busyPct:integer(busy,0,100) };
}

export function available(gpu, bytes) {
  return gpu.freeMiB >= 2048 + 512 + Math.ceil(bytes / MiB) && gpu.busyPct <= 20;
}

function sample() {
  let total = 0, idle = 0;
  const cores = cpus();
  for (const {times:t} of cores) {
    idle += t.idle;
    total += t.idle + t.user + t.sys + t.nice + (process.platform === 'win32' ? 0 : t.irq);
  }
  return {total,idle,count:cores.length,ms:performance.now()};
}

function interval(start) {
  const end = sample(), windowMs = end.ms-start.ms;
  const cpuMs = end.total-start.total, idleMs = end.idle-start.idle;
  const coverage = cpuMs / (logicalCPUs * windowMs);
  const valid = start.count === logicalCPUs && end.count === logicalCPUs &&
    idleMs >= 0 && idleMs <= cpuMs && coverage >= 0.8 && coverage <= 1.2;
  return {windowMs,cpuMs,idleMs,busyPct:valid ? 100*(1-idleMs/cpuMs) : null,
    freeMiB:Math.floor(freemem()/MiB)};
}

async function background() {
  const start = sample();
  await sleep(1000);
  return interval(start);
}

// Require a stable window including all three pre-trial samples.
function ready(samples) {
  const loads = samples.slice(-3).map(m => m.busyPct);
  return quietStart(samples) && Math.max(...loads)-Math.min(...loads) <= 10;
}

export function classify({before,runs,after,gpuAfter}, bytes) {
  const passes = runs.map(r => r.during);
  const boundary = [...before.slice(-3),after];
  const { reasons } = quiet([{
    before, externalBeforePct:before.at(-1).busyPct, externalAfterPct:after.busyPct, passes,
    minFreeMiB:Math.min(...boundary.concat(passes).map(m => m.freeMiB)),
  }]);
  const loads = boundary.map(m => m.busyPct);
  if (loads.every(Number.isFinite) && Math.max(...loads)-Math.min(...loads) > 10 &&
      !reasons.includes('background-spread')) reasons.push('background-spread');
  if (runs.some(r=>r.gpuWait?.length)) reasons.push('gpu-busy-before');
  if (!available(gpuAfter,bytes)) reasons.push('gpu-after');
  return { qualified:reasons.length === 0, reasons };
}

export function timings(stdout, repeats) {
  const lines = stdout.trim().split(/\r?\n/);
  assert.equal(lines.length, repeats+2, 'Incomplete trial');
  const read = (index, prefix) => {
    assert(lines[index].startsWith(prefix), 'Unexpected CUDA timing record');
    return integer(lines[index].slice(prefix.length),1);
  };
  const loadNs = read(0,'load_ns,'), firstNs = read(1,'first_ns,');
  const warm = Array.from({length:repeats}, (_,i) => read(i+2,'warm_ns,'+i+',')).sort((a,b)=>a-b);
  return { loadNs,firstNs,coldNs:loadNs+firstNs,
    medianNs:(warm[Math.floor((repeats-1)/2)] + warm[Math.floor(repeats/2)])/2,
    p95Ns:warm[Math.ceil(repeats*0.95)-1], minNs:warm[0], maxNs:warm.at(-1) };
}

export function stats(stderr, side, {dtype,rows,used,experts}, repeats) {
  const fields = /Stats \{([^}]+)\}/.exec(stderr);
  assert(fields, 'Missing Rust dispatch counters');
  const counters = Object.fromEntries([...fields[1].matchAll(/(\w+):\s*(\d+)/g)]
    .map(([,key,value]) => [key,integer(value)]));
  const batches = repeats+1, jobs = batches*rows*used;
  const mma = side === 'rust' && dtype !== 'f16';
  const half = side === 'rust' && dtype === 'f16' && rows*used > experts;
  assert.equal(counters.batches,batches);
  assert.equal(counters.jobs,jobs);
  assert.equal(counters.mma_jobs, mma ? jobs : 0, 'Unexpected integer tensor-core path');
  assert.equal(counters.grouped_f16_jobs, half ? jobs : 0, 'Unexpected FP16 path');
  assert.equal(counters.evictions,0,'Fixture must remain resident');
  assert.equal(counters.uploads,experts,'Fixture must be preloaded exactly once');
  // The fixture assigns expert (row + slot) % experts. Count each
  // 8-job group once per pair, including partially populated tails.
  const uses = Array(experts).fill(0);
  for (let row=0; row<rows; row++) for (let slot=0; slot<used; slot++) uses[(row+slot)%experts]++;
  const tiles = uses.reduce((n,count) => n + Math.ceil(count/8), 0);
  assert.equal(counters.groups, mma || half ? batches*tiles : 0, 'Incorrect expert group count');
  return counters;
}

export function compare(products, reference) {
  const crossRound = products.oracle.equals(reference);
  const rustExact = products.rust.equals(products.oracle), directExact = products.direct.equals(products.oracle);
  return {crossRound,rustExact,directExact,exact:crossRound && rustExact && directExact};
}

// Optional fresh-process loading control. The Rust fixture generator
// remains separate from the shipping worker. Match the resident bank
// shape, driver path and output against the same pinned fork products.
export function workerRecord(stderr,item,side,product,repeats){
  const records=stderr.split(/\r?\n/).filter(s=>s.startsWith('rust_operator,'));
  assert.equal(records.length,1);
  const r=JSON.parse(records[0].slice('rust_operator,'.length));
  const path=side==='rust'?'matrix':'direct';
  const kernel=item.dtype==='f16'?'float_project':path==='matrix'?'matrix_project':'quant_project';
  const expected={backend:'cuda',device:0,product,path,kernel,repeats,slots:10,exact:true,
    fixture:item.fixture,result:item.result,expected:item.result};
  for(const key of ['family','rows','used','experts','dtype'])expected[key]=item[key];
  for(const [k,v] of Object.entries(expected))assert.equal(r[k],v,'Unexpected '+k);
  assert.deepEqual(r.matrix,kernel==='matrix_project'?['cuda-imma-s8',64,128]:null);
  assert(Number.isSafeInteger(r.dispatches)&&r.dispatches>0);
  const image=stderr.match(/^cuda_image,(sm_\d+),(cubin|ptx)\r?$/gm);
  assert.equal(image?.length,1);
  return {kernel,dispatches:r.dispatches,image:image[0].trim()};
}

async function main() {
  assert(Number(process.versions.node.split('.')[0]) >= 22, 'Requires Node 22+');
  const strings = ['rust','oracle','out','device','dtype','rounds','repeats','wait','worker'];
  const { values:opt } = parseArgs({ options:{
    ...Object.fromEntries(strings.map(k => [k,{type:'string'}])),
    edges:{type:'boolean'}, 'allow-loaded':{type:'boolean'},
  }});
  const rust = realpathSync(opt.rust), oracle = realpathSync(opt.oracle);
  const worker=opt.worker===undefined?null:realpathSync(opt.worker);
  const pins=worker?JSON.parse(readFileSync(new URL('./native/vectors.json',import.meta.url),'utf8')):null;
  if(worker){
    assert(statSync(worker).isFile()&&worker!==rust&&worker!==oracle&&!opt.edges);
    assert.equal(digest(oracle),pins.producer.oracle,'Require the pinned fork expert control');
  }
  assert(rust !== oracle && statSync(rust).isFile() && statSync(oracle).isFile(), 'Supply separate binaries');
  const device = integer(opt.device ?? '0',0,65535);
  const edges = !!opt.edges, allowLoaded = !!opt['allow-loaded'];
  const types = (opt.dtype ?? 'all') === 'all' ? Object.keys(formats) : [opt.dtype];
  assert(types.every(t => Object.hasOwn(formats,t)), 'Unsupported expert format');
  const rounds = edges ? 1 : integer(opt.rounds ?? '2',1,100);
  const repeats = edges ? 1 : integer(opt.repeats ?? '20',1,100000);
  const wait = integer(opt.wait ?? '30',3,3600);
  const root = fileURLToPath(new URL('../../results/local/', import.meta.url)), out = resolve(opt.out);
  mkdirSync(root,{recursive:true});
  assert.equal(realpathSync(dirname(out)),realpathSync(root),'Use a new directory under results/local');
  const shapes = worker ? [[8,8,15]] : edges ? [[8,8,15],[16,10,10],[16,1,1]] : [[1,10,10],[8,10,12]];
  const disk = statfsSync(root);
  const maxFixture = Math.max(...shapes.map(s=>s[2]))*2*1536*7168/32*Math.max(...types.map(t=>formats[t]));
  assert(disk.bavail*disk.bsize > maxFixture + 64*MiB + types.length*rounds*(8*MiB+repeats*640),
    'Insufficient fixture space');
  mkdirSync(out,{mode:0o700});
  const summary = {
    startedUtc:new Date().toISOString(), platform:process.platform, arch:process.arch, node:process.version,
    binary:{rust:digest(rust),oracle:digest(oracle)}, logicalCPUs, device, types, rounds, repeats,
    edges, wait, allowLoaded, complete:false, comparedValues:0, qualifiedRounds:0, cases:[],
  };
  if(worker)summary.binary.worker=digest(worker);
  const save = () => writeFileSync(join(out,'summary.json'),JSON.stringify(summary,null,2)+'\n',{mode:0o600});
  const log = (name,data) => writeFileSync(join(out,name),data,{mode:0o600,flag:'wx'});
  const env = {...process.env, CUDA_DEVICE_ORDER:'PCI_BUS_ID'};
  function launch(tag,program,args,run) {
    const start = sample();
    const child = spawnSync(program,args,{cwd:out,env,windowsHide:true,maxBuffer:16*MiB});
    if (run) run.during = interval(start);
    log(tag+'.stdout.log',child.stdout ?? '');
    log(tag+'.stderr.log',child.stderr ?? '');
    assert(!child.error && child.status===0,tag+' failed. See private logs');
    return {stdout:child.stdout.toString(),stderr:child.stderr.toString()};
  }
  function gpu(tag) {
    const {stdout} = launch(tag,'nvidia-smi',[
      '--query-gpu=index,pci.bus_id,uuid,name,driver_version,memory.free,utilization.gpu',
      '--format=csv,noheader,nounits',
    ]);
    const {identity,...measurement} = card(stdout,device,process.env.CUDA_VISIBLE_DEVICES);
    summary.gpu ??= identity;
    assert.deepEqual(identity,summary.gpu,'GPU identity changed');
    env.CUDA_VISIBLE_DEVICES = identity.uuid;
    return measurement;
  }

  async function runCase(dtype,family,[rows,used,experts]) {
    const width = family==='nano' ? 768 : 1536;
    const bytes = 2*experts*width*(family==='nano'?4096:7168)/32*formats[dtype];
    const shape = [rows,used,experts].map(String);
    const name = [dtype,family,...shape].join('-'), fixture = join(out,name+'.bin');
    const record = {dtype,family,rows,used,experts,width,rounds:[]};
    const offset = summary.cases.length;
    summary.cases.push(record);
    launch(name+'-fixture',rust,['fixture',family,...shape,fixture,dtype]);
    assert.equal(statSync(fixture).size,bytes+4*rows*(used+width),'Unexpected fixture size');
    record.fixtureSha256 = digest(fixture);
    const item=pins?.vectors.find(v=>v.dtype===dtype&&v.family===family&&v.rows===rows&&
      v.used===used&&v.experts===experts);
    if(worker)assert.equal(record.fixtureSha256,item?.fixture,'Input differs from pinned fixture');
    let reference;
    for (let round=1; round<=rounds; round++) {
      const order = trialOrder(round+2*offset,true,true).map(s => s==='demand'?'direct':s);
      const trial = {round,order,before:[],runs:[]};
      record.rounds.push(trial);
      if (!edges) {
        for (let i=0; i<wait && !ready(trial.before); i++) trial.before.push(await background());
        if (!ready(trial.before) && !allowLoaded) throw Error('CPU quiet window timed out before '+name);
      }
      const id = name+'-'+round;
      for (const side of order) {
        const tag = id+'-'+side, path = side==='direct'?'direct':'matrix';
        const run = {side,path,gpuBefore:gpu(tag+'-gpu')};
        trial.runs.push(run);
        // WDDM can still report utilization from the preceding process.
        // Retain each failed sample and disqualify any affected timing.
        for (let retry=0; retry<5 && !available(run.gpuBefore,bytes); retry++) {
          (run.gpuWait ??= []).push(run.gpuBefore);
          await sleep(1000);
          run.gpuBefore=gpu(tag+'-retry-'+retry);
        }
        if (!available(run.gpuBefore,bytes)) throw Error('GPU busy or insufficient headroom before '+tag);
        run.startedUtc = new Date().toISOString();
        if(worker){
          env.CUDA_CACHE_PATH=join(out,tag+'-cache');
          mkdirSync(env.CUDA_CACHE_PATH);
        }
        const {stdout,stderr} = launch(tag,side==='oracle'?oracle:(worker??rust),[
          ...(worker&&side!=='oracle'?['check','cuda']:[]),
          family,path,...shape,String(repeats),fixture,join(out,tag+'.f32'),'0',dtype,
        ],run);
        Object.assign(run,timings(stdout,repeats));
        if (side!=='oracle') run.stats = worker
          ? workerRecord(stderr,item,side,summary.gpu.name,repeats)
          : stats(stderr,side,record,repeats);
      }
      // No fixture generation, hashing or output scans during the window.
      if (!edges) {
        trial.after = await background();
        trial.gpuAfter = gpu(id+'-after');
        trial.quiet = classify(trial,bytes);
      }
      const products = {};
      for (const run of trial.runs) {
        const output = join(out,id+'-'+run.side+'.f32');
        assert.equal(statSync(output).size,4*rows*used*width,'Unexpected output size');
        const data = readFileSync(output);
        for (let i=0; i<data.length; i+=4) assert(Number.isFinite(data.readFloatLE(i)),'Nonfinite product');
        products[run.side] = data;
        run.productSha256 = createHash('sha256').update(data).digest('hex');
        if(worker)assert.equal(run.productSha256,item.result);
      }
      reference ??= products.oracle;
      Object.assign(trial,compare(products,reference));
      assert(trial.exact,'Expert mismatch in '+id);
      summary.comparedValues += 2*rows*used*width;
      if (trial.quiet?.qualified) summary.qualifiedRounds++;
      save();
      console.log(id,'exact',edges?'edges':trial.quiet.qualified?'quiet':trial.quiet.reasons.join(','),
        ...(edges ? [] : trial.runs.map(r=>r.side+'='+r.medianNs+' ns')));
    }
    assert.equal(digest(fixture),record.fixtureSha256,'Fixture changed during trial');
    unlinkSync(fixture); // Retain outputs and hashes. A failed comparison also keeps its raw fixture.
  }
  try {
    for (const dtype of types) for (const family of ['nano','flash']) {
      for (const shape of shapes) await runCase(dtype,family,shape);
    }
    if(worker){
      assert.equal(digest(worker),summary.binary.worker);
      assert.equal(digest(oracle),summary.binary.oracle);
    }
    summary.complete = true;
    if (!edges) {
      summary.qualified = summary.qualifiedRounds === summary.cases.length*rounds;
      if (!summary.qualified && !allowLoaded) process.exitCode = 2;
    }
  } finally {
    summary.finishedUtc = new Date().toISOString();
    save();
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) await main();
