// Node 22+, from the checkout root. See native/CUDA.md for binary and fixture contracts.
// --rust EXE --oracle EXE --out results/local/NEW --wait 30 --rounds 2 --repeats 10 --device 0 --dtype mxfp4|q8_0|f16|all
// --allow-loaded permits a CPU timeout only. GPU headroom is always required.
// A qualified round covers all three processes, with one idle check per launch.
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
import { quietStart, trialOrder } from './contention.mjs';

assert(Number(process.versions.node.split('.')[0]) >= 22, 'Requires Node 22+');
const { values: opt } = parseArgs({ options: {
  rust: {type:'string'}, oracle: {type:'string'}, out: {type:'string'},
  device: {type:'string', default:'0'}, rounds: {type:'string', default:'2'},
  repeats: {type:'string', default:'10'}, wait: {type:'string', default:'30'},
  'allow-loaded': {type:'boolean', default:false},
  dtype: {type:'string',default:'mxfp4'},
}});
function integer(text, low, high = Number.MAX_SAFE_INTEGER) {
  const n = Number(text);
  assert(/^\d+$/.test(text) && Number.isSafeInteger(n) && n >= low && n <= high, 'Invalid integer');
  return n;
}
const formats=['mxfp4','q8_0','f16'];
const types=opt.dtype==='all'?formats:[opt.dtype];
assert(types.every(t=>formats.includes(t)),'Unsupported expert format');
const device = integer(opt.device, 0, 65535);
const rounds = integer(opt.rounds, 1, 100);
const repeats = integer(opt.repeats, 1, 100000);
const wait = integer(opt.wait, 3, 3600);
const rust = realpathSync(opt.rust);
const oracle = realpathSync(opt.oracle);
assert(rust !== oracle && statSync(rust).isFile() && statSync(oracle).isFile(), 'Supply separate binaries');
const out = resolve(opt.out);
const root = fileURLToPath(new URL('../../results/local/', import.meta.url));
mkdirSync(root, {recursive:true});
assert.equal(realpathSync(dirname(out)),realpathSync(root),'Use a fresh directory directly under results/local');
const disk = statfsSync(root);
const maxFixture=12*2*1536*7168/32*Math.max(...types.map(t=>blockBytes(t)));
assert(disk.bavail * disk.bsize > maxFixture + 32e6 + types.length*rounds*(3e6 + repeats*480), 'Insufficient disk space');
mkdirSync(out, {mode:0o700});
const log = (name, data) => writeFileSync(join(out,name),data,{mode:0o600,flag:'wx'});
function fileHash(path) {
  const fd = openSync(path,'r');
  const hash = createHash('sha256');
  const scratch = Buffer.allocUnsafe(1 << 20);
  try {
    for (;;) {
      const n = readSync(fd,scratch);
      if (!n) return hash.digest('hex');
      hash.update(scratch.subarray(0,n));
    }
  } finally { closeSync(fd); }
}

// Use PCI ordering in child processes so the sampled GPU matches the CUDA
// ordinal, even with a changed device order or a caller-provided device mask.
const env = {...process.env, CUDA_DEVICE_ORDER:'PCI_BUS_ID'};
const logicalCPUs = cpus().length;
const summary = {
  startedUtc:new Date().toISOString(), platform:process.platform, arch:process.arch,
  device, types, rounds, repeats, wait, allowLoaded:opt['allow-loaded'], logicalCPUs, node:process.version,
  binary:{rust:fileHash(rust), oracle:fileHash(oracle)}, cases:[],
  complete:false, comparedValues:0, qualifiedRounds:0,
};
const save = () => writeFileSync(join(out,'summary.json'),JSON.stringify(summary,null,2)+'\n',{mode:0o600});
function launch(tag, program, args) {
  const child = spawnSync(program,args,{cwd:out,env,windowsHide:true,maxBuffer:16 << 20});
  log(tag+'.stdout.log',child.stdout ?? '');
  log(tag+'.stderr.log',child.stderr ?? '');
  assert(!child.error && child.status===0, tag+' failed. See private logs');
  return child.stdout.toString('utf8').trim();
}
function gpu(tag) {
  const text = launch(tag,'nvidia-smi',[
    '--query-gpu=index,pci.bus_id,uuid,name,driver_version,memory.free,utilization.gpu',
    '--format=csv,noheader,nounits',
  ]);
  const cards = text.split(/\r?\n/).map(line => line.split(/,\s*/).map(v => v.trim()))
    .sort((a,b) => a[1].localeCompare(b[1]));
  let card = cards[device];
  if (env.CUDA_VISIBLE_DEVICES !== undefined) {
    const slot = env.CUDA_VISIBLE_DEVICES.split(',')[device]?.trim();
    if (slot?.startsWith('GPU-')) {
      const matches = cards.filter(c => c[2].startsWith(slot));
      assert.equal(matches.length,1,'Ambiguous CUDA GPU identity');
      [card] = matches;
    } else card = cards[integer(slot,0)];
  }
  assert(card && card.length===7,'No matching physical GPU in nvidia-smi');
  const [index,pci,uuid,name,driver,free,load] = card;
  summary.gpu ??= {index,pci,uuid,name,driver};
  assert.deepEqual(summary.gpu,{index,pci,uuid,name,driver},'GPU identity changed');
  return {freeMiB:integer(free,0),busyPct:integer(load,0,100)};
}
const available = measurement => measurement.freeMiB >= 2048 && measurement.busyPct <= 20;
function sample() {
  const cores = cpus();
  let idle=0, total=0;
  for (const {times:t} of cores) {
    idle += t.idle;
    total += t.idle+t.user+t.sys+t.nice;
    if (process.platform!=='win32') total += t.irq;
  }
  return {idle,total,count:cores.length,ms:performance.now()};
}
async function background() {
  const start = sample();
  await sleep(1000);
  const end = sample();
  const cpuMs=end.total-start.total, idleMs=end.idle-start.idle, windowMs=end.ms-start.ms;
  const coverage = cpuMs/(logicalCPUs * windowMs);
  const valid = start.count===logicalCPUs && end.count===logicalCPUs && idleMs>=0 && idleMs<=cpuMs &&
    coverage>=0.8 && coverage<=1.2;
  return {windowMs,cpuMs,idleMs,busyPct:valid ? 100*(1-idleMs/cpuMs) : null,
    freeMiB:Math.floor(freemem()/2**20)};
}
async function beforeLaunch(run,tag) {
  for (let i=0; i<wait; i++) {
    run.before.push(await background());
    if (quietStart(run.before)) break;
  }
  run.cpuReady = quietStart(run.before);
  run.gpuBefore = gpu(tag+'-gpu-before');
  if (!available(run.gpuBefore)) throw Error('GPU busy or below 2048 MiB free. No process launched for '+tag);
  if (!run.cpuReady && !summary.allowLoaded) throw Error('CPU quiet window timed out before '+tag);
}
function qualify(runs) {
  const reasons=[];
  if (runs.some(r=>!r.cpuReady)) reasons.push('background-before');
  if (runs.some(r=>r.after.busyPct===null || r.after.busyPct>35)) reasons.push('background-after');
  const pct = runs.flatMap(r=>[r.before.at(-1).busyPct,r.after.busyPct]);
  if (pct.every(Number.isFinite) && Math.max(...pct)-Math.min(...pct)>10) reasons.push('background-spread');
  if (runs.some(r=>!available(r.gpuAfter))) reasons.push('gpu-after');
  return {qualified:!reasons.length,reasons};
}

function parseTimings(csv) {
  const lines=csv.split(/\r?\n/);
  assert.equal(lines.length,repeats+2,'Incomplete CUDA timing log');
  function read(index,prefix) {
    const line=lines[index];
    assert(line.startsWith(prefix),'Malformed CUDA timing record');
    return integer(line.slice(prefix.length),1);
  }
  const loadNs=read(0,'load_ns,'), firstNs=read(1,'first_ns,');
  const warm=Array.from({length:repeats},(_,i)=>read(i+2,'warm_ns,'+i+',')).sort((a,b)=>a-b);
  return {
    loadNs, firstNs, coldNs:loadNs+firstNs, meanNs:warm.reduce((sum,n)=>sum+n,0)/repeats,
    medianNs:(warm[Math.floor((repeats-1)/2)] + warm[Math.floor(repeats/2)])/2,
    p95Ns:warm[Math.ceil(repeats*0.95)-1], minNs:warm[0], maxNs:warm.at(-1),
  };
}

function blockBytes(dtype) {return {mxfp4:17,q8_0:34,f16:64}[dtype];}
async function runCase(family,rows,dtype) {
  const used=10, experts=rows===1?10:12;
  const width=family==='nano'?768:1536;
  const pairBytes=width*(family==='nano'?4096:7168)/32*blockBytes(dtype)*2;
  const name=dtype+'-'+family+'-'+rows;
  const shape=[String(rows),String(used),String(experts)];
  const fixture=join(out,name+'.bin');
  const record={family,dtype,rows,used,experts,width,rounds:[]};
  const offset=summary.cases.length;
  summary.cases.push(record);
  launch(name+'-fixture',rust,['fixture',family,...shape,fixture,dtype]);
  assert.equal(statSync(fixture).size,experts*pairBytes+4*rows*(used+width),'Unexpected fixture length');
  record.fixtureSha256=fileHash(fixture);
  const values=rows*used*width;
  let baseline;
  for (let round=1;round<=rounds;round++) {
    // Reverse each pair and rotate the middle arm across input shapes and pairs.
    const order=trialOrder(round+2*offset,true,true).map(side=>side==='demand'?'wire':side);
    const trial={round,order,runs:[]};
    record.rounds.push(trial);
    const products={};
    for (const side of order) {
      const tag=name+'-'+round+'-'+side;
      const output=join(out,tag+'.f32');
      const path=side==='wire'?'wire':'matrix';
      const run={side,path,startedUtc:new Date().toISOString(),before:[]};
      trial.runs.push(run);
      await beforeLaunch(run,tag);
      const start=performance.now();
      const csv=launch(tag,side==='oracle'?oracle:rust,[
        family,path,...shape,String(repeats),fixture,output,String(device),dtype,
      ]);
      run.wallMs=performance.now()-start;
      run.after=await background();
      run.gpuAfter=gpu(tag+'-gpu-after');
      Object.assign(run,parseTimings(csv));
      assert.equal(statSync(output).size,4*values,'Unexpected product size');
      const raw=readFileSync(output);
      for (let i=0;i<raw.length;i+=4) assert(Number.isFinite(raw.readFloatLE(i)),'Nonfinite product');
      products[side]=raw;
      run.productSha256=createHash('sha256').update(raw).digest('hex');
      save();
    }
    baseline ??= products.oracle;
    trial.quiet=qualify(trial.runs);
    trial.crossRound=products.oracle.equals(baseline);
    trial.rustExact=products.rust.equals(products.oracle);
    trial.wireExact=products.wire.equals(products.oracle);
    trial.exact=trial.rustExact && trial.wireExact;
    assert(trial.exact && trial.crossRound,'Expert product mismatch in '+name+', round '+round);
    const bySide=Object.fromEntries(trial.runs.map(r=>[r.side,r]));
    const ratio=(a,b)=>({load:a.loadNs/b.loadNs,first:a.firstNs/b.firstNs,cold:a.coldNs/b.coldNs,
      median:a.medianNs/b.medianNs,p95:a.p95Ns/b.p95Ns});
    trial.rustOverOracle=ratio(bySide.rust,bySide.oracle);
    trial.wireOverRust=ratio(bySide.wire,bySide.rust);
    summary.comparedValues += 2*values;
    summary.qualifiedRounds += Number(trial.quiet.qualified);
    save();
    console.log(name,round,'exact',trial.quiet.qualified?'quiet':trial.quiet.reasons.join(','),
      ...trial.runs.map(r=>r.side+'='+r.medianNs+' ns'));
  }
  assert.equal(fileHash(fixture),record.fixtureSha256,'Fixture changed');
  // This file was generated in our new directory. Keep small products, hashes
  // and timing logs, and retain the original fixture on a failed comparison.
  unlinkSync(fixture);
}
try {
  for (const dtype of types) for (const family of ['nano','flash'])
    for (const rows of [1,8]) await runCase(family,rows,dtype);
  summary.complete=true;
  summary.qualified=summary.qualifiedRounds===rounds*summary.cases.length;
} finally {
  summary.finishedUtc=new Date().toISOString();
  save();
}
