// Node 22+, from the checkout root. Use previously verified immutable MXFP4 shards.
// --rust EXE --oracle-f32 FORK_TRACE --family nano --mode process --device 0
// --budget-mib 4096 --threads 8 --tokens 1,21424 --passes 2 --out results/local/NEW -- SHARD
// The fork trace must begin with the same forced tokens, including any BOS.
// This is an accuracy replay. Full-file hashing warms the OS cache.
import assert from 'node:assert/strict';
import { spawnSync, spawn } from 'node:child_process';
import { pipeline } from 'node:stream/promises';
import { once } from 'node:events';
import { createHash, randomBytes } from 'node:crypto';
import {
  closeSync, mkdirSync, openSync, readFileSync, readSync, realpathSync, statfsSync, statSync, writeFileSync,
} from 'node:fs';
import { cpus } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { gpuModel } from '../../runtime/wan/gpu-model.mjs';
import { flashFiles } from '../../runtime/wan/flash-model.mjs';
import { score } from './quality.mjs';

assert(Number(process.versions.node.split('.')[0]) >= 22, 'Requires Node 22+');
const keys = ['rust','oracle-f32','family','mode','device','budget-mib','threads','tokens','passes','out'];
const {values:o, positionals} = parseArgs({
  allowPositionals:true, options:Object.fromEntries(keys.map(k=>[k,{type:'string'}])),
});
function integer(s,min,max) {
  assert(/^\d+$/.test(s) && +s>=min && +s<=max, 'Invalid numeric argument or measurement');
  return +s;
}
const {family,mode} = o;
assert(['nano','flash'].includes(family) &&
  ['local','wire','process','split','relay','relay-split'].includes(mode));
const relay=mode==='relay'||mode==='relay-split';
const workerMode=mode==='relay-split'?'split':mode==='relay'?'process':mode;
const device = integer(o.device,0,0), budgetMiB = integer(o['budget-mib'],1,2**30);
const threads = integer(o.threads,1,4096), passes = integer(o.passes,1,16);
const ids = o.tokens.split(',').map(t=>integer(t,0,262143));
const rows = ids.length;
const kernel = process.env.MOENET_CUDA_KERNEL ?? 'auto';
const tile = integer(process.env.MOENET_CUDA_ROWS ?? '1',1,16);
assert(['auto','grouped','direct'].includes(kernel),'Unknown expert kernel');
assert(rows<=4096 && o.tokens.length<30000, 'Trace exceeds context or command line');
const rust = realpathSync(o.rust), oracle = realpathSync(o['oracle-f32']);
const MiB = 2**20, oracleStat = statSync(oracle);
assert(statSync(rust).isFile() && oracleStat.isFile() &&
  oracleStat.size%MiB===0 && oracleStat.size>=rows*MiB, 'Expected full fork logit rows');
const shards = positionals.map(p=>realpathSync(p));
const pins = family==='nano'?[gpuModel('mxfp4')]:flashFiles.slice(0,3);
assert.equal(shards.length,pins.length,'Incorrect shard count');
const stamp = file => {
  const s=statSync(file,{bigint:true});
  assert(s.isFile() && s.size>0n);
  return [s.dev,s.ino,s.size,s.mtimeNs].join('/');
};
const stamps=shards.map(stamp);
shards.forEach((p,i)=>assert.equal(statSync(p).size,pins[i].bytes,'Wrong shard size or order'));
const root=fileURLToPath(new URL('../../results/local/',import.meta.url)), out=resolve(o.out);
mkdirSync(root,{recursive:true});
assert.equal(realpathSync(dirname(out)),realpathSync(root),'Use a new directory directly under results/local');
const disk=statfsSync(root);
assert(disk.bavail*disk.bsize>(rows*passes+32)*MiB,'Insufficient disk space');
mkdirSync(out,{mode:0o700});
const log=(name,data)=>writeFileSync(join(out,name),data,{flag:'wx',mode:0o600});
const report={family,mode,kernel,tile,device,budgetMiB,threads,rows,passes,complete:false,shards:[],results:[]};

function hashFile(path) {
  const fd=openSync(path,'r'), buf=Buffer.allocUnsafe(8*MiB), hash=createHash('sha256');
  try {
    for (;;) {
      const n=readSync(fd,buf);
      if (!n) return hash.digest('hex');
      hash.update(buf.subarray(0,n));
    }
  } finally { closeSync(fd); }
}
function gpu(stage) {
  const r=spawnSync('nvidia-smi',['--query-gpu=index,name,driver_version,memory.free,utilization.gpu',
    '--format=csv,noheader,nounits'],{encoding:'utf8',windowsHide:true});
  log(stage+'.log',(r.stdout??'')+(r.stderr??''));
  assert.equal(r.status,0,'Cannot verify GPU availability');
  const lines=r.stdout.trim().split(/\r?\n/);
  assert.equal(lines.length,1,'Expected one physical GPU');
  const [index,name,driver,free,busy]=lines[0].split(',').map(v=>v.trim());
  assert(index==='0' && name && driver);
  return {name,driver,freeMiB:integer(free,0,2**30),busyPct:integer(busy,0,100)};
}
function sample() {
  const cores=cpus();
  let total=0,idle=0;
  for (const {times:t} of cores) {
    idle+=t.idle;
    total+=t.user+t.nice+t.sys+t.idle+(process.platform==='win32'?0:t.irq);
  }
  return {idle,total,n:cores.length,ms:performance.now()};
}
function busy(a,b) {
  const total=b.total-a.total, idle=b.idle-a.idle, fraction=total/((b.ms-a.ms)*a.n);
  return a.n===b.n && fraction>=0.8 && fraction<=1.2 && idle>=0 && idle<=total ?
    100*(1-idle/total):null;
}
// Simulate the authenticated channel locally with private OS pipes.
// The two CLI endpoints have independent processes, files and lifetimes.
// The coordinator cannot spawn a helper or execute GPU work in stdio mode.
async function bridge(env,trace,stderr) {
  const split=workerMode==='split'?'-split':'';
  const workerLog=openSync(join(out,'worker.log'),'wx',0o600);
  const children=[];
  const start=(role,tokens,count,logFd,vars)=>{
    const args=[family,role+split+'-stdio',device,budgetMiB,threads,report.digest,tokens,count,...shards];
    const child=spawn(rust,args.map(String),{cwd:out,env:vars,windowsHide:true,stdio:['pipe','pipe',logFd]});
    children.push(child);
    return child;
  };
  const stop=()=>{for (const child of children) if (child.exitCode===null) child.kill();};
  const timeout=setTimeout(stop,15*60*1000);
  try {
    const worker=start('worker','0',1,workerLog,env);
    const coordinator=start('coordinator',o.tokens,passes,stderr,{...env,MOENET_LOGITS_FILE:trace});
    // The coordinator closes its input after consuming the final reply,
    // before the worker sees request EOF. Close only the request writer.
    // Await each reply write and both exit statuses. Never discard a
    // truncated response or treat premature peer exit as a success.
    const replies=async()=>{
      for await (const b of worker.stdout) {
        await new Promise((resolve,reject)=>{
          coordinator.stdin.write(b,err=>err?reject(err):resolve());
        });
      }
      coordinator.stdin.end();
    };
    const result=await Promise.all([
      once(coordinator,'exit'),once(worker,'exit'),
      pipeline(coordinator.stdout,worker.stdin),replies(),
      new Promise((resolve,reject)=>{
        coordinator.stdin.once('error',reject).once('close',resolve);
      }),
    ]);
    report.requestBytes=worker.stdin.bytesWritten;
    report.responseBytes=coordinator.stdin.bytesWritten;
    report.workerExit=result[1][0];
    assert.equal(report.workerExit,0,'External CUDA worker failed');
    assert(report.requestBytes>64 && report.responseBytes>64,'Empty exchange');
    return result[0][0];
  } finally {
    clearTimeout(timeout);
    stop();
    closeSync(workerLog);
  }
}

function compare(path) {
  assert.equal(statSync(path).size,rows*passes*MiB,'Unexpected trace size');
  const ref=openSync(oracle,'r'), trace=openSync(path,'r');
  const a=Buffer.allocUnsafe(MiB), b=Buffer.allocUnsafe(MiB);
  try {
    for (let pass=0;pass<passes;pass++) {
      const hash=createHash('sha256');
      let matched=0;
      for (let i=0;i<rows;i++) {
        assert.equal(readSync(ref,a,0,MiB,i*MiB),MiB);
        assert.equal(readSync(trace,b,0,MiB,(pass*rows+i)*MiB),MiB);
        if (a.equals(b)) matched++;
        hash.update(b);
      }
      report.results.push({pass,matched,sha256:hash.digest('hex')});
    }
  } finally {closeSync(ref);closeSync(trace);}
  assert(report.results.every(r=>r.matched===rows && r.sha256===report.results[0].sha256),
    'Logit mismatch. See private results');
}
try {
  report.binary=hashFile(rust);
  for (const [i,path] of shards.entries()) {
    console.log('Checking checkpoint SHA-256',i+1,'of',shards.length);
    const hash=hashFile(path);
    assert.equal(hash,pins[i].sha256,'Wrong model shard or order');
    report.shards.push(hash);
  }
  report.digest=family==='nano'?report.shards[0]:createHash('sha256')
    .update(Buffer.concat(report.shards.map(h=>Buffer.from(h,'hex')))).digest('hex');
  const trace=join(out,'trace.f32'), error=join(out,'stderr.log');
  const before=sample();
  await sleep(1000);
  report.cpuBeforePct=busy(before,sample());
  report.gpuBefore=gpu('gpu-before');
  assert(report.gpuBefore.freeMiB>=budgetMiB+2600 && report.gpuBefore.busyPct<=20,'GPU unavailable');
  assert.deepEqual(shards.map(stamp),stamps,'Checkpoint changed');
  const stdout=relay?null:openSync(trace,'wx',0o600), stderr=openSync(error,'wx',0o600);
  const start=sample();
  try {
    const args=[family,mode,device,budgetMiB,threads,report.digest,o.tokens,passes,...shards].map(String);
    const env={...process.env, MOENET_WORKER_EPOCH:String(randomBytes(8).readBigUInt64LE() || 1n)};
    report.exit=relay ? await bridge(env,trace,stderr) :
      spawnSync(rust,args,{cwd:out,env,windowsHide:true,stdio:['ignore',stdout,stderr]}).status;
  } finally {if (stdout!==null) closeSync(stdout);closeSync(stderr);}
  const end=sample();
  report.wallMs=end.ms-start.ms;
  report.cpuDuringPct=busy(start,end);
  await sleep(1000);
  report.cpuAfterPct=busy(end,sample());
  report.gpuAfter=gpu('gpu-after');
  assert.equal(report.exit,0,'CUDA trace failed. See private stderr.log');
  assert.deepEqual(shards.map(stamp),stamps,'Checkpoint changed during inference');
  compare(trace);
  const lines=readFileSync(error,'utf8').split(/\r?\n/);
  if (relay) lines.push(...readFileSync(join(out,'worker.log'),'utf8').split(/\r?\n/));
  report.timing=lines.filter(l=>/^(cuda|cuda_cumulative|worker_load_ns|load_ns|decode_ns|tile_rows|pass),/.test(l));
  assert(lines.includes('tile_rows,'+tile),'Unexpected tile width');
  const starts = lines.filter(l=>l.startsWith('decode_ns,')).map(l=>Number(l.split(',')[1]));
  const count = Math.ceil(rows / tile);
  assert(starts.length===passes*count && starts.every((pos,i)=>pos===(i%count)*tile),
    'Skipped, duplicated or reordered tile');
  assert(lines.some(l=>l.startsWith('cuda,'+family[0].toUpperCase()+family.slice(1)+','+workerMode+',0,'+threads+',')),
    'Missing requested CUDA path');
  const dispatch = lines.find(l=>l.startsWith('kernel,'))?.match(/^kernel,(sm_(\d+)),(Direct|Grouped)$/);
  assert(dispatch,'Missing physical device path');
  report.sm=dispatch[1];
  report.selected=dispatch[3].toLowerCase();
  const expected=kernel==='auto' ? (Number(dispatch[2])>=80?'grouped':'direct') : kernel;
  assert.equal(report.selected,expected,'Unexpected kernel selection');
  const stats = lines.filter(l=>l.startsWith('cuda_cumulative,'));
  assert(stats.length,'No recorded CUDA work');
  for (const line of stats) {
    const jobs = Number(/\bjobs: (\d+)/.exec(line)?.[1]);
    const mma = Number(/\bmma_jobs: (\d+)/.exec(line)?.[1]);
    assert(jobs>0 && mma===(expected==='grouped'?jobs:0),'Unexpected CUDA projection path');
  }
  // Prefix-only oracles can be longer than this run. Only score a complete,
  // aligned token stream. All additional passes already matched byte for byte.
  if (rows>1 && oracleStat.size===rows*MiB) {
    report.quality=score(ids,oracle,trace);
    assert(report.quality.exact,'Quality replay changed');
  }
  report.complete=true;
  console.log(family,mode,rows*passes,'rows matched,',rows*passes*262144,'binary32 values');
} finally { log('summary.json',JSON.stringify(report,null,2)+'\n'); }
