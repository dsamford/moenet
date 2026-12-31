// Separate position coverage, retrieval quality, and incremental generation.
// The model checkpoint is never copied to the test directory.
import assert from 'node:assert/strict';
import { openSync, closeSync, readFileSync, writeFileSync, statfsSync, realpathSync, mkdirSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { cpus } from 'node:os';
import { pathToFileURL } from 'node:url';

const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const read = file => JSON.parse(readFileSync(file,'utf8').replace(/^\uFEFF/,''));
const sample = () => cpus().reduce(([idle,total],c) => [
  idle+c.times.idle, total+Object.values(c.times).reduce((a,b)=>a+b,0)
],[0,0]);
const usage = ([i,t],[j,u]) => u>t ? 100*(1-(j-i)/(u-t)) : null;
function gpu() {
  const args = ['--query-gpu=pci.bus_id,driver_version,utilization.gpu,memory.free','--format=csv,noheader,nounits'];
  const run = spawnSync('nvidia-smi',args,{windowsHide:true, encoding:'utf8'});
  assert.equal(run.status,0,'Need CUDA telemetry for this single-card test');
  return run.stdout.trim().split(/\r?\n/).map(x=>x.split(',').map(v=>v.trim()));
}

export function validateGeneration(result, capacity, cap) {
  const {prompt_tokens:n,generated:k,eog,token_sha256:digest} = result;
  assert.equal(capacity,result.capacity);
  assert.equal(result.cap,cap??capacity-n);
  assert(Number.isInteger(n)&&n>0&&Number.isInteger(k)&&k>0&&k<=result.cap);
  assert(n+result.cap<=capacity && typeof eog==='boolean');
  assert.equal(result.last_input_exclusive,n+k-1);
  assert(eog || k===result.cap);
  assert(/^[0-9a-f]{64}$/.test(digest));
  return {positions:n+k,remaining:capacity-n-k,ended:eog?'eog':'cap'};
}
export function validateLong(result, metadata, passes, rows) {
  assert.equal(result.tokens,rows);
  assert.equal(metadata.input_tokens,rows);
  assert.equal(result.blocks,40);
  assert.equal(passes.length,metadata.device_bytes.length);
  let first=0;
  for (const pass of passes) {
    assert.equal(pass.first,first);
    assert(pass.end>first&&pass.rows===rows);
    assert(/^[0-9a-f]{64}$/.test(pass.residual_sha256));
    first=pass.end;
  }
  assert.equal(first,result.blocks);
  assert.equal(result.probes.length,6);
  assert.equal(result.probes.at(-1).input_length,rows);
  for(const q of result.probes) {
    assert(q.input_length<=rows&&q.input_length>q.origin);
    assert.equal(q.correct,q.gold_id===q.predicted_id);
    assert(q.rank>=1&&q.rank<=262144&&(!q.correct||q.rank===1));
  }
  return {positions:rows,correct:result.probes.filter(p=>p.correct).length,
    questions:result.probes.length,peakPlannedBytes:Math.max(...metadata.device_bytes)};
}
async function main() {
  const keys=['worker','plan','out','mode','capacity','slots','tile','budget-mib','cap','prompt','max-cpu-pct'];
  const {values:v}=parseArgs({options:Object.fromEntries(keys.map(k=>[k,{type:'string'}]))});
  const input=read(v.plan),worker=realpathSync(v.worker),dir=resolve(v.out);
  const mode=v.mode,capacity=Number(v.capacity??4096),tile=Number(v.tile??(mode==='long'?512:16));
  const maxCpu=Number(v['max-cpu-pct']??20), budget_mib=Number(v['budget-mib']??22000);
  const family=input.family, slots=Number(v.slots??(family==='nano'?128:12));
  const cap=v.cap===undefined ? undefined : Number(v.cap);
  assert(['nano','flash'].includes(family)&&['long','generate'].includes(mode));
  assert(Number.isSafeInteger(capacity)&&capacity>=4096&&capacity<=1048576);
  assert(Number.isSafeInteger(tile)&&tile>0&&tile<=4096);
  assert(Number.isSafeInteger(slots)&&slots>0&&slots<=512);
  assert(Number.isSafeInteger(budget_mib)&&budget_mib>0&&maxCpu>0&&maxCpu<=100);
  const device={...input.stages[0].device,budget_mib};
  assert.equal(device.backend,'cuda');
  const at=sample();
  await new Promise(r=>setTimeout(r,1000));
  const preflightCpu=usage(at,sample());
  const [pci,driver,busy,free]=gpu()[device.index];
  assert.equal(pci.slice(-10).toLowerCase(),device.pci.slice(-10).toLowerCase());
  assert(+busy<=20&&+free>=budget_mib+2048,'GPU busy or insufficient memory');
  assert(preflightCpu!==null&&preflightCpu<=maxCpu,'Host too busy');
  const prompt=v.prompt?readFileSync(v.prompt,'utf8'):
    '[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]Write consecutive integers from 100000 through 109999, one per line, with no omissions, no code, no explanation and no ellipses. Begin immediately.[/INST][THINK][/THINK]';
  const request=mode==='long' ? {
    model:input.shards[0].file,rows:capacity,tile,
    stages:Array.from({length:4},(_,i)=>({first:10*i,end:10*(i+1),device}))
  } : {
    prompt,cap,plan:{family,shards:input.shards,capacity,tile,logits:true,tokens:[],
      stages:[{first:0,end:family==='nano'?40:52,device,expert_slots:slots}]}
  };
  if(mode==='long')assert(family==='nano'&&cap===undefined&&!v.prompt&&!v.slots);
  else assert(tile>=8&&(cap===undefined||(Number.isSafeInteger(cap)&&cap>0&&cap<capacity)));
  mkdirSync(dir,{mode:0o700});
  const disk=statfsSync(dir);
  assert(disk.bavail*disk.bsize>(mode==='long'?capacity*73728:0)+2**30,'Insufficient space for pass files');
  const save=(name,b)=>writeFileSync(join(dir,name),b,{flag:'wx',mode:0o600});
  save('plan.json',JSON.stringify(request));
  const destination=join(dir,mode==='long'?'prefill':'result.json');
  const before=sample();
  const fd=openSync(join(dir,'run.log'),'wx',0o600);
  let run;
  try {
    run=spawnSync(worker,[mode,join(dir,'plan.json'),destination],
      {windowsHide:true,encoding:'utf8',stdio:['ignore','pipe',fd],maxBuffer:16<<20});
  } finally { closeSync(fd); }
  const meanCpu=usage(before,sample());
  if(run.error)throw run.error;
  assert.equal(run.status,0,'See run.log');
  const result=mode==='long'
    ? validateLong(read(join(destination,'result.json')),read(join(destination,'input.json')),
        request.stages.map((s,i)=>read(join(destination,'stage-'+i+'.json'))),capacity)
    : validateGeneration(read(destination),capacity,cap);
  const report={mode,family,capacity,tile,result,preflightCpu,meanCpu,contested:meanCpu===null||Math.max(meanCpu,preflightCpu)>20,
    gpu:{name:device.product,driver,preflightFreeMiB:+free,preflightBusy:+busy},
    workerSha256:sha(readFileSync(worker)),planSha256:sha(readFileSync(join(dir,'plan.json')))};
  save('summary.json',JSON.stringify(report,null,2));
  console.log(report);
}
if(process.argv[1]&&pathToFileURL(resolve(process.argv[1])).href===import.meta.url)await main();
