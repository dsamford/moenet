// Full Rust Nano target on one RTX 5090. Baseline and candidate runs use
// one byte-identical request. Only the coordinator width changes. There is
// no draft model, distributed worker or untouched C++ fork in this test.
// node rust-port/tests/native/coordinator-bench.mjs --worker EXE --plan nano-eager.json --out NEW_DIR
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {mkdirSync,readFileSync,realpathSync,statSync,writeFileSync} from 'node:fs';
import {cpus} from 'node:os';
import {join,resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {parseArgs} from 'node:util';
import {gpuModel} from '../../../runtime/wan/gpu-model.mjs';
import {routed} from '../../../runtime/wan/network.mjs';
import {quiet,sample} from './joined-bench.mjs';
import {rustDevice} from './segment-diff.mjs';
import {validateGeneration} from './window-test.mjs';

const widths=[16,64,128,256],capacity=4096;
const sha=bytes=>createHash('sha256').update(bytes).digest('hex');
const read=path=>JSON.parse(readFileSync(path,'utf8').replace(/^\uFEFF/,''));
const save=(path,value)=>writeFileSync(path,typeof value==='string'?value:JSON.stringify(value,null,2),
  {flag:'wx',mode:0o600});
const cpu=()=>cpus().reduce(([i,t],c)=>[i+c.times.idle,t+Object.values(c.times).reduce((s,n)=>s+n,0)],[0,0]);
const usage=([i,t],[j,u])=>u>t?100*(1-(j-i)/(u-t)):null;
const busy=n=>!Number.isFinite(n)||n<0||n>20;

export function options(args){
  const text={type:'string'};
  const {values:v}=parseArgs({args,options:{worker:text,plan:text,out:text,rows:text,cap:text,
    slots:text,'budget-mib':text,wait:text,starts:text,diagnostic:{type:'boolean',default:false}}});
  for(const key of ['worker','plan','out'])assert(v[key],'Missing --'+key);
  for(const [key,n,min,max] of [['rows',273,257,capacity-1],['cap',8,1,capacity-257],['slots',128,1,511],
    ['budget-mib',23000,1,32768],['wait',60,0,3600],['starts',1,1,20]]){
    v[key]=Number(v[key]??n);
    assert(Number.isSafeInteger(v[key])&&v[key]>=min&&v[key]<=max,'Invalid --'+key);
  }
  assert(v.rows+v.cap<=capacity,'Prompt plus generation exceeds context');
  return v;
}

function makeRequest(input,v){
  const pin=gpuModel('mxfp4');
  assert.equal(input.family,'nano');
  assert.equal(input.shards.length,1);
  const file=realpathSync(input.shards[0].file);
  assert.equal(input.shards[0].sha256,pin.sha256,'Unexpected Nano checkpoint pin');
  assert.equal(statSync(file).size,pin.bytes);
  const device={...rustDevice(input.stages[0].device,'auto'),budget_mib:v['budget-mib']};
  assert(device.backend==='cuda'&&device.pci&&device.index===0&&device.product==='NVIDIA GeForce RTX 5090');
  // Same synthetic token pattern as tools/cuda-lab/verify.mjs. BOS and
  // "x" consume two positions. The worker checks the exact token count.
  return {pipeline:16,cap:v.cap,prompt:'x'+' apple'.repeat(v.rows-2),
    plan:{family:'nano',shards:[{file,sha256:pin.sha256}],capacity,tile:16,tokens:[],logits:true,
      stages:[{first:0,end:40,device,expert_slots:v.slots}]}};
}

export function validate(result,width,v){
  validateGeneration(result,capacity,v.cap);
  assert.deepEqual([result.family,result.prompt_tokens,result.batchRows,result.coordinatorRows,result.pipeline],
    ['nano',v.rows,16,width,16],'Unexpected target or coordinator configuration');
  assert.match(result.decode_logits_sha256,/^[a-f0-9]{64}$/);
  assert(Array.isArray(result.prefixes));
  assert.equal(result.prefixes.length,Math.ceil(v.rows/64));
  for(const [i,p] of result.prefixes.entries()){
    assert(Array.isArray(p)&&p.length===3);
    const [at,id,digest]=p;
    assert.equal(at,Math.min((i+1)*64,v.rows),'Missing or out-of-order prefix');
    assert(Number.isInteger(id)&&id>=0&&id<262144);
    assert(typeof digest==='string'&&/^[0-9a-f]{64}$/.test(digest),'Malformed prefix SHA-256');
  }
  for(const key of ['setup_ms','prefill_ms','wall_ms'])
    assert(Number.isSafeInteger(result[key])&&result[key]>=0,'Missing duration '+key);
  assert(result.wall_ms>=result.setup_ms+result.prefill_ms);
  assert.equal(result.device_bytes.length,1);
  const [bytes]=result.device_bytes;
  assert(Number.isSafeInteger(bytes)&&bytes>0&&bytes<=v['budget-mib']*2**20);
}

// A matching greedy token is insufficient if any bit of the checkpoint
// vocabulary scores changed. Keep mismatch evidence for every tested width.
export function compare(control,result){
  const differingPrefixes=[];
  for(const [i,[at,id,digest]] of result.prefixes.entries()){
    const [position,expected,hash]=control.prefixes[i];
    assert.equal(at,position);
    if(id!==expected||digest!==hash)
      differingPrefixes.push({at,decisionChanged:id!==expected,logitsChanged:digest!==hash});
  }
  const tokensMatch=control.generated===result.generated&&control.eog===result.eog&&
    control.token_sha256===result.token_sha256;
  const decodeLogitsMatch=control.decode_logits_sha256===result.decode_logits_sha256;
  return {tokensMatch,decodeLogitsMatch,differingPrefixes,exact:tokensMatch&&decodeLogitsMatch&&!differingPrefixes.length};
}

function execution(log,device,v,bytes){
  const lines=log.split(/\r?\n/);
  const records=key=>lines.filter(s=>s.startsWith(key+','));
  assert.deepEqual(records('rust_gpu'),['rust_gpu,cuda,0,'+device.product]);
  assert.deepEqual(records('native_policy'),['native_policy,auto,sm_120,matrix']);
  assert.deepEqual(records('generation_allocations'),['generation_allocations,['+bytes+']']);
  const segments=records('native_rust_segment');
  assert.equal(segments.length,1);
  assert.match(segments[0],/^native_rust_segment,0,39,dispatches,[1-9]\d*,device_bytes,[1-9]\d*$/);
  const slots=records('expert_residency').map(line=>{
    const m=/^expert_residency,block,(\d+),slots,(\d+),waves,(\d+),hits,(\d+),misses,(\d+),upload_bytes,(\d+)$/.exec(line);
    assert(m&&Number(m[2])===v.slots&&Number(m[3])>0,'Unexpected paging diagnostics');
    return m.slice(1).map(Number);
  });
  assert.deepEqual(slots.map(s=>s[0]),routed,'Missing Nano expert layer');
  return {expertUploadBytes:slots.reduce((n,s)=>n+s[5],0),expertMisses:slots.reduce((n,s)=>n+s[4],0)};
}

async function main(){
  const v=options(process.argv.slice(2));
  const worker=realpathSync(v.worker),out=resolve(v.out);
  const request=makeRequest(read(v.plan),v),device=request.plan.stages[0].device;
  mkdirSync(out,{mode:0o700});
  const plan=join(out,'request.json');
  save(plan,request);
  const identity={workerSha256:sha(readFileSync(worker)),requestSha256:sha(readFileSync(plan)),
    checkpointSha256:request.plan.shards[0].sha256};
  save(join(out,'settings.json'),{...identity,options:v,widths,device});
  const trials=[];
  let control;
  for(let start=0;start<v.starts;start++){
    for(const width of start%2?[...widths].reverse():widths){
      const base=join(out,'start-'+start+'-rows-'+width);
      const destination=base+'.result.json';
      assert.equal(sha(readFileSync(worker)),identity.workerSha256,'Worker changed between runs');
      assert.equal(sha(readFileSync(plan)),identity.requestSha256,'Request changed between runs');
      const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!/^(MOENET_|MNB_)/i.test(k)));
      env.MOENET_PREFIX_CHECK=String(v.rows);
      if(width!==16)env.MOENET_COORDINATOR_ROWS=String(width);
      const before=await quiet(device,v,base);
      const cpuStart=cpu(),at=performance.now();
      const run=spawnSync(worker,['generate',plan,destination],{
        cwd:out,env,windowsHide:true,encoding:'utf8',stdio:['ignore','pipe','pipe'],
        timeout:1800000,maxBuffer:16<<20});
      const elapsedMs=performance.now()-at,cpuPct=usage(cpuStart,cpu());
      save(base+'.log',run.stderr??'');
      if(run.error)throw run.error;
      assert.equal(run.status,0,'Worker failed. Inspect '+base+'.log');
      const result=read(destination);
      validate(result,width,v);
      const paging=execution(run.stderr,device,v,result.device_bytes[0]);
      const after=(await sample(device)).reading;
      assert.equal(before.driver,after.driver);
      const contested=v.diagnostic||[before.cpuPct,before.gpuPct,cpuPct,after.cpuPct,after.gpuPct].some(busy);
      control??=result;
      const trial={start,width,elapsedMs,cpuPct,before,after,contested,...paging,result,...compare(control,result)};
      trials.push(trial);
      save(base+'.json',trial);
      console.log(JSON.stringify({start,width,elapsedMs,cpuPct,contested,setupMs:result.setup_ms,
        auditedPrefillMs:result.prefill_ms,generated:result.generated,...paging,...compare(control,result)}));
    }
  }
  const summary={...identity,reference:'Rust 16-row target',promptTokens:v.rows,cap:v.cap,
    exact:trials.every(t=>t.exact),contested:trials.some(t=>t.contested),trials};
  save(join(out,'comparison.json'),summary);
  assert(summary.exact,'Coordinator output diverged. Inspect comparison.json');
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url))await main();
