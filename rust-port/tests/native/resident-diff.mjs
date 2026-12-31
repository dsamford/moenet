// node rust-port/tests/native/resident-diff.mjs --worker EXE --plans DIR --out NEW_DIR [--family nano|flash|both]
// --wait SECONDS (default 30) and --max-cpu-pct N (default 20) apply to
// preflight only. CPU load above 20% always marks a run as contested.
// Requires --features cuda,qualification. Each family uses one authenticated
// set of whole MXFP4 shards, independent eager and paged device contexts,
// and two passes per context. The second pass includes rollback probes.
import assert from 'node:assert/strict';
import {spawn,spawnSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {createReadStream,mkdirSync,readFileSync,realpathSync,statSync,writeFileSync} from 'node:fs';
import {cpus,freemem} from 'node:os';
import {join,resolve} from 'node:path';
import {createInterface} from 'node:readline';
import {setTimeout as sleep} from 'node:timers/promises';
import {fileURLToPath} from 'node:url';
import {parseArgs} from 'node:util';
import {flashFiles,flashRouted} from '../../../runtime/wan/flash-model.mjs';
import {gpuModel} from '../../../runtime/wan/gpu-model.mjs';
import {routed} from '../../../runtime/wan/network.mjs';
import {checkCudaPeers,verifyReplay} from './segment-diff.mjs';

const cpu=()=>cpus().reduce(([idle,total],{times:t})=>
  [idle+t.idle,total+t.idle+t.user+t.sys+t.nice+t.irq],[0,0]);
function usage([idle,total],[endIdle,end]){
  return end>total?100*(1-(endIdle-idle)/(end-total)):null;
}
async function sha(path){
  const h=createHash('sha256');
  for await(const bytes of createReadStream(path))h.update(bytes);
  return h.digest('hex');
}
function single(text,tag,re){
  const rows=text.split(/\r?\n/).filter(l=>l.startsWith(tag+','));
  assert.equal(rows.length,1,'Missing or duplicate '+tag);
  const m=re.exec(rows[0]);
  assert(m,'Malformed '+tag);
  const values=m.slice(1).map(Number);
  assert(values.every(Number.isSafeInteger));
  return values;
}
export function audit(text,plan,digest){
  const rows=plan.tokens.length,{tile,family}=plan;
  const [{first,end,device,expert_slots:slots}]=plan.stages;
  const layers=(family==='nano'?routed:flashRouted).filter(i=>first<=i&&i<end);
  assert(layers.length>0);
  verifyReplay(text,digest,rows,tile);
  const lines=text.split(/\r?\n/);
  const match=/^cuda_image,(sm_\d+),(cubin|ptx)\r?$/m.exec(text);
  assert(match,'Missing CUDA image');
  const [,arch,image]=match;
  assert(lines.includes(['cuda_device',device.index,arch,device.product].join(',')));
  assert(lines.includes(['rust_gpu',device.backend,device.index,device.product].join(',')));
  const path=device.path==='auto'?(Number(arch.slice(3))>=80?'matrix':'direct'):device.path??'direct';
  if(device.path==='auto')assert(lines.includes('native_policy,auto,'+arch+','+path));
  if(path==='matrix'){
    assert(lines.includes('matrix_path,cuda-imma-s8,64,128'));
    if(device.path==='auto')assert(single(text,'cuda_tiles',/^cuda_tiles,(\d+),(\d+),(\d+)$/).some(v=>v>0));
  }else assert(!lines.some(l=>l.startsWith('matrix_path,')));
  const [from,to,estimated]=single(text,'resident_estimate',/^resident_estimate,(\d+),(\d+),(\d+)$/);
  const [lo,hi,dispatches,deviceBytes]=single(text,'native_rust_segment',
    /^native_rust_segment,(\d+),(\d+),dispatches,(\d+),device_bytes,(\d+)$/);
  assert.deepEqual([from,to,lo,hi],[first,end,first,end-1]);
  assert(estimated===deviceBytes&&deviceBytes>0&&deviceBytes<=device.budget_mib*2**20&&dispatches>0);
  const [open,submit,drain]=single(text,'stage_load_ns',/^stage_load_ns,(\d+),(\d+),(\d+)$/);
  const [admission]=single(text,'admission_and_load_ns',/^admission_and_load_ns,(\d+)$/);
  assert(open+submit+drain<=admission&&admission>0);
  const passNs=[0,0];
  for(const [,pass,ns] of text.matchAll(/^segment_ns,([01]),\d+,(\d+)\r?$/gm))passNs[pass]+=Number(ns);
  assert(passNs.every(n=>Number.isSafeInteger(n)&&n>0));
  const residency=text.split(/\r?\n/).filter(l=>l.startsWith('expert_residency,')).map(line=>{
    const [block,count,waves,hits,misses,uploadBytes]=single(line,'expert_residency',
      /^expert_residency,block,(\d+),slots,(\d+),waves,(\d+),hits,(\d+),misses,(\d+),upload_bytes,(\d+)$/);
    const calls=3*Math.ceil(rows/tile);
    const replay=Math.floor(rows/tile)*Math.min(tile,7)+Math.min(rows%tile,7);
    assert.equal(count,slots);
    assert(waves>=calls&&waves<=hits+misses&&hits+misses<=waves*slots);
    assert(misses>0&&hits+misses<=(rows*2+replay)*10);
    assert.equal(uploadBytes,misses*pairBytes(family));
    return {block,slots,waves,hits,misses,uploadBytes};
  });
  assert.deepEqual(residency.map(r=>r.block),slots?layers:[]);
  return {arch,image,path,deviceBytes,dispatches,loadNs:{open,submit,drain,admission},passNs,residency};
}
const pairBytes=family=>family==='nano'?3342336:11698176;
export function compare(text,eager,paged,digests){
  const parts=text.split(/^resident_phase,(eager|paged)\r?\n/m);
  assert.deepEqual([parts.length,parts[1],parts[3]],[5,'eager','paged']);
  const [authNs]=single(parts[0],'resident_auth_ns',/^resident_auth_ns,(\d+)$/);
  const [words]=single(parts[4],'resident_equal',/^resident_equal,(\d+)$/);
  assert.equal(words,eager.tokens.length*3*(eager.family==='nano'?3072:5632));
  assert.equal(digests[0],digests[1],'Different residual bits');
  const a=audit(parts[2],eager,digests[0]),b=audit(parts[4],paged,digests[1]);
  for(const key of ['arch','image','path'])assert.equal(a[key],b[key]);
  const savedBytes=b.residency.reduce((n,r)=>n+(512-r.slots)*pairBytes(eager.family),0);
  assert(savedBytes>0&&a.deviceBytes-b.deviceBytes===savedBytes,'Unexpected expert memory saving');
  return {authNs,words,residualSha256:digests[0],savedBytes,eager:a,paged:b};
}

async function quiet(device,seconds,maxCpuPct){
  const deadline=Date.now()+seconds*1000;
  for(;;){
    const start=cpu();
    await sleep(1000);
    const cpuPct=usage(start,cpu());
    const smi=spawnSync('nvidia-smi',['--query-gpu=pci.bus_id,memory.free,utilization.gpu,driver_version',
      '--format=csv,noheader,nounits'],{windowsHide:true,encoding:'utf8'});
    assert.equal(smi.status,0,'Cannot measure CUDA contention');
    const cards=smi.stdout.trim().split(/\r?\n/).map(l=>l.split(',').map(s=>s.trim()));
    const card=cards.find(([pci])=>pci.toLowerCase().endsWith(device.pci));
    assert(card,'Expected the plan PCI device');
    const [,free,load,driver]=card;
    if(cpuPct!==null&&cpuPct<=maxCpuPct&&+load<=20&&+free>=device.budget_mib+2560&&freemem()>=2**31){
      checkCudaPeers(cards.map(r=>r.slice(0,3).join(',')).join('\n'),[device]);
      return {cpuPct,freeMiB:+free,gpuPct:+load,driver};
    }
    assert(Date.now()<deadline,'No low-contention slot within wait limit');
  }
}
export function contested(before,during){
  return [before,during.eager,during.paged,during.whole].some(n=>!Number.isFinite(n)||n<0||n>20);
}
async function run(worker,plans,out,family,wait,maxCpuPct){
  const paths=['eager','paged'].map(name=>join(plans,family+'-'+name+'.json'));
  const [eager,paged]=paths.map(p=>JSON.parse(readFileSync(p,'utf8')));
  const [{device}]=eager.stages;
  assert(eager.family===family&&device.backend==='cuda'&&device.pci&&eager.stages.length===1);
  const pins=family==='nano'?[gpuModel('mxfp4')]:flashFiles.slice(0,3);
  assert.deepEqual(eager.shards.map(s=>[s.sha256,statSync(s.file).size]),pins.map(p=>[p.sha256,p.bytes]));
  const dir=join(out,family),preflight=await quiet(device,wait,maxCpuPct);
  const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!/^(MOENET_|MNB_)/i.test(k)));
  const log=[],cpuPct={},start=cpu();
  let phase,at;
  const child=spawn(worker,['resident-check',...paths,dir],{env,windowsHide:true,stdio:['ignore','ignore','pipe']});
  const result=new Promise(done=>{child.on('error',()=>done(null));child.on('close',done);});
  for await(const line of createInterface({input:child.stderr,crlfDelay:Infinity})){
    log.push(line);
    if(line.startsWith('resident_phase,')){phase=line.split(',')[1];at=cpu();}
    if(line.startsWith('verified_replay,')&&phase)cpuPct[phase]=usage(at,cpu());
  }
  const status=await result,text=log.join('\n')+'\n';
  cpuPct.whole=usage(start,cpu());
  writeFileSync(join(out,family+'.log'),text,{flag:'wx',mode:0o600});
  assert.equal(status,0,'Worker failed. Inspect the private '+family+' log');
  const files=['eager','paged'].map(name=>join(dir,name+'.f32'));
  const report=compare(text,eager,paged,await Promise.all(files.map(sha)));
  for(const file of files)assert.equal(statSync(file).size,report.words*4);
  return {family,rows:eager.tokens.length,tile:eager.tile,product:device.product,maxCpuPct,
    preflight,cpuPct,contested:contested(preflight.cpuPct,cpuPct),...report};
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const string={type:'string'};
  const {values:v}=parseArgs({options:{worker:string,plans:string,out:string,family:string,wait:string,'max-cpu-pct':string}});
  const family=v.family??'both',wait=Number(v.wait??30);
  const maxCpuPct=Number(v['max-cpu-pct']??20);
  assert(Number.isFinite(maxCpuPct)&&maxCpuPct>0&&maxCpuPct<=100,'Invalid --max-cpu-pct');
  assert(['nano','flash','both'].includes(family)&&Number.isSafeInteger(wait)&&wait>=0&&wait<=3600);
  const worker=realpathSync(v.worker),plans=realpathSync(v.plans),out=resolve(v.out);
  mkdirSync(out,{mode:0o700});
  const workerSha256=await sha(worker),reports={};
  const save=(name,value)=>writeFileSync(join(out,name+'.json'),JSON.stringify(value,null,2),
    {flag:'wx',mode:0o600,flush:true});
  for(const f of family==='both'?['nano','flash']:[family]){
    try{
      reports[f]={workerSha256,passed:true,...await run(worker,plans,out,f,wait,maxCpuPct)};
    }catch(error){
      reports[f]={workerSha256,family:f,passed:false,error:error.message};
      process.exitCode=1;
    }
    save(f,reports[f]);
    console.log(JSON.stringify(reports[f]));
  }
  save('summary',reports);
}
