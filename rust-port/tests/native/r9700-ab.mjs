// Linux lab, Node 22+. Use a new private directory under results/local.
// node rust-port/tests/native/r9700-ab.mjs --worker /path/moenet-gpu --plan /path/plan.json --out /path/new-dir --widths 16,512 --profiles off:matrix:dense,reuse:experts:all --starts 2
// Defaults: plan tile, off:all, one start, --wait 30 seconds for idle.
// Add --profiles off:all:all,pack --require-pack on eligible routed blocks
// to require a dispatch marker on each pack trial. Other flags check selection
// of the profile only. In particular, ahead may fall back for wider tiles.
// Segment times exclude rollback probes, hashing, file I/O and any CPU head.
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {createHash} from 'node:crypto';
import {once} from 'node:events';
import {closeSync,createReadStream,mkdirSync,openSync,readFileSync,readSync,statSync,writeFileSync} from 'node:fs';
import {release} from 'node:os';
import {isAbsolute,join,resolve} from 'node:path';
import {setTimeout as sleep} from 'node:timers/promises';
import {fileURLToPath} from 'node:url';
import {parseArgs} from 'node:util';

const save=(path,data)=>writeFileSync(path,JSON.stringify(data,null,2)+'\n',{flag:'wx',mode:0o600});
const read=path=>readFileSync(path,'utf8').trim();
const integer=(n,min=0,max=Number.MAX_SAFE_INTEGER)=>{
  assert(/^(0|[1-9]\d*)$/.test(n)&&+n>=min&&+n<=max,'Invalid integer '+n);
  return +n;
};

// Mirror device/src/r9700.rs. 'all' only includes the base profile.
const base=['matrix','attention','index','recurrent','router','dense','vocab','reuse','experts'];
const extras=['short','joined','ahead','scan','pack','online','precise','wide','beside','many'];
function validProfile(profile){
  if(profile==='off')return true;
  const flags=profile.split(',');
  if(new Set(flags).size!==flags.length)return false;
  if(flags[0]==='all')return flags.slice(1).every(f=>extras.includes(f));
  const has=f=>flags.includes(f);
  return flags.every(f=>base.includes(f)||extras.includes(f))
    &&(!has('reuse')||has('dense')||has('vocab'))
    &&(!has('short')||has('vocab'))
    &&(!has('joined')||has('dense'))
    &&(!has('ahead')||has('dense')||has('experts'))
    &&(!has('scan')||has('recurrent'))
    &&(!has('online')||has('attention'))
    &&(!has('precise')||has('online'))
    &&(!has('wide')||has('dense')||has('router'))
    &&(!(has('pack')||has('many'))||has('experts'));
}
const packs=profile=>profile.split(',').includes('pack');

export function options(args){
  const s={type:'string'};
  const {values:v}=parseArgs({args,options:{worker:s,plan:s,out:s,profiles:s,widths:s,starts:s,wait:s,
    'require-pack':{type:'boolean'}}});
  for(const k of ['worker','plan','out'])assert(v[k],'Missing --'+k);
  assert(isAbsolute(v.plan),'Use an absolute plan path');
  const profiles=(v.profiles??'off:all').split(':');
  assert(profiles.includes('off')&&new Set(profiles).size===profiles.length,'Include off exactly once');
  for(const profile of profiles)assert(validProfile(profile),'Invalid gfx1201 profile '+profile);
  assert(!v['require-pack']||profiles.some(packs),'--require-pack needs a pack profile');
  const widths=v.widths?.split(',').map(n=>integer(n,1,4096));
  if(widths)assert.equal(new Set(widths).size,widths.length,'Repeated tile');
  return {...v,profiles:['off',...profiles.filter(p=>p!=='off')],widths,
    starts:integer(v.starts??1,1,100),wait:integer(v.wait??30,0,3600)};
}

export function validate(plan){
  const {family,stages,tokens,tile,shards,input}=plan;
  assert(['nano','flash'].includes(family)&&stages.length===1);
  assert(tokens.length>0&&tokens.length<=(plan.capacity??4096)&&tokens.every(t=>Number.isInteger(t)&&t>=0&&t<262144));
  integer(tile,1,4096);
  assert.equal(shards.length,family==='nano'?1:3);
  for(const a of input?[...shards,input]:shards)
    assert(isAbsolute(a.file)&&/^[0-9a-f]{64}$/i.test(a.sha256),'Expected absolute pinned inputs');
  const [{device:d,helpers=[]}]=stages;
  assert(!helpers.length&&d.backend==='hip'&&['matrix','auto'].includes(d.path),'Expected one HIP matrix stage');
  assert.match(d.pci??'',/^[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]$/);
  assert(typeof d.product==='string'&&d.product.trim()&&!/[\r\n]/.test(d.product));
  integer(d.index);integer(d.budget_mib,1);
  return d;
}

function times(values,full){
  const sorted=values.slice(0,full).sort((a,b)=>a-b);
  const middle=Math.floor(full/2);
  const sum=a=>integer(a.reduce((s,x)=>s+x,0));
  return {tiles:values.length,fullTiles:full,sumNs:sum(values),fullSumNs:sum(sorted),
    fullMedianNs:full?(sorted[middle]+sorted[full-1-middle])/2:null};
}

// Reject missing, duplicate and out-of-order tile or pass records.
export function audit(log,plan,profile,digest,requirePack=false){
  const [{device:d,first,end}]=plan.stages;
  const rows=plan.tokens.length,width=plan.tile,full=Math.floor(rows/width);
  const segment=[[],[]],lines=[];
  let pass=0,pos=0;
  for(const line of log.split(/\r?\n/)){
    if(line.startsWith('segment_ns,')){
      const [,p,at,ns,...extra]=line.split(',');
      assert(pass<2&&pos<rows&&!extra.length&&p===String(pass)&&at===String(pos),'Unexpected tile');
      segment[pass].push(integer(ns,1));
      pos+=width;
    }else if(line.startsWith('pass_sha256,')){
      assert(pass<2&&pos>=rows&&line==='pass_sha256,'+pass+','+digest,'Wrong pass digest or incomplete pass');
      pass++;pos=0;
    }else if(line.startsWith('verified_replay,')){
      assert.equal(pass,2);lines.push(line);
    }else lines.push(line);
  }
  assert.equal(pass,2);
  const tagged=tag=>lines.filter(line=>line.startsWith(tag+','));
  const one=tag=>{const a=tagged(tag);assert.equal(a.length,1,'Expected one '+tag);return a[0];};
  assert.equal(one('verified_replay'),'verified_replay,'+rows+','+(plan.logits?'cpu_head':'gpu_residuals'));
  assert.deepEqual(tagged('rust_gfx1201'),profile==='off'?[]:['rust_gfx1201,'+profile]);
  const packLine='rust_gfx1201_kernel,amd_expert_pack';
  const packHits=tagged('rust_gfx1201_kernel').filter(line=>line.split(',')[1]==='amd_expert_pack');
  assert(packHits.every(line=>line===packLine),'Invalid expert pack dispatch');
  assert(packHits.length<=1&&(!packHits.length||packs(profile)),'Unexpected expert pack dispatch');
  assert(!requirePack||!packs(profile)||packHits.length===1,'Missing expert pack dispatch');
  assert.equal(one('rust_gpu'),['rust_gpu','hip',d.index,d.product].join(','));
  assert.equal(one('matrix_path'),'matrix_path,amd-wmma-s8,64,128');
  if(d.path==='auto')assert.equal(one('native_policy'),'native_policy,auto,gfx1201,matrix');
  const cards=lines.filter(line=>line.startsWith('HIP '));
  assert.equal(cards.length,1);
  const card=/^HIP (\d+) device=(\d+) (.+) target=gfx1201 wave=32 available_bytes=(\d+)$/.exec(cards[0]);
  assert(card&&card[2]===String(d.index)&&card[3]===d.product,'Expected the requested gfx1201 card');
  const stage=/^native_rust_segment,(\d+),(\d+),dispatches,(\d+),device_bytes,(\d+)$/.exec(one('native_rust_segment'));
  assert(stage&&+stage[1]===first&&+stage[2]===end-1&&+stage[3]>0);
  const load=one('stage_load_ns').split(',').slice(1).map(n=>integer(n));
  assert.equal(load.length,3);
  const readyNs=integer(one('admission_and_load_ns').slice('admission_and_load_ns,'.length),1);
  assert(readyNs>=load.reduce((s,n)=>s+n,0));
  return {hip:card[1],dispatches:+stage[3],deviceBytes:+stage[4],readyNs,expertPack:packHits.length===1,
    stageNs:{open:load[0],submit:load[1],drain:load[2]},first:times(segment[0],full),warm:times(segment[1],full)};
}

function cpu(){
  const t=read('/proc/stat').split('\n',1)[0].split(/\s+/).slice(1,9).map(Number);
  return [t[3],t.reduce((a,b)=>a+b,0)];
}
function busy([i,t],[j,u]){
  return u>t&&j>=i&&j-i<=u-t?100*(1-(j-i)/(u-t)):null;
}
const noisy=pct=>pct===null||pct>20;
const sensor=(d,key)=>read('/sys/bus/pci/devices/'+d.pci+'/'+key);
const gpuBusy=d=>integer(sensor(d,'gpu_busy_percent'),0,100);

async function quiet(d,wait){
  assert.equal(sensor(d,'vendor'),'0x1002','Expected AMD PCI vendor');
  const until=Date.now()+wait*1000;
  do{
    const start=cpu(),gpu=gpuBusy(d);
    await sleep(1000);
    const cpuPct=busy(start,cpu()),gpuPct=Math.max(gpu,gpuBusy(d));
    const free=integer(sensor(d,'mem_info_vram_total'),1)-integer(sensor(d,'mem_info_vram_used'));
    if(!noisy(cpuPct)&&!noisy(gpuPct)&&free>=(d.budget_mib+2048)*2**20)return {cpuPct,gpuPct,free};
  }while(Date.now()<until);
  throw Error('CPU or GPU busy, or inadequate free VRAM. No worker launched for this trial.');
}

// Compare actual bytes in bounded memory, independently of the worker digests.
async function hash(file,reference){
  const h=createHash('sha256');
  const fd=reference?openSync(reference,'r'):null;
  const buffer=Buffer.alloc(1<<20);
  try{
    for await(const chunk of createReadStream(file,{highWaterMark:buffer.length})){
      if(fd!==null){
        const n=readSync(fd,buffer,0,chunk.length,null);
        assert(n===chunk.length&&buffer.subarray(0,n).equals(chunk),'Output bytes differ from off');
      }
      h.update(chunk);
    }
    return h.digest('hex');
  }finally{if(fd!==null)closeSync(fd);}
}

async function trial(worker,dir,plan,profile,wait,baseline,requirePack){
  const d=plan.stages[0].device;
  const file=join(dir,'output.f32'),config=join(dir,'plan.json'),log=join(dir,'worker.log');
  mkdirSync(dir,{mode:0o700});
  save(config,plan);
  const before=await quiet(d,wait);
  const fd=openSync(log,'wx',0o600);
  const samples=[],start=cpu();
  let last=start;
  // GPU utilization includes our own work. Monitor it but never infer
  // exclusivity or contention from a busy GPU while the worker is alive.
  const timer=setInterval(()=>{
    try{
      const next=cpu();
      samples.push({cpuPct:busy(last,next),gpuPct:gpuBusy(d)});
      last=next;
    }catch{samples.push({cpuPct:null,gpuPct:null});}
  },1000);
  try{
    const child=spawn(worker,['run',config,file],{stdio:['ignore',fd,fd],
      env:{...process.env,MOENET_GFX1201:profile}});
    const [code,signal]=await once(child,'close');
    assert(code===0&&!signal,'Worker failed, inspect '+log);
  }finally{clearInterval(timer);closeSync(fd);}
  const cpuPct=busy(start,cpu()),noise=noisy(cpuPct)||samples.some(s=>noisy(s.cpuPct)||s.gpuPct===null);
  save(join(dir,'load.json'),{before,samples,cpuPct,noise});
  const words=plan.logits?262144:3*(plan.family==='nano'?3072:5632);
  assert.equal(statSync(file).size,plan.tokens.length*words*4,'Wrong result length');
  const sha256=await hash(file,baseline);
  const result={profile,width:plan.tile,sha256,before,cpuPct,noise,...audit(read(log),plan,profile,sha256,requirePack)};
  save(join(dir,'trial.json'),result);
  return {file,result};
}

async function main(){
  assert(process.platform==='linux'&&+process.versions.node.split('.')[0]>=22,'Requires Linux and Node 22+');
  const v=options(process.argv.slice(2)),worker=resolve(v.worker),out=resolve(v.out);
  const plan=JSON.parse(read(v.plan)),device=validate(plan);
  const widths=v.widths??[plan.tile];
  mkdirSync(out,{mode:0o700});
  const runs=[];
  let baseline;
  for(let start=1;start<=v.starts;start++){
    const order=start%2?v.profiles:[...v.profiles].reverse();
    for(const tile of widths)for(const profile of order){
      const label=[start,tile,profile].join('-');
      const {file,result}=await trial(worker,join(out,label),{...plan,tile},profile,v.wait,baseline,v['require-pack']);
      baseline??=file;
      assert.equal(result.sha256,runs[0]?.sha256??result.sha256);
      runs.push({start,...result});
      console.log(JSON.stringify({start,...result}));
    }
  }
  save(join(out,'summary.json'),{kernel:release(),workerSha256:await hash(worker),planSha256:await hash(v.plan),
    device,rows:plan.tokens.length,kind:plan.logits?'cpu_head':'gpu_residuals',noise:runs.some(r=>r.noise),runs});
}

if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url))await main();
