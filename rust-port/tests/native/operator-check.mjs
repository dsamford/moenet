// Run the device binaries with the same complete inputs that were byte-compared
// to the unchanged fork. Never allow a changed fixture to bless a result.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {spawnSync} from 'node:child_process';
import {closeSync,mkdirSync,openSync,readFileSync,readSync,realpathSync,statfsSync,statSync,unlinkSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {cpus} from 'node:os';
import {parseArgs} from 'node:util';
import {setTimeout as sleep} from 'node:timers/promises';
import {timings} from '../grouped-bench.mjs';
import {awaitCudaSlot,dispatch,checkNativeTile,checkAutomatic} from './dispatch.mjs';

const {source,vectors}=JSON.parse(readFileSync(new URL('vectors.json',import.meta.url),'utf8'));
const pciPattern=/^[\da-f]{4}:[\da-f]{2}:[\da-f]{2}\.[0-7]$/i;
const sha=bytes=>createHash('sha256').update(bytes).digest('hex');
const latent=({family})=>family==='nano'?768:1536;
const labelOf=({family,dtype,rows,used,experts})=>[family,dtype,rows,used,experts].join('-');

function readProducts(dir,item,expected){
  const file=join(dir,labelOf(item)+'.f32'), size=item.rows*item.used*latent(item)*4;
  assert.equal(statSync(file).size,size,'Wrong product file length');
  const bytes=readFileSync(file);
  assert.equal(bytes.length,size);
  assert.equal(sha(bytes),expected,'Wrong product file digest');
  for(let i=0;i<size;i+=4)assert(Number.isFinite(bytes.readFloatLE(i)),'Nonfinite product');
  return bytes;
}

// Recompute both bounds from the downloaded products independently of the worker.
export function numericalGate(actual,reference,width){
  assert(actual.length>0&&actual.length===reference.length&&Number.isSafeInteger(width)&&
    width>0&&actual.length%(width*4)===0,'Wrong product shape');
  let max_abs=0,max_relative_l2=0;
  for(let start=0;start<actual.length;start+=width*4){
    let norm=0,error=0;
    for(let i=start;i<start+width*4;i+=4){
      const x=actual.readFloatLE(i), y=reference.readFloatLE(i);
      assert(Number.isFinite(x)&&Number.isFinite(y),'Nonfinite product');
      const diff=x-y;
      max_abs=Math.max(max_abs,Math.abs(diff));
      error+=diff*diff;
      norm+=y*y;
    }
    if(error!==0)max_relative_l2=Math.max(max_relative_l2,Math.sqrt(error/norm));
  }
  assert(max_abs<=1e-3&&max_relative_l2<=1e-5,
    'Failed MXFP4 gate, max_abs='+max_abs+' max_relative_l2='+max_relative_l2);
  return {max_abs,max_relative_l2};
}

export function checkPrior(prior,item,current,dir,bytes){
  const {execution:now,digest}=current,label=labelOf(item);
  assert(prior.complete===true&&prior.rustGpu===true&&prior.backend===now.backend&&
    prior.results.length===prior.expected,'Require a complete prior Rust report for this backend');
  const matches=prior.results.filter(row=>row.label===label);
  assert.equal(matches.length,1,'Require exactly one prior result for '+label);
  const [{execution:old,digest:previous,exact}]=matches;
  assert(typeof now.pci==='string'&&pciPattern.test(now.pci),'A PCI address is required for --same-card');
  for(const key of ['backend','product','pci'])assert.equal(old[key],now[key],'Different GPU '+key);
  for(const key of ['family','dtype','rows','used','experts','fixture'])assert.equal(old[key],item[key],
    'Different prior fixture '+key);
  assert.equal(old.source,source);
  assert.equal(old.expected,item.result);
  assert.equal(exact,previous===item.result);
  assert.equal(old.exact,exact);
  assert.equal(previous,old.result);
  assert.equal(digest,previous,'Same-card digest mismatch for '+label);
  assert(bytes.equals(readProducts(dir,item,previous)),'Same-card products differ for '+label);
}

// The worker counts the initial run plus every replay. Each fusion removes
// one launch per run, even when the projections span multiple weight banks.
export function projectionBanks(actual,stderr){
  const {backend,architecture,selected,family,dtype,batch_rows:rows,dispatches,repeats,experts}=actual;
  const matrix=selected==='matrix',coded=dtype!=='f16';
  // Old unfused controls report neither field. Never accept a partial record.
  const {group_pack:group,expert_pack:pack}=actual;
  assert((group===undefined&&pack===undefined)||(typeof group==='boolean'&&typeof pack==='boolean'),
    'Invalid Rust fusion fields');
  assert(!group||(matrix&&coded&&rows<=16),'Invalid group_pack path');
  const marker='rust_gfx1201_kernel,amd_expert_pack';
  const lines=stderr.split(/\r?\n/);
  assert.deepEqual(lines.filter(line=>line.startsWith(marker)),pack?[marker]:[],'Wrong expert_pack dispatch marker');
  if(pack){
    assert(backend==='hip'&&architecture==='gfx1201'&&matrix&&dtype==='mxfp4'
      &&stderr.includes(' target=gfx1201 wave=32 '),'Invalid expert_pack path');
  }
  // Wide direct FP16 launches split at the 32-bit global-ID limit.
  const jobs=rows*10;
  const projections=coded?2:(family==='nano'?[4096,768]:[7168,1536])
    .map(n=>Math.ceil(jobs/Math.floor(0xffffffff/256/(n/8)))).reduce((a,b)=>a+b);
  const overhead=(matrix?(rows>16?3:1):0)+(coded?2:0)-(group?1:0)-(pack?1:0);
  const banks=(dispatches/(repeats+1)-overhead)/projections;
  assert(Number.isSafeInteger(dispatches)&&Number.isInteger(banks)&&banks>=1&&banks<=experts,
    'Invalid Rust projection dispatch count');
  return banks;
}

async function main(){
const keys=['id','generator','runner','backend','path','device','dtype','family','rows','repeats','batch-rows',
  'mx-reference','same-card'];
const {values:v}=parseArgs({options:{
  ...Object.fromEntries(keys.map(k=>[k,{type:'string'}])),
  'rust-gpu':{type:'boolean'},
  wait:{type:'string',default:'0'},
}});
const rustGpu=v['rust-gpu'];
const {backend,path,id}=v, device=v.device??'0', repeats=Number(v.repeats??3);
assert(/^\d+$/.test(v.wait)&&Number(v.wait)<=3600&&(!Number(v.wait)||backend==='cuda'));
assert(Number(process.versions.node.split('.')[0])>=22);
assert(/^[a-zA-Z0-9_-]{1,60}$/.test(id??'') && /^\d{1,3}$/.test(device));
assert(Number.isInteger(repeats) && repeats>=1 && repeats<=1000);
const paths={cuda:['matrix','direct'],hip:['matrix','dot'],intel:['matrix','direct'],metal:['matrix','direct']};
const supported=rustGpu?['direct','matrix','auto']:paths[backend];
assert(Object.hasOwn(paths,backend)&&supported.includes(path),'Require an explicit native path');
const cases=vectors.filter(t=>(!v.family||t.family===v.family) &&
   (!v.dtype||v.dtype===t.dtype) && (!v.rows||Number(v.rows)===t.rows));
assert(cases.length>0,'No supported operator cases selected');
let mxDir,priorDir,prior,priorHash;
if(v['mx-reference']!==undefined){
  assert(v['mx-reference']&&rustGpu&&backend!=='cuda'&&cases.some(t=>t.dtype==='mxfp4'),
    '--mx-reference requires a non-CUDA Rust run including MXFP4');
  mxDir=realpathSync(v['mx-reference']);
}
if(v['same-card']!==undefined){
  assert(v['same-card']&&rustGpu,'--same-card requires a prior Rust report directory');
  priorDir=realpathSync(v['same-card']);
  const bytes=readFileSync(join(priorDir,'report.json'));
  prior=JSON.parse(bytes.toString('utf8'));
  priorHash=sha(bytes);
}
const width=Number(v['batch-rows']??0);
if(v['batch-rows']!==undefined)assert(rustGpu&&Number.isSafeInteger(width)&&width>0&&width<=4096&&
  cases.every(c=>width%c.rows===0),'Use whole fixture copies in the Rust worker, up to 4096 rows');
const generator=realpathSync(v.generator),runner=realpathSync(v.runner);
const root=fileURLToPath(new URL('../../../results/local/',import.meta.url));
mkdirSync(root,{recursive:true});
const out=join(root,id);
mkdirSync(out,{mode:0o700});
const disk=statfsSync(out);
assert(disk.bavail*disk.bsize>1024**3,'Need 1 GiB free for the largest fixture and raw output');
const trial=(file,args)=>{
  const result=spawnSync(file,args,{windowsHide:true,cwd:out,maxBuffer:8<<20,encoding:'utf8'});
  return result;
};
function hash(file){
  const fd=openSync(file,'r'), buf=Buffer.allocUnsafe(4<<20), h=createHash('sha256');
  try{ for (;;) {const n=readSync(fd,buf); if(!n)return h.digest('hex');h.update(buf.subarray(0,n));} }
  finally{closeSync(fd)}
}
function sample(){
  return cpus().reduce(([i,n],{times:t})=>[i+t.idle,n+t.user+t.sys+t.idle+t.nice],[0,0]);
}
// The segment worker reports its own launches. Verify the CLI, driver and
// file evidence independently. A matrix policy still uses FP32 accumulation
// for FP16 weights and must identify that kernel honestly.
function rustDispatch(item,stderr,digest,metrics){
  const prefix='rust_operator,';
  const records=stderr.split(/\r?\n/).filter(line=>line.startsWith(prefix));
  assert.equal(records.length,1,'Expected one Rust operator record');
  const actual=JSON.parse(records[0].slice(prefix.length));
  const {family,dtype,rows,used,experts,fixture,result}=item;
  const matrix=path==='matrix'||(path==='auto'&&actual.selected==='matrix'), coded=dtype!=='f16';
  if(path==='auto'){
    const selected=matrix?'matrix':'direct';
    assert.equal(actual.selected,selected);
    checkAutomatic(backend,actual.architecture,actual.selected,stderr);
  }
  const kernel=coded?(matrix?'matrix_project':'quant_project'):'float_project';
  const ordinal=Number(device);
  const expected={backend,path,device:ordinal,family,dtype,rows,used,experts,repeats,
    slots:10,kernel,source,fixture,result:digest,expected:result,exact:digest===result};
  Object.assign(expected,{selected:matrix?'matrix':'direct',batch_rows:width||rows,copies:width?width/rows:1});
  for(const [key,value] of Object.entries(expected))
    assert.equal(actual[key],value,'Wrong Rust operator field '+key);
  if(metrics){
    assert.equal(actual.status,digest===result?'exact':'numerical-only');
    for(const [key,value] of Object.entries(metrics)){
      const measured=actual.metrics[key];
      assert(Number.isFinite(measured)&&Math.abs(measured-value)<=value*1e-12,
        'Reported MXFP4 error differs from downloaded products for '+key);
    }
  }else assert.equal(digest,result,'Downloaded products differ from pinned control');
  checkNativeTile(backend,kernel,actual.matrix,stderr);
  assert.equal(typeof actual.product,'string');
  assert(actual.product.trim().length>0,'Missing GPU product');
  assert(actual.pci===null || pciPattern.test(actual.pci));
  const banks=projectionBanks(actual,stderr);
  if(backend==='cuda'){
    const card=/^cuda_device,(\d+),sm_(\d+),(.+)$/m.exec(stderr);
    assert(card && Number(card[1])===ordinal && Number(card[2])>=(matrix?80:61) &&
      card[3]===actual.product,'Unexpected CUDA driver or kernel capability');
    if(path==='auto'){
      assert.equal(actual.architecture,'sm_'+card[2]);
      assert.equal(matrix,Number(card[2])>=80);
      if(matrix){
        assert.equal(actual.cuda_tiles.length,3);
        assert(actual.cuda_tiles.every(n=>Number.isSafeInteger(n)&&n>=0));
        assert.equal(actual.cuda_tiles.reduce((a,b)=>a+b),coded?2*banks*(repeats+1):0);
      }
    }
  }else if(backend==='hip'){
    assert(stderr.includes(' device='+ordinal+' '+actual.product+' target='),'Missing HIP device');
  }else if(backend==='intel'){
    assert(stderr.includes('Intel GPU '+ordinal+' PCI=8086:') &&
      stderr.includes(' name='+actual.product+' driver='),'Missing Intel GPU');
  }else{
    assert(ordinal===0 && stderr.includes('GPU '+actual.product+', Apple10+='),'Missing Metal device');
  }
  return actual;
}
const busy=([i,t],[j,u])=>u>t?100*(1-(j-i)/(u-t)):null;
const report={backend,path,device,repeats,runner:hash(runner),generator:hash(generator),
  reference:'NVIDIA RTX 5090 fork products',expected:cases.length,complete:false,results:[]};
if(rustGpu)report.rustGpu=true;
if(mxDir)report.mxReference={max_abs:1e-3,max_relative_l2:1e-5};
if(priorDir)report.sameCard={report:priorHash};
const save=()=>writeFileSync(join(out,'report.json'),JSON.stringify(report,null,2)+'\n',{mode:0o600});
save();
for(const item of cases){
  const {family,dtype,rows,used,experts}=item;
  const shape=[rows,used,experts].map(String);
  const label=labelOf(item),input=join(out,label+'.bin'),output=join(out,label+'.f32');
  const mx=mxDir&&dtype==='mxfp4'?readProducts(mxDir,item,item.result):null;
  const x=trial(generator,['fixture',family,...shape,input,dtype]);
  assert(x.status===0 && hash(input)===item.fixture,'Fixture generation or digest failed');
  const a=sample();
  await sleep(1000);
  const gpuWaitSeconds=backend==='cuda'?await awaitCudaSlot(
    ()=>trial('nvidia-smi',['--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits']),
    Number(v.wait),sleep):0;
  const b=sample();
  const args=[family,path,...shape,String(repeats),input,output,device,dtype];
  if(width)args.push(String(width));
  if(mx)args.push('--mx-reference',mxDir);
  const y=trial(runner,rustGpu?['check',backend,...args]:args);
  const c=sample();
  writeFileSync(join(out,label+'.log'),(y.stdout??'')+'\n'+(y.stderr??''),{mode:0o600,flag:'wx'});
  assert.equal(y.status,0,label+' device execution failed, inspect local log');
  const digest=hash(output);
  const result={label,digest,exact:digest===item.result,gpuWaitSeconds,cpuBefore:busy(a,b),cpuDuring:busy(b,c),...timings(y.stdout,repeats)};
  const bytes=mx||priorDir?readProducts(out,item,digest):null;
  if(mx)result.metrics=numericalGate(bytes,mx,latent(item));
  result.execution=rustGpu?rustDispatch(item,y.stderr,digest,result.metrics):dispatch(report,item,y.stderr);
  if(priorDir){
    checkPrior(prior,item,result,priorDir,bytes);
    result.sameCardExact=true;
  }
  result.status=result.exact?'exact':mx?'numerical-only':'failed';
  report.results.push(result);
  save();
  console.log(label,result.status,result.metrics??'');
  // Only the fresh, locally generated fixture. Keep raw outputs for diagnosis.
  if(result.status==='failed')throw Error('Cross-device binary32 mismatch, qualification stopped');
  unlinkSync(input);
}
report.complete=true;
report.exact=report.results.every(r=>r.exact);
report.status=report.exact?'exact':'numerical-only';
if(priorDir)report.sameCard.exact=true;
save();
}

if(import.meta.main??(process.argv[1]&&realpathSync.native(process.argv[1])===realpathSync.native(fileURLToPath(import.meta.url))))await main();
