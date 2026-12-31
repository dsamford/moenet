// Run the device binaries with the same complete inputs that were byte-compared
// to the unchanged fork. Never allow a changed fixture to bless a result.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {spawnSync} from 'node:child_process';
import {closeSync,mkdirSync,openSync,readFileSync,readSync,realpathSync,statfsSync,unlinkSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {cpus} from 'node:os';
import {parseArgs} from 'node:util';
import {setTimeout as sleep} from 'node:timers/promises';
import {timings} from '../grouped-bench.mjs';
import {awaitCudaSlot,dispatch,checkNativeTile,checkAutomatic} from './dispatch.mjs';

const {source,vectors}=JSON.parse(readFileSync(new URL('vectors.json',import.meta.url),'utf8'));
const keys=['id','generator','runner','backend','path','device','dtype','family','rows','repeats','batch-rows'];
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
function rustDispatch(item,stderr,digest){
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
    slots:10,kernel,source,fixture,result,expected:result,exact:true};
  if(width) Object.assign(expected,{batch_rows:width,copies:width/rows});
  for(const [key,value] of Object.entries(expected))
    assert.equal(actual[key],value,'Wrong Rust operator field '+key);
  assert.equal(digest,result,'Downloaded products differ from pinned control');
  checkNativeTile(backend,kernel,actual.matrix,stderr);
  assert.equal(typeof actual.product,'string');
  assert(actual.product.trim().length>0,'Missing GPU product');
  assert(actual.pci===null || /^[\da-f]{4}:[\da-f]{2}:[\da-f]{2}\.[0-7]$/i.test(actual.pci));
  // Each projection bank covers all jobs. Wide direct FP16 launches
  // split at the 32-bit global-ID limit. The up and down widths differ.
  const jobs=(width||rows)*10;
  const projections=coded?2:(family==='nano'?[4096,768]:[7168,1536])
    .map(n=>Math.ceil(jobs/Math.floor(0xffffffff/256/(n/8)))).reduce((a,b)=>a+b);
  const banks=(actual.dispatches/(repeats+1)-Number(matrix)*(width>16?3:1)-(coded?2:0))/projections;
  assert(Number.isSafeInteger(actual.dispatches) && Number.isInteger(banks) &&
    banks>=1 && banks<=experts,'Invalid Rust projection dispatch count');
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
const save=()=>writeFileSync(join(out,'report.json'),JSON.stringify(report,null,2)+'\n',{mode:0o600});
save();
for(const item of cases){
  const {family,dtype,rows,used,experts}=item;
  const shape=[rows,used,experts].map(String);
  const label=[family,dtype,...shape].join('-'),input=join(out,label+'.bin'),output=join(out,label+'.f32');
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
  const y=trial(runner,rustGpu?['check',backend,...args]:args);
  const c=sample();
  writeFileSync(join(out,label+'.log'),(y.stdout??'')+'\n'+(y.stderr??''),{mode:0o600,flag:'wx'});
  assert.equal(y.status,0,label+' device execution failed, inspect local log');
  const digest=hash(output);
  const result={label,digest,exact:digest===item.result,gpuWaitSeconds,cpuBefore:busy(a,b),cpuDuring:busy(b,c),...timings(y.stdout,repeats)};
  result.execution=rustGpu?rustDispatch(item,y.stderr,digest):dispatch(report,item,y.stderr);
  report.results.push(result);
  save();
  console.log(label,result.exact?'exact':'DIFFERS');
  // Only the fresh, locally generated fixture. Keep raw outputs for diagnosis.
  if(result.exact)unlinkSync(input);
  else throw Error('Cross-device binary32 mismatch, qualification stopped');
}
report.complete=true;
save();
