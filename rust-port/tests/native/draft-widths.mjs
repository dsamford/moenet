// Native CUDA Nano MTP. Use an operator-approved idle RTX 5090.
// node rust-port/tests/native/draft-widths.mjs --id widths-01 --runner <moenet-gpu.exe>
// --sparse changes 275 to 2067 tokens. --dry pins adapter files and renders
// the input without launching a device or opening the large checkpoint.
// The pinned native-q8 oracle needs a proposal after every commit. It rolls
// back each extra proposal, so score only the common decisions. Do not
// compare elapsed time against that unequal amount of work.
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {closeSync,mkdirSync,openSync,readFileSync,readdirSync,readSync,realpathSync,writeFileSync} from 'node:fs';
import {cpus,freemem} from 'node:os';
import {isAbsolute,join} from 'node:path';
import {setTimeout as sleep} from 'node:timers/promises';
import {fileURLToPath} from 'node:url';
import {parseArgs} from 'node:util';

const root=fileURLToPath(new URL('../../../',import.meta.url));
const pins={
  'ggml-base.dll':'a788b24a06c7835f61446131aa025a79807a6c4fad47591712194e0e03cfb85c',
  'ggml.dll':'71e070ff90b12fccf89b3774fd16aed8f3fe076be08ab107e237e68d0bbfb584',
  'llama.dll':'afde9cb315391702a933fecbe2f73f208b2db4f00844e04ce41a4942b70f49f4',
  'ggml-cpu.dll':'c4a3113394d941d2b3329adc032d97330de1e600cc1d35aa1c5287f784e43c04',
  'ggml-cuda.dll':'ebb792f93ad9d2156398f1d12f0cb0c98fbf02bfa51d7acb85b68b1ebbdb7770',
  'oracle.exe':'58bef0b31fc3f22497917486415d331b87f5849ae4c70d56d4529277ad812636',
};
const digest=x=>createHash('sha256').update(x).digest('hex');
function hashFile(path){
  const hash=createHash('sha256'),buf=Buffer.alloc(4<<20),fd=openSync(path,'r');
  try{
    for(;;){
      const n=readSync(fd,buf);
      if(!n)return hash.digest('hex');
      hash.update(buf.subarray(0,n));
    }
  }finally{closeSync(fd)}
}
const width=3072,vocab=262144,widths=[16,64,128,256];
const token=i=>(177*i+41)%vocab;
const state=k=>((k*17+23)%2039-1019)/512;
function schedule(prompt,rows,oracle=false){
  const result=[];
  for(let start=0;start<prompt;start+=rows){
    const end=Math.min(prompt,start+rows);
    result.push({start,end,depth:end===prompt?7:oracle?1:0});
  }
  result.push({start:prompt,end:prompt+1,depth:3,verify:true});
  return result;
}
function request({start,end,depth,verify}){
  const states=Array.from({length:width*(end-start)},(_,k)=>state(width*start+k));
  // A one-row target decision confirms exactly pending and replaces the
  // entire speculative suffix without depending on either model's guess.
  if(verify)return {position:start,target:[token(end)],states,depth};
  return {tokens:Array.from({length:end-start},(_,i)=>token(start+i)),states,pending:token(end),depth};
}
function oracleInput(steps){
  const data=Buffer.alloc(4*(1+3*steps.length+steps.at(-1).end*(1+width)));
  let off=data.writeUInt32LE(steps.length);
  for(const {start,end,depth} of steps){
    assert(end-start<=16&&depth>=1&&depth<=7&&end+depth<=4096);
    for(const x of [end-start,depth,token(end)])off=data.writeUInt32LE(x,off);
    for(let i=start;i<end;i++)off=data.writeUInt32LE(token(i),off);
    for(let i=start*width;i<end*width;i++)off=data.writeFloatLE(state(i),off);
  }
  assert.equal(off,data.length);
  return data;
}
function oracleOutput(steps,data){
  let off=0;
  const records=steps.map(({end,depth})=>{
    const tokens=[],gaps=[],hidden=[];
    for(let j=0;j<depth;j++){
      tokens.push(data.readUInt32LE(off));gaps.push(data.readUInt32LE(off+4));
      off+=8;
      hidden.push(data.subarray(off,off+4*width));
      off+=4*width;
    }
    assert(tokens.every(x=>x<vocab)&&gaps.every(x=>x<=100000));
    return {position:end,tokens,gaps,stateSha256:digest(Buffer.concat(hidden))};
  });
  assert.equal(off,data.length);
  return records.slice(-2);
}
function rustOutput(steps,stdout){
  const records=stdout.trim().split(/\r?\n/).map(s=>JSON.parse(s));
  assert.equal(records.length,steps.length);
  let roundNs=0;
  for(const [i,r] of records.entries()){
    const {end,depth,verify}=steps[i];
    assert.equal(r.position,end);
    assert.deepEqual(r.emitted,verify?[token(end)]:undefined);
    assert.equal(r.tokens.length,depth);assert.equal(r.gaps.length,depth);
    assert(r.tokens.every(x=>Number.isSafeInteger(x)&&x>=0&&x<vocab));
    assert(r.gaps.every(x=>Number.isSafeInteger(x)&&x>=0&&x<=100000));
    assert(Number.isSafeInteger(r.timing_ns)&&r.timing_ns>0);
    assert.match(r.sha256,/^[a-f0-9]{64}$/);
    assert.match(r.stateSha256,/^[a-f0-9]{64}$/);
    if(depth===0){
      assert.equal(r.sha256,digest(''));
      assert.equal(r.stateSha256,digest(''));
    }
    roundNs+=r.timing_ns;
    delete r.timing_ns;
  }
  return {roundNs,final:records.slice(-2)};
}
function compare(actual,expected){
  return actual.map((a,i)=>{
    const ref=expected[i];
    assert.equal(a.position,ref.position);
    assert.equal(a.tokens.length,ref.tokens.length);
    const matches=key=>a[key].filter((x,j)=>x===ref[key][j]).length;
    return {position:a.position,proposed:a.tokens.length,tokens:matches('tokens'),gaps:matches('gaps'),
      states:a.stateSha256===ref.stateSha256};
  });
}
function sample(){
  return cpus().reduce(([idle,n],{times:t})=>[idle+t.idle,n+t.user+t.sys+t.idle+t.nice+t.irq],[0,0]);
}
function usage([i,n]){
  const [j,m]=sample();assert(m>n);
  return Math.round(1000*(1-(j-i)/(m-n)))/10;
}
function selfTest(){
  const prompt=275,steps=schedule(prompt,16,true),data=oracleInput(steps);
  assert.equal(data.readUInt32LE(0),steps.length);
  let offset=4;
  for(const s of steps){
    assert.equal(data.readUInt32LE(offset),s.end-s.start);
    offset+=12;
    for(let i=s.start;i<s.end;i++,offset+=4)assert.equal(data.readUInt32LE(offset),token(i));
    for(let k=s.start*width;k<s.end*width;k++,offset+=4)assert.equal(data.readFloatLE(offset),state(k));
  }
  assert.equal(offset,data.length);
  const output=Buffer.alloc(steps.reduce((s,r)=>s+r.depth*(8+4*width),0));
  const control=oracleOutput(steps,output);
  assert.throws(()=>oracleOutput(steps,output.subarray(1)));
  for(const rows of widths){
    const rust=schedule(prompt,rows);
    const messages=rust.map(request);
    assert.deepEqual(messages.slice(0,-1).flatMap(x=>x.tokens),Array.from({length:prompt},(_,i)=>token(i)));
    let k=0;
    for(const r of messages)for(const x of r.states)assert.equal(x,state(k++));
    assert.equal(k,(prompt+1)*width);
    const results=rust.map(({end,depth,verify})=>JSON.stringify({tokens:Array(depth).fill(0),
      gaps:Array(depth).fill(0),position:end,sha256:digest(''),stateSha256:digest(Buffer.alloc(depth*width*4)),
      timing_ns:1,emitted:verify?[token(end)]:undefined}));
    const parsed=rustOutput(rust,results.join('\n'));
    assert.deepEqual(compare(parsed.final,control).map(r=>r.tokens),[7,3]);
    assert(compare(parsed.final,control).every(r=>r.states));
    parsed.final[0].gaps[0]=1;
    assert.equal(compare(parsed.final,control)[0].gaps,6);
    assert.throws(()=>rustOutput(rust,results.slice(0,-1).join('\n')));
  }
  console.log('Passed Nano fixture, frame, oracle and verification checks.');
}

async function main(){
  const {values:v}=parseArgs({options:{
    'native-graph':{type:'boolean'},id:{type:'string'},runner:{type:'string'},template:{type:'string'},oracle:{type:'string'},
    'max-cpu-pct':{type:'string'},wait:{type:'string'},sparse:{type:'boolean'},dry:{type:'boolean'},
    'self-test':{type:'boolean'},
  }});
  if(v['self-test'])return selfTest();
  assert.equal(process.platform,'win32');
  assert(!v.sparse||v['native-graph'],'sparse attention requires --native-graph, fork_native_q8 ends at 2048');
  const prompt=v.sparse?2067:275;
  const maxCpu=Number(v['max-cpu-pct']??20),wait=Number(v.wait??30);
  assert(maxCpu>0&&maxCpu<=100&&Number.isInteger(wait)&&wait>=0&&wait<=3600);
  const dir=realpathSync(v.oracle??join(root,'.cache/rust-pt16/mtp-native'));
  assert.deepEqual(readdirSync(dir).filter(x=>/\.dll$/i.test(x)).sort(),
    Object.keys(pins).filter(x=>x.endsWith('.dll')).sort(),'Unexpected DLL search candidate');
  for(const [name,pin] of Object.entries(pins))assert.equal(hashFile(join(dir,name)),pin,'Unpinned '+name);
  const template=v.template??join(root,'results/local/pt16-nano-trial/direct.plan.json');
  const {family,checkpoint,device}=JSON.parse(readFileSync(template,'utf8').replace(/^\uFEFF/,''));
  assert.equal(family,'nano');
  assert(v['native-graph']||device.path==='direct','fork_native_q8 requires a direct CUDA plan');
  assert(isAbsolute(checkpoint),'Expected an absolute checkpoint path');
  assert(device.backend==='cuda'&&device.index===0&&device.product==='NVIDIA GeForce RTX 5090');
  assert(['direct','matrix'].includes(device.path)&&Number.isSafeInteger(device.budget_mib)&&device.budget_mib>0);
  assert.match(device.pci,/^[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]$/);
  const steps=schedule(prompt,16,true),input=oracleInput(steps);
  if(v.dry){console.log('Verified oracle binaries and Nano fixture',prompt,digest(input));return}
  assert(/^[a-zA-Z0-9_-]{1,60}$/.test(v.id??''));
  const runner=realpathSync(v.runner);
  const out=join(root,'results/local',v.id);
  mkdirSync(out,{mode:0o700});
  const write=(file,data)=>{const path=join(out,file);writeFileSync(path,data,{flag:'wx'});return path};
  assert.equal(hashFile(checkpoint),'36ce093d088dd22895b633231b15a126de621ebe18b4b9d68d5d222734b51b19');
  const {SystemRoot,TEMP,TMP,USERPROFILE,LOCALAPPDATA}=process.env;
  const system=join(SystemRoot,'System32');
  const base={SystemRoot,TEMP,TMP,USERPROFILE,LOCALAPPDATA,PATH:system};
  const report={prompt,device,oracle:pins['oracle.exe'],runner:hashFile(runner),fixture:digest(input),
    forkNativeQ8:!v['native-graph'],discardedOracleProposals:steps.length-2,contested:false,samples:[],rust:[]};
  async function trial(label,exe,args,cwd,env,stdin){
    let reading;
    for(let i=0;i<=wait;i++){
      const before=sample();await sleep(1000);
      const cpu=usage(before);
      const smi=spawnSync(join(system,'nvidia-smi.exe'),['--query-gpu=pci.bus_id,memory.free,utilization.gpu,driver_version',
        '--format=csv,noheader,nounits'],{windowsHide:true,encoding:'utf8'});
      assert.equal(smi.status,0);
      const samples=smi.stdout.trim().split(/\r?\n/).map(l=>l.split(',').map(x=>x.trim()))
        .filter(([bus])=>bus.toLowerCase().replace(/^0000(?=[0-9a-f]{4}:)/,'')===device.pci);
      assert.equal(samples.length,1);
      const [,free,gpu,driver]=samples[0];
      if(cpu<=maxCpu&&/^\d+$/.test(gpu)&&Number(gpu)<=20&&Number(free)>=device.budget_mib+2048&&freemem()>=2**31){
        reading={label,cpu,gpu:Number(gpu),freeMiB:Number(free),driver};break;
      }
    }
    assert(reading,'Machine busy or insufficient headroom');
    const start=sample();
    const r=spawnSync(exe,args,{env,cwd,windowsHide:true,maxBuffer:32<<20,input:stdin});
    reading.meanCpu=usage(start);
    report.contested ||= Math.max(reading.cpu,reading.meanCpu)>20;
    report.samples.push(reading);
    if(r.error)throw r.error;
    write(label+'.log',r.stderr);
    write(label+'.output',r.stdout);
    assert.equal(r.status,0,'Inspect '+label+'.log');
    return r;
  }
  const oracle=await trial('oracle',join(dir,'oracle.exe'),[checkpoint,join(dir,'ggml-cpu.dll'),
    join(dir,'ggml-cuda.dll'),String(width)],dir,{...base,MOENET_STRICT_GPU:'CUDA0',
    MOENET_COORDINATOR_PCI:device.pci,MOENET_CUDA_DRAFT:'native-q8'},input);
  const proposals=steps.length-2+10;
  const evidence=oracle.stderr.toString().split(/\r?\n/);
  assert(evidence.some(l=>/^MOENET_GPU_GUARD 1 CUDA0 [1-9]\d* 0$/.test(l)),'Missing CUDA placement guard');
  assert.deepEqual(evidence.filter(l=>l.startsWith('native-q8,')),
    ['native-q8,input_rows,'+(prompt+1+proposals)+',output_rows,'+proposals]);
  report.reference=oracleOutput(steps,oracle.stdout);
  let control;
  for(const rows of widths){
    const tag='rust-'+rows;
    const plan=write(tag+'.json',JSON.stringify({family,checkpoint,device,pipeline:rows/16,state_digest:true,fork_native_q8:report.forkNativeQ8,rounds:[]}));
    const work=schedule(prompt,rows),env={...base};
    if(rows>16)env.MOENET_COORDINATOR_ROWS=String(rows);
    const req=work.map(s=>JSON.stringify(request(s))+'\n').join('');
    const r=await trial(tag,runner,['draft-serve',plan],out,env,req);
    const lines=r.stderr.toString().split(/\r?\n/);
    assert(lines.includes('rust_gpu,cuda,0,'+device.product));
    assert.deepEqual(lines.filter(l=>l.startsWith('draft_prefill,')),rows>16?['draft_prefill,rows,'+rows+',frame,16']:[]);
    assert.deepEqual(lines.filter(l=>l.startsWith('matrix_path,')),device.path==='matrix'?['matrix_path,cuda-imma-s8,64,128']:[]);
    const result=rustOutput(work,r.stdout.toString());
    control??=result.final;
    const sameRust=JSON.stringify(result.final)===JSON.stringify(control);
    const matches=compare(result.final,report.reference);
    report.rust.push({rows,...result,sameRust,matches});
    console.log(tag,'same Rust outputs',sameRust,'round ns',result.roundNs,'fork agreement',JSON.stringify(matches));
  }
  report.widthsExact=report.rust.every(t=>t.sameRust);
  report.forkChoicesExact=report.rust.every(t=>t.matches.every(m=>m.tokens===m.proposed&&m.gaps===m.proposed));
  report.forkStatesExact=report.rust.every(t=>t.matches.every(m=>m.states));
  write('summary.json',JSON.stringify(report,null,2)+'\n');
  if(!report.widthsExact||!report.forkChoicesExact||!report.forkStatesExact)process.exitCode=2;
}
await main();
