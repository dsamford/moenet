// Windows RTX 5090, authenticated Nano or Flash MXFP4, 16-row frames.
// See DEVICE-RESULTS.md for the isolated untouched e6b5e0e worker pins.
// node joined-bench.mjs --worker EXE --fork EXE --plans DIR --out DIR
//   --family both --layer flash-layer-01.gguf [--rows 512 --depth 128
//   --limit 1024 --warm 1 --starts 1 --wait 60 --single --diagnostic --local-slots --nano-layers DIR]
// --reuse OLD_OUT rechecks retained joined Rust evidence and reruns the fork.
// Diagnostics and reused trials never count as low-contention benchmarks.
import {LocalSlots} from './local-slots.mjs';
import {layerHashes} from '../../../runtime/wan/layer-hashes.mjs';
import assert from 'node:assert/strict';
import {spawn,spawnSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {mkdirSync,readFileSync,realpathSync,statSync,writeFileSync} from 'node:fs';
import {cpus,freemem} from 'node:os';
import {dirname,join,resolve} from 'node:path';
import {setTimeout as sleep} from 'node:timers/promises';
import {fileURLToPath} from 'node:url';
import {parseArgs} from 'node:util';
import {flashFiles,flashId} from '../../../runtime/wan/flash-model.mjs';
import {gpuModel} from '../../../runtime/wan/gpu-model.mjs';
import {checkFile} from '../../../runtime/wan/split.mjs';
import {forkFrames,checkCudaPeers,expertStage,rustDevice} from './segment-diff.mjs';

const hash=b=>createHash('sha256').update(b).digest('hex');
const read=p=>JSON.parse(readFileSync(p,'utf8').replace(/^\uFEFF/,''));
const write=(p,x)=>writeFileSync(p,typeof x==='string'||Buffer.isBuffer(x)?x:JSON.stringify(x,null,2),{flag:'wx',mode:0o600});
const cpu=()=>cpus().reduce(([i,t],x)=>[i+x.times.idle,t+Object.values(x.times).reduce((s,n)=>s+n,0)],[0,0]);
const load=([i,t],[j,u]=cpu())=>u>t?100*(1-(j-i)/(u-t)):null;
const busy=x=>!Number.isFinite(x)||x<0||x>20;

export function timings(text,{rows,depth,limit,warm},side){
  const lines=text.split(/\r?\n/).filter(l=>/^MOENET_GPU_(JOIN_ROWS|BATCH|SEGMENT)/.test(l));
  let i=0,id=1,cap=16;
  const take=(name,count)=>{
    const [key,...fields]=(lines[i++]??'').split(' ');
    assert.equal(key,'MOENET_GPU_'+name,'Missing or out-of-order '+name);
    assert.equal(fields.length,count);
    assert(fields.every(f=>/^\d+(?:\.\d+)?$/.test(f)&&Number(f)<=Number.MAX_SAFE_INTEGER),'Invalid '+name);
    return fields.map(Number);
  };
  if(side!=='fork'){
    [cap]=take('JOIN_ROWS',1);
    const max=side==='single'?16:Math.min(limit,1024,depth*8);
    assert(Number.isInteger(cap)&&cap>=16&&cap<=max&&!(cap&(cap-1)),'Invalid worker acknowledgement');
  }
  const requests=[];
  for(let request=0;request<=warm;request++){
    const widths={};
    let serviceMs=0,decodeMs=0,waitMs=0,queuedMs=0,joined=0;
    for(let p=0;p<rows;){
      let n=1,w=Math.min(16,rows-p),ms;
      if(cap>16){
        const [seq,count,width,service,decode,wait,queued]=take('BATCH',7);
        assert.equal(seq,id);
        assert(Number.isInteger(count)&&count>=1&&width<=cap&&p+width<=rows,'Invalid execution span');
        assert.equal(width,count===1?w:count*16,'Short frames cannot join');
        assert(service>=decode&&queued>=wait,'Inconsistent execution timing');
        n=count; w=width; ms=service;
        decodeMs+=decode; waitMs+=wait; queuedMs+=queued;
        if(n>1)joined++;
      }
      widths[w]=(widths[w]??0)+1;
      for(let k=0;k<n;k++){
        const [seq,pos,size,frameMs]=take('SEGMENT',4);
        assert.deepEqual([seq,pos,size],[id++,p,Math.min(16,rows-p)]);
        if(cap>16)assert(Math.abs(ms/n-frameMs)<=0.00101,'Inconsistent per-frame share');
        else ms=frameMs;
        p+=size;
      }
      serviceMs+=ms;
    }
    assert(serviceMs>0,'No measured service');
    requests.push({widths,serviceMs,joined,...(cap>16?{decodeMs,waitMs,queuedMs}:{})});
  }
  assert.equal(i,lines.length,'Unconsumed timing records');
  if(side==='joined'||side==='slots')assert(requests.some(r=>r.joined),'No worker joined any frames');
  return {cap,requests};
}

export function ready(header,flash,local=false){
  assert.equal(header.length,24);
  assert.deepEqual([0,4,8].map(i=>header.readUInt32LE(i)),[flash?0x34474452:0x33474452,flash?1:2,4096]);
  const flags=header.readUInt32LE(12);
  assert.equal(flags>>>8,(7<<8)|16,'Verification or frame width changed');
  assert.equal(flags&0xfb,local?128:0,'Unsupported worker flags or CPU fallback');
  return {flags,stateBytes:Number(header.readBigUInt64LE(16))};
}

export function contention({diagnostic,reuse},trial){
  return !!diagnostic||!!reuse||busy(trial.before.cpuPct)||busy(trial.before.gpuPct)||
    busy(trial.cpuPct)||busy(trial.loadCpuPct)||busy(trial.afterLoad?.gpuPct)||
    busy(trial.afterLoad?.cpuPct)||!trial.passes.length||trial.passes.some(p=>busy(p.cpuPct));
}

// Hashing a large checkpoint can outlast the quiet window. Sample again
// after startup without charging the pause to admission or GPU service.
export async function sample(device){
  const a=cpu();
  await sleep(1000);
  const cpuPct=load(a);
  const smi=spawnSync('nvidia-smi',['--query-gpu=pci.bus_id,memory.free,utilization.gpu,driver_version,name',
    '--format=csv,noheader,nounits'],{windowsHide:true,encoding:'utf8'});
  assert.equal(smi.status,0,'Cannot measure CUDA load');
  const cards=smi.stdout.trim().split(/\r?\n/).map(l=>l.split(',').map(x=>x.trim()));
  const card=cards.find(([pci])=>pci.toLowerCase().endsWith(device.pci));
  assert(card&&card[4]===device.product,'Wrong PCI device or product');
  const [,free,util,driver,product]=card;
  assert(/^\d+$/.test(free)&&/^\d+$/.test(util),'Missing GPU readings');
  return {cards,reading:{cpuPct,freeMiB:+free,gpuPct:+util,driver,product}};
}

export async function quiet(device,{wait,diagnostic},path){
  const until=Date.now()+wait*1000;
  for(;;){
    const {cards,reading}=await sample(device);
    if((diagnostic||!busy(reading.cpuPct))&&!busy(reading.gpuPct)&&
       reading.freeMiB>=device.budget_mib+2560&&freemem()>=2**31){
      checkCudaPeers(cards.map(c=>c.slice(0,3).join(',')).join('\n'),[device]);
      return reading;
    }
    if(Date.now()>=until){
      write(path+'.blocked.json',reading);
      throw Error('No low-contention window. Last sample '+JSON.stringify(reading));
    }
  }
}

// Keep the stream reader active while writing no more than depth frames ahead.
// A request starts only after every preceding response has been consumed.
export async function exchange(child,{flash,packed,depth,warm,device,confirm,localPlan},start){
  const it=child.stdout[Symbol.asyncIterator]();
  let chunk=Buffer.alloc(0);
  async function fill(buf){
    for(let n=0;n<buf.length;){
      if(!chunk.length){
        const x=await it.next();
        assert(!x.done,'Short worker response');
        chunk=x.value;
      }
      const k=chunk.copy(buf,n);
      n+=k;
      chunk=chunk.subarray(k);
    }
    return buf;
  }
  const words=ready(await fill(Buffer.alloc(24)),flash,!!localPlan);
  const readyMs=performance.now()-start.at,loadCpuPct=load(start.cpu);
  const afterLoad=device?(await sample(device)).reading:null;
  const ahead=confirm?await confirm():1;
  assert(ahead===1||ahead===depth);
  const frames=packed.length/2;
  const output=Buffer.allocUnsafe(packed.reduce((n,b,i)=>i%2?n+b.length:n,0));
  const passes=[];
  const slots=localPlan?new LocalSlots(localPlan,depth,packed[1].length):null;
  try{
  for(let pass=0;pass<=warm;pass++){
    const headers=Array.from({length:frames},(_,i)=>{
      const h=Buffer.from(packed[2*i]);
      h.writeUInt32LE(pass*frames+i+1,4);
      return h;
    });
    let sent=0,offset=0,submitMs=0,consumeMs=0,firstReplyMs;
    const before=cpu(),at=performance.now();
    for(let f=0;f<frames;f++){
      const sending=performance.now();
      while(sent<Math.min(f+ahead,frames)){
        if(sent>f&&(headers[sent].readUInt32LE(12)&0xffff)!==16)break;
        slots?.submit(headers[sent],packed[2*sent+1]);
        child.stdin.write(headers[sent]);
        if(!slots)child.stdin.write(packed[2*sent+1]);
        sent++;
      }
      submitMs+=performance.now()-sending;
      assert(headers[f].equals(await fill(Buffer.alloc(16))),'Reply header or order changed');
      const end=offset+packed[2*f+1].length;
      const receiving=performance.now();
      if(slots)slots.consume(headers[f],output.subarray(offset,end));
      else await fill(output.subarray(offset,end));
      consumeMs+=performance.now()-receiving;
      if(!f)firstReplyMs=performance.now()-at;
      offset=end;
    }
    const wallMs=performance.now()-at,cpuPct=load(before),digest=hash(output);
    if(pass)assert.equal(digest,passes[0].digest,'Resident reset changed residuals');
    passes.push({wallMs,cpuPct,digest,submitMs,consumeMs,firstReplyMs});
  }
  }finally{slots?.close();}
  child.stdin.end();
  assert(!chunk.length&&(await it.next()).done,'Trailing worker bytes');
  return {output,readyMs,loadCpuPct,afterLoad,...words,passes,transport:{fullFrameDepth:ahead,tailDepth:1}};
}

async function trial(config,side,base,planFile,plan,packed,index){
  const {stage:{device},shards,family}=plan;
  const flash=family==='flash',fork=side==='fork';
  const exe=fork?config.fork:config.worker;
  const meta={side,index,exeSha256:hash(readFileSync(exe)),planSha256:hash(readFileSync(planFile)),
    limit:config.limit,inputSha256:config.inputSha256};
  let report,output,log;
  if(config.reuse&&side==='joined'){
    const prior=join(config.reuse,family+'-'+index+'-'+side);
    report=read(prior+'.capture.json');
    assert.deepEqual(report.meta,meta,'Changed retained plan or binary');
    log=readFileSync(prior+'.log','utf8');
    output=readFileSync(prior+'.f32');
    assert.equal(output.length,config.rows*(flash?5632:3072)*3*4);
    assert.equal(report.passes.length,config.warm+1);
    const digest=hash(output);
    assert(report.passes.every(x=>x.digest===digest),'Retained output changed');
    report.reused=true;
    write(base+'.log',log);
  }else{
    const joinedControl=fork&&!!config['joined-control'];
    const args=fork?[flash?config.layer:shards[0].file,'Vulkan0','4',flash?'3':'3,4',...(!flash&&plan.layer_files?[shards[1].file]:[])]:['prefill',planFile];
    const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!/^(MOENET_|MNB_)/i.test(k)));
    env.MOENET_GPU_TIMING='1';
    if(fork)Object.assign(env,{
      ...(flash?{MNB_MODEL:flashId}:{}),...((flash||plan.layer_files)?{MOENET_LAYER_FILES:'1'}:{}),
      MNB_BACKEND:'cuda',MNB_DEVICE:String(device.index),MNB_PATH:'matrix',
      MOENET_STRICT_GPU:'Vulkan0',MOENET_CONTEXT:'4096',MOENET_GPU_ROWS:'16',MOENET_GPU_DRAFTS:'7',
    });
    if(joinedControl)env.MOENET_GPU_JOIN_ROWS=String(Math.min(config.limit,config.depth*8));
    else if(!fork)env.MOENET_GPU_JOIN_ROWS=side==='single'?'16':String(config.limit);
    const before=await quiet(device,config,base),start={cpu:cpu(),at:performance.now()};
    const child=spawn(exe,args,{cwd:config.out,env,windowsHide:true,timeout:1800000});
    const closed=new Promise(done=>child.on('close',done));
    let err;
    child.on('error',e=>{err=e;});
    child.stdin.on('error',e=>{err=e;});
    log='';
    child.stderr.setEncoding('utf8').on('data',s=>{log+=s;});
    const confirm=async()=>{
      if(side!=='joined'&&side!=='slots'&&!joinedControl)return 1;
      const deadline=Date.now()+5000;
      for(;;){
        const m=/^MOENET_GPU_JOIN_ROWS (\d+)\r?\n/m.exec(log);
        if(m){
          const n=Number(m[1]);
          assert(n>=16&&n<=Math.min(config.limit,config.depth*8)&&!(n&(n-1)),'Invalid join acknowledgement');
          return n>16?config.depth:1;
        }
        assert(Date.now()<deadline,'No join acknowledgement');
        await sleep(10);
      }
    };
    try{
      const result=await exchange(child,{flash,packed,depth:config.depth,warm:config.warm,device,confirm,localPlan:side==='slots'?planFile:null},start);
      const status=await closed;
      if(err)throw err;
      assert.equal(status,0,'Worker failed. Inspect private log');
      ({output,...report}=result);
      Object.assign(report,{meta,before,cpuPct:load(start.cpu)});
    }finally{
      if(child.exitCode===null&&child.signalCode===null)child.kill();
      await closed;
      write(base+'.log',log);
    }
  }
  write(base+'.f32',output);
  write(base+'.capture.json',report);
  if(fork)assert(log.includes(device.product+' (native cuda '+device.index+', path matrix)'),'Incorrect fork path');
  else{
    assert(log.split(/\r?\n/).includes('rust_gpu,cuda,'+device.index+','+device.product),'Incorrect Rust device');
    assert.match(log,/^native_policy,auto,sm_120,matrix\r?$/m);
    const windows=[...log.matchAll(/^prefill_window,rows,16,depth,(\d+),upgraded,true,device_bytes,(\d+)\r?$/gm)];
    assert.equal(windows.length,1,'No unique negotiated window');
    const [,depth,bytes]=windows[0];
    assert.equal(+depth,config.depth,'Window negotiation disagrees with host');
    assert(+bytes>0&&+bytes<=device.budget_mib*2**20,'Unexpected admission bytes');
    report.window={depth:+depth,bytes:+bytes};
    assert.match(log,new RegExp('^native_rust_segment,3,'+(plan.stage.end-1)+',dispatches,[1-9]\\d*,device_bytes,'+bytes+'\\r?$','m'));
  }
  report.telemetry=timings(log,config,fork&&config['joined-control']?'joined':side);
  assert.deepEqual(report.transport,{fullFrameDepth:report.telemetry.cap>16?config.depth:1,tailDepth:1});
  report.contested=contention(config,report);
  write(base+'.json',report);
  console.log(family,index,side,JSON.stringify({readyMs:report.readyMs,contested:report.contested,...report.telemetry}));
  return {report,output};
}

export function options(args){
  const string={type:'string'},flag={type:'boolean',default:false};
  const {values:v}=parseArgs({args,options:{worker:string,fork:string,plans:string,out:string,layer:string,
    family:string,rows:string,depth:string,limit:string,starts:string,warm:string,wait:string,
    single:flag,'joined-control':string,'local-slots':flag,'nano-layers':string,diagnostic:flag,reuse:string,'layer-files':flag}});
  for(const [key,n,min,max] of [['rows',512,32,4096],['depth',128,4,128],['limit',1024,32,1024],
    ['starts',1,1,20],['warm',1,0,50],['wait',60,0,3600]]){
    v[key]=Number(v[key]??n);
    assert(Number.isSafeInteger(v[key])&&v[key]>=min&&v[key]<=max,'Invalid --'+key);
  }
  assert(!(v.limit&(v.limit-1)),'Expected a power-of-two limit');
  v.family??='both';
  assert(['nano','flash','both'].includes(v.family));
  for(const k of ['worker','fork','plans','out',...(v.family==='nano'?[]:['layer'])])assert(v[k],'Missing --'+k);
  assert(!v['joined-control']||(!v.reuse&&!(v.depth&(v.depth-1))),'Joined fork needs a fresh run and power-of-two depth');
  assert(!v.reuse||(!v.single&&!v['local-slots']),'Reuse requires the two-way comparison');
  return v;
}

// One local card, no relay. The decoder and peer both offer 2,048 rows.
export function hostDepth(width,available,requested){
  const eightRows=(8*width*4+16+4096)*6;
  const depth=Math.min(requested,Math.floor(Math.min(available/16,2**31)/(2*eightRows)));
  assert(depth>=4,'Insufficient host memory for joined frames');
  return depth;
}

async function main(){
  const c=options(process.argv.slice(2));
  for(const key of ['worker','fork','plans','layer','reuse','nano-layers'])if(c[key])c[key]=realpathSync(c[key]);
  const pin=c['joined-control']?read(c['joined-control']):null;
  if(c['joined-control'])assert(['9397cfe923c1d0143fec4ec37766e7cfc48bf80d','03ee533955bb55d32d9f379b634e161b61318377'].includes(pin?.revision),'Unreviewed joined control');
  const control={revision:pin?.revision??'e6b5e0e78fbadefd2c0c0663e3e8bea7d0288e88',worker:hash(readFileSync(c.fork)),
    library:hash(readFileSync(join(dirname(c.fork),'moenet_cuda.dll')))};
  if(c['joined-control']){
    assert.deepEqual(control,pin,'Changed large-batches executable, library or revision');
  }else{
    assert.equal(control.worker,'09e9c95f9a7c5354a38f5938f86e2ece37d4fd97f126f5dd044c817e00213bf2');
    assert.equal(control.library,'e7c459237c48379b071909650d988eeffd028fa35d2966530d21f4c39b3d2db5');
  }
  c.out=resolve(c.out);
  mkdirSync(c.out,{mode:0o700});
  write(join(c.out,'settings.json'),{config:c,control});
  for(const family of c.family==='both'?['nano','flash']:[c.family]){
    const flash=family==='flash',width=3*(flash?5632:3072);
    const p=read(join(c.plans,family+'-eager.json'));
    assert.equal(p.family,family);
    const nanoLayers=!flash&&c['nano-layers'];
    const layered=flash?c['layer-files']:!!nanoLayers;
    const shards=nanoLayers?layerHashes.mxfp4.slice(0,2).map(([,sha256],i)=>({sha256,file:realpathSync(join(nanoLayers,'layer-0'+(i+1)+'.gguf'))})):layered?[{file:c.layer,sha256:'ab78ebd21d957dd7ecdc90a72f006e97524d3db17baf4c76ea9b95ce7f970ce8'}]:p.shards.map(s=>({...s,file:realpathSync(s.file)}));
    const pins=nanoLayers?layerHashes.mxfp4.slice(0,2).map(([bytes,sha256])=>({bytes,sha256})):layered?[{sha256:shards[0].sha256,bytes:6232566400}]:flash?flashFiles.slice(0,3):[gpuModel('mxfp4')];
    assert.deepEqual(shards.map(s=>[s.sha256,statSync(s.file).size]),pins.map(s=>[s.sha256,s.bytes]));
    const device=rustDevice(p.stages[0].device,'auto');
    assert(device.backend==='cuda'&&device.pci&&device.index===0&&device.product==='NVIDIA GeForce RTX 5090');
    const planFile=join(c.out,family+'-plan.json');
    const data=Buffer.alloc(c.rows*width*4);
    let state=0x98137;
    for(let i=0;i<data.length;i+=4){
      state=(Math.imul(state,1664525)+1013904223)>>>0;
      data.writeFloatLE(((state>>>16)-32768)/32768,i);
    }
    const packed=forkFrames(data,width,c.rows),inputSha256=hash(data);
    const available=Math.min(freemem(),process.availableMemory?.()??Infinity);
    const depth=hostDepth(width,available,c.depth);
    const plan={family,shards,...(layered?{layer_files:true}:{}),stage:expertStage(device,flash),capacity:4096,rows:16,rollback:7,
      prompt_tokens:c.rows,prefillWindowRows:2048,depth:c.depth,peers:[{v:1,rows:2048}],
      available_bytes:c.reuse?read(join(c.reuse,family+'-plan.json')).available_bytes:available};
    assert.equal(hostDepth(width,plan.available_bytes,c.depth),depth,'Retained host depth changed');
    write(planFile,plan);
    const slotPlan=join(c.out,family+'-slots.json');
    if(c['local-slots'])write(slotPlan,{...plan,local_slots:true});
    let checked=false;
    for(let i=0;i<c.starts;i++){
      const sides=[...(c['local-slots']?['slots']:[]),'joined',...(c.single?['single']:[]),'fork'];
      if(i%2)sides.reverse();
      let baseline;
      const reports=[];
      for(const side of sides){
        if(nanoLayers&&side==='fork'&&!checked){
          for(const [j,shard] of shards.entries())await checkFile(shard.file,pins[j].bytes,pins[j].sha256,Buffer.alloc(4<<20));
          checked=true;
        }
        if(flash&&side==='fork'&&!checked){
          await checkFile(c.layer,6232566400,'ab78ebd21d957dd7ecdc90a72f006e97524d3db17baf4c76ea9b95ce7f970ce8',Buffer.alloc(4<<20));
          checked=true;
        }
        const base=join(c.out,family+'-'+i+'-'+side);
        const {report,output}=await trial({...c,depth,inputSha256},side,base,side==='slots'?slotPlan:planFile,plan,packed,i);
        baseline??=output;
        assert(output.equals(baseline),'Residual bytes differ. Inspect private captures');
        reports.push(report);
      }
      const result={family,index:i,rows:c.rows,control,inputSha256,residualSha256:hash(baseline),
        words:baseline.length/4,contested:reports.some(t=>t.contested),exact:true,reports};
      write(join(c.out,family+'-'+i+'-comparison.json'),result);
      console.log(family,'matched',result.words,'residuals',result.residualSha256,result.contested?'contested':'low-contention');
    }
  }
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url))await main();
