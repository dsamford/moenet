// Two independent Flash border workers on a single card, checked against
// an unsplit two-layer execution by the untouched native CUDA fork.
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {createHash} from 'node:crypto';
import {mkdirSync,readFileSync,realpathSync,writeFileSync} from 'node:fs';
import {cpus,freemem} from 'node:os';
import {dirname,join,resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {parseArgs} from 'node:util';
import {flashId} from '../../../runtime/wan/flash-model.mjs';
import {checkFile} from '../../../runtime/wan/split.mjs';
import {rustDevice} from './segment-diff.mjs';
import {sample,quiet,contention} from './joined-bench.mjs';

const sha=b=>createHash('sha256').update(b).digest('hex');
const read=f=>JSON.parse(readFileSync(f,'utf8').replace(/^\uFEFF/,''));
const save=(p,v)=>writeFileSync(p,typeof v==='string'||Buffer.isBuffer(v)?v:JSON.stringify(v,null,2),{flag:'wx',mode:0o600});
const cpu=()=>cpus().reduce(([i,t],x)=>[i+x.times.idle,t+Object.values(x.times).reduce((s,n)=>s+n,0)],[0,0]);
const load=([i,t],[j,u]=cpu())=>u>t?100*(1-(j-i)/(u-t)):null;
const stride=5632*3*4;
const layoutPin='77f18527a223e373a93b3a8cf8c90fe5cc2a625545c573fa041f38d14537924a';
const held=Array.from({length:128},(_,i)=>4*i);
const route=sha(JSON.stringify({layoutPin,held,layer:2,padding:'bucket16'}));

export function checkBorder(h,id,pos,rows){
  assert.equal(h.length,48);
  assert.equal(h.toString('latin1',0,4),'MBL1');
  assert.deepEqual([h.readUInt32LE(8),h.readUInt32LE(12),h[16],h[17],h.readUInt16LE(18)],[id,pos,rows,10,2]);
  assert(h.subarray(22).every(x=>!x),'Expected one unbound native FP32 message');
  const products=h.readUInt16LE(20);
  assert(products<=rows*10);
  const slots=Math.min(rows*10,16*Math.max(1,Math.ceil(products/16)));
  const bytes=rows*60+4*Math.ceil(slots/2)+slots*1536*4;
  assert.equal(h.readUInt32LE(4),bytes);
  return {bytes,products};
}

export function checkJobs(body,rows,n){
  const jobs=rows*10,offset=jobs*6;
  let count=0;
  for(let i=0;i<jobs;i++){
    const expert=body.readUInt16LE(i*2);
    assert(expert<512&&(i%10===0||expert>body.readUInt16LE(i*2-2)));
    const weight=body.readFloatLE(2*jobs+4*i);
    assert(Number.isFinite(weight)&&weight>=0);
    if(expert%4===0)assert.equal(body.readUInt16LE(offset+2*count++),i);
  }
  assert.equal(n,count);
  const padded=4*Math.ceil(n/2);
  assert(body.subarray(offset+2*n,offset+padded).every(x=>!x));
  const end=offset+padded+n*1536*4;
  assert(end<=body.length&&body.subarray(end).every(x=>!x));
}

function channel(child){
  const stream=child.stdout[Symbol.asyncIterator]();
  let chunk=Buffer.alloc(0);
  return {
    async take(size){
      const buf=Buffer.allocUnsafe(size);
      for(let at=0;at<size;){
        if(!chunk.length){
          const next=await stream.next();
          assert(!next.done,'Truncated worker output. Check private log');
          chunk=next.value;
        }
        const len=chunk.copy(buf,at);
        at+=len;
        chunk=chunk.subarray(len);
      }
      return buf;
    },
    async finish(){assert(!chunk.length&&(await stream.next()).done,'Unexpected trailing worker bytes');},
  };
}

function requests(){
  // Nine new positions, then a five-position rewind within the last frame,
  // then append. Fresh data on the replay makes stale state visible.
  const spans=[...Array.from({length:8},(_,i)=>[16*i,16]),[128,9],[132,7],[139,1]];
  let x=0x98137;
  return spans.map(([pos,n])=>{
    const data=Buffer.allocUnsafe(n*stride);
    for(let j=0;j<data.length;j+=4){
      x=(Math.imul(x,1664525)+1013904223)>>>0;
      data.writeFloatLE(((x>>>16)-32768)/32768,j);
    }
    return {pos,n,data};
  });
}

function worker(exe,args,env,base,out){
  const child=spawn(exe,args,{cwd:out,windowsHide:true,timeout:900000,env});
  const closed=new Promise(done=>child.once('close',done));
  let log='',error;
  child.on('error',e=>{error=e;});
  child.stdin.on('error',e=>{error=e;});
  child.stderr.setEncoding('utf8').on('data',s=>{log+=s;});
  const {take,finish}=channel(child);
  return {take,write:b=>child.stdin.write(b),
    async end(){
      child.stdin.end();
      await finish();
      assert.equal(await closed,0);
      if(error)throw error;
      return log;
    },
    async cleanup(){
      if(child.exitCode===null&&child.signalCode===null)child.kill();
      await closed;
      save(base+'.log',log);
    },
  };
}

async function trial(c,fork,device,layers,frames){
  const base=join(c.out,fork?'fork':'pair');
  const before=await quiet({...device,budget_mib:fork?14500:20500},c,base);
  const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!/^(MOENET_|MNB_)/i.test(k)));
  env.MOENET_GPU_TIMING='1';
  const start=performance.now(),initial=cpu(),workers=[],passes=[];
  let outputs;
  try{
    for(const role of fork?['fork']:['first','second']){
      const one=role==='first';
      let w;
      if(fork){
        w=worker(c.fork,[layers[0].file,'Vulkan0','4','3,4',layers[1].file],
          {...env,MNB_MODEL:flashId,MOENET_LAYER_FILES:'1',MNB_BACKEND:'cuda',MNB_DEVICE:'0',MNB_PATH:'matrix',
            MOENET_STRICT_GPU:'Vulkan0',MOENET_CONTEXT:'4096',MOENET_GPU_ROWS:'16',MOENET_GPU_DRAFTS:'7'},base,c.out);
      }else{
        const path=join(c.out,role+'.json');
        const part='moenet-border-v1 '+layoutPin+' '+route+' 2 4 bucket16 '+held.join(',');
        const plan={family:'flash',layer_files:true,shards:one?layers:layers.slice(1),
          stage:{first:one?3:4,end:one?4:5,device:{...device,budget_mib:one?12500:8000},
            ...(c.slots?{expert_slots:c.slots}:{})},
          border:{layout:{file:c.layout,sha256:layoutPin},route_sha256:route,[role]:part},
          capacity:4096,rows:16,rollback:7,depth:16,available_bytes:freemem(),prefillWindowRows:2048,
          peers:[{v:1,rows:2048}],prompt_tokens:137};
        save(path,plan);
        w=worker(c.worker,['prefill',path],{...env,MOENET_GPU_JOIN_ROWS:'1024',MNB_MODEL_SHA256:layoutPin,
          ...(one?{MNB_BORDER_FIRST:part,MNB_BORDER_GGUF:layers[1].file}:{MNB_BORDER_SECOND:part})},join(c.out,role),c.out);
      }
      workers.push(w);
      const ready=await w.take(24);
      assert.deepEqual([0,4,8,12].map(i=>ready.readUInt32LE(i)),[0x34474452,fork?2:1,4096,(7<<16)|(16<<8)|(fork?0:one?32:64)]);
    }
    const readyMs=performance.now()-start,loadCpuPct=load(initial);
    const afterLoad=(await sample(device)).reading;
    let id=0;
    for(let run=0;run<=c.warm;run++){
      const replies=[],packets=[];
      const a=cpu(),t=performance.now();
      let selected=0;
      for(const {pos,n,data} of frames){
        const h=Buffer.alloc(16);
        [0x3147534d,++id,3,(pos<<16)|n].forEach((x,i)=>h.writeUInt32LE(x,4*i));
        const [first,second]=workers;
        first.write(h);first.write(data);
        assert((await first.take(16)).equals(h),'Wrong first reply');
        const residual=await first.take(data.length);
        if(fork){replies.push(residual);continue;}
        const next=Buffer.from(h);
        next.writeUInt32LE(4,8);
        second.write(next);second.write(residual);
        const header=await first.take(48);
        const {bytes,products}=checkBorder(header,id,pos,n);
        selected+=products;
        const body=await first.take(bytes);
        checkJobs(body,n,products);
        packets.push(body);
        second.write(header);second.write(body);
        assert((await second.take(16)).equals(next),'Wrong second reply');
        replies.push(await second.take(data.length));
      }
      const wallMs=performance.now()-t,cpuPct=load(a);
      const bytes=Buffer.concat(replies),digest=sha(bytes),bodyHash=sha(Buffer.concat(packets));
      if(!fork)assert(selected>0&&selected<frames.reduce((n,f)=>n+10*f.n,0),'No actual expert split');
      if(run){
        assert(bytes.equals(outputs),'Reset changed output');
        assert.equal(passes[0].bodyHash,bodyHash,'Changed border data on reset');
      }
      outputs=bytes;
      passes.push({wallMs,cpuPct,digest,selected,bodyHash});
    }
    let index=0;
    for(const w of workers){
      const log=await w.end();
      if(fork)assert(log.includes(device.product+' (native cuda 0, path matrix)'));
      else{
        assert(log.includes('rust_gpu,cuda,0,'+device.product));
        assert.match(log,/^native_policy,auto,sm_120,matrix\r?$/m);
        assert.match(log,/^MOENET_GPU_JOIN_ROWS 16\r?$/m);
        assert(!log.includes('MOENET_GPU_BATCH'));
        const loaded=[...log.matchAll(/^expert_residency,block,(\d+),slots,(\d+),waves,(\d+),hits,(\d+),misses,(\d+),upload_bytes,(\d+)\r?$/gm)];
        if(c.slots){
          assert.deepEqual(loaded.map(x=>+x[1]),index===0?[3,4]:[4]);
          assert(loaded.every(x=>+x[2]===c.slots&&+x[3]>0&&+x[5]>0&&+x[6]>0));
        }else assert.equal(loaded.length,0);
        index++;
        assert.match(log,/native_rust_segment,\d+,\d+,dispatches,[1-9]/);
      }
      assert.equal((log.match(/^MOENET_GPU_SEGMENT /gm)??[]).length,id);
    }
    const report={readyMs,before,loadCpuPct,afterLoad,passes,cpuPct:load(initial)};
    report.contested=contention(c,report);
    save(base+'.report.json',report);
    save(base+'.f32',outputs);
    return {report,outputs};
  }finally{await Promise.all(workers.map(w=>w.cleanup()));}
}

async function main(){
  const s={type:'string'},flag={type:'boolean',default:false};
  const {values:c}=parseArgs({options:{worker:s,fork:s,out:s,plan:s,layout:s,warm:s,slots:s,wait:s,diagnostic:flag,'joined-control':s}});
  for(const k of ['worker','fork','plan','layout'])c[k]=realpathSync(c[k]);
  for(const [k,d,max] of [['warm',2,32],['slots',0,512],['wait',90,3600]]){
    c[k]=Number(c[k]??d);assert(Number.isInteger(c[k])&&c[k]>=0&&c[k]<=max);
  }
  c.out=resolve(c.out);mkdirSync(c.out,{mode:0o700});
  const pins={rust:sha(readFileSync(c.worker)),fork:sha(readFileSync(c.fork)),
    library:sha(readFileSync(join(dirname(c.fork),'moenet_cuda.dll')))};
  if(c['joined-control']){
    const control=read(c['joined-control']);
    assert.deepEqual(control,{revision:'03ee533955bb55d32d9f379b634e161b61318377',worker:pins.fork,library:pins.library});
    pins.revision=control.revision;
  }else{
    pins.revision='e6b5e0e78fbadefd2c0c0663e3e8bea7d0288e88';
    assert.equal(pins.fork,'09e9c95f9a7c5354a38f5938f86e2ece37d4fd97f126f5dd044c817e00213bf2');
    assert.equal(pins.library,'e7c459237c48379b071909650d988eeffd028fa35d2966530d21f4c39b3d2db5');
  }
  const raw=readFileSync(c.layout);
  assert.equal(sha(raw),layoutPin);
  const layers=JSON.parse(raw).layers.slice(0,2).map(({file,sha256})=>({file:realpathSync(join(dirname(c.layout),file)),sha256}));
  const p=read(c.plan);
  assert.equal(p.family,'flash');
  const device=rustDevice(p.stages[0].device,'auto');
  assert(device.backend==='cuda'&&device.index===0&&device.pci&&device.product==='NVIDIA GeForce RTX 5090');
  const frames=requests();
  save(join(c.out,'settings.json'),{c,pins,device,input:sha(Buffer.concat(frames.map(f=>f.data)))});
  const pair=await trial(c,false,device,layers,frames);
  for(const [i,layer] of layers.entries())await checkFile(layer.file,JSON.parse(raw).layers[i].bytes,layer.sha256,Buffer.alloc(4<<20));
  const fork=await trial(c,true,device,layers,frames);
  assert(pair.outputs.equals(fork.outputs),'Border outputs differ from fork');
  const r={words:pair.outputs.length/4,exact:true,sha256:sha(pair.outputs),contested:pair.report.contested||fork.report.contested,
    products:pair.report.passes[0].selected,slots:c.slots};
  save(join(c.out,'comparison.json'),r);
  console.log(r);
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url))await main();
