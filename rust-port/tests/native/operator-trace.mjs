// Offline diagnosis only. Build moenet-gpu with qualification on each target,
// then set MOENET_OPERATOR_TRACE=1 for a single-copy pinned "check" invocation.
// node operator-trace.mjs CUDA_OUTPUT.f32.trace HIP_OUTPUT.f32.trace
// The result gate in check still fails on a mismatching product. This observer
// cannot distinguish ex2.approx from rcp.approx inside a fused activation.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFileSync,statSync} from 'node:fs';
import {pathToFileURL} from 'node:url';

const {vectors}=JSON.parse(readFileSync(new URL('vectors.json',import.meta.url)));
const sha=b=>createHash('sha256').update(b).digest();
const maxTrace=16<<20;
const saturation=Buffer.from('41102cb4','hex').readFloatBE();

export function decode(bytes){
  assert(bytes.length<=maxTrace && bytes.length>32,'Invalid trace size');
  const body=bytes.subarray(0,-32);
  assert(sha(body).equals(bytes.subarray(-32)),'Damaged trace');
  const end=body.indexOf(10);
  assert(end>0&&end<1024,'Missing trace header');
  const {format,backend,architecture,path,fixture}=JSON.parse(body.toString('utf8',0,end));
  assert.equal(format,'moenet-operator-v1');
  assert(['cuda','hip','intel','metal'].includes(backend));
  assert(architecture===null||typeof architecture==='string');
  assert(['direct','matrix'].includes(path));
  const c=vectors.find(v=>v.fixture===fixture);
  assert(c,'Unknown fixture');
  const {rows,used,family,dtype}=c, jobs=rows*used, coded=dtype!=='f16';
  const [l,h]=family==='nano'?[768,4096]:[1536,7168];
  let offset=end+1;
  const stages={};
  function take(name,count,width,packed=false){
    const size=count*width*(packed?1:4);
    assert(offset+size<=body.length,'Truncated '+name);
    const data=body.subarray(offset,offset+size);
    offset+=size;
    if(!packed)for(let i=0;i<size;i+=4){
      if(!Number.isFinite(data.readFloatLE(i)))assert.fail('Nonfinite '+name);
    }
    stages[name]={width,packed,data};
  }
  if(coded){
    take('latentScale',rows,l/32);
    take('latentCode',rows,l,true);
  }
  take('up',jobs,h);
  take('activation',jobs,h);
  if(coded){
    take('hiddenScale',jobs,h/32);
    take('hiddenCode',jobs,h,true);
  }
  take('down',jobs,l);
  assert.equal(offset,body.length,'Trailing bytes');
  const result=sha(stages.down.data).toString('hex');
  return {c,stages,device:{backend,architecture,path,result}};
}

function branch(v){
  const x=Math.fround(v/16);
  if(v<=0)return 'clamped';
  if(x<Math.fround(0.6))return 'polynomial';
  return x>=saturation?'saturated':'exp2Reciprocal';
}

export function differences(a,b){
  assert.equal(a.c.fixture,b.c.fixture,'Different pinned fixtures');
  const {used,experts}=a.c, changes=[];
  for(const [name,{width,packed,data:x}] of Object.entries(a.stages)){
    const y=b.stages[name].data;
    if(x.equals(y))continue;
    const branches={};
    let first,changed=0;
    for(let pos=0;pos<x.length;pos+=packed?1:4){
      if(packed?x[pos]===y[pos]:x.readUInt32LE(pos)===y.readUInt32LE(pos))continue;
      changed++;
      let activation;
      if(name==='activation'){
        const u=a.stages.up.data,v=b.stages.up.data;
        const same=u.readUInt32LE(pos)===v.readUInt32LE(pos);
        const group=same?branch(u.readFloatLE(pos)):'differentUp';
        branches[group]=(branches[group]??0)+1;
        activation={group,up:[u.readFloatLE(pos),v.readFloatLE(pos)]};
      }
      if(first)continue;
      const index=packed?pos:pos/4, job=Math.floor(index/width);
      const latent=name.startsWith('latent'), row=latent?job:Math.floor(job/used);
      const slot=job%used;
      // Fixture IDs rotate by one per input row in examples/cuda_experts.rs.
      const route=latent?{}:{slot,expert:(row+slot)%experts};
      const axis=name.endsWith('Scale')?'block':'column';
      const value=z=>packed?z.readInt8(pos):{
        value:z.readFloatLE(pos),bits:z.readUInt32LE(pos).toString(16).padStart(8,'0')
      };
      first={row,...route,[axis]:index%width,reference:value(x),candidate:value(y),activation};
    }
    changes.push({name,changed,first,...(name==='activation'?{branches}:{})});
  }
  return changes;
}

export function compare(reference,candidate){
  const a=decode(reference),b=decode(candidate);
  assert.equal(a.device.backend,'cuda','Provide CUDA trace first');
  assert.equal(a.device.result,a.c.result,'CUDA did not reproduce pinned products');
  const changes=differences(a,b);
  const {fixture,family,dtype,rows,used,experts}=a.c;
  return {fixture,family,dtype,rows,used,experts,reference:a.device,candidate:b.device,
    firstDifference:changes[0]?.name??null,changes};
}

if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url){
  assert.equal(process.argv.length,4,'Expected two trace files');
  function read(path){
    const st=statSync(path);
    assert(st.isFile()&&st.size<=maxTrace,'Expected a small regular trace file');
    return readFileSync(path);
  }
  const report=compare(read(process.argv[2]),read(process.argv[3]));
  console.log(JSON.stringify(report,null,2));
  if(report.firstDifference)process.exitCode=2;
}
