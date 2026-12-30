// Offline, one native routed group per model. No server or remote workers.
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {mkdirSync,mkdtempSync,readFileSync,writeFileSync} from 'node:fs';
import {join,resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {parseArgs} from 'node:util';
import {expertEnvironment,nativeEnvironment} from '../runtime/wan/gpu-env.mjs';
import {summarizeProfile} from './expert-profile.mjs';

const {values,positionals}=parseArgs({allowPositionals:true,options:{
  backend:{type:'string',default:'cuda'},path:{type:'string',default:'matrix'},
  device:{type:'string',default:'0'},nano:{type:'string'},flash:{type:'string'},help:{type:'boolean'}
}});
if(values.help||positionals.length!==1||(!values.nano&&!values.flash)){
  console.log('node tools/check-expert-layer.mjs OUT [--nano layer-01.gguf] [--flash flash-layer-01.gguf] [--backend cuda|hip] [--path matrix|dot|dot-wave|baseline] [--device nativeIndex]');
  process.exit(values.help?0:1);
}
const {backend,path,device}=values;
assert.match(device,/^(0|[1-9]\d{0,2})$/);
assert(['cuda','hip'].includes(backend));
assert(path==='matrix'||(backend==='hip'&&['dot','dot-wave','baseline'].includes(path)));
const exe=join(resolve(positionals[0]),process.platform==='win32'?'moenet-segment-native.exe':'moenet-segment-native');
const local=fileURLToPath(new URL('../results/local/',import.meta.url));
mkdirSync(local,{recursive:true});
const dir=mkdtempSync(join(local,'expert-layer-'));
console.log('Private native layer logs in',dir);
const results=[];
for(const model of ['nano','flash']){
  if(!values[model]) continue;
  const flash=model==='flash',width=3*(flash?5632:3072);
  // Three rejected rows after the first verification. Exercise a reset too.
  const windows=[[0,16],[16,5],[18,5],[0,16]];
  const frames=windows.map(([pos,rows],i)=>{
    const data=Buffer.alloc(16+4*width*rows);
    data.write('MSG1');data.writeUInt32LE(i+1,4);data.writeUInt32LE(3,8);
    data.writeUInt32LE((pos<<16)|rows,12);
    let seed=pos+1;
    for(let j=16;j<data.length;j+=4){
      seed=(Math.imul(seed,1664525)+1013904223)>>>0;
      data.writeFloatLE(seed/2**31-1,j);
    }
    return data;
  });
  function run(name,profile,overlap){
    const env={...nativeEnvironment('Vulkan0'),MNB_BACKEND:backend,MNB_PATH:path,MNB_DEVICE:device,
      MOENET_LAYER_FILES:'1',MOENET_COMPACT:'1',MOENET_CHAIN:'1',MOENET_GPU_ROWS:'16',
      MOENET_GPU_DRAFTS:'7',MOENET_CONTEXT:'32768',...(flash&&{MNB_MODEL:'mistral-5-flash-mxfp4'}),
      ...expertEnvironment({backend},{MOENET_EXPERT_OVERLAP:overlap?'1':'0',
        ...(profile&&{MOENET_EXPERT_PROFILE:dir,MOENET_EXPERT_PROMPT_TOKENS:'16'})})};
    const proc=spawnSync(exe,[resolve(values[model]),'Vulkan0','2','3'],{cwd:dir,windowsHide:true,env,
      input:Buffer.concat(frames),timeout:180000,maxBuffer:16*1024*1024});
    if(proc.error) throw proc.error;
    const diag=proc.stderr.toString();
    writeFileSync(join(dir,model+'-'+name+'.log'),diag,{flag:'wx'});
    assert.equal(proc.status,0,model+' '+name+' failed, see local log');
    assert(diag.includes('(native '+backend+' '+device+', path '+path+')'));
    if(profile||overlap) assert(diag.includes('MOENET_GPU_EXPERT_OPTIONS PROFILE '+Number(profile)+' OVERLAP '+Number(overlap)));
    else assert(!diag.includes('MOENET_GPU_EXPERT_OPTIONS'));
    const data=proc.stdout;
    assert.equal(data.toString('ascii',0,4),flash?'RDG4':'RDG3');
    assert.equal(data.readUInt32LE(4),1);
    const output=[];
    let at=24;
    for(const frame of frames){
      assert(frame.subarray(0,16).equals(data.subarray(at,at+16)));
      const result=data.subarray(at+16,at+frame.length);
      for(let j=0;j<result.length;j+=4) assert(Number.isFinite(result.readFloatLE(j)));
      assert(result.some(n=>n!==0));
      output.push(result);
      at+=frame.length;
    }
    assert.equal(data.length,at);
    assert(output[0].equals(output.at(-1)),'reset changed first group output');
    if(!profile) return {data};
    const stats=JSON.parse(readFileSync(env.MNB_EXPERT_FILE,'utf8'));
    summarizeProfile(stats);
    assert.deepEqual([stats.backend,stats.path,stats.device,stats.overlap],[backend,path,Number(device),overlap]);
    assert.equal(stats.blocks.length,2);
    for(const [phase,rows,count,back] of [['prefill',16,2,0],['verify',5,2,3]]){
      const b=stats.blocks.find(v=>v.phase===phase);
      const s=stats.batches.find(v=>v.phase===phase);
      assert.deepEqual([b.block,b.count,b.rows,b.selections,s.rolledBackRows],[3,count,rows,rows*count*10,back]);
      assert(b.routedMs.mean>0&&s.decodeMs.mean>0);
      if(overlap) assert(b.mainMs.mean>0&&b.overlapMs.mean>=0&&b.overlapMs.mean<=Math.min(b.mainMs.mean,b.routedMs.mean));
      else assert(!b.mainMs&&!b.overlapMs);
    }
    return {data,stats,counts:JSON.stringify(stats,(k,v)=>['routedMs','decodeMs','overlap','mainMs','overlapMs'].includes(k)?undefined:v)};
  }
  const base=run('default',false,false),serial=run('profile',true,false),concurrent=run('overlap',true,true),
    bare=run('unobserved-overlap',false,true);
  assert([serial,concurrent,bare].every(other=>base.data.equals(other.data)),'worker output differs');
  assert(serial.counts===concurrent.counts,'activation or co-activation counts differ');
  const intervals=concurrent.stats.blocks.map(({phase,rows,count,routedMs,mainMs,overlapMs})=>
    ({phase,rows,count,routedMs:routedMs.mean,mainMs:mainMs.mean,overlapMs:overlapMs.mean}));
  results.push({model,backend,path,device,block:3,windows,intervals,sha256:createHash('sha256').update(base.data).digest('hex')});
  console.log(model,backend,path,'block 3 matched serial and concurrent workers with profiling on and off, including rollback and reset');
}
writeFileSync(join(dir,'comparison.json'),JSON.stringify(results,null,2)+'\n',{flag:'wx'});
