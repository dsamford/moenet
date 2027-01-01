import test from 'node:test';
import assert from 'node:assert/strict';
import {checkControl,checkGraph,measured,qualifying,replaySetup} from './cuda-replay.mjs';

test('CUDA replay isolates the underlying #87 policy from inherited overrides',()=>{
  const parent={Path:'kept',moenet_CUDA_MIXER16:'1',MNB_PATH:'test',MOENET_KERNELS:'baseline',
    MOENET_CUDA_KERNELS:'all',MOENET_CUDA_GRAPH:'graph',MOENET_CUDA_ATTENTION:'1',MOENET_FUSION:'off'};
  assert.deepEqual(replaySetup({},parent),{
    env:{Path:'kept',MOENET_FUSION:'all',MOENET_CUDA_GRAPH:'off'},
    controls:{kernels:'auto',graph:'off',fusion:'all'}
  });
  for(const kernels of ['auto','off','all'])for(const graph of ['off','graph']) {
    const {env,controls}=replaySetup({kernels,graph},parent);
    assert.deepEqual(controls,{kernels,graph,fusion:'all'});
    assert.equal(env.MOENET_CUDA_KERNELS,kernels==='auto'?undefined:kernels);
    assert.equal(env.MOENET_CUDA_GRAPH,graph);
    assert.equal(env.MOENET_KERNELS,undefined);
  }
  for(const invalid of [{kernels:'baseline'},{kernels:''},{graph:'auto'},{graph:'tape'}]) {
    assert.throws(()=>replaySetup(invalid,parent));
  }
});

test('CUDA control rejects inactive or mixed dispatch and leaked experiments',()=>{
  const base='matrix_path,cuda-imma-s8,64,128\r\nkernel_fusion,All\r\n';
  checkControl(base,{kernels:'auto'});
  for(const kernels of ['off','all']) {
    const explicit=base+'cuda_kernels,'+kernels+'\n';
    checkControl(explicit,{kernels});
    assert.throws(()=>checkControl(explicit,{kernels:'auto'}));
    assert.throws(()=>checkControl(base,{kernels}));
  }
  for(const marker of ['cuda_experiment,attn_score_reuse,groups,1,threads,128','kernels,baseline',
      'cuda_mixer16,rows,16','cuda_kernels,all']) {
    assert.throws(()=>checkControl(base+marker,{kernels:'auto'}));
  }
  assert.throws(()=>checkControl('kernel_fusion,All',{kernels:'auto'}));
  assert.throws(()=>checkControl(base.replace('All','Decode'),{kernels:'auto'}));
});

test('CUDA graph qualification requires actual submitted graph work',()=>{
  const stats='cuda_steps,Graph,steps,7,calls,25,updates,8,built,3,update_ns,1,launch_ns,1,build_ns,1\r\n';
  assert.equal(checkGraph('',{graph:'off'}),null);
  assert.deepEqual(checkGraph(stats,{graph:'graph'}),{steps:7,calls:25,updates:8,built:3});
  assert.throws(()=>checkGraph(stats,{graph:'off'}));
  for(const invalid of ['',stats+stats,stats.replace('Graph','Tape'),stats.replace('steps,7','steps,0'),
      stats.replace('built,3','built,0'),stats.replace('calls,25','calls,1')]) {
    assert.throws(()=>checkGraph(invalid,{graph:'graph'}));
  }
});

test('CUDA replay separates fully dense and fully sparse tiles',()=>{
  const ms=Array.from({length:16},(_,i)=>(i+1)*1e6);
  assert.deepEqual(measured(ms,256,4096),{median:8.5,mean:8.5,dense:4.5,sparse:12.5});
  assert.equal(measured(ms,128,2048).sparse,null);
  const mixed=measured([1e6,2e6,8e6,4e6],768,3072);
  assert.equal(mixed.dense,1.5);
  assert.equal(mixed.sparse,4);
  for(const x of [[],[0],[-4],[1.5],[null],[Number.NaN],[1,2]]) {
    assert.throws(()=>measured(x,128,128));
  }
  assert.throws(()=>measured(ms,257,4096));
});
test('CUDA replay rejects background load, missing samples and memory drift',()=>{
  const before={gpu:1,free:23520};
  const ok={pre:11,during:20,post:20,before,after:before};
  assert(qualifying(ok));
  for(const bad of [{pre:9},{during:null},{during:20.1},{post:21},
      {before:{gpu:16,free:23520}},{after:{gpu:0,free:22200}}]){
    assert(!qualifying({...ok,...bad}));
  }
});
