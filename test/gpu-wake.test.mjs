import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {gpuWake,gpuWakeEnabled,wakeFrameMs,wakeLeadMs,wakeLimitMs,wakeTimerMs} from '../runtime/wan/gpu-wake.mjs';
import {nativeEnvironment} from '../runtime/wan/gpu-env.mjs';

// Two workers and a manual clock. round(wait) idles for wait milliseconds after
// the last reply, then delivers one verification frame and its reply.
function lab(options={}) {
  let time=0,timer,position=100;
  const calls=[];
  const workers=[0,1].map(i=>({wake(ms) {calls.push({i,ms,at:time});return true;}}));
  const wake=gpuWake(workers,{enabled:()=>true,promptTokens:100,now:()=>time,
    later(run,ms) {return timer={run,at:time+ms};},cancel(t) {if(t===timer) timer=undefined;},...options});
  function advance(ms) {
    const end=time+ms;
    if(timer&&timer.at<=end) {
      const {run,at}=timer;
      timer=undefined;
      time=at;
      run();
    }
    time=end;
  }
  return {wake,calls,advance,get pending() {return timer!==undefined;},
    round(wait) {
      advance(wait);
      const before=calls.length;
      wake.header({position:position+=3,rows:4});
      const direct=calls.slice(before);
      time+=5;
      wake.replied();
      return direct;
    }};
}

test('GPU wake is off unless Linux asks for it, and only strict workers inherit it',()=>{
  assert.equal(gpuWakeEnabled({},'linux'),false);
  assert.equal(gpuWakeEnabled({MOENET_GPU_WAKE:'1'},'win32'),false);
  assert.equal(gpuWakeEnabled({MOENET_GPU_WAKE:'1'},'linux'),true);
  const env=(device,value,platform='linux')=>nativeEnvironment(device,{MOENET_GPU_WAKE:value},platform).MOENET_GPU_WAKE;
  assert.equal(env('Vulkan0','1'),'1');
  assert.equal(env('Vulkan0','0'),undefined);
  assert.equal(env(undefined,'1'),undefined);
  assert.equal(env('Vulkan0','1','win32'),undefined);
  const off=lab({enabled:()=>false});
  for(let i=0;i<8;i++) off.round(100);
  assert.deepEqual(off.calls,[]);
});

test('a header wakes both GPUs, and steady rounds start the first one ahead of time',()=>{
  const l=lab();
  assert.deepEqual(l.round(100).map(c=>[c.i,c.ms]),[[0,wakeFrameMs],[1,wakeLimitMs]]);
  for(let i=0;i<3;i++) l.round(100);
  const before=l.calls.length,start=l.calls.at(-1).at+5;
  l.round(100);
  const [timed]=l.calls.slice(before);
  assert.deepEqual([timed.i,timed.ms,timed.at-start],[0,wakeTimerMs,100-wakeLeadMs]);
  assert.equal(l.wake.stats.hits,1);
});

test('the prediction follows a changed round time and pauses while it keeps missing',()=>{
  const l=lab();
  for(let i=0;i<8;i++) l.round(80);
  for(let i=0;i<12;i++) l.round(220);
  const hits=l.wake.stats.hits;
  for(let i=0;i<4;i++) l.round(220);
  assert.equal(l.wake.stats.hits,hits+4);
  // Waits that alternate widely are missed almost every time.
  const x=lab();
  for(let i=0;i<40;i++) x.round([20,400,150,700,60,300,1000][i%7]);
  assert.ok(x.wake.stats.idle>x.wake.stats.early+x.wake.stats.late);
});

test('no GPU is loaded for a prompt, a new request or a closed session',()=>{
  const l=lab();
  l.wake.header({position:50,rows:4});
  l.wake.replied();
  l.wake.header({position:104,rows:8});
  l.wake.replied();
  assert.deepEqual(l.calls,[]);
  for(let i=0;i<6;i++) l.round(100);
  assert.equal(l.pending,true);
  const n=l.calls.length;
  l.wake.header({position:0,rows:8});
  l.wake.replied();
  assert.equal(l.pending,false);
  l.advance(1000);
  assert.equal(l.calls.length,n);
  for(let i=0;i<6;i++) l.round(100);
  l.wake.close();
  assert.equal(l.pending,false);
});

test('an idle session gets at most one bounded load after its last round',()=>{
  const l=lab();
  for(let i=0;i<6;i++) l.round(100);
  const n=l.calls.length;
  l.advance(1e6);
  assert.deepEqual(l.calls.slice(n).map(c=>c.ms),[wakeTimerMs]);
});

test('the native worker enforces the same limit and keeps the load apart from the model',()=>{
  const read=name=>readFileSync(new URL('../runtime/wan/'+name,import.meta.url),'utf8');
  const wake=read('gpu-wake.hpp'),worker=read('segment.cpp'),build=read('build-wsl.sh');
  assert.equal(Number(/wake_limit_ms=(\d+)/.exec(wake)[1]),wakeLimitMs);
  assert.equal(Buffer.from(/wake_tag=0x([0-9a-f]+)/.exec(wake)[1],'hex').reverse().toString(),'WAK1');
  assert.doesNotMatch(wake.replace(/\/\/.*/g,''),/llama|sched|moenet_batch/);
  assert.match(worker,/h\[3\]>0 && h\[3\]<=moenet_native::wake_limit_ms/);
  assert.match(build,/gpu-wake\.hpp/);
});
