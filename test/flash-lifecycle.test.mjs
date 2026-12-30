import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {PassThrough} from 'node:stream';
import {setTimeout as delay} from 'node:timers/promises';
import {enrolledLink,flashDesk} from '../runtime/wan/flash-enrolled.mjs';
import {flashPins} from '../runtime/wan/flash-expert-pins.mjs';
import {runFlashSite} from '../runtime/wan/flash-runtime.mjs';
import {checkFile} from '../runtime/wan/split.mjs';

const snapshot=JSON.parse(await readFile(new URL('../examples/flash-lab.json',import.meta.url)));
for(const [s,{devices}] of snapshot.sites.entries()) for(const [i,d] of devices.entries()) d.pci='0000:'+s+i+':00.0';
const options={epoch:1,manifestSha256:'a'.repeat(64)};
const config={site:'lab',coordinator:false,modelDir:'local'};
const beat=Buffer.alloc(16),link={class:'internet'};

test('heartbeats cannot extend the Flash loading deadline or retain a reservation', {timeout:3000}, async t=>{
  const socket=new PassThrough();
  t.after(()=>socket.destroy());
  let beats=0;
  const desk=flashDesk({put(){},prove(){},log(){},busy(){},classify:()=>link,beat,loadTimeoutMs:60,
    async get(_,timeout) {
      if(timeout===undefined) return {id:'worker',version:1,site:'lab',fingerprint:options.manifestSha256};
      // Model the registration reader that skips heartbeats forever.
      while(!socket.destroyed) {beats++;await delay(5);}
      throw Error('Closed');
    }});
  await assert.rejects(desk.worker(socket),/deadline exceeded/);
  assert.ok(beats>0);
  assert.ok(socket.destroyed);
  assert.deepEqual(desk.status(),[]);
});

test('a disconnected Flash site abandons verification before probing a GPU',async t=>{
  const socket=new PassThrough(),path=enrolledLink({socket,link,beat});
  t.after(()=>socket.destroy());
  let probed=false;
  const job=runFlashSite(config,snapshot,options,{path,
    async verify(_dir,_session,_i,signal) {
      socket.destroy();
      await new Promise(resolve=>signal.addEventListener('abort',resolve,{once:true}));
      // Already aborted. An omitted cancellation check here would open a file.
      await checkFile('must-not-open',0,'',Buffer.alloc(1),signal);
    },
    async probe(){probed=true;}
  });
  await assert.rejects(job,/connection closed/);
  assert.equal(probed,false);
});

function probe() {
  const cards=snapshot.sites[1].devices;
  const gpus=cards.map(d=>({...d,deviceId:d.pci}));
  const workers=cards.map((d,index)=>({...d.worker,index,id:d.id,pci:d.pci,path:'matrix',slots:String(index)}));
  const backends=['cuda','hip','sycl'].map(backend=>({backend,
    devices:gpus.map((g,index)=>({...g,index})).filter(d=>d.worker.backend===backend)}));
  return {gpus,workers,inventory:{backends}};
}

for(const earlyExit of [false,true]) test(earlyExit?
  'a lost earlier Flash stage withdraws the worker while the next stage opens':
  'a disconnect in the last stage open closes all cards without advertising ready',async t=>{
  const socket=new PassThrough();
  t.after(()=>socket.destroy());
  let ready=false,exitFirst;
  const opened=[],closed=[];
  const path=enrolledLink({socket,link,beat,ready(){ready=true;}});
  const job=runFlashSite(config,snapshot,options,{path,verify:async()=>flashPins,probe,
    async open(_bin,_spec,_session,d,_move,signal,onExit) {
      opened.push(d.id);
      if(opened.length===1) exitFirst=onExit;
      if(earlyExit&&opened.length===2) {
        exitFirst();
        await new Promise(resolve=>signal.addEventListener('abort',resolve,{once:true}));
      } else if(!earlyExit&&d.tail) socket.destroy();
      return {id:d.id,memory:{weights:1,cache:1,scratch:1},async close(){closed.push(d.id);return 0;}};
    }
  });
  await assert.rejects(job,/connection closed/);
  assert.equal(opened.length,earlyExit?2:snapshot.sites[1].devices.length);
  assert.deepEqual(closed,opened);
  assert.equal(ready,false);
});
