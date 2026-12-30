import test from 'node:test';
import assert from 'node:assert/strict';
import {once} from 'node:events';
import {createConnection} from 'node:net';
import {profiles,replySize,routed} from '../runtime/wan/network.mjs';
import {replayRoute} from '../runtime/wan/replay-lab.mjs';
import {reader,startCluster} from '../runtime/wan/transport.mjs';

const seq=b=>b.readUInt32LE(4);
function frame(number,head=false) {
  const b=Buffer.alloc(replySize(1,head));
  b.write('MSG1');
  b.writeUInt32LE(number,4);
  b.writeUInt32LE(routed[0],8);
  b.writeUInt32LE(1,12);
  b.writeFloatLE(number+0.5,16);
  return b;
}

test('fresh decoder pipes restart at one while warm-up and prompt frames advance the resident route',async()=>{
  const received=[],begun=[];
  const next=replayRoute({
    depth:12,localPipe:true,returnHead:true,
    begin(profile) {begun.push(profile);return {finish:()=>received.length};},
    async compute(b,info) {
      assert.equal(info.rows,1);
      received.push(seq(b));
      return b.subarray(0,replySize(1,true));
    }
  });
  const owners=[{segment:true,compact:true,chain:true,blocks:routed}];
  for(let i=1;i<=2;i++) {
    const hub=await startCluster(owners,null,null,null,null,next());
    const socket=createConnection(hub.bridge.pipe);
    try {
      await once(socket,'connect');
      const read=reader(socket,true);
      socket.write(hub.bridge.key);
      socket.write(frame(1));
      assert.deepEqual(await read(replySize(1,true)),frame(1,true));
      assert.equal(hub.startupCalls,1);
      hub.begin(profiles.fiber);
      socket.write(Buffer.concat([frame(2),frame(3)]));
      for(const n of [2,3]) assert.deepEqual(await read(replySize(1,true)),frame(n,true));
      assert.equal(hub.end({}),3*i);
    } finally {
      socket.destroy();
      await hub.close();
    }
  }
  assert.deepEqual(begun,[profiles.loopback,profiles.fiber,profiles.loopback,profiles.fiber]);
  assert.deepEqual(received,[1,2,3,4,5,6]);
});

test('pipelined replies retain their own local number without mutating either side',async()=>{
  const pending=[];
  const next=replayRoute({begin(){},compute(b) {
    const {promise,resolve}=Promise.withResolvers();
    pending.push({b,resolve:()=>resolve(b)});
    return promise;
  }});
  const first=next(),warm=first.compute(frame(1));
  assert.throws(next,/busy/);
  pending[0].resolve();
  await warm;
  const pipe=next();
  assert.throws(()=>first.begin(),/unavailable/);
  await assert.rejects(first.compute(frame(2)),/unavailable/);
  const inputs=[1,2,3].map(n=>frame(n));
  const jobs=inputs.map(b=>pipe.compute(b));
  assert.deepEqual(pending.map(({b})=>seq(b)),[1,2,3,4]);
  for(const n of [3,1,2]) {
    pending[n].resolve();
    assert.deepEqual(await jobs[n-1],frame(n));
    assert.equal(seq(pending[n].b),n+1);
    assert.deepEqual(inputs[n-1],frame(n));
  }
});

test('a gap, duplicate or short decoder frame never reaches the resident route',async()=>{
  for(const invalid of [frame(0),frame(1),frame(3),Buffer.alloc(8)]) {
    let calls=0;
    const next=replayRoute({compute(b){calls++;return b;}});
    const pipe=next();
    await pipe.compute(frame(1));
    await assert.rejects(pipe.compute(invalid),/sequence/);
    assert.equal(calls,1);
    assert.throws(next,/unavailable/);
  }
});

test('a reply must carry the wire sequence even when its number matches the decoder',async()=>{
  for(const bad of [()=>frame(1),()=>Buffer.alloc(4),()=>{throw Error('worker disconnected');}]) {
    const next=replayRoute({compute:b=>seq(b)===1?b:bad()});
    await next().compute(frame(1));
    const pipe=next();
    await assert.rejects(pipe.compute(frame(1)),/sequence|worker disconnected/);
    await assert.rejects(pipe.compute(frame(2)),/unavailable/);
    assert.throws(next,/unavailable/);
  }
});
