import {test} from 'node:test';
import assert from 'node:assert/strict';
import {duplexPair} from 'node:stream';
import {enrolledLink} from '../runtime/wan/flash-enrolled.mjs';
import {probeFlashPaths} from '../runtime/wan/flash-report.mjs';
import {reader} from '../runtime/wan/transport.mjs';
import {flashCodec} from '../runtime/wan/flash-codec.mjs';
import {maxEcho,reportFrame,frames} from '../runtime/wan/run-report.mjs';
import {limit,send} from '../runtime/wan/peer.mjs';

function pair(t){
  const sockets=duplexPair();
  return sockets.map(socket=>{
    t.after(()=>socket.destroy());
    return enrolledLink({socket,read:reader(socket,true),link:{class:'internet'},shared:true,startupProbe:true});
  });
}

for(const format of ['int8','bf16','float32']) test('coordinator samples '+format+' on the enrolled socket before FLH2',async t=>{
  const [coordinator,worker]=pair(t);
  const mark=Buffer.alloc(53,7);
  mark.write('FLH2');
  const handshake=worker.read(53);
  await limit(probeFlashPaths([coordinator],{rows:16},[],()=>format),3000);
  const s=coordinator.startup;
  assert.equal(s.batchBytes,Math.min(maxEcho,flashCodec.wireSize(16,false,format)));
  assert.equal(s.rttMs.n,5);
  assert.ok(s.upMbps>0&&s.downMbps>0);
  await send(coordinator.socket,mark);
  assert.deepEqual(await limit(handshake,3000),mark);
});

test('known prompt boundary reaches only opted-in Flash workers even when direct hops skip probes',async t=>{
  for(const [opted,tokens] of [[true,16384],[false,16384],[true,undefined]]) {
    const [p,w]=pair(t);
    p.expertPrompt=opted;
    w.expertContext=32768;
    const hello=Buffer.alloc(53,3);
    hello.write('FLH2');
    const pending=w.read(53);
    await probeFlashPaths([{},p,{}],{rows:8,context:32768},[{mode:'direct'},{mode:'direct'}],()=>assert.fail(),tokens);
    await send(p.socket,hello);
    assert.deepEqual(await limit(pending,2000),hello);
    assert.equal(w.expertTokens,opted?tokens:undefined);
  }
});

test('Flash rejects duplicate, out-of-context, late or unnegotiated expert hints',async t=>{
  const hint=n=>reportFrame(frames.expertPrompt,undefined,n);
  for(const [context,size,bytes] of [[128,53,hint(128)],[128,53,Buffer.concat([hint(1),hint(1)])],
    [128,16,hint(12)],[undefined,53,hint(12)]]) {
    const [p,w]=pair(t);
    w.expertContext=context;
    await send(p.socket,bytes);
    await assert.rejects(limit(w.read(size),2000),/Unexpected Flash expert prompt length/);
  }
});

test('bypassed, legacy and unshared paths get no bulk probes',async()=>{
  const path={startupProbe:true,shared:true};
  const paths=[{shared:true},path,{startupProbe:true}];
  await probeFlashPaths(paths,{rows:8},[{mode:'direct'},{mode:'direct'}],()=>assert.fail());
  for(const p of paths) assert.equal(p.startup,undefined);
});

test('an incomplete startup probe closes that stream before model frames',async t=>{
  const [p,w]=pair(t);
  w.socket.once('data',()=>p.socket.destroy());
  await assert.rejects(limit(probeFlashPaths([p],{rows:8},[],()=>'int8'),2500),/close|EOF|ended/i);
  assert.equal(p.startup,undefined);
  assert.ok(p.socket.destroyed);
});
