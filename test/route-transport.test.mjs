import test from 'node:test';
import assert from 'node:assert/strict';
import {labTls} from '../runtime/wan/lab-tls.mjs';
import {header,profiles,routed,segmentRowBytes} from '../runtime/wan/network.mjs';
import {openRoute} from '../runtime/wan/route-transport.mjs';

function frame(seq,index,pos=0,rows=1) {
  const b=Buffer.alloc(16+rows*segmentRowBytes);
  b.write('MSG1');
  b.writeUInt32LE(seq,4);
  b.writeUInt32LE(routed[7*index],8);
  b.writeUInt16LE(rows,12);
  b.writeUInt16LE(pos,14);
  return b;
}

function setup(chain,adaptive,fail=-1) {
  const order=[];
  const owners=Array.from({length:4},(_,i)=>({
    device:i%2?'Vulkan0':'CPU',blocks:routed.slice(7*i,7*i+7),segment:true,compact:true,
    ...(chain?{chain}:{}),...(adaptive?{codec:'adaptive'}:{})
  }));
  const workers=owners.map((o,i)=>({
    async compute(b,n) {
      if(i===fail) throw Error('worker disconnected');
      order.push([i,b.readUInt32LE(4),b.readUInt16LE(14)]);
      assert.equal(b.length,n);
      assert.equal(b.readUInt32LE(8),o.blocks[0]);
      assert.equal(b.readFloatLE(16),chain?i:0);
      const response=Buffer.from(b);
      response.writeFloatLE(i+1,16);
      return response;
    }
  }));
  return {owners,workers,order};
}

test('direct and hub paths transmit ordered real frames over mTLS',async t=>{
  const lab=await labTls(4,true);
  t.after(()=>lab.close());
  for(const [chain,adaptive] of [[true,true],[true,false],[false,true]]) {
    const {owners,workers,order}=setup(chain,adaptive);
    const route=await openRoute(owners,workers,lab);
    try {
      let seq=0;
      const rec=route.begin({...profiles.cable,rttMs:0});
      const calls=chain?1:4;
      for(const [position,rows] of [[0,1],[1,3],[2,1]]) for(let i=0;i<calls;i++) {
        const b=frame(++seq,i,position,rows);
        const reply=await route.compute(b,header(b.subarray(0,16),seq));
        assert.deepEqual(reply.subarray(0,16),b.subarray(0,16));
        assert.equal(reply.readFloatLE(16),chain?4:i+1);
      }
      assert.deepEqual(order,[0,1,2].flatMap(p=>[0,1,2,3].map(i=>[i,chain?p+1:p*4+i+1,p])));
      const net=rec.finish({promptTokens:1,generatedTokens:3,steps:[{draft:2,committed:1},{draft:0,committed:1}]});
      assert.equal(net.expertCalls,84);
      assert.equal(net.calls,3*calls);
      assert.equal(net.hops.length,3*(chain?5:8));
      assert.equal(net.hops.some(([,a,d])=>a>0&&d>0),adaptive);
      assert.equal(net.peerBytes>0,chain);
      assert.deepEqual(net.groupPositions,[0,1,2]);
      assert.equal(net.upBytes+net.downBytes+net.peerBytes,net.hops.reduce((n,[b])=>n+b,0));
    } finally {await route.close();}
  }
});

test('a failed intermediate worker poisons the session before downstream execution',async t=>{
  const lab=await labTls(4,true);
  t.after(()=>lab.close());
  const {owners,workers,order}=setup(true,true,2);
  const route=await openRoute(owners,workers,lab);
  try {
    route.begin(profiles.loopback);
    const b=frame(1,0);
    await assert.rejects(route.compute(b,header(b.subarray(0,16),1)),/worker disconnected/);
    assert.throws(()=>route.begin(profiles.loopback),/worker disconnected/);
    assert.deepEqual(order,[[0,1,0],[1,1,0]]);
  } finally {await route.close();}
});
