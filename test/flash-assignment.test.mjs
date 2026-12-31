import test from 'node:test';
import assert from 'node:assert/strict';
import {duplexPair} from 'node:stream';
import {reader} from '../runtime/wan/transport.mjs';
import {registrationFrames,assignmentBytes} from '../runtime/wan/flash-assignment.mjs';

const beat=Buffer.from('HB01............');
const sized=(n,op='assign')=>{
  const msg={op,route:{snapshot:{pad:''},options:{}}};
  msg.route.snapshot.pad='x'.repeat(n-Buffer.byteLength(JSON.stringify(msg)));
  return msg;
};
const prefix=n=>{const buf=Buffer.alloc(4);buf.writeUInt32BE(n);return buf;};
const raw=msg=>{const body=Buffer.from(JSON.stringify(msg));return Buffer.concat([prefix(body.length),body]);};
function channel(t) {
  const [a,b]=duplexPair();
  t.after(()=>{a.destroy();b.destroy();});
  const read=reader(b),readOffer=reader(a);
  const base=registrationFrames(beat),client=base.flashWorker({socket:b,read}),server=base.flashServer();
  async function offered(fn,offer={offer:1}) {
    await client.put(b,offer);
    const got=await base.get(readOffer);
    assert.equal(got.assignmentBytes,assignmentBytes);
    await server.offer(async()=>{
      await server.put(a,{offered:true});
      assert.deepEqual(await client.get(read),{offered:true,assignmentBytes});
      await fn();
    })(a,readOffer,got);
  }
  return {a,b,read,base,client,server,offered};
}

test('only a negotiated Flash assignment crosses the 64 KiB registration limit, once',async t=>{
  const {a,read,base,client,server,offered}=channel(t);
  await offered(async()=>{
    await assert.rejects(base.put(a,sized(65537)),/too large/);
    await assert.rejects(server.put(a,sized(65537,'price')),/too large/);
    const price=sized(65536,'price');
    await Promise.all([server.put(a,price),client.get(read).then(v=>assert.deepEqual(v,price))]);
    a.write(beat);
    const assignment=sized(assignmentBytes);
    await Promise.all([server.put(a,assignment),client.get(read).then(v=>assert.deepEqual(v,assignment))]);
    await assert.rejects(server.put(a,assignment),/too large/);
    a.write(prefix(65537));
    await assert.rejects(client.get(read),/Invalid registration frame/);
  });
});

test('ordinary registration and a legacy Flash offer keep their original limits',async t=>{
  const {a,read,base,client,server}=channel(t);
  await server.offer(async()=>{
    await server.put(a,{offered:true});
    assert.deepEqual(await client.get(read),{offered:true});
    await assert.rejects(server.put(a,sized(65537)),/too large/);
    a.write(prefix(65537));
    await assert.rejects(base.get(read),/Invalid registration frame/);
  })(a,null,{offer:1});
});

test('worker requires capacity confirmation even when its own offer supports larger assignments',async t=>{
  const {a,b,read,base,client}=channel(t);
  await client.put(b,{offer:1});
  await base.put(a,{offered:true});
  await client.get(read);
  a.write(prefix(65537));
  await assert.rejects(client.get(read),/Invalid registration frame/);
});

test('a negotiated worker still rejects oversized prices before reading the full body',async t=>{
  const {a,read,client,offered}=channel(t);
  await offered(async()=>{
    a.write(raw(sized(65537,'price')).subarray(0,32));
    await assert.rejects(client.get(read),/Invalid large Flash assignment/);
  });
});

test('an oversized assignment is rejected even when both peers opt in',async t=>{
  const {a,read,server,client,offered}=channel(t);
  await offered(async()=>{
    await assert.rejects(server.put(a,sized(assignmentBytes+1)),/too large/);
    a.write(prefix(assignmentBytes+1));
    await assert.rejects(client.get(read),/Invalid registration frame/);
  });
});

test('negotiation applies only to one authenticated socket and ends when its offer is gone',async t=>{
  const {a,server,offered}=channel(t);
  const {a:other}=channel(t);
  await offered(async()=>{
    await assert.rejects(server.put(other,sized(65537)),/too large/);
  });
  await assert.rejects(server.put(a,sized(65537)),/too large/);
});
