import test from 'node:test';
import assert from 'node:assert/strict';
import {Duplex,PassThrough} from 'node:stream';
import {enrolledLink,flashDesk} from '../runtime/wan/flash-enrolled.mjs';
import {flashCodec} from '../runtime/wan/flash-codec.mjs';
import {frames,reportFrame} from '../runtime/wan/run-report.mjs';
import {reader} from '../runtime/wan/transport.mjs';

const beat=reportFrame(frames.beat),link={class:'internet'};
test('a successful Flash report half-closes and drains late heartbeats before destroying the socket',async t=>{
  const writes=[],ended=Promise.withResolvers();
  const socket=new Duplex({read(){},write(b,_,done){writes.push(b);done();},final(done){ended.resolve();done();}});
  t.after(()=>socket.destroy());
  const path=enrolledLink({socket,read:reader(socket,true),link,beat,shared:true});
  path.freeze();
  const report=reportFrame(frames.reports,Buffer.from('all sites'));
  socket.write(report);
  const closing=path.finish();
  assert.equal(path.finish(),closing);
  await ended.promise;
  socket.push(beat);
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(socket.readableLength,0);
  assert.equal(socket.destroyed,false);
  socket.push(null);
  await closing;
  assert.equal(socket.destroyed,true);
  assert.deepEqual(writes,[report]);
});

test('a worker that never closes cannot hold the coordinator after reporting',{timeout:6000},async t=>{
  const socket=new Duplex({read(){},write(b,_,done){done();}});
  t.after(()=>socket.destroy());
  const path=enrolledLink({socket,read:reader(socket,true),link,beat,shared:true});
  path.freeze();
  await path.finish();
  assert.equal(socket.destroyed,true);
});

function reply(seq,rows,tail,format) {
  const raw=Buffer.alloc(flashCodec.wireSize(rows,tail,'float32'));
  raw.write('MSG1');
  raw.writeUInt32LE(seq,4);
  raw.writeUInt32LE(3,8);
  raw.writeUInt32LE(rows,12);
  return flashCodec.packFrame(raw,rows,tail,format);
}

test('a failed Flash relay drains full intermediate replies and short final replies before reports',async t=>{
  const fingerprint='a'.repeat(64),sites=['coordinator','middle','tail'].map(id=>({id}));
  const ready=Promise.withResolvers(),offers=new Map();
  const desk=flashDesk({put(){},prove(){},busy(){},classify:()=>link,beat,
    get:(read,timeout)=>timeout?{ready:true}:offers.get(read),
    log:()=>{if(desk.status().filter(e=>e.status==='ready').length===2) ready.resolve();},
    async run(_config,_snapshot,_options,{paths}) {
      for(const [i,path] of paths.entries()) {
        const tail=i===1,format=tail?'int8':'float32';
        const first=reply(1,8,tail,format),queued=reply(2,4,tail,format);
        const part=reportFrame(frames.part,Buffer.from('worker '+i));
        path.socket.write(Buffer.concat([first,beat,queued,part]));
        // Failure after the first header, with its body and another complete
        // reply still queued. The part must begin at the exact next boundary.
        assert.deepEqual(await path.read(16),first.subarray(0,16));
        path.freeze();
        assert.deepEqual(await path.control(),part.subarray(0,16));
        assert.deepEqual(await path.raw(part.length-16),part.subarray(16));
      }
    }});
  // Connect the tail first. Only the approved order determines reply sizes.
  const workers=sites.slice(1).reverse().map(({id})=>{
    const socket=new PassThrough(),read=reader(socket,true);
    t.after(()=>socket.destroy());
    offers.set(read,{id,site:id,fingerprint,version:2});
    return desk.worker(socket,read);
  });
  await ready.promise;
  await desk.start(desk.pick({fingerprint,sites,relay:true},{}));
  await Promise.all(workers);
});

test('a malformed Flash size leaves no safe boundary for a report',async t=>{
  const socket=new PassThrough(),path=enrolledLink({socket,read:reader(socket,true),link,beat});
  t.after(()=>socket.destroy());
  const bad=Buffer.alloc(16);
  bad.write('MSG1');
  bad.writeUInt32LE(3,8);
  bad.writeUInt32LE(17,12);
  socket.write(Buffer.concat([bad,reportFrame(frames.part)]));
  assert.deepEqual(await path.read(16),bad);
  path.freeze();
  await assert.rejects(path.control(),/Unexpected Flash frame/);
});
