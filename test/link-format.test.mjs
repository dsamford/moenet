// Rounded values on the link, checked bit for bit against a second, plain
// implementation of the definition, then through two connected sites.
import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdtemp,readFile,rm,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {PassThrough} from 'node:stream';
import {gpuModel} from '../runtime/wan/gpu-model.mjs';
import {connectGpuSite,startGpuListener} from '../runtime/wan/gpu-site.mjs';
import {negotiatedFormat,linkFormat,openHeader,packFrame,peerFormats,unpackFrame,wireSize} from '../runtime/wan/link-format.mjs';
import {limit} from '../runtime/wan/peer.mjs';
import {profiles,routed} from '../runtime/wan/network.mjs';
import {reader} from '../runtime/wan/transport.mjs';
import {siteConfig} from '../tools/gpu-plan.mjs';

const E=3072,f32=Math.fround,sha=b=>createHash('sha256').update(b).digest('hex');
function head(rows,seq=1,position=0) {
  const b=Buffer.alloc(16);
  b.write('MSG1');b.writeUInt32LE(seq,4);b.writeUInt32LE(routed[0],8);b.writeUInt32LE(position*65536+rows,12);
  return b;
}
// Integer arithmetic only, so every platform makes the same values.
function values(n,seed=1) {
  const x=new Float32Array(n);
  let s=seed>>>0;
  for(let i=0;i<n;i++) {
    s=(Math.imul(s,1664525)+1013904223)>>>0;
    x[i]=(((s>>>8)-2**23)*2**-20)*2**-((s&7));
  }
  return x;
}
// Values that rounding gets wrong first. Each block of 32 lies in one stream.
function sample(rows,tail) {
  const S=tail?1:3,x=values(rows*S*E,rows+7);
  const set=(stream,block,f)=>{for(let i=0;i<32;i++) x[(block*32+i)*S+stream]=f(i);};
  set(0,0,()=>0);
  set(0,1,i=>i===5?-0:i===6?127:i-15.5);              // Scale 1: exact halves.
  set(0,2,i=>i===0?1e-44:0);                         // The scale becomes zero.
  set(0,3,i=>i===3?1e38:i*1e-3);                     // One huge value takes the block.
  set(0,4,i=>-127-(i===9?1:0)/1024);
  set(0,5,i=>i%2?2**-130:-(2**-131));                // A subnormal scale: sent as zeros.
  set(0,6,i=>(i%2?-170:i)*2**-149);                  // Its rounded scale would give code -170.
  set(0,7,i=>(i-16)*127*2**-130);                    // The smallest scales that are kept.
  if(S===3) {
    set(1,0,i=>1e6+i);                               // Next to an all-zero stream.
    set(2,95,i=>(i-16)*2**-9);
  }
  return x;
}

// The definition, written for reading: nearest integer, ties to even.
function nearest(v) {
  const down=Math.floor(v),rest=v-down;
  return rest<.5?down:rest>.5?down+1:down%2?down+1:down;
}
function plainInt8(x,S) {
  const codes=[],scales=[],back=new Float32Array(x.length);
  for(let row=0;row<x.length/(S*E);row++) for(let s=0;s<S;s++) for(let b=0;b<E/32;b++) {
    const at=Array.from({length:32},(_,i)=>(row*E+b*32+i)*S+s);
    let scale=f32(Math.max(...at.map(i=>Math.abs(x[i])))/127);
    if(scale<2**-126) scale=0;
    scales.push(scale);
    for(const i of at) {
      const code=scale?nearest(f32(x[i]/scale)):0;
      codes.push(code);
      back[i]=code*scale;
    }
  }
  const wire=Buffer.concat([Buffer.from(Int8Array.from(codes).buffer),Buffer.from(Float32Array.from(scales).buffer)]);
  return {wire,back};
}
function plainBf16(x) {
  const out=Buffer.alloc(x.length*2),b=Buffer.alloc(4);
  for(let i=0;i<x.length;i++) {
    b.writeFloatLE(x[i]);
    const u=b.readUInt32LE(),low=u&0xffff;
    let high=u>>>16;
    if(low>0x8000||(low===0x8000&&high&1)) high++;
    out.writeUInt16LE(high,i*2);
  }
  return out;
}
const floats=b=>new Float32Array(new Uint8Array(b).buffer);

for(const tail of [false,true]) test('packed values equal the definition bit for bit, '+(tail?'tail reply':'three streams'),()=>{
  for(const rows of [1,4,5,16]) {
    const x=sample(rows,tail),S=tail?1:3,body=Buffer.from(x.buffer);
    const frame=Buffer.concat([head(rows),body]);
    const {wire,back}=plainInt8(x,S);
    const int8=packFrame(frame,'int8',tail),bf16=packFrame(frame,'bf16',tail);
    assert.equal(int8.length,wireSize(rows,tail,'int8'));
    assert.equal(bf16.length,wireSize(rows,tail,'bf16'));
    assert.ok(int8.subarray(16).equals(wire));
    assert.ok(bf16.subarray(16).equals(plainBf16(x)));
    assert.equal(packFrame(frame,'float32',tail),frame);
    for(const [format,packed] of [['int8',int8],['bf16',bf16]]) {
      // A socket hands over bytes at any alignment.
      const shifted=Buffer.concat([Buffer.alloc(3),packed]).subarray(3);
      const opened=openHeader(shifted.subarray(0,16));
      assert.equal(opened.format,format);
      const result=unpackFrame(opened.head,shifted.subarray(16),format,tail);
      assert.ok(result.subarray(0,16).equals(head(rows)));
      const got=floats(result.subarray(16)),want=format==='int8'?back:floats(Buffer.concat(Array.from({length:x.length},(_,i)=>
        Buffer.concat([Buffer.alloc(2),bf16.subarray(16+2*i,18+2*i)]))));
      for(let i=0;i<got.length;i++) if(got[i]!==want[i]) assert.fail(format+' value '+i+': '+got[i]+' for '+want[i]);
    }
  }
});

test('packed bytes stay the same between releases',()=>{
  // Also produced by a separate C++ program.
  const frame=Buffer.concat([head(4),Buffer.from(sample(4,false).buffer)]);
  assert.equal(sha(packFrame(frame,'int8').subarray(16)),'bd8ffcfe15c5665bcddc237a5332c436378d89a3cfb06b2eea56d33e2027b0ba');
  assert.equal(sha(packFrame(frame,'bf16').subarray(16)),'105a94717933888f0ec201bc550b69995f645e7a7118c3923ad03ba0e4e6c992');
});

test('the largest value of a block always gets code 127',()=>{
  // Random mantissas over every exponent a scale can have, and both sides of
  // the smallest and the largest one.
  const S=3,x=new Float32Array(16*S*E),n=x.length/32,bits=new Uint32Array(x.buffer),low=127*2**-126,most=3.4028e38;
  let s=99;
  const next=()=>s=(Math.imul(s,1664525)+1013904223)>>>0;
  for(let round=0;round<40;round++) {
    const frame=Buffer.concat([head(16),Buffer.alloc(x.length*4)]);
    for(let k=0;k<n;k++) {
      const row=Math.floor(k/(S*E/32)),stream=Math.floor(k/(E/32))%S,b=k%(E/32),at=i=>(row*E+b*32+i)*S+stream;
      for(let i=0;i<32;i++) x[at(i)]=0;
      const i=next()>>>27,exponent=1+(next()>>>8)%253;
      bits[at(i)]=((next()&0x80000000)|(exponent<<23)|(next()>>>9))>>>0;
      if(k%64===0) x[at(i)]=low*(1+((next()>>>8)-2**23)*2**-44);
      if(k%64===1) x[at(i)]=-most*(1-(next()>>>8)*2**-44);
    }
    Buffer.from(x.buffer).copy(frame,16);
    const wire=packFrame(frame,'int8').subarray(16),codes=new Int8Array(new Uint8Array(wire.subarray(0,x.length)).buffer),scales=floats(wire.subarray(x.length));
    for(let k=0;k<n;k++) {
      let high=0;
      for(let i=k*32;i<k*32+32;i++) high=Math.max(high,Math.abs(codes[i]));
      if(high!==(scales[k]?127:0)||(scales[k]&&scales[k]<2**-126)) assert.fail('block '+k+': code '+high+', scale '+scales[k]);
    }
    unpackFrame(head(16),wire,'int8');
  }
});

test('planted errors in packed frames change the result or are refused',()=>{
  const x=values(4*3*E,3),frame=Buffer.concat([head(4),Buffer.from(x.buffer)]),good=packFrame(frame,'int8').subarray(16),n=x.length;
  const want=unpackFrame(head(4),good,'int8');
  const differs=change=>{
    const body=Buffer.from(good);
    change(body);
    assert.ok(!unpackFrame(head(4),body,'int8').equals(want));
  };
  const swap=(b,a,c,size)=>{const t=Buffer.from(b.subarray(a,a+size));b.copy(b,a,c,c+size);t.copy(b,c);};
  differs(b=>b.writeFloatLE(b.readFloatLE(n)*2,n));             // Wrong scale.
  differs(b=>b.copyWithin(32,0,n-32));                          // Codes one block late.
  differs(b=>swap(b,0,3*E,3*E));                                // Two rows swapped.
  differs(b=>swap(b,0,E,E));                                    // Two streams swapped.
  differs(b=>b.copyWithin(n+4,n,b.length-4));                   // Scales one block late.
  const refused=(change,why)=>{
    const body=Buffer.from(good);
    change(body);
    assert.throws(()=>unpackFrame(head(4),body,'int8'),why);
  };
  for(const bad of [NaN,Infinity,-1,-0,3e38]) refused(b=>b.writeFloatLE(bad,n+8),/link scale/);
  refused(b=>b.writeInt8(-128,77),/link code/);
  assert.throws(()=>unpackFrame(head(4),good.subarray(1),'int8'),/length/);
  const half=packFrame(frame,'bf16').subarray(16);
  for(const bad of [0x7f80,0xff80,0x7fc0]) {
    const body=Buffer.from(half);
    body.writeUInt16LE(bad,40);
    assert.throws(()=>unpackFrame(head(4),body,'bf16'),/Nonfinite/);
  }
  // Values that a format cannot carry never leave this site.
  for(const [format,bad] of [['int8',NaN],['int8',-Infinity],['int8',3.4028234663852886e38],['bf16',NaN],['bf16',Infinity],['bf16',3.4028234663852886e38]]) {
    const own=Buffer.from(frame);
    own.writeFloatLE(bad,16+400);
    assert.throws(()=>packFrame(own,format),/Nonfinite/,format+' '+bad);
  }
});

test('a frame names its format, and unknown numbers and names are refused',()=>{
  const late=Buffer.from(head(8,1,0));
  late.write('MSG2');
  const frame=Buffer.concat([late,Buffer.from(values(8*3*E).buffer)]);
  const opened=openHeader(packFrame(frame,'int8').subarray(0,16));
  assert.ok(opened.head.equals(late));
  assert.deepEqual(openHeader(late),{format:'float32',head:late});
  for(const bad of [[0x4d,0x46,0x31,3],[0x4d,0x46,0x31,0],[0x4d,0x46,0x33,1]]) assert.throws(()=>openHeader(Buffer.concat([Buffer.from(bad),Buffer.alloc(12)])),/Unknown link format/);
  assert.equal(linkFormat(undefined),'float32');
  for(const bad of ['fp8','toString','',null,['int8'],['float32'],{toString:'bf16'}])
    assert.throws(()=>linkFormat(bad),/Choose float32, bf16, int8/);
  assert.deepEqual(peerFormats(undefined),['float32']);
  assert.deepEqual(peerFormats(['int8','int4-zstd']),['float32','int8']);
  for(const bad of ['int8',[1],Array(33).fill('int8')]) assert.throws(()=>peerFormats(bad));
});

async function pair(t,compute) {
  const dir=await mkdtemp(join(tmpdir(),'moenet-format-'));
  t.after(()=>rm(dir,{recursive:true,force:true}));
  const model=gpuModel('mxfp4'),manifest={modelSha256:model.sha256,modelBytes:model.bytes,version:4,chain:true,compact:true,segments:true,
    spine:'spine.gguf',spineBytes:1,spineTensors:103,spineSha256:sha('x'),banks:[]};
  for(let i=0;i<4;i++) {
    const file='segment-'+i+'.gguf';
    await writeFile(join(dir,file),String(i));
    manifest.banks.push({file,blocks:routed.slice(i*7,i*7+7),bytes:1,sha256:sha(String(i)),tensors:i===1?225:240});
  }
  const config=async site=>siteConfig({...JSON.parse(await readFile(new URL('../examples/gpu-'+site+'-2gpu.json',import.meta.url),'utf8')),profile:'mxfp4'},16384);
  const up=new PassThrough(),down=new PassThrough(),sent={up:[],down:[]};
  const socket=(name,out)=>({write:(b,done)=>{sent[name].push(Buffer.from(b));return out.write(b,done);},destroy:()=>out.end()});
  let loads=0;
  const open=site=>owner=>{loads++;return {async ready(){},async close(){},async compute(frame){return compute(site,owner.index,frame);}};};
  const listener=await startGpuListener(manifest,await config('linux'),dir,open('linux'),{read:reader(up,true),socket:socket('down',down)});
  listener.done.catch(()=>{});
  const route=await connectGpuSite(manifest,await config('windows'),dir,open('windows'),{read:reader(down,true),socket:socket('up',up)},2);
  t.after(async()=>{await route.close();await listener.close();});
  return {route,listener,sent,up,down,loads:()=>loads};
}

test('sites compute on the rounded values, and the format changes between requests without a reload',async t=>{
  const seen=[];
  // Every worker adds one, so each direction carries different values.
  const x=await pair(t,(site,index,frame)=>{
    if(index===1) seen.push(Buffer.from(frame.subarray(16)));
    const out=Buffer.from(frame),v=floats(out.subarray(16)).map(z=>z+1);
    Buffer.from(v.buffer).copy(out,16);
    return out;
  });
  const start=values(8*3*E,11);
  const through=(v,format)=>{
    if(format==='float32') return v;
    const frame=Buffer.concat([head(8),Buffer.from(v.buffer,v.byteOffset,v.byteLength)]),wire=packFrame(frame,format);
    return floats(unpackFrame(head(8),wire.subarray(16),format).subarray(16));
  };
  const add=(v,n)=>{for(let i=0;i<n;i++) v=v.map(z=>z+1);return v;};
  let seq=0;
  for(const format of ['float32','int8','bf16','float32']) {
    x.route.useFormat(format);
    const ledger=x.route.begin(profiles.loopback);
    seen.length=0;
    const up=x.sent.up.length;
    // The second frame goes back to the start of the first: a rollback.
    for(const position of [0,8,8]) {
      const reply=await x.route.compute(Buffer.concat([head(8,++seq,position),Buffer.from(start.buffer)]));
      const arrived=through(add(start,1),format);
      assert.ok(seen.at(-1).equals(Buffer.from(arrived.buffer)));
      assert.ok(reply.subarray(16).equals(Buffer.from(through(add(arrived,2),format).buffer)));
      assert.ok(reply.subarray(0,16).equals(head(8,seq,position)));
    }
    for(const b of x.sent.up.slice(up)) assert.equal(b.length,wireSize(8,false,format));
    if(format==='float32') assert.equal(x.sent.up.at(-1).toString('latin1',0,4),'MSG1');
    assert.equal(ledger.finished,false);
  }
  assert.equal(x.loads(),3);
});

test('wrong format or sequence fails on the header even if the peer leaves the socket open',async t=>{
  for(const wrongFormat of [true,false]) {
    const x=await pair(t,(site,index,frame)=>frame);
    x.route.begin(profiles.loopback);
    const {write}=x.down;
    x.down.write=(b,done)=>{
      const raw=Buffer.from(b.subarray(0,16));
      if(wrongFormat) raw.set([0x4d,0x46,0x31,2]);
      else raw.writeUInt32LE(2,4);
      return write.call(x.down,raw,done);
    };
    const frame=Buffer.concat([head(8),Buffer.from(values(8*3*E).buffer)]);
    await assert.rejects(limit(x.route.compute(frame),2000),wrongFormat?/Wrong link format/:/Wrong expert reply or sequence/);
  }
});

test('a damaged packed reply and a lost peer end the request on both sites',async t=>{
  let broken=false;
  const x=await pair(t,(site,index,frame)=>{
    if(broken&&index===2) x.down.end();
    return frame;
  });
  x.route.useFormat('int8');
  x.route.begin(profiles.loopback);
  const body=Buffer.from(values(8*3*E).buffer);
  await x.route.compute(Buffer.concat([head(8,1),body]));
  broken=true;
  await assert.rejects(limit(x.route.compute(Buffer.concat([head(8,2,8),body])),5000),/EOF|end|closed/i);
  await assert.rejects(limit(x.listener.done,5000));
  const y=await pair(t,(site,index,frame)=>frame);
  y.route.useFormat('int8');
  y.route.begin(profiles.loopback);
  const {write}=y.down;
  y.down.write=(b,done)=>{
    b=Buffer.from(b);
    b.writeFloatLE(NaN,b.length-4);
    return write.call(y.down,b,done);
  };
  await assert.rejects(limit(y.route.compute(Buffer.concat([head(8,1),body])),5000),/link scale/);
});

test('direct WAN defaults use both endpoints and explicit phase formats require common support',()=>{
  const full=peerFormats(['int8','bf16']),legacy=peerFormats(),packed=peerFormats(['int8']);
  for(const ends of [[full,legacy],[legacy,full]]) {
    assert.equal(negotiatedFormat('wan','mxfp4',ends),'float32');
    assert.throws(()=>negotiatedFormat('wan','mxfp4',ends,'int8'),/cannot use link format int8/);
  }
  assert.equal(negotiatedFormat('wan','mxfp4',[full,packed]),'int8');
  assert.equal(negotiatedFormat('lan','mxfp4',[full,packed]),'float32');
  assert.equal(negotiatedFormat('wan','iq2',[full,packed]),'float32');
  assert.equal(negotiatedFormat('wan','mxfp4',[full,full],'int8:bf16'),'int8:bf16');
  assert.throws(()=>negotiatedFormat('wan','mxfp4',[full,packed],'int8:bf16'),/cannot use link format bf16/);
});
