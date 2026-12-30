// How values travel between two sites. The native workers always see float32.
// Each packed frame names its own format, and a reply uses the format of its
// request, so the coordinator can change it between two requests.
//   bf16: the upper half of a float32, rounded to nearest, ties to even.
//   int8: one float32 scale (largest magnitude / 127) for 32 neighboring
//         values of one stream, codes rounded to nearest, ties to even. A
//         block that would need a subnormal scale (all values below 1.5e-36)
//         is sent as zeros with scale zero.
// Both round. Only float32 keeps the bytes of the native frame.
import {replySize} from './network.mjs';

const block=32,round=Math.fround;
// Below this a float32 loses digits, and largest/scale could pass 127.
const smallest=2**-126;
// The number is the last byte of the frame header. A later step, such as
// lossless coding on top of int8, takes the next free number.
const numbers={float32:0,bf16:1,int8:2};
export const linkFormats=Object.keys(numbers);
export const packedFormats=linkFormats.filter(f=>f!=='float32');
export function linkFormat(value='float32') {
  if(typeof value!=='string'||!Object.hasOwn(numbers,value)) throw Error('Unknown link format. Choose '+linkFormats.join(', '));
  return value;
}
// A policy selects one ordinary format per frame at the coordinator.
export function phaseFormats(value='float32') {
  if(typeof value!=='string') throw Error('Unknown link format');
  const parts=value.split(':');
  if(parts.length>2) throw Error('Unknown link format. Choose PREFILL:DECODE');
  const prefill=linkFormat(parts[0]),decode=linkFormat(parts[1]??prefill);
  return {prefill,decode,name:prefill===decode?prefill:prefill+':'+decode};
}

// '+' fits the shared report word schema on earlier releases.
export function reportedFormats(value='float32') {
  if(typeof value!=='string') throw Error('Unknown link format');
  return phaseFormats(value.replace('+',':'));
}

// Where nobody chose a format. int8 sends 28% of the bytes, and in our test 3,360
// answers were as often correct as with float32. That test used the MXFP4 model, so
// iq2 stays exact, as do local links and peers that read float32 only.
export function usualFormat(kind,profile,readable) {
  return kind==='wan'&&profile!=='iq2'&&readable.includes('int8')?'int8':'float32';
}

// A coordinator link has one peer. A direct hop needs a format supported
// by both workers. A specific user choice must be honored on every endpoint.
export function negotiatedFormat(kind,profile,ends,requested) {
  const common=linkFormats.filter(f=>ends.length&&ends.every(formats=>formats.includes(f)));
  const {name,prefill,decode}=phaseFormats(requested??usualFormat(kind,profile,common));
  for(const f of [prefill,decode]) if(!common.includes(f))
    throw Error('This worker cannot use link format '+f+'. Upgrade it, or choose --'+kind+'-format float32');
  return name;
}

// What an authenticated peer says it can read. Names from a newer one are ignored.
export function peerFormats(offered) {
  if(offered===undefined) return ['float32'];
  if(!Array.isArray(offered)||offered.length>32||offered.some(f=>typeof f!=='string')) throw Error('Invalid link formats');
  return linkFormats.filter(f=>f==='float32'||offered.includes(f));
}

// MSG1 and MSG2 become MF1 and MF2 with the format number behind them.
const M=0x4d,F=0x46;
export function openHeader(raw) {
  if(raw[0]!==M||raw[1]!==F) return {format:'float32',head:raw};
  const format=packedFormats.find(f=>numbers[f]===raw[3]);
  if(!format||(raw[2]!==0x31&&raw[2]!==0x32)) throw Error('Unknown link format');
  const head=Buffer.from(raw);
  head.write('MSG');
  head[3]=raw[2];
  return {format,head};
}
function packedHeader(head,format) {
  const text=head.toString('latin1',0,4);
  if(text!=='MSG1'&&text!=='MSG2') throw Error('Expected a segment frame');
  const b=Buffer.from(head.subarray(0,16));
  b[1]=F;
  b[2]=head[3];
  b[3]=numbers[format];
  return b;
}
// Bytes on the wire, with the 16-byte header. `tail` is the short reply of one
// normalized stream instead of three residual streams.
// An adapter must be selected before decoding a frame. Never infer the
// model from a byte count or let a peer choose an arbitrary width.
export function activationCodec(width) {
  if(!Number.isSafeInteger(width)||width<=0||width%block||width>65536) throw Error('Invalid stream width');
  return Object.freeze({
    wireSize:(rows,tail,format)=>size(width,rows,tail,format),
    packFrame:(frame,format,tail=false)=>encode(width,frame,format,tail),
    unpackFrame:(head,body,format,tail=false)=>decode(width,head,body,format,tail)
  });
}
export const {wireSize,packFrame,unpackFrame}=activationCodec((replySize(1,true)-16)/4);
function size(width,rows,tail,format) {
  const raw=rows*width*(tail?1:3)*4;
  return 16+(format==='bf16'?raw/2:format==='int8'?raw/4+raw/block:raw);
}

// A socket chunk can start anywhere. Typed arrays need their alignment.
const view=(Type,b)=>{
  const bytes=b.byteOffset%Type.BYTES_PER_ELEMENT?new Uint8Array(b):b;
  return new Type(bytes.buffer,bytes.byteOffset,bytes.byteLength/Type.BYTES_PER_ELEMENT);
};
const bad=()=>{throw Error('Nonfinite value for the link');};

function encode(width,frame,format,tail) {
  if(format==='float32') return frame;
  const body=frame.subarray(16),rows=body.length/(4*width*(tail?1:3));
  if(!Number.isSafeInteger(rows)||rows<1) throw Error('Wrong link frame length');
  const wire=Buffer.from(new ArrayBuffer(size(width,rows,tail,format)));
  packedHeader(frame,format).copy(wire);
  if(format==='bf16') {
    const bits=view(Uint32Array,body),out=view(Uint16Array,wire.subarray(16));
    for(let i=0;i<bits.length;i++) {
      const u=bits[i],half=(u+0x7fff+((u>>>16)&1))>>>16;
      if((u&0x7f800000)===0x7f800000||(half&0x7f80)===0x7f80) bad();
      out[i]=half;
    }
    return wire;
  }
  const x=view(Float32Array,body),streams=tail?1:3,step=block*streams;
  const codes=view(Int8Array,wire.subarray(16,16+x.length)),scales=view(Float32Array,wire.subarray(16+x.length));
  let at=0,k=0;
  for(let row=0;row<x.length;row+=width*streams) for(let s=0;s<streams;s++) for(let b=0;b<width;b+=block,k++) {
    const from=row+b*streams+s,end=from+step;
    let most=0,finite=0;
    for(let i=from;i<end;i+=streams) {
      const a=Math.abs(x[i]);
      if(a>most) most=a;
      finite+=a*0;
    }
    let scale=round(most/127);
    if(finite!==0||round(scale*127)===Infinity) bad();
    if(scale<smallest) scale=0;
    scales[k]=scale;
    if(scale===0) {
      codes.fill(0,at,at+=block);
      continue;
    }
    // A float32 near 3 * 2^22 has no fraction bits: adding it rounds to the
    // nearest integer, ties to even.
    for(let i=from;i<end;i+=streams) codes[at++]=round(round(x[i]/scale)+12582912)-12582912;
  }
  return wire;
}

// The body comes from another machine: check everything the format can break.
function decode(width,head,body,format,tail) {
  if(format==='float32') return Buffer.concat([head,body]);
  const n=format==='bf16'?body.length/2:body.length/(1+4/block);
  if(!Number.isSafeInteger(n)||n<1||n%(tail?width:width*3)) throw Error('Wrong link frame length');
  const frame=Buffer.from(new ArrayBuffer(16+n*4));
  head.copy(frame,0,0,16);
  if(format==='bf16') {
    const half=view(Uint16Array,body),out=view(Uint32Array,frame.subarray(16));
    for(let i=0;i<n;i++) {
      if((half[i]&0x7f80)===0x7f80) throw Error('Nonfinite link value');
      out[i]=half[i]<<16;
    }
    return frame;
  }
  const codes=view(Int8Array,body.subarray(0,n)),scales=view(Float32Array,body.subarray(n)),out=view(Float32Array,frame.subarray(16));
  const streams=tail?1:3,step=block*streams;
  let at=0,k=0;
  for(let row=0;row<n;row+=width*streams) for(let s=0;s<streams;s++) for(let b=0;b<width;b+=block,k++) {
    const scale=scales[k],from=row+b*streams+s,end=from+step;
    if(!(scale>=0)||Object.is(scale,-0)||round(scale*127)===Infinity) throw Error('Invalid link scale');
    for(let i=from;i<end;i+=streams) {
      const code=codes[at++];
      if(code===-128) throw Error('Invalid link code');
      out[i]=code*scale;
    }
  }
  return frame;
}

// Counts one direction of one request, for the run report.
export function linkMeter() {
  let out,back,sent,received,pack,unpack;
  // The first format, and the later one if it changed.
  const name=(seen,to)=>{const [first]=seen?.split('+')??[to];return first===to?to:first+'+'+to;};
  function sending(to,bytes) {
    out=name(out,to);
    sent+=bytes;
  }
  const meter={
    reset() {out=back=undefined;sent=received=pack=unpack=0;},
    pack(frame,to,tail) {
      const start=performance.now(),wire=packFrame(frame,to,tail);
      if(to!=='float32') pack+=performance.now()-start;
      sending(to,wire.length);
      return wire;
    },
    unpack(head,body,from,tail) {
      const start=performance.now(),frame=unpackFrame(head,body,from,tail);
      if(from!=='float32') unpack+=performance.now()-start;
      received+=16+body.length;
      back=name(back,from);
      return frame;
    },
    // Bytes handed on unread between two links of the same format.
    count(format,{sentBytes=0,receivedBytes=0}) {
      if(sentBytes) sending(format,sentBytes);
      if(receivedBytes) back=name(back,format);
      received+=receivedBytes;
    },
    // A hop of a direct route may only receive.
    fields:()=>({format:out??back??'float32',sentBytes:sent,receivedBytes:received,packMs:Number(pack.toFixed(3)),unpackMs:Number(unpack.toFixed(3))})
  };
  meter.reset();
  return meter;
}
