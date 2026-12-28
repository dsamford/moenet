// MSG1 remains the native ABI. In a negotiated compressed session the peer
// stream adds u32 body length and u32 CRC32 of the original residual bytes.
// No JS floating-point conversion or shared dictionary across requests.
import * as zlib from 'node:zlib';
import {header} from './network.mjs';

export const codec='exp-zstd';

export function checkCodec(name) {
  if(name!==codec) throw Error('Unknown residual codec');
  if(!zlib.zstdCompressSync||!zlib.zstdDecompressSync||!zlib.crc32)
    throw Error('exp-zstd requires Node with Zstandard and CRC32 support');
}

function payloadSize(raw) {
  if(raw.length!==16) throw Error('Expected MSG1 header');
  const info=header(raw,raw.readUInt32LE(4));
  if(!info.segment) throw Error('Expected a residual frame');
  return info.upBytes-16;
}

// Validate the length against a checked MSG1 row count *before* reading it.
export function wireLength(prefix) {
  if(prefix.length!==24) throw Error('Expected compressed header');
  const raw=payloadSize(prefix.subarray(0,16)),length=prefix.readUInt32LE(16);
  if(length<=raw*3/4||length>raw) throw Error('Invalid residual body length');
  return length;
}

export function encodeResidual(frame) {
  const size=payloadSize(frame.subarray(0,16));
  if(frame.length!==16+size) throw Error('Wrong residual byte count');
  const raw=frame.subarray(16),n=size/4,exponents=Buffer.allocUnsafe(n);
  // Only the eight exponent bits have consistently low entropy. Keep
  // the sign and 23 fraction bits in a fixed three-byte lane.
  for(let i=0,p=0;i<n;i++,p+=4) exponents[i]=(raw[p+3]<<1)|(raw[p+2]>>>7);
  const zip=zlib.zstdCompressSync(exponents,{params:{[zlib.constants.ZSTD_c_compressionLevel]:1}});
  const store=zip.length>=n,length=store?size:3*n+zip.length;
  const result=Buffer.allocUnsafe(24+length);
  frame.copy(result,0,0,16);
  result.writeUInt32LE(length,16);
  result.writeUInt32LE(zlib.crc32(raw),20);
  if(store) raw.copy(result,24);
  else {
    zip.copy(result,24);
    for(let p=0,q=24+zip.length;p<size;p+=4,q+=3) {
      result[q]=raw[p];
      result[q+1]=raw[p+1];
      result[q+2]=(raw[p+2]&127)|(raw[p+3]&128);
    }
  }
  return result;
}

export function decodeResidual(wire) {
  const length=wireLength(wire.subarray(0,24)),size=payloadSize(wire.subarray(0,16));
  if(wire.length!==24+length) throw Error('Truncated or oversized residual body');
  const frame=Buffer.allocUnsafe(16+size);
  wire.copy(frame,0,0,16);
  const raw=frame.subarray(16);
  if(length===size) wire.copy(raw,0,24);
  else {
    const n=size/4,start=24+length-3*n;
    const exponents=zlib.zstdDecompressSync(wire.subarray(24,start),{
      maxOutputLength:n,params:{[zlib.constants.ZSTD_d_windowLogMax]:20}
    });
    if(exponents.length!==n) throw Error('Incorrect exponent count');
    for(let i=0,p=0,q=start;i<n;i++,p+=4,q+=3) {
      raw[p]=wire[q];
      raw[p+1]=wire[q+1];
      raw[p+2]=(wire[q+2]&127)|(exponents[i]<<7);
      raw[p+3]=(wire[q+2]&128)|(exponents[i]>>>1);
    }
  }
  if(zlib.crc32(raw)!==wire.readUInt32LE(20)) throw Error('Residual checksum mismatch');
  return frame;
}
