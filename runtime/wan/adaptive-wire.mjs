import {header} from './network.mjs';
import {checkCodec,codec,encodeResidual,decodeResidual,wireLength} from './residual.mjs';

// Create one instance per directed link. Only completed attempts update
// either estimate. A bypass supplies no evidence about compressibility.
export function compressionPolicy() {
  let savings=.15,combinedNsPerByte=6,skipped=0;
  const alpha=.25;
  return {
    choose(mbps,rawBytes) {
      if(!Number.isSafeInteger(rawBytes)||rawBytes<1||
         (mbps!==null&&(!Number.isFinite(mbps)||mbps<=0))) throw Error('Invalid residual link or size');
      if(mbps===null) return false;
      // At 1 Mbps a byte takes 8000 ns. RTT is equal for both choices.
      const savedNs=rawBytes*savings*8000/mbps;
      if(savedNs>rawBytes*combinedNsPerByte) return true;
      // Re-sample stale marginal or slow links without adding periodic
      // codec overhead to high-bandwidth links.
      if(mbps<=300&&++skipped>=16) {
        skipped=0;
        return true;
      }
      return false;
    },
    observe(rawBytes,encodedBytes,encodeNs) {
      if(!Number.isSafeInteger(rawBytes)||rawBytes<1||!Number.isSafeInteger(encodedBytes)||
         encodedBytes<1||encodedBytes>rawBytes||!Number.isSafeInteger(encodeNs)||encodeNs<0||
         (encodeNs===0&&encodedBytes!==rawBytes)) throw Error('Invalid residual observation');
      if(encodeNs===0) return;
      skipped=0;
      // A failed attempt sends rawBytes, so it records zero savings while
      // still paying for the attempt. Approximate decoder cost by encoder cost.
      savings+=alpha*((rawBytes-encodedBytes)/rawBytes-savings);
      combinedNsPerByte+=alpha*(2*encodeNs/rawBytes-combinedNsPerByte);
    }
  };
}

function nativeBytes(prefix) {
  if(prefix.length!==16) throw Error('Expected segment header');
  const info=header(prefix,prefix.readUInt32LE(4));
  if(!info.segment) throw Error('Expected MSG1 or MSG2 segment');
  return info.upBytes;
}

const elapsedNs=start=>Math.max(1,Number(process.hrtime.bigint()-start));

export function packResidual(frame,attempt) {
  if(!Buffer.isBuffer(frame)||frame.length!==nativeBytes(frame.subarray(0,16)))
    throw Error('Wrong residual byte count');
  if(!attempt) return {wire:frame,encodeNs:0};
  checkCodec(codec);
  const start=process.hrtime.bigint();
  const wire=encodeResidual(frame);
  if(wire.length>=frame.length) return {wire:frame,encodeNs:elapsedNs(start)};
  wire.write('MSZ'); // Preserve the native version byte.
  return {wire,encodeNs:elapsedNs(start)};
}

async function exact(read,n) {
  const b=await read(n);
  if(!Buffer.isBuffer(b)||b.length!==n) throw Error('Invalid residual read length');
  return b;
}

export async function readResidual(read,allowCompressed,allowEnd=false) {
  const first=await read(16,allowEnd);
  if(allowEnd&&first===null) return null;
  if(!Buffer.isBuffer(first)||first.length!==16) throw Error('Invalid residual read length');
  const magic=first.toString('latin1',0,4);
  if(magic!=='MSZ1'&&magic!=='MSZ2') {
    const bytes=nativeBytes(first);
    const frame=Buffer.concat([first,await exact(read,bytes-16)]);
    return {frame,decodeNs:0,bytes,compressed:false};
  }
  if(allowCompressed!==true) throw Error('Compressed residual not negotiated');
  checkCodec(codec);
  // Restore MSG1 or MSG2 in a private header before passing it to the
  // bounded length and CRC checks. Never mutate the stream reader's buffer.
  const prefix=Buffer.from(first);
  prefix.write('MSG');
  const rawBytes=nativeBytes(prefix);
  const extended=Buffer.concat([prefix,await exact(read,8)]);
  const length=wireLength(extended);
  if(24+length>=rawBytes) throw Error('Compressed residual must be smaller than raw');
  const wire=Buffer.concat([extended,await exact(read,length)]);
  const start=process.hrtime.bigint();
  const frame=decodeResidual(wire);
  return {frame,decodeNs:elapsedNs(start),bytes:wire.length,compressed:true};
}
