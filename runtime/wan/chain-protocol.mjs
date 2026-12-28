import {createHash,randomBytes} from 'node:crypto';
import {contextCode} from './context.mjs';
import {segmentVersion} from './native-profile.mjs';
import {routed,segmentRowBytes} from './network.mjs';

// One hello per mTLS session. The coordinator sends the same bytes to
// both ends of the chain. The final worker compares the two entire buffers.
// MNC4 | version, codec, log2(context/4096), strict GPU flag | nonce[16] | digest[32] |
// devices[4] (u32 LE) | directed link rates[5] (f64 LE).
export const helloBytes=112;
const devicesAt=56,ratesAt=72;

function identity(m) {
  if(m?.version!==4||!Array.isArray(m.banks)||m.banks.length!==4) throw Error('Expected v4 chain manifest');
  const digest=createHash('sha256');
  // Fixed-width binary digests exclude deployment fields and JSON order.
  for(const hash of [m.modelSha256,m.spineSha256,...m.banks.map(b=>b?.sha256)]) {
    if(typeof hash!=='string'||!/^[a-f0-9]{64}$/i.test(hash)) throw Error('Invalid chain artifact digest');
    digest.update(hash,'hex');
  }
  return digest.digest();
}

function deviceId(owner,index) {
  if(!Number.isInteger(index)||index<0||index>=4||owner?.chain!==true||owner.compact!==true||
     owner.segment!==true||!Array.isArray(owner.blocks)||owner.blocks.length!==7||
     routed.slice(7*index,7*index+7).some((b,j)=>owner.blocks[j]!==b))
    throw Error('Invalid chain worker role or index');
  if(owner.codec!==undefined&&owner.codec!=='adaptive') throw Error('Invalid chain codec');
  if(owner.strictGpu!==undefined&&typeof owner.strictGpu!=='boolean') throw Error('Invalid strict GPU mode');
  if(owner.device==='CPU') {
    if(owner.strictGpu) throw Error('Strict GPU chain rejects CPU workers');
    return 0;
  }
  if(typeof owner.device!=='string'||!/^Vulkan(0|[1-9]\d*)$/.test(owner.device))
    throw Error('Invalid chain device');
  const id=1+Number(owner.device.slice(6));
  if(id>0xffffffff) throw Error('Chain device index out of range');
  return id;
}

function rate(mbps) {
  if(!Number.isFinite(mbps)||mbps<1||mbps>8000) throw Error('Invalid chain bandwidth');
  return mbps;
}

export function chainHello(manifest,owners,mbps) {
  if(!Array.isArray(owners)||owners.length!==4||!Array.isArray(mbps)||mbps.length!==5)
    throw Error('Expected four workers and five chain link rates');
  const b=Buffer.alloc(helloBytes);
  b.write('MNC4');
  b[4]=segmentVersion;
  b[5]=Number(owners[0]?.codec==='adaptive');
  b[6]=contextCode(owners[0]?.context);
  b[7]=Number(owners[0]?.strictGpu===true);
  randomBytes(16).copy(b,8);
  identity(manifest).copy(b,24);
  for(const [i,owner] of owners.entries()) {
    b.writeUInt32LE(deviceId(owner,i),devicesAt+i*4);
    if(contextCode(owner.context)!==b[6]) throw Error('Inconsistent chain contexts');
    if(Number(owner.strictGpu===true)!==b[7]) throw Error('Inconsistent strict GPU mode');
    if(owner.codec!==owners[0].codec) throw Error('Inconsistent chain codecs');
  }
  for(const [i,value] of mbps.entries()) b.writeDoubleLE(rate(value),ratesAt+i*8);
  return b;
}

export function verifyHello(b,manifest,index,owner) {
  if(!Buffer.isBuffer(b)||b.length!==helloBytes||b.toString('latin1',0,4)!=='MNC4'||
     b[4]!==segmentVersion||b[6]!==contextCode(owner.context)||b[7]!==Number(owner.strictGpu===true)||b.subarray(8,24).every(v=>v===0))
    throw Error('Malformed chain hello');
  if(!identity(manifest).equals(b.subarray(24,56))) throw Error('Chain artifact identity mismatch');
  const id=deviceId(owner,index);
  if(b[5]!==Number(owner.codec==='adaptive')||b.readUInt32LE(devicesAt+index*4)!==id)
    throw Error('Chain worker device or codec mismatch');
  const mbps=Array.from({length:5},(_,i)=>rate(b.readDoubleLE(ratesAt+i*8)));
  return {mbps};
}

const fields=['bytes','encodeNs','decodeNs','serviceUs'];
function validateStats(record) {
  if(!fields.every(k=>Number.isInteger(record?.[k])&&record[k]>=0&&record[k]<=0xffffffff))
    throw Error('Invalid chain stats value');
  // Without the native header, check whether *any* supported row count
  // could produce this MSG1 or strictly smaller MSZ1 transfer.
  const {bytes,encodeNs}=record;
  const rows=Math.ceil((bytes-16)/segmentRowBytes),raw=rows*segmentRowBytes;
  if(rows<1||rows>64||(bytes!==16+raw&&(bytes<=24+raw*3/4||!encodeNs)))
    throw Error('Invalid chain residual byte count');
}

export function readStats(buffer) {
  if(!Buffer.isBuffer(buffer)||buffer.length%16||buffer.length>64) throw Error('Invalid chain stats length');
  const records=[];
  for(let offset=0;offset<buffer.length;offset+=16) {
    const record={};
    for(const [i,key] of fields.entries()) record[key]=buffer.readUInt32LE(offset+i*4);
    validateStats(record);
    records.push(record);
  }
  return records;
}

export function appendStats(previousBuffer,record) {
  if(readStats(previousBuffer).length===4) throw Error('Chain stats already complete');
  validateStats(record);
  const next=Buffer.allocUnsafe(16);
  for(const [i,key] of fields.entries()) next.writeUInt32LE(record[key],i*4);
  return Buffer.concat([previousBuffer,next]);
}
