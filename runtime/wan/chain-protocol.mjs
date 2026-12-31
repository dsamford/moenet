import {createHash,randomBytes} from 'node:crypto';
import {gpuLayout,nativeExperts,targetByHash} from './gpu-model.mjs';
import {batchRows,contextCode,defaultRows,gpuDraftWindow,gpuWarmReserve} from './context.mjs';
import {legacyPipeline,pipelineDepth} from './lanes.mjs';
import {segmentVersion} from './native-profile.mjs';
import {indexDigest,isLayerIndex,layerLayout,maxCards} from './layer-files.mjs';
import {routed,segmentRowBytes} from './network.mjs';

// One hello per mTLS session. The coordinator sends the same bytes to
// both ends of the chain. The final worker compares the two entire buffers.
// MNC4 | version, codec, log2(context/4096), strict GPU flag | nonce[16] | digest[32] |
// devices[4] (u32 LE) | directed link rates[5] (f64 LE).
export const helloBytes=112;
const devicesAt=56,ratesAt=72;
const legacyOutput=16,batchAt=88;

function identity(m) {
  if(isLayerIndex(m)) return indexDigest(m.profile);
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
  if(gpuDraftWindow(owner?.maxDraft)!==3) throw Error('Extended rollback requires a grouped GPU site');
  if(!Number.isInteger(index)||index<0||index>=4||!Array.isArray(owner?.blocks)||owner.blocks.length!==7||
     routed.slice(7*index,7*index+7).some((b,j)=>owner.blocks[j]!==b))
    throw Error('Invalid chain worker role or index');
  return chainDevice(owner);
}

function chainDevice(owner) {
  if(owner.chain!==true||owner.compact!==true||owner.segment!==true)
    throw Error('Invalid chain worker role');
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

// MNG2 is the same message for one file per layer. It binds the pinned index
// of those files and the box of every worker.
// MNG1 keeps the 112-byte envelope with a deployment fingerprint
// instead of four device IDs and five codec hints. GPU sites use raw frames.
// Addresses are local routing choices, independent of TLS identities.
// Sessions with one file per layer name the box of every worker. The boxes form
// a chain, so the workers of a box are adjacent and hold consecutive layers.
export const layerSession=owners=>Array.isArray(owners)&&owners.some(o=>o?.box!==undefined);
export const lastBox=owners=>owners.at(-1).box??1;
export const boxOwners=(owners,box)=>owners.filter((o,i)=>(o.box??Number(i>0))===box);
function validateBoxes(owners) {
  const devices=new Map();
  let box=0;
  for(const o of owners) {
    if(!Number.isInteger(o?.box)||(o.box!==box&&o.box!==box+1)||(o===owners[0]&&o.box!==0))
      throw Error('GPU workers must follow the order of their boxes');
    box=o.box;
    const seen=devices.get(box)??[];
    if(seen.includes(o.device)) throw Error('GPU workers of one box must use distinct devices');
    if(seen.length===maxCards) throw Error('Expected at most '+maxCards+' GPUs per box');
    devices.set(box,[...seen,o.device]);
  }
  // One computer can hold every layer, but then on several cards.
  if(box<1&&owners.length<2) throw Error('Expected GPU workers on two boxes, or several on one');
}

export function validateGroups(owners,profile) {
  const layers=layerSession(owners);
  if(layers) validateBoxes(owners);
  else if(!Array.isArray(owners)||![2,3].includes(owners.length))
    throw Error('Expected two or three GPU workers');
  const {returnHead=false}=owners[0]??{};
  if(typeof returnHead!=='boolean'||(returnHead&&!nativeExperts(profile))) throw Error('Invalid GPU return mode');
  const explicit=layers||owners.some(o=>o?.layerCounts!==undefined);
  const counts=owners.map(o=>o?.blocks?.length);
  const layout=layers?layerLayout(counts):gpuLayout(owners.length-1,profile,explicit?counts:undefined);
  const {outputCap=legacyOutput,warmPrefix=0,promptTokens,context}=owners[0];
  const maxDraft=gpuDraftWindow(owners[0].maxDraft);
  if(!Number.isSafeInteger(outputCap)||outputCap<2||outputCap+promptTokens>context||
     (warmPrefix!==0&&(!Number.isSafeInteger(warmPrefix)||warmPrefix<=2048||
       warmPrefix>Math.min(promptTokens,context-gpuWarmReserve(maxDraft)))))
    throw Error('Invalid GPU output capacity or warm-up prefix');
  const {sendAhead}=owners[0];
  if(sendAhead!==undefined&&(sendAhead!==true||maxDraft===3)) throw Error('Invalid GPU send-ahead mode');
  batchRows(owners[0].rows,context);
  pipelineDepth(owners[0].depth);
  const same=(given,wanted)=>Array.isArray(given)&&given.length===wanted.length&&wanted.every((x,j)=>given[j]===x);
  for(const [i,{segments,blocks}] of layout.entries()) {
    const owner=owners[i];
    if(owner?.index!==i||owner.strictGpu!==true||owner.codec!==undefined||
       (explicit&&!same(owner.layerCounts,counts))||
       !same(owner.segments,segments)||!same(owner.blocks,blocks)||
       !Number.isSafeInteger(owner.promptTokens)||owner.promptTokens<1||owner.promptTokens>owner.context||
       (owner.outputCap===undefined?legacyOutput:owner.outputCap)!==outputCap||
       (owner.warmPrefix===undefined?0:owner.warmPrefix)!==warmPrefix||
       owner.context!==owners[0].context||owner.promptTokens!==owners[0].promptTokens||
       (owner.returnHead??false)!==returnHead||owner.rows!==owners[0].rows||owner.depth!==owners[0].depth||
       gpuDraftWindow(owner.maxDraft)!==maxDraft||owner.sendAhead!==sendAhead)
      throw Error('Invalid GPU worker group or stage');
    chainDevice(owner);
  }
  if(!layers&&owners.length===3&&owners[1].device===owners[2].device)
    throw Error('Linux GPU workers must use distinct devices');
}

function groupedHello(manifest,owners,nonce,box) {
  validateGroups(owners,targetByHash(manifest.modelSha256).id);
  const layers=layerSession(owners);
  if(layers!==isLayerIndex(manifest)) throw Error('Layer files and worker assignment do not match');
  const b=Buffer.alloc(helloBytes);
  b.write(layers?'MNG2':'MNG1');
  b[4]=segmentVersion;
  b[5]=owners.length;
  b[6]=contextCode(owners[0].context);
  b[7]=1;
  nonce.copy(b,8);
  identity(manifest).copy(b,24);
  // Exact ordered block lists bind the counts and even a boundary within a
  // shared GGUF. Keep the byte-identical MNG1 fingerprint for legacy layouts.
  const roles=owners.map(o=>[o.index,o.segments,o.blocks,o.device,o.promptTokens,...(layers?[o.box]:[])]);
  const {outputCap=legacyOutput,warmPrefix=0}=owners[0];
  if(outputCap!==legacyOutput||warmPrefix!==0) roles.push([outputCap,warmPrefix]);
  // Bind both sides to the same retained history without changing a fixed
  // session's fingerprint. A legacy site will reject the new digest.
  const maxDraft=gpuDraftWindow(owners[0].maxDraft);
  if(maxDraft!==3) roles.push({maxDraft});
  if(owners[0].returnHead) roles.push({returnHead:true});
  if(owners[0].sendAhead) roles.push({sendAhead:true});
  // A longer chain also names the box that is addressed, and how frames get
  // from each box to the next one: `direct`, or `relay` through the coordinator.
  const boxes=lastBox(owners);
  if(boxes>1) {
    if(!Number.isInteger(box)||box<1||box>boxes) throw Error('Invalid GPU box');
    roles.push({hops:owners[0].hops??Array(boxes-1).fill('relay'),box});
  }
  createHash('sha256').update(JSON.stringify(roles)).digest().copy(b,56);
  // Zero means 8 rows and at most 8 batches in flight, as in alpha.8.
  const {rows=0,depth=0}=owners[0];
  b[batchAt]=rows;
  b[batchAt+1]=depth;
  return b;
}

export function gpuHello(manifest,owners,box=1,nonce=randomBytes(16)) {
  return groupedHello(manifest,owners,nonce,box);
}

export function verifyGpuHello(b,manifest,owners,box=1) {
  if(!Buffer.isBuffer(b)||b.length!==helloBytes||b.subarray(8,24).every(v=>v===0))
    throw Error('Malformed GPU site hello');
  const {rows=defaultRows,depth=legacyPipeline}=owners[0];
  const theirs=[b[batchAt]||defaultRows,b[batchAt+1]||legacyPipeline];
  if(theirs[0]!==rows||theirs[1]!==depth)
    throw Error('The coordinator uses '+theirs[0]+' rows and up to '+theirs[1]+' batches in flight, this site '+
      rows+' and '+depth+'. Set the same --rows and --pipeline on both sites');
  if(!b.equals(groupedHello(manifest,owners,b.subarray(8,24),box)))
    throw Error('GPU site deployment or stage mismatch');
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
