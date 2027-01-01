// Flow control and native joining are separate. Several frames can be in
// flight even when the GPU has space to compute only one at a time.
import {joinedRows,joinedEnvironment} from './joined-rows.mjs';
import {freemem} from 'node:os';
import {frameLimit,gpuPipeline,maxPipeline,maxPrefillRows,pipelineDepth} from './lanes.mjs';
import {wireSize} from './link-format.mjs';
import {flashCodec} from './flash-codec.mjs';

export function prefillOffer(model,{cards=1,relays=0,available=Math.min(freemem(),process.availableMemory?.()??Infinity),
  queueMiB=process.env.MOENET_PREFILL_QUEUE_MIB??2048}={}) {
  if(!['nano','flash'].includes(model)||!Number.isSafeInteger(cards)||cards<1||
     !Number.isSafeInteger(relays)||relays<0||!(available>=0)||
     !Number.isSafeInteger(Number(queueMiB))||Number(queueMiB)<1||Number(queueMiB)>4096)
    throw Error('Invalid prefill capacity or MOENET_PREFILL_QUEUE_MIB (1-4096)');
  // Budget full-precision expansion, both directions, copies per local
  // stage and relay, and 4 KiB overhead at the smallest frame width.
  const size=model==='flash'?flashCodec.wireSize:wireSize;
  const bytes=(size(8,false,'float32')+4096)*(4+2*cards+2*relays);
  const budget=Math.min(Math.floor(available/16),Number(queueMiB)*2**20);
  return {v:1,rows:Math.min(maxPrefillRows,8*Math.floor(budget/bytes))};
}

export function readOffer(offer) {
  if(offer?.v!==1) return undefined;
  if(!Number.isSafeInteger(offer.rows)||offer.rows<0||offer.rows>maxPrefillRows||offer.rows%8)
    throw Error('Invalid prefill window offer');
  return {v:1,rows:offer.rows};
}

export function checkWindow(rows,depth,version,offer) {
  pipelineDepth(depth,rows);
  if(version===undefined&&depth<=maxPipeline) return;
  if(version!==1||!readOffer(offer)||depth*rows>offer.rows)
    throw Error('Unnegotiated or oversized prefill window');
}

// Snapshot once at admission. Never resize a resident queue mid-request.
export function prefillWindow({model,rows,requested,offers,local,decoder,legacy=maxPipeline}) {
  const limit=frameLimit(rows),peers=offers.map(readOffer);
  const upgraded=(decoder===limit||decoder===1024/rows)&&peers.every(Boolean);
  const most=Math.min(upgraded?Math.min(decoder,limit):legacy,Math.floor(readOffer(local).rows/rows),
    ...peers.filter(Boolean).map(o=>Math.floor(o.rows/rows)));
  if(most<(model==='flash'?2:1)) throw Error('Insufficient prefill queue memory for '+model);
  // Even a legacy route can use its agreed frame limit. Only upgraded
  // sessions can exceed it or join frames for a single GPU execution.
  const depth=gpuPipeline(requested,most,upgraded?rows:undefined);
  if(model==='flash'&&depth<2) throw Error('Flash requires a pipeline of at least two frames');
  return {depth,...(upgraded&&{prefill:1,maxDepth:most})};
}

export function joinScope(rows,depth,version) {
  if(version!==1||rows!==16||depth<4) return {};
  const joinRows=2**Math.floor(Math.log2(rows*depth/2));
  return {joinRows,joinWaitUs:0,joinPolicy:'ready-v1/'+depth};
}

// Local-only upper bounds. The native implementation must check its actual
// workspace requirements. Never authorize extra scratch on missing evidence.
export function nativeWindow({rows,depth,prefill,slackBytes,worker,split,rowBytes},source=process.env) {
  if(prefill!==1) return {};
  frameLimit(rows);
  if(!Number.isSafeInteger(depth)) throw Error('Missing prefill depth');
  pipelineDepth(depth,rows);
  const spare=Number.isSafeInteger(slackBytes)&&slackBytes>0?slackBytes:0;
  const cap=joinedRows({worker,rows,depth,spareBytes:spare,split,rowBytes},source);
  return {...joinedEnvironment(cap),MOENET_PREFILL_WINDOW_ROWS:String(rows*depth),MOENET_PREFILL_SPARE_BYTES:String(spare)};
}
