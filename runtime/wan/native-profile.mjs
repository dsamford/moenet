// The segment worker declares the build's CPU profile and actual context
// allocation on its binary pipe. Expert-only workers still speak RDY1.
import {batchRows,contextSize,defaultRows} from './context.mjs';
export const cpuProfile='nano-avx2-v1';
export const segmentVersion=2;
export function segmentReady(frame,owner) {
  if(owner.strictGpu && !/^Vulkan(0|[1-9]\d*)$/.test(owner.device)) throw Error('Strict GPU device required');
  if(frame.length!==24||frame.toString('latin1',0,4)!==(owner.strictGpu?'RDG3':'RDY2')||
     frame.readUInt32LE(4)!==owner.blocks.length||frame.readUInt32LE(8)!==contextSize(owner.context))
    throw Error('Wrong segment worker, context or version. Rebuild both native targets.');
  const profile=frame.readUInt32LE(12),cacheBytes=Number(frame.readBigUInt64LE(16));
  // The worker confirms a row limit other than the default.
  const rows=owner.strictGpu?batchRows(owner.rows,owner.context):defaultRows;
  if(profile!==(rows===defaultRows?Number(owner.device==='CPU'):rows<<8)||!Number.isSafeInteger(cacheBytes)||cacheBytes<=0)
    throw Error('Invalid worker arithmetic, row limit or cache metadata. Rebuild the native worker.');
  return {cacheBytes,cpuProfile:owner.strictGpu?'vulkan-strict-v1':profile?cpuProfile:'automatic'};
}
