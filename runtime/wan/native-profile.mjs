// The segment worker declares the build's CPU profile and actual context
// allocation on its binary pipe. Expert-only workers still speak RDY1.
import {batchRows,contextSize,defaultRows,gpuDraftWindow} from './context.mjs';
export const cpuProfile='nano-avx2-v1';
export const segmentVersion=2;
export function segmentReady(frame,owner) {
  if(owner.strictGpu && !/^Vulkan(0|[1-9]\d*)$/.test(owner.device)) throw Error('Strict GPU device required');
  if(frame.length!==24||frame.toString('latin1',0,4)!==(owner.strictGpu?'RDG3':'RDY2')||
     frame.readUInt32LE(4)!==owner.blocks.length||frame.readUInt32LE(8)!==contextSize(owner.context))
    throw Error('Wrong segment worker, context or version. Rebuild both native targets.');
  // A worker says which ends of a hand-off it can use, and only if it was offered them.
  const announced=frame.readUInt32LE(12),handoff=announced&(owner.handoff??0);
  const profile=announced-handoff,cacheBytes=Number(frame.readBigUInt64LE(16));
  // RDG3 bytes 13 and 14 are zero for legacy 8-row / 3-draft workers.
  const rows=owner.strictGpu?batchRows(owner.rows,owner.context):defaultRows;
  const maxDraft=gpuDraftWindow(owner.maxDraft);
  const history=maxDraft===3?0:maxDraft;
  if((history&&owner.strictGpu!==true)||frame[14]!==history)
    throw Error('Wrong rollback window. Rebuild the native worker.');
  const flags=Number(owner.device==='CPU')|(owner.returnHead?2:0)|(owner.sendAhead?4:0)|(rows===defaultRows?0:rows<<8)|(history<<16);
  if(profile!==flags||!Number.isSafeInteger(cacheBytes)||cacheBytes<=0)
    throw Error('Invalid worker arithmetic, row limit or cache metadata. Rebuild the native worker.');
  return {cacheBytes,...(owner.handoff&&{handoff}),cpuProfile:owner.strictGpu?owner.native?'native-'+owner.native.backend+'-v1':'vulkan-strict-v1':profile?cpuProfile:'automatic'};
}
