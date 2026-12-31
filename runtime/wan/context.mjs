import {maxContext} from './network.mjs';
export const defaultContext=4096;
export function contextSize(value=defaultContext) {
  if(!Number.isInteger(value)||value<defaultContext||value>maxContext||(value&(value-1)))
    throw Error('Context must be a power of two from 4096 to 1048576');
  return value;
}
// Prompt rows per GPU batch. Attention scores take rows * context * 16 heads *
// 4 bytes, so allow no more than the default needs with the full window.
export const defaultRows=8,maxRows=16;
// A missing rollback window always denotes the original three drafts.
// Every strict GPU tile must hold the last token plus a full draft.
export const maxGpuDraft=7;
export function gpuDraftWindow(maxDraft=3) {
  if(maxDraft!==3&&maxDraft!==maxGpuDraft) throw Error('Invalid GPU rollback window');
  return maxDraft;
}
// Sending ahead: guesses in a chain's first batch and in each batch sent before
// earlier replies are back. All unconfirmed guesses must fit the rollback window.
export const defaultAhead='ahead-1-2';
export function aheadPattern(name) {
  const m=typeof name==='string'?/^ahead-([1-6])-([1-6])$/.exec(name):null;
  if(!m) return null;
  const [first,next]=[+m[1],+m[2]];
  if(first+next>maxGpuDraft) throw Error('Send-ahead patterns allow '+maxGpuDraft+' unconfirmed guesses');
  return {first,next};
}
export function gpuWarmReserve(maxDraft) {
  return gpuDraftWindow(maxDraft)===maxGpuDraft?40:16;
}
export function largestRows(context) {
  return maxRows*contextSize(context)<=defaultRows*maxContext?maxRows:defaultRows;
}
export function batchRows(rows=defaultRows,context=defaultContext) {
  if(rows!==defaultRows&&rows!==maxRows) throw Error('Choose 8 or 16 prompt rows per batch');
  if(rows>largestRows(context)) throw Error('A context of '+context+' allows 8 prompt rows per batch');
  return rows;
}
export function contextCode(value) {
  return Math.log2(contextSize(value)/defaultContext);
}
export function requestDeadline(context) {
  return Math.max(600000,contextSize(context)*250);
}
// The counterbalanced schedule can leave a graph waiting for two full
// prompts on the other graph. Only the local runner opts into that wait.
export function nextHeaderDeadline(timeoutMs,context,paired) {
  return paired===true?2*requestDeadline(context)+60000:timeoutMs;
}

// Prompt rows that the coordinator computes together, MOENET_COORDINATOR_ROWS. The frames to the workers keep
// 16 rows. undefined: one frame, as always.
export function coordinatorRows(rows,pipeline,env=process.env) {
  const value=env.MOENET_COORDINATOR_ROWS;
  if(value===undefined) return undefined;
  if(!['64','128','256'].includes(value)) throw Error('Choose MOENET_COORDINATOR_ROWS=64, 128 or 256');
  if(rows!==16) throw Error('MOENET_COORDINATOR_ROWS needs --rows 16');
  if(!Number.isSafeInteger(pipeline)||pipeline<=1||pipeline*rows<Number(value)) throw Error('MOENET_COORDINATOR_ROWS='+value+' needs --pipeline '+Number(value)/rows+' or more');
  return Number(value);
}
