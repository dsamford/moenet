import {maxContext} from './network.mjs';
export const defaultContext=4096;
export function contextSize(value=defaultContext) {
  if(!Number.isInteger(value)||value<defaultContext||value>maxContext||(value&(value-1)))
    throw Error('Context must be a power of two from 4096 to 1048576');
  return value;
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
