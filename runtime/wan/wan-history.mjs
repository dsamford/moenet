import {maxGpuDraft} from './context.mjs';

export const historyKeyTokens=4;

// Replay wan-history.hpp from the already emitted answer only. Find the
// latest two disjoint historical copies of the current suffix. Neither
// their keys nor their continuations may overlap each other or the current
// key. Do not search older pairs after seeing a disagreement.
export function lookupProposal(history,outputCap) {
  const suffix=historyKeyTokens;
  const width=Math.min(maxGpuDraft,outputCap-history.length-1);
  if(width<suffix||history.length<suffix+2*(suffix+width)) return [];
  const key=history.slice(-suffix);
  let recent;
  for(let i=history.length-suffix-width;i>=suffix;i--) {
    if(!key.every((token,j)=>token===history[i-suffix+j])) continue;
    if(!recent) {
      recent=history.slice(i,i+width);
      i-=suffix+width-1;
      continue;
    }
    let n=0;
    while(n<width&&recent[n]===history[i+n]) n++;
    return n>=suffix?recent.slice(0,n):[];
  }
  return [];
}
