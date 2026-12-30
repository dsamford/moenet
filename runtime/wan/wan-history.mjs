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

// Replay ahead_suffix from the already committed prefix only. Exclude
// the query's two known tokens from both the older key and its continuation.
export function aheadSuffix(output,draft,width) {
  if(width<7||draft.length!==4) return [];
  const n=output.length;
  for(let i=n-2-3-4;i>=2;i--) {
    if(output[i-2]===output[n-2]&&output[i-1]===output[n-1]&&
       draft.every((token,j)=>output[i+j]===token)) return output.slice(i+4,i+7);
  }
  return [];
}
