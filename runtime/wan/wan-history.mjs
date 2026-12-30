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

// Replay ahead_suffix from the committed prefix only. Version 1 used
// the last complete match unconditionally. Keep it for archived reports.
export function aheadSuffix(output,draft,width,version=1) {
  if(version!==1&&version!==2) throw Error('Unsupported history extension version');
  const key=2,mtp=4,extra=3,span=key+mtp+extra;
  if(width<mtp+extra||draft.length!==mtp) return [];
  const n=output.length;
  let recent=-1,older=-1;
  for(let i=n-span;i>=key;i--) {
    if(output[i-2]!==output[n-2]||output[i-1]!==output[n-1]||
       !draft.every((token,j)=>output[i+j]===token)) continue;
    if(version===1) return output.slice(i+mtp,i+mtp+extra);
    if(recent>=0) {older=i;break;}
    recent=i;
    i-=span-1;
  }
  if(recent<0) return [];

  // Additional context also has to fit between the two reserved spans
  // and between the recent span and the query.
  let limit=Math.min(8,n-recent-span);
  if(older>=0) limit=Math.min(limit,recent-older-span);
  function context(i) {
    let k=0;
    while(k<limit&&k<i-key&&output[i-key-1-k]===output[n-key-1-k]) k++;
    return k;
  }
  const a=context(recent);
  if(older<0&&a===0) return [];
  let source=recent,count=extra;
  if(older>=0) {
    const b=context(older);
    if(b>a) source=older;
    if(a===b) {
      count=0;
      while(count<extra&&output[recent+mtp+count]===output[older+mtp+count]) count++;
    }
  }
  return output.slice(source+mtp,source+mtp+count);
}
