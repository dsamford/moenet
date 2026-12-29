// Integer replay of wan-depth.hpp. A request owns one controller. The
// verifier never consults this step's target results to choose its width.
import {maxGpuDraft} from './context.mjs';

export function wanDepth() {
  const accept=[860,840,820,790,750,700,650];
  let sweepUs=120000,committedMilli=3000,rowUs=2500;
  const average=(prior,value)=>Math.floor((7*prior+Math.max(1,Math.min(value,3*prior)))/8);
  return {
    extend(gaps) {
      if(gaps.length<3) return true;
      if(gaps.length>=maxGpuDraft || accept[0]<350) return false;
      let prefix=1000;
      for(const [j,gap] of gaps.entries()) {
        const confidence=500+Math.floor(Math.min(3840,gap)/8);
        prefix=Math.floor(prefix*Math.floor((2*confidence+accept[j])/3)/1000);
      }
      const gain=Math.floor(prefix*accept[gaps.length]/1000);
      return gain*sweepUs>committedMilli*(rowUs+Math.max(1500,rowUs));
    },
    observe({draft,accepted,committed,elapsedUs,draftUs}) {
      for(let j=0;j<accepted;j++) accept[j]=Math.floor((7*accept[j]+1004)/8);
      if(accepted<draft) accept[accepted]=Math.floor((7*accept[accepted]+4)/8);
      if(!draft) return;
      sweepUs=average(sweepUs,elapsedUs);
      committedMilli=Math.floor((7*committedMilli+1000*committed)/8);
      rowUs=average(rowUs,Math.floor(draftUs/draft));
    }
  };
}
