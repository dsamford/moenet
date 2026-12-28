import {cost,segmentRowBytes} from './network.mjs';
import {routeCost} from './route.mjs';

export const defaults=Object.freeze({version:'prefix-cost-v1',baseUs:400000,extraUs:110000});

// Pay one pair of headers per block in MOE1 or per whole span in MSG1.
// Additional verification rows add serialization without another RTT.
export function networkCost(profile,banks) {
  if(banks[0]?.chain) return routeCost(profile,true);
  if(profile.paths&&profile.paths.length!==banks.length) throw Error('Expected one path per bank');
  let fixed=0,row=0;
  for(const [i,bank] of banks.entries()) {
    const path=profile.paths?.[i]??profile;
    // Use the raw fallback bound until the controller observes real times.
    const bytes=bank.codec==='exp-zstd'?24:16;
    const headers=cost(path,{upBytes:bytes,downBytes:bytes});
    const segment=bank.segment===true, calls=segment?1:bank.blocks.length;
    const payload=segment?{upBytes:segmentRowBytes,downBytes:segmentRowBytes}:{upBytes:3152,downBytes:3072};
    fixed+=calls*(path.rttMs+headers.serialMs);
    row+=calls*cost(path,payload).serialMs;
  }
  return {fixedUs:Math.round(1000*fixed),rowUs:Math.round(1000*row)};
}

export function validateCost(c) {
  if(!c||!['fixedUs','rowUs','baseUs','extraUs'].every((key,i)=>
     Number.isInteger(c[key])&&c[key]>=(i<2?0:1)&&c[key]<=100000000))
    throw Error('Invalid sweep or row cost');
  return c;
}

// Independent replay of the native extend decision. Prefix and conditional
// scores are in thousandths. Never peek at the next proposal or its outcome.
export function extend({baseUs,extraUs,fixedUs,rowUs},gaps,trust) {
  const d=gaps.length;
  if(d!==1&&d!==2) throw Error('Can only extend a 1- or 2-token prefix');
  let prefix=1000, gain=1000;
  for(const [j,gap] of gaps.entries()) {
    const p=150+Math.floor(Math.min(gap,3000)/4)+50*(trust[j]-2);
    prefix=Math.floor(prefix*Math.max(50,Math.min(950,p))/1000);
    gain+=prefix;
  }
  const next=(d===1?500:400)+50*(trust[d]-2);
  const increment=Math.floor(prefix*next/1000);
  const marginal=extraUs+rowUs;
  const pass=baseUs+fixedUs+rowUs+d*marginal;
  return pass*increment>gain*marginal;
}
