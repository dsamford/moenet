// Model the prefill only. No model execution or added delays on the LAN.
// The two-site comparison keeps this benchmark's alternating assignment.
import {readFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import {maxContext,segmentRowBytes} from '../runtime/wan/network.mjs';
import {csv} from './paired-report.mjs';

export function prefillCost(prompt,mbps,rttMs,direct) {
  if(!Number.isInteger(prompt)||prompt<1||prompt>maxContext||!Number.isFinite(mbps)||mbps<=0||
     !Number.isFinite(rttMs)||rttMs<0) throw Error('Invalid prefill scenario');
  const groups=Math.ceil(prompt/64),one=prompt*segmentRowBytes+groups*16;
  const frames=(direct?5:8)*groups;
  const rawBytes=one*(direct?5:8);
  const telemetry=direct?groups*160:0;
  const crossBytes=one*4+telemetry;
  const seconds=(n,bytes)=>n*rttMs/2000+8*bytes/1e6/mbps;
  return {prompt,mode:direct?'direct':'compact',mbps,rttMs,groups,frames,rawBytes,telemetry,crossBytes,
    twoSiteLinkSeconds:seconds(4*groups,crossBytes),allSeparateLinkSeconds:seconds(frames,rawBytes+telemetry)};
}

if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url) {
  const ref=JSON.parse(await readFile('results/paired-local.json')).rows.find(r=>r.k===0);
  const results=[];
  for(const prompt of [ref.promptTokens,maxContext-ref.cap]) {
    for(const [mbps,rtt] of [[25,30],[100,30],[1000,12],[8000,12]]) {
      for(const direct of [false,true]) results.push(prefillCost(prompt,mbps,rtt,direct));
    }
  }
  console.log(csv(results));
}
