// Isolate the path effect. At each observed fixed-depth prefix, compare
// different costs with identical past outcomes and the same available logits.
// These are independent one-step choices, never a latency prediction.
import {readFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import {extend,networkCost} from '../runtime/wan/net-cost.mjs';
import {summarize} from './adaptive-summary.mjs';

export function decisions(rows,price) {
  const widths=[0,0,0,0];
  for(const row of rows) {
    const trust=[2,2,2];
    let emitted=1;
    for(const s of row.steps) {
      // Compare full-budget positions. An actual EOG can still stop recursion.
      if(row.cap-emitted>=4) {
        let d=1;
        while(d<s.draft&&extend(price,s.gaps.slice(0,d),trust)) d++;
        widths[d]++;
      }
      // Keep the same fixed-depth history on every candidate path. Credit
      // the accepted prefix and debit the first miss, never the hidden tail.
      for(let j=0;j<s.accepted;j++) trust[j]=Math.min(4,trust[j]+1);
      if(s.accepted<s.draft) trust[s.accepted]=Math.max(0,trust[s.accepted]-1);
      emitted+=s.committed;
    }
  }
  const [,depth1,depth2,depth3]=widths;
  const positions=depth1+depth2+depth3;
  if(!positions) throw Error('No full-budget fixed-depth observations');
  return {positions,depth1,depth2,depth3,meanDepth:(depth1+2*depth2+3*depth3)/positions};
}

export function inspect(local,wan) {
  summarize(local,wan);
  const rows=local.rows.filter(r=>r.k===3);
  const {baseUs,extraUs}=wan.policy;
  const compare=(condition,p,banks)=>{
    const cost=networkCost(p,banks);
    return {condition,...cost,...decisions(rows,{...cost,baseUs,extraUs})};
  };
  const samples=Object.entries(wan.links).map(([key,p])=>
    compare(key,wan.policy.estimate??p,wan.layout.banks));
  for(const rttMs of [12,30,60]) for(const upMbps of [5,25,100,1000,8000])
    samples.push(compare('rtt'+rttMs+'_up'+upMbps+'_down300',{rttMs,upMbps,downMbps:300},wan.layout.banks));
  return samples;
}

if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href) {
  const paths=process.argv.slice(2);
  if(paths.length!==2) throw Error('Expected LOCAL.json and WAN.json');
  const rows=inspect(...await Promise.all(paths.map(async p=>JSON.parse(await readFile(p,'utf8')))));
  console.log(Object.keys(rows[0]).join(','));
  for(const row of rows) console.log(Object.values(row).map(x=>typeof x==='number'?+x.toFixed(5):x).join(','));
}
