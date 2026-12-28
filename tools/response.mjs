// Score causal forecasts against the same measured histories. The
// no-surge replay changes timing inputs only, never tokens or batch widths.
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import {extraRttMs,profiles} from '../runtime/wan/network.mjs';
import {quote,responsiveQuote,responsiveExtend} from '../runtime/wan/online-cost.mjs';
import {extend} from '../runtime/wan/net-cost.mjs';
import {summarize} from './adaptive-summary.mjs';

const mean=(a,f)=>a.reduce((s,x)=>s+f(x),0)/a.length;
const count=(a,f)=>a.filter(f).length;
const price=(q,d)=>q.baseUs+d*q.extraUs;

function estimator(cost,k) {
  const past=[];
  return s=>{
    const q=k==='responsive'?responsiveQuote(cost,past):quote(cost,past);
    if(q.change) past.splice(0,past.length-2);
    // Reprice identical work at the original B and M to isolate calibration
    // from the effects of depth and recent acceptance.
    const initial=quote(cost,[]);
    const rows=past.reduce((n,t)=>n+t.draft,8);
    const outputs=past.reduce((n,t)=>n+t.committed,8);
    initial.tokenUs=Math.trunc(((4+past.length)*initial.baseUs+rows*initial.extraUs)/outputs);
    if(s.draft) past.push(s);
    if(past.length>12) past.shift();
    return {q,initial};
  };
}

// Compare decisions only up to the first disagreement. Exclude cases that
// must stop for EOG or the generation budget. No invented future gaps.
function compare(step,remaining,eog,decide) {
  for(let d=1;d<=step.draft&&d<3&&d+2<=remaining;d++) {
    if(eog.includes(step.proposals[d-1])) break;
    const other=decide(step.gaps.slice(0,d));
    if(other!==(d<step.draft)) return other?-1:1;
  }
  return 0;
}

export function auditTrace(row,k=row.k) {
  const {cost,steps}=row;
  assert.ok(k==='responsive'||k==='online');
  const live=estimator(cost,k),without=estimator(cost,k);
  const trust=[2,2,2],prefill=Math.ceil(row.promptTokens/64);
  let remaining=row.cap-1;
  return steps.map((s,i)=>{
    const pass=i+1;
    const addedUs=row.network?1000*row.network.workers.reduce((sum,w)=>sum+(w.segment?1:w.blocks.length),0)*
      extraRttMs(row.network.profile,pass+prefill,prefill):0;
    assert.ok(s.targetUs>=addedUs);
    const {q,initial}=live(s);
    if(k===row.k) assert.deepEqual(q,s.quote);
    const {q:clean}=without({...s,targetUs:s.targetUs-addedUs,elapsedUs:s.elapsedUs-addedUs});
    const forecast=price(q,s.draft),delta=forecast-price(clean,s.draft);
    const decide=prior=>k==='responsive'?
      gaps=>responsiveExtend(prior,gaps,trust,remaining):
      gaps=>extend({...prior,fixedUs:0,rowUs:0},gaps,trust);
    // Choice comparisons only make sense on the policy's own live prefix.
    const own=k===row.k;
    const costChoice=own?compare(s,remaining,row.eog,decide(initial)):null;
    const delayChoice=own?compare(s,remaining,row.eog,decide(clean)):null;
    const ruleChoice=own&&k==='responsive'?compare(s,remaining,row.eog,
      gaps=>extend({...q,fixedUs:0,rowUs:0},gaps,trust)):0;
    const observed={pass,k,addedUs,delta,change:q.change??0,delayChoice,ruleChoice,costChoice,
      draft:s.draft,forecastError:Math.abs(forecast-s.elapsedUs),error:Math.abs(delta-addedUs)};
    remaining-=s.committed;
    for(let j=0;j<s.accepted;j++) trust[j]=Math.min(4,trust[j]+1);
    if(s.accepted<s.draft) trust[s.accepted]=Math.max(0,trust[s.accepted]-1);
    return observed;
  });
}

// Include both live policies' histories per estimator. Neither estimator
// gets to pick its own evaluation widths or discard a difficult trace.
export function responseReport(local,wan) {
  summarize(local,wan);
  assert.ok(wan.policy?.calibration&&wan.policy?.responsive);
  assert.deepEqual(wan.links.surge,profiles.surge);
  const data=wan.rows.filter(r=>r.link==='surge'&&['online','responsive'].includes(r.k)).flatMap(r=>
    ['online','responsive'].flatMap(k=>auditTrace(r,k)));
  const rows=[];
  for(let pass=1;pass<=Math.max(...data.map(x=>x.pass));pass++) {
    for(const k of ['online','responsive']) {
      const a=data.filter(x=>x.pass===pass&&x.k===k);
      rows.push({pass,k,traces:a.length,addedMs:a[0].addedUs/1000,
        forecastDeltaMs:mean(a,x=>x.delta)/1000,deltaMaeMs:mean(a,x=>x.error)/1000,
        forecastMaeMs:mean(a,x=>x.forecastError)/1000,
        resetsUp:count(a,x=>x.change===1),resetsDown:count(a,x=>x.change===-1)});
    }
  }
  return rows;
}

export function depthReport(local,wan) {
  summarize(local,wan);
  assert.ok(wan.policy?.calibration&&wan.policy?.responsive);
  return [local,wan].flatMap(report=>Object.keys(report.links).flatMap(link=>
    ['online','responsive'].map(k=>{
      const requests=report.rows.filter(r=>r.link===link&&r.k===k);
      const steps=requests.flatMap(r=>auditTrace(r));
      const other=requests.flatMap(r=>auditTrace(r,k==='online'?'responsive':'online'));
      return {link,k,requests:requests.length,steps:steps.length,
        meanDepth:mean(steps,x=>x.draft),resetsUp:count(steps,x=>x.change===1),
        resetsDown:count(steps,x=>x.change===-1),forecastMaeMs:mean(steps,x=>x.forecastError)/1000,
        otherOnSameStepsMaeMs:mean(other,x=>x.forecastError)/1000,
        deeperVsStaticPrice:count(steps,x=>x.costChoice===1),shallowerVsStaticPrice:count(steps,x=>x.costChoice===-1),
        deeperVsOldRule:k==='responsive'?count(steps,x=>x.ruleChoice===1):null,
        shallowerVsOldRule:k==='responsive'?count(steps,x=>x.ruleChoice===-1):null,
        deeperVsNoSurge:count(steps,x=>x.delayChoice===1),shallowerVsNoSurge:count(steps,x=>x.delayChoice===-1)};
    })));
}

if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href) {
  const [base,distributed,mode,...rest]=process.argv.slice(2);
  if(!base||!distributed||rest.length||mode&&mode!=='--depth')
    throw Error('Expected LOCAL.json WAN.json [--depth]');
  const reports=await Promise.all([base,distributed].map(async p=>JSON.parse(await readFile(p,'utf8'))));
  const rows=mode?depthReport(...reports):responseReport(...reports);
  console.log(Object.keys(rows[0]).join(','));
  for(const g of rows) console.log(Object.values(g).map(x=>typeof x==='number'?+x.toFixed(6):x).join(','));
}
