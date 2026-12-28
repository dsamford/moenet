// Score forecasts *before* observing each completed step. For a comparison
// with fixed network costs, use the same realized widths and prefix history.
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import {extend} from '../runtime/wan/net-cost.mjs';
import {quote} from '../runtime/wan/online-cost.mjs';
import {summarize} from './adaptive-summary.mjs';

export function auditRequest(row) {
  assert.equal(row.k,'online');
  const {cost,steps}=row,trust=[2,2,2],observations=[];
  const initial=cost.baseUs+cost.fixedUs+cost.rowUs;
  const initialExtra=cost.extraUs+cost.rowUs;
  let emitted=1;
  for(const [i,s] of steps.entries()) {
    const {baseUs,extraUs,pairs}=s.quote;
    // The earlier of two stop decisions is observable. Further gaps beyond
    // the actual stop never need to be invented.
    let choice=0;
    const limit=Math.min(3,row.cap-emitted-1);
    for(let d=1;d<=s.draft&&d<limit;d++) {
      if(row.eog.includes(s.proposals[d-1])) break;
      const frozen=extend(cost,s.gaps.slice(0,d),trust);
      if(frozen!==(s.draft>d)) {
        choice=frozen?-1:1;
        break;
      }
    }
    if(i>0&&limit===3) {
      const fixed=initial+initialExtra*s.draft;
      const predicted=baseUs+extraUs*s.draft;
      observations.push({baseUs,extraUs,pairs,choice,
        priorError:Math.abs(fixed-s.elapsedUs),onlineError:Math.abs(predicted-s.elapsedUs)});
    }
    for(let j=0;j<s.accepted;j++) trust[j]=Math.min(4,trust[j]+1);
    if(s.accepted<s.draft) trust[s.accepted]=Math.max(0,trust[s.accepted]-1);
    emitted+=s.committed;
  }
  return observations;
}

export function calibrationReport(local,wan) {
  summarize(local,wan);
  assert.ok(wan.policy?.calibration,'No online measurements');
  return [local,wan].flatMap(report=>Object.keys(report.links).map(link=>{
    const rows=report.rows.filter(r=>r.k==='online'&&r.link===link);
    const {baseUs,extraUs,rowUs,fixedUs}=rows[0].cost;
    const steps=rows.flatMap(auditRequest);
    const count=fn=>steps.filter(fn).length;
    const meanMs=key=>steps.length?steps.reduce((n,x)=>n+x[key],0)/steps.length/1000:null;
    return {link,requests:rows.length,observations:steps.length,
      targetSlopeFits:count(x=>x.pairs>0),deeper:count(x=>x.choice>0),shallower:count(x=>x.choice<0),
      initialBaseMs:(baseUs+fixedUs+rowUs)/1000,initialMarginalMs:(extraUs+rowUs)/1000,
      meanBaseMs:meanMs('baseUs'),meanMarginalMs:meanMs('extraUs'),
      priorMaeMs:meanMs('priorError'),onlineMaeMs:meanMs('onlineError')};
  }));
}

// Diagnostic only. Hold the recorded widths fixed and perturb synchronized
// target timings, without revealing a change of path to the prior. The shift
// cannot affect its own prediction and disappears from the finite window.
export function stepResponse(row,delayUs,after=6) {
  assert.ok(Number.isSafeInteger(delayUs)&&delayUs>0);
  assert.ok(Number.isSafeInteger(after)&&after>=0);
  const history=[],differences=[];
  for(const [i,step] of row.steps.entries()) {
    const estimate=quote(row.cost,history);
    if(i>=after) {
      const delta=estimate.baseUs-step.quote.baseUs+step.draft*(estimate.extraUs-step.quote.extraUs);
      differences.push(delta);
      history.push({...step,targetUs:step.targetUs+delayUs,elapsedUs:step.elapsedUs+delayUs});
    } else history.push(step);
  }
  return differences;
}

export function shiftReport(local,wan) {
  summarize(local,wan);
  const rttIncreaseMs=20;
  const delayUs=wan.count*rttIncreaseMs*1000;
  return Object.keys(wan.links).flatMap(link=>{
    const traces=wan.rows.filter(r=>r.link===link&&r.k==='online').map(r=>stepResponse(r,delayUs));
    assert.ok(traces.length>0,'No online measurements');
    const length=Math.min(13,...traces.map(t=>t.length));
    return Array.from({length},(_,i)=>({link,rttIncreaseMs,extraDelayMs:delayUs/1000,
      completedDelayedSteps:i,requests:traces.length,
      meanPredictedIncreaseMs:traces.reduce((n,t)=>n+t[i],0)/traces.length/1000}));
  });
}

if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href) {
  const paths=process.argv.slice(2);
  const report=paths.at(-1)==='--shift'?shiftReport:calibrationReport;
  if(report===shiftReport) paths.pop();
  if(paths.length!==2) throw Error('Expected LOCAL.json and WAN.json [--shift]');
  const rows=report(...await Promise.all(paths.map(async p=>JSON.parse(await readFile(p,'utf8')))));
  if(!rows.length) throw Error('Insufficient decode steps for analysis');
  console.log(Object.keys(rows[0]).join(','));
  for(const row of rows) console.log(Object.values(row).map(x=>typeof x==='number'?+x.toFixed(5):x).join(','));
}
