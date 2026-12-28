// Offline replay. Only previously completed steps belong in history.
export const calibration='median-window-v1';
export const responsivePolicy='continuation-v1';

const median=values=>{
  const sorted=[...values].sort((a,b)=>a-b);
  return Math.trunc((sorted[Math.floor((sorted.length-1)/2)]+sorted[Math.floor(sorted.length/2)])/2);
};
function shrink(prior,estimate,n) {
  const bounded=Math.min(prior*4,Math.max(1,Math.trunc(prior/4),estimate));
  return Math.trunc((4*prior+n*bounded)/(4+n));
}

export function quote(cost,history) {
  const recent=history.slice(-12);
  const samples=recent.length;
  const initialBase=cost.baseUs+cost.fixedUs+cost.rowUs;
  const initialExtra=cost.extraUs+cost.rowUs;
  const head=Math.max(1,Math.trunc(cost.extraUs*2/5));
  const initialTarget=initialExtra-head;
  if(!samples) return {samples,pairs:0,baseUs:initialBase,extraUs:initialExtra,headUs:head};
  const groups=[1,2,3].map(d=>recent.filter(s=>s.draft===d).map(s=>s.targetUs));
  const active=[0,1,2].filter(i=>groups[i].length>=3);
  let pairs=0, target=initialTarget;
  if(active.length>=2) {
    const lo=active[0],hi=active.at(-1);
    pairs=Math.min(groups[lo].length,groups[hi].length);
    const slope=Math.trunc((median(groups[hi])-median(groups[lo]))/(hi-lo));
    target=shrink(initialTarget,slope,pairs);
  }
  const headUs=shrink(head,median(recent.map(s=>Math.trunc(s.draftUs/s.draft))),samples);
  const intercept=median(recent.map(s=>s.elapsedUs-s.draftUs-target*s.draft));
  return {samples,pairs,baseUs:shrink(initialBase,intercept,samples),extraUs:headUs+target,headUs};
}

// history is restricted to the current latency regime by the replay loop.
export function responsiveQuote(cost,history) {
  let recent=history.slice(-12),q=quote(cost,recent),change=0;
  const residual=s=>s.elapsedUs-s.draftUs-(q.extraUs-q.headUs)*s.draft;
  if(recent.length>=5) {
    const past=recent.slice(-7,-2).map(residual),pair=recent.slice(-2).map(residual);
    const center=median(past),mad=median(past.map(x=>Math.abs(x-center)));
    const gate=Math.max(120000,Math.trunc(center/6),3*mad);
    if(pair.every(y=>y>center+gate)) change=1;
    if(pair.every(y=>y<center-gate)) change=-1;
    if(change) {
      recent=recent.slice(-2);
      q=quote(cost,recent);
    }
  }
  if(recent.length>=3||change) {
    const prior=cost.baseUs+cost.fixedUs+cost.rowUs;
    q.baseUs=Math.min(4*prior,Math.max(1,Math.trunc(prior/4),median(recent.slice(-5).map(residual))));
  }
  const rows=recent.reduce((n,s)=>n+s.draft,8);
  const committed=recent.reduce((n,s)=>n+s.committed,8);
  const tokenUs=Math.trunc(((4+recent.length)*q.baseUs+rows*q.extraUs)/committed);
  return {...q,change,tokenUs};
}

export function responsiveExtend(price,gaps,trust,remaining) {
  const d=gaps.length;
  if((d!==1&&d!==2)||remaining<d+2) throw Error('No room to extend');
  let prefix=1000;
  for(const [j,g] of gaps.entries()) {
    const score=150+Math.trunc(Math.min(g,3000)/4)+50*(trust[j]-2);
    prefix=Math.trunc(prefix*Math.min(950,Math.max(50,score))/1000);
  }
  const score=(gaps.at(-1)>=2000?[600,500]:[450,400])[d-1]+25*(trust[d]-2);
  const saved=remaining===d+2?price.baseUs:price.tokenUs;
  return Math.trunc(prefix*score/1000)*saved>1000*price.extraUs;
}

export function replayPrice(prior,history,step,responsive=false) {
  const expected=responsive?responsiveQuote(prior,history):quote(prior,history);
  if(!step.quote||Object.keys(step.quote).length!==Object.keys(expected).length||
      Object.keys(expected).some(k=>step.quote[k]!==expected[k]))
    throw Error('Online cost quote differs from earlier observations');
  const {elapsedUs,draftUs,targetUs,draft,ms}=step;
  if(![elapsedUs,draftUs,targetUs].every(n=>Number.isSafeInteger(n)&&n>=0&&n<=600000000)||
      !targetUs||draftUs+targetUs>elapsedUs||Boolean(draftUs)!==Boolean(draft)||
      Math.abs(ms*1000-elapsedUs)>.001)
    throw Error('Invalid online step timing');
  // Both predicted costs already contain transport. Never add it again.
  return {baseUs:expected.baseUs,extraUs:expected.extraUs,fixedUs:0,rowUs:0,
    ...(responsive?{tokenUs:expected.tokenUs,change:expected.change}:{})};
}
