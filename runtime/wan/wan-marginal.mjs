// Integer replay of wan-marginal.hpp. A new request starts without samples.
import {segmentRowBytes,headRowBytes} from './network.mjs';
import {maxGpuDraft} from './context.mjs';
import {wireSize} from './link-format.mjs';

const increment=head=>segmentRowBytes+(head?headRowBytes:segmentRowBytes);
const median=a=>{
  a.sort((a,b)=>a-b);
  return (a[(a.length-1)>>1]+a[a.length>>1])/2;
};
const middle=a=>Math.trunc(median(a));

function sample(s) {
  const {accepted,committed,proposals}=s;
  const draft=s.draft??proposals?.length;
  const elapsed=s.elapsedUs??Math.round(s.ms*1000);
  const head=s.draftUs??Math.round(s.draftMs*1000);
  const target=s.targetUs??Math.round(s.targetMs*1000);
  if(![draft,accepted,committed].every(Number.isSafeInteger)||draft<0||draft>maxGpuDraft||
     (proposals!==undefined&&proposals.length!==draft)||accepted<0||accepted>draft||
     committed<1||committed<accepted||committed>accepted+1||
     ![elapsed,head,target].every(n=>Number.isSafeInteger(n)&&n>=0&&n<=600000000)||
     head+target>elapsed+1||
     (s.targetMs!==undefined&&(!Number.isFinite(s.targetMs)||Math.abs(s.targetMs*1000-target)>.51)))
    throw Error('Invalid marginal cost evidence');
  return {draft,accepted,committed,elapsed,head,target};
}

export function wanMarginal(returnHead=false) {
  const extraBytes=increment(returnHead),priorUs=extraBytes/1024*100;
  const recent=[],accept=[860,800,700,600,500,400,350];
  let rounds=0;

  function quote(d) {
    const last=recent.slice(-8),deltas=[],pooled=[];
    const committed=last.reduce((n,s)=>n+s.committed,0);
    for(let i=1;i<recent.length;i++) {
      const a=recent[i-1],b=recent[i];
      if(Math.abs(a.draft-b.draft)!==1) continue;
      const delta=(b.target-a.target)*(b.draft-a.draft);
      pooled.push(delta);
      if(Math.min(a.draft,b.draft)===d) deltas.push(delta);
    }
    const pairs=deltas.length;
    const samples=pairs>=3?deltas:pooled,weight=samples.length;
    const marginal=weight>=3?Math.max(0,middle(samples)):priorUs;
    return {tokenUs:committed?Math.trunc(middle(last.map(s=>s.elapsed))*last.length/committed):40000,
      headUs:last.length?middle(last.map(s=>Math.trunc(s.head/s.draft))):2500,
      targetUs:Math.trunc((priorUs*2+marginal*weight)/(2+weight)),pairs,pooled:pooled.length};
  }

  return {
    quote,
    extend(gaps) {
      const d=gaps.length;
      if(d<3) return true;
      if(d>=maxGpuDraft||accept[0]<350) return false;
      if(rounds<6&&d>=3+rounds%2) return false;
      const last=recent.at(-1)?.draft??3;
      if(rounds%16===9&&d>=last-1) return false;
      let prefix=1000;
      for(const [j,g] of gaps.entries()) {
        const confidence=250+Math.floor(Math.min(5840,g)/8);
        prefix=Math.floor(prefix*Math.floor((2*confidence+accept[j])/3)/1000);
      }
      const gain=Math.floor(prefix*accept[d]/1000);
      if(rounds%16===1&&d>=last) return d===last&&gain>=150;
      const q=quote(d);
      return gain*q.tokenUs>1000*(q.headUs+q.targetUs);
    },
    observe(step) {
      const s=sample(step);
      for(let j=0;j<s.accepted;j++) accept[j]=Math.floor((15*accept[j]+1008)/16);
      if(s.accepted<s.draft) accept[s.accepted]=Math.floor((15*accept[s.accepted]+8)/16);
      if(s.draft<3) return;
      if(recent.length===64) recent.shift();
      recent.push(s);
      rounds++;
    },
    summary() {
      return {rounds,window:recent.length,extraBytes,
        prices:[3,4,5,6].map(d=>({from:d,to:d+1,...quote(d)}))};
    }
  };
}

// Offline whole-run medians are descriptive, not inputs to any decision.
// The target timer already covers the network and both sites. Optional
// MOENET_GPU_EXCHANGE records or joined gpuTelemetry frames are decode-only.
// Their write + reply interval includes Linux processing and queueing.
// Only joined detailed records separate remote service from transit.
export function summarizeWanCosts(steps,exchanges=[],returnHead=false,linkFormat='float32') {
  const size=(rows,head)=>wireSize(rows,head,linkFormat);
  const extraBytes=size(1,false)+size(1,returnHead)-32;
  if(exchanges.length&&exchanges.length!==steps.length) throw Error('Wrong WAN exchange count');
  const joined=Array.isArray(exchanges[0]?.workers);
  const detailed=joined&&exchanges[0].remoteMs!==undefined;
  const groups=new Map();
  for(const [i,step] of steps.entries()) {
    const s=sample(step),rows=s.draft+1,bytes=size(rows,false);
    if(exchanges.length) {
      const x=exchanges[i];
      const times=joined?[x?.wanAndRemoteMs]:[x?.writeMs,x?.replyMs];
      if(x?.rows!==rows||x.bytes!==bytes||((!joined||returnHead||x.replyBytes!==undefined)&&x.replyBytes!==size(rows,returnHead))||x.pos!==step.position||
         !times.every(n=>Number.isFinite(n)&&n>=0)||
         (i&&x.seq!==exchanges[i-1].seq+1))
        throw Error('Misaligned WAN exchange evidence');
      s.wanRemote=Math.round(times.reduce((a,b)=>a+b)*1000);
      if(detailed) {
        if(![x.remoteMs,x.transportResidualMs].every(Number.isFinite)||x.remoteMs<0||
           Math.abs(x.wanAndRemoteMs-x.remoteMs-x.transportResidualMs)>.002)
          throw Error('Invalid remote timing evidence');
        s.remote=Math.round(x.remoteMs*1000);
        s.transport=Math.round(x.transportResidualMs*1000);
      }
    }
    if(!groups.has(s.draft)) groups.set(s.draft,[]);
    groups.get(s.draft).push(s);
  }
  const byDraft=[];
  for(const [draft,group] of [...groups].sort(([a],[b])=>a-b)) {
    const row={draft,count:group.length,...(returnHead?
        {requestBytes:size(draft+1,false),replyBytes:size(draft+1,true)}:
        {bytesEachWay:size(draft+1,false)}),
      medianDraftUs:median(group.map(s=>s.head)),medianTargetUs:median(group.map(s=>s.target)),
      medianRoundUs:median(group.map(s=>s.elapsed)),
      ...(exchanges.length&&{medianWanRemoteUs:median(group.map(s=>s.wanRemote))}),
      ...(detailed&&{medianRemoteUs:median(group.map(s=>s.remote)),
        medianTransportResidualUs:median(group.map(s=>s.transport))})};
    const prev=byDraft.at(-1);
    // Preserve signed deltas and sample counts so jitter is visible.
    if(prev?.draft===draft-1) row.increment={extraBytes,
      draftUs:row.medianDraftUs-prev.medianDraftUs,targetUs:row.medianTargetUs-prev.medianTargetUs,
      roundUs:row.medianRoundUs-prev.medianRoundUs,
      ...(exchanges.length&&{wanRemoteUs:row.medianWanRemoteUs-prev.medianWanRemoteUs}),
      ...(detailed&&{remoteUs:row.medianRemoteUs-prev.medianRemoteUs,
        transportResidualUs:row.medianTransportResidualUs-prev.medianTransportResidualUs})};
    byDraft.push(row);
  }
  return byDraft;
}
