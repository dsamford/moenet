// Ordered native argument, conditional acceptance (per mille), median timing
// in microseconds and fraction of an uncompressed row (units of 1/32).
// Refit the measured fields using tools/wan-fit.mjs. Positions 5-7 are priors.
const formats=['float32','bf16','int8'];
const seeds=[
  {hit:[932,833,721,512],row:2864,target4:84627,other:2273,wire32:32},
  {hit:[941,827,696,542],row:2910,target4:80892,other:2424,wire32:16},
  {hit:[922,810,696,513],row:3012,target4:80380,other:2723,wire32:9}
];
export function wanCostFormat(format) {
  const index=formats.indexOf(format);
  if(index<0) throw Error('Invalid cost format');
  return index+1;
}

// Auditable, request-local replay of wan-cost.hpp. An omitted format
// reproduces v1 traces. Live decisions only consult completed rounds.
export function wanCost(returnHead=false,format) {
  const seed=format===undefined?null:seeds[wanCostFormat(format)-1];
  const prior=seed?[...seed.hit,400,300,200]:[930,800,700,620,500,400,350];
  const hit=[...prior],unseen=prior.map(()=>0),reached=prior.map(()=>0);
  let last=3,held=0,row=3500,target3=80000,extra=returnHead?2400:3600;
  let other=10000,change=4000,previous=0,beforeSwitch=0,from=0,interrupted=false;
  if(seed) {
    last=4;
    row=seed.row;
    other=seed.other;
    extra=1200+Math.round((returnHead?1200:1800)*seed.wire32/32);
    target3=seed.target4-extra+(returnHead?0:Math.round(3000*seed.wire32/32));
  }
  let steady=0;
  const edge=Array(4).fill(extra),samples=Array(4).fill(0),recent=[0,0,0];
  const update=(prior,sample)=>Math.floor((7*prior+Math.max(0,Math.min(sample,3*prior+1000))+4)/8);

  function penalty(d) {
    if(!seed) return (d-3)*extra;
    let value=0;
    for(let j=3;j<d;j++) value+=edge[j-3];
    return value;
  }

  function price(d) {
    let p=1000,tokens=1000;
    for(let j=0;j<d;j++) {
      p=Math.floor(p*hit[j]/1000);
      tokens+=p;
    }
    const sweep=target3+penalty(d)+d*row+other;
    return Math.floor((sweep+(d===last?0:Math.floor(change/6)))*1000/tokens);
  }

  function depth() {
    if(held<6) return last;
    let best=last;
    for(let d=Math.max(3,last-1);d<=Math.min(7,last+1);d++) {
      if(seed&&d>last&&d>4&&reached[d-2]<8) continue;
      if(price(d)<price(best)) best=d;
    }
    if(seed&&best>last&&held>=32&&unseen[best-1]>=32) return best;
    return price(best)*100<price(last)*97?best:last;
  }

  function measure(d,target) {
    if(d!==last) {
      change=update(change,target-target3-penalty(d));
      from=steady>=3?last:0;
      beforeSwitch=previous;
      last=d;
      held=1;
      steady=0;
      return;
    }
    recent[steady++%3]=target;
    if(steady>=3) {
      const lo=Math.min(...recent),hi=Math.max(...recent);
      previous=recent[0]+recent[1]+recent[2]-lo-hi;
      if(from) {
        const j=Math.min(from,d)-3;
        const delta=(previous-beforeSwitch)*(d-from);
        edge[j]=Math.floor((3*edge[j]+Math.max(-edge[j],Math.min(delta,3*edge[j]+1000))+2)/4);
        samples[j]++;
        from=0;
      }
      const base=Math.max(0,previous-penalty(d));
      if((lo-penalty(d))*4>target3*5||(hi-penalty(d))*4<target3*3) target3=base;
      else target3=update(target3,base);
    }
    held++;
  }

  function observe(step) {
    const {accepted,elapsedUs:elapsed,draftUs:draft,targetMs}=step;
    const d=step.draft??step.proposals?.length,target=Math.round(targetMs*1000);
    if(![d,accepted,draft,target,elapsed].every(Number.isSafeInteger)||d<0||d>7||
      accepted<0||accepted>d||draft<0||!Number.isFinite(targetMs)||targetMs<0||
      elapsed<0||elapsed>600000000||draft+target>elapsed+1)
      throw Error('Invalid adaptive cost timing evidence');
    const requested=depth();
    for(let j=0;j<accepted;j++) hit[j]=Math.floor((15*hit[j]+1008)/16);
    if(accepted<d) hit[accepted]=Math.floor((15*hit[accepted]+8)/16);
    for(let j=0;j<hit.length;j++) {
      if(j<d&&j<=accepted) {unseen[j]=0;reached[j]++;}
      else if(++unseen[j]>=16&&unseen[j]%8===0) hit[j]=Math.floor((3*hit[j]+prior[j]+2)/4);
    }
    if(d<3||d!==requested) {
      interrupted=true;
      held=from=steady=0;
      return;
    }
    if(interrupted) {
      interrupted=false;
      held=1;
      return;
    }
    row=update(row,Math.floor(draft/d));
    other=update(other,elapsed-draft-target);
    if(seed) return measure(d,target);
    if(d!==last) {
      change=update(change,target-target3-(d-3)*extra);
      from=last;
      beforeSwitch=previous;
      last=d;
      held=1;
      return;
    }
    if(from) {
      extra=update(extra,(target-beforeSwitch)*(d-from));
      from=0;
    }
    previous=target;
    target3=update(target3,target-(d-3)*extra);
    held++;
  }

  return {depth,extend:gaps=>gaps.length<depth(),observe,
    quote:()=>({last,held,row,target3,extra,other,change,hit:[...hit],
      ...(seed&&{format,edge:[...edge],samples:[...samples],reached:[...reached]}),
      usPerToken:[3,4,5,6,7].map(price)})};
}
