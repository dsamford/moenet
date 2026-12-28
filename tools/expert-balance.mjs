// Expert popularity and the assignment of one layer's experts inside a pool.
// Reads radiance-expert-stats/1 counts. Loads no weights and opens no sockets.
import {readFile,readdir} from 'node:fs/promises';
import {join} from 'node:path';

const kinds=['prefill','decode','mixed'];

// Cards whose measured times differ by less than this count as equally fast.
const sameSpeed=1.05;

export function random(seed) {
  let a=seed>>>0;
  return ()=>{
    a=a+0x6d2b79f5>>>0;
    let t=Math.imul(a^a>>>15,1|a);
    t=t+Math.imul(t^t>>>7,61|t)^t;
    return ((t^t>>>14)>>>0)/4294967296;
  };
}

// Sum the trunk layers in order. The draft head is outside the routed chain.
// The holdout must use the same routed layer IDs as the training files.
export function readCounts(files,{layers,experts},layout={}) {
  const total=Array.from({length:layers},()=>new Float64Array(experts));
  for(const d of files) {
    if(d?.format!=='radiance-expert-stats/1') throw Error('Unknown expert count format');
    if(d.n_experts!==experts) throw Error('Expert counts do not match the model');
    const ids=[];
    for(let l=0;l<(d.n_trunk_layers??d.n_layers);l++) if(d.layer_experts[l]) ids.push(l);
    layout.routed??=ids;
    if(ids.length!==layers||ids.some((id,i)=>id!==layout.routed[i])) throw Error('Expert counts have different routed layers');
    for(const kind of kinds) for(const [i,l] of ids.entries()) {
      const row=d.counts?.[kind]?.[l]??[];
      if(row.length&&row.length!==experts) throw Error('Invalid expert count row');
      for(const [e,n] of row.entries()) {
        if(!Number.isFinite(n)||n<0) throw Error('Invalid expert count');
        total[i][e]+=n;
      }
    }
  }
  return total;
}

export const shares=rows=>rows.map(row=>{
  const sum=row.reduce((a,b)=>a+b,0);
  return Float64Array.from(row,n=>sum?n/sum:1/row.length);
});

// The names sort by start time. Place on the older part and judge on the newer.
export async function loadCounts(dir,model,holdout=.5) {
  const names=(await readdir(dir)).filter(n=>n.endsWith('.json')).sort();
  const cut=Math.round(names.length*(1-holdout));
  if(cut<1||cut>=names.length) throw Error('Expected count files on both sides of the holdout');
  const layout={};
  const part=async list=>{
    const rows=readCounts(await Promise.all(list.map(async n=>JSON.parse(await readFile(join(dir,n),'utf8')))),model,layout);
    const selections=rows[0].reduce((a,b)=>a+b,0);
    if(!selections) throw Error('Expert counts are empty');
    return {files:list.length,tokens:selections/model.expertsPerToken,shares:shares(rows)};
  };
  return {train:await part(names.slice(0,cut)),test:await part(names.slice(cut))};
}

// Give each card the share of selections that makes all cards finish together.
// offsets are the exchange times that a card pays before it starts.
function targets(times,offsets) {
  const order=times.map((_,i)=>i).sort((a,b)=>offsets[a]-offsets[b]);
  let rate=0,base=0,finish=Infinity;
  for(const i of order) {
    if(offsets[i]>=finish) break;
    rate+=1/times[i]; base+=offsets[i]/times[i];
    finish=(1+base)/rate;
  }
  return times.map((t,i)=>Math.max(0,(finish-offsets[i])/t));
}

function fill(p,order,times,offsets,slots,want) {
  const owner=new Int16Array(p.length).fill(-1),load=times.map(()=>0),left=[...slots];
  const place=(e,i)=>{ owner[e]=i; load[i]+=p[e]; left[i]--; };
  const cards=times.map((_,i)=>i).sort((a,b)=>times[a]-times[b]||offsets[a]-offsets[b]);
  const tiers=[];
  for(const i of cards) {
    if(tiers.length&&times[i]<=times[tiers.at(-1)[0]]*sameSpeed) tiers.at(-1).push(i);
    else tiers.push([i]);
  }
  let r=0;
  for(const [n,tier] of tiers.entries()) {
    const last=n===tiers.length-1,goal=tier.reduce((s,i)=>s+want[i],0);
    let sum=0;
    for(;r<order.length;r++) {
      const e=order[r];
      if(!last&&sum+p[e]/2>=goal) break;
      // Balance equally fast cards against each other, hottest expert first.
      let to=-1,best=Infinity;
      for(const i of tier) if(left[i]) {
        const at=offsets[i]+(load[i]+p[e])*times[i];
        if(at<best||(at===best&&left[i]>left[to])) { best=at; to=i; }
      }
      if(to<0) break;
      place(e,to); sum+=p[e];
    }
  }
  // The slowest cards are full. The coldest experts go wherever there is room.
  const spilled=r<order.length;
  for(;r<order.length;r++) {
    const e=order[r];
    let to=-1,best=Infinity;
    for(const i of cards) if(left[i]) {
      const at=offsets[i]+(load[i]+p[e])*times[i];
      if(at<best) { best=at; to=i; }
    }
    if(to<0) return null;
    place(e,to);
  }
  return {owner,load,spilled,finish:Math.max(...times.map((t,i)=>load[i]?offsets[i]+load[i]*t:0))};
}

// Popular experts go to faster cards and rare ones to slower cards. All
// experts have the same size, so memory only sets the number of slots.
export function assignExperts(p,times,slots,offsets=times.map(()=>0)) {
  if(slots.reduce((a,b)=>a+Math.min(b,p.length),0)<p.length) return null;
  const order=Array.from(p,(_,i)=>i).sort((a,b)=>p[b]-p[a]||a-b);
  let want=targets(times,offsets),best=fill(p,order,times,offsets,slots,want);
  for(let n=0;n<12&&best?.spilled;n++) {
    // Cold experts returned to a fast card. Take fewer hot ones there instead.
    const now=n?fill(p,order,times,offsets,slots,want):best;
    if(!now) break;
    if(now.finish<best.finish) best=now;
    const goal=targets(times,offsets);
    want=want.map((w,i)=>Math.max(0,w+goal[i]-now.load[i]));
  }
  return best;
}

function binomial(n,p) {
  if(p<=0||p>=1) return Array.from({length:n+1},(_,k)=>Number(k===(p<=0?0:n)));
  const out=[];
  let log=n*Math.log1p(-p);
  for(let k=0;k<=n;k++) { out.push(Math.exp(log)); log+=Math.log((n-k)/(k+1))+Math.log(p/(1-p)); }
  return out;
}

// A small batch never splits exactly by the average shares. Return the mean
// finish of the last card for n random selections. Two cards are exact. More
// cards are treated as independent, which is slightly pessimistic.
export function busiest(load,times,offsets,n) {
  const used=load.map((_,i)=>i).filter(i=>load[i]>0);
  const at=(i,k)=>k?offsets[i]+k/n*times[i]:0;
  if(used.length===1) return at(used[0],n);
  if(used.length===2) {
    const [a,b]=used,f=binomial(n,load[a]);
    return f.reduce((s,q,k)=>s+q*Math.max(at(a,k),at(b,n-k)),0);
  }
  const points=used.flatMap((i,c)=>binomial(n,load[i]).map((q,k)=>({c,q,at:at(i,k)}))).sort((a,b)=>a.at-b.at);
  const cdf=used.map(()=>0);
  let before=0,mean=0;
  for(const x of points) {
    cdf[x.c]+=x.q;
    const now=cdf.reduce((a,b)=>a*Math.min(1,b),1);
    mean+=x.at*(now-before); before=now;
  }
  return mean;
}

// Spare slots hold second copies of the hottest experts a card lacks.
export function addCopies(p,owner,spare) {
  const order=Array.from(p,(_,i)=>i).sort((a,b)=>p[b]-p[a]||a-b);
  return spare.map((n,i)=>order.filter(e=>owner[e]!==i).slice(0,Math.max(0,n)));
}

// Replay random batches drawn from p. An expert with a copy runs on whichever
// holder would finish first. Draws are independent between tokens, unlike text.
export function replay(p,owner,copies,times,offsets,{tokens,picks,batches=200,seed=1}) {
  const next=random(seed),cdf=new Float64Array(p.length);
  let sum=0;
  for(let e=0;e<p.length;e++) cdf[e]=sum+=p[e];
  const draw=()=>{
    const x=next()*sum;
    let lo=0,hi=p.length-1;
    while(lo<hi) { const m=lo+hi>>1; if(cdf[m]>x) hi=m; else lo=m+1; }
    return lo;
  };
  if(p.reduce((k,x)=>k+Number(x>0),0)<picks) throw Error('Fewer used experts than selections per token');
  const held=copies.map(list=>new Set(list)),n=tokens*picks;
  let total=0,share=0;
  for(let b=0;b<batches;b++) {
    const load=times.map(()=>0),flexible=[];
    const at=(i,k)=>k?offsets[i]+k/n*times[i]:0;
    for(let t=0;t<tokens;t++) {
      const chosen=new Set();
      while(chosen.size<picks) chosen.add(draw());
      for(const e of chosen) {
        if(held.some(s=>s.has(e))) flexible.push(e); else load[owner[e]]++;
      }
    }
    for(const e of flexible) {
      let to=owner[e];
      for(const [i,s] of held.entries()) if(s.has(e)&&at(i,load[i]+1)<at(to,load[to]+1)) to=i;
      load[to]++;
    }
    total+=Math.max(...load.map((k,i)=>at(i,k)));
    share+=Math.max(...load)/n;
  }
  return {ms:total/batches,busiestShare:share/batches};
}
