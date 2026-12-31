// Chooses a Flash layout whose expert sets stay private. The coordinator runs this. It knows
// the cards, their memory and the prices that each machine answers, never an expert number.
// The result is an ordinary private route: every site checks it again against its own limits.
import {estimatePipeline} from './site-cost.mjs';
import {cardBudget,layoutScore} from './elastic-placement.mjs';
import {flashCodec} from './flash-codec.mjs';
import {flashPair} from './flash-experts.mjs';
import {flashGeometry,flashRouted} from './flash-model.mjs';
import {kernelPolicy,poolWorker} from './expert-pool.mjs';
import {budget,expertBytes,inventory,pairBytes} from './flash-private-plan.mjs';
import {pipelineDepth} from './lanes.mjs';
import {residentKeepRatio} from './resident-experts.mjs';
import {maxPriceSplits,maxSessionSplits,phaseUs,priceCounts,splitKey,validatePriceAnswer} from './private-prices.mjs';
import {validatePrivateRoute} from './private-experts.mjs';

const n=flashRouted.length,margin=512*2**20,GiB=2**30;
const keep=Math.log(residentKeepRatio); // what a change has to gain before it is worth it
const forNeed=1600; // questions per machine for layouts that need a split. The rest looks for speed.

// `ask(site, request)` returns the answer of one machine. `machines` are the links to the
// workers as estimatePipeline() takes them. `handoffMs` is one step from card to card.
export async function choosePrivateFlash({sites,include=[],modelSha256,inexact=false,priced=()=>true,cache=()=>({whole:new Map(),splits:new Map()}),context=32768,rollback=7,mtp=true,returnHead=true,
  scratchBytes=GiB,rows=8,pipeline=5,machines=sites.slice(1).map(s=>({id:s.id})),handoffMs=1,previous,ask}) {
  const cards=inventory(sites).map(d=>({...d,room:cardBudget(d)})),settings={context,rollback,mtp,returnHead,scratchBytes};
  const at=new Map(cards.map((c,i)=>[c.id,i])),depth=pipelineDepth(pipeline);
  if(include.some(s=>!sites.some(v=>v.id===s))) throw Error('An included Flash site has no offer');

  // Prices, asked once each and kept as one number per phase. `cache` belongs to one machine
  // and one connection: {whole,splits}. The next choice then asks only what is new.
  const caches=new Map(sites.map(s=>[s.id,cache(s.id)])),of=i=>caches.get(cards[i].site);
  const trips={};
  async function question(site,request) {
    const c=caches.get(site),a=validatePriceAnswer(await ask(site,{version:1,modelSha256,...request}),{modelSha256,...request},'flash');
    trips[site]=(trips[site]??0)+1;
    const us=(values,phase)=>phaseUs(a.shapes,values,phase);
    c.shapes=a.shapes.length;
    for(const w of a.whole) c.whole.set(w.card,w.us.map(l=>({gen:us(l,'verify'),prompt:us(l,'prefill')})));
    a.splits.forEach((o,i)=>{
      const part=k=>o.us.map(t=>t[k]);
      c.splits.set(splitKey(request.splits[i]),o&&{sets:o.sets,gen:us(part(0),'verify'),prompt:us(part(0),'prefill'),own:us(part(1),'prefill'),
        help:o.sets.map((_,k)=>us(part(k+2),'prefill'))});
    });
  }
  // A machine that gives no prices can still take whole layers, at its measured time.
  for(const s of sites) {
    const c=caches.get(s.id),unknown=s.devices.map(d=>d.id).filter(id=>!c.whole.has(id));
    if(!unknown.length) continue;
    if(priced(s.id)) {
      for(let i=0;i<unknown.length;i+=8) await question(s.id,{cards:unknown.slice(i,i+8),splits:[]});
      continue;
    }
    for(const d of s.devices) {
      const ms=d.flashLayerMs?.[rows]??d.layerMs;
      if(!(ms>0)) throw Error(s.id+' gives no prices, and '+d.id+' has no measured layer time');
      c.whole.set(d.id,Array(n).fill({gen:ms*1000,prompt:ms*1000}));
    }
  }
  const allowed=(a,b)=>{
    const [x,y]=[cards[a],cards[b]];
    if(a===b||x.site!==y.site||!priced(x.site)||!poolWorker(x.worker)||!poolWorker(y.worker)) return false;
    try {return flashPair(x,y,kernelPolicy(x.worker,y.worker,inexact).inexact)==='pool';} catch {return false;}
  };
  const allow=cards.map((_,a)=>cards.map((_,b)=>allowed(a,b))),can=(a,b)=>allow[a][b];
  // Splits with one helper, by cards and layer. `load` asks for all missing ones at once, in as
  // few frames as possible. Beyond the limit a split simply has no price.
  const requests=([a,b,layer])=>priceCounts.map(experts=>({layer,from:cards[a].deviceId,helpers:[[cards[b].deviceId,experts]]}));
  async function load(wanted,limit) {
    const bySite=new Map();
    for(const w of wanted) for(const q of requests(w)) {
      const {site}=cards[w[0]],c=caches.get(site),id=splitKey(q);
      if(c.splits.has(id)||c.splits.size>=limit) continue;
      c.splits.set(id,null);
      if(!bySite.has(site)) bySite.set(site,[]);
      bySite.get(site).push(q);
    }
    await Promise.all([...bySite].map(async([site,all])=>{
      const step=Math.min(maxPriceSplits,Math.floor(50000/(100+36*caches.get(site).shapes)));
      let i=0;
      try {for(;i<all.length;i+=step) await question(site,{cards:[],splits:all.slice(i,i+step)});}
      catch(e) {for(const q of all.slice(i)) caches.get(site).splits.delete(splitKey(q));throw e;}
    }));
  }
  const prices=wanted=>wanted.flatMap(w=>requests(w).flatMap(q=>{
    const o=of(w[0]).splits.get(splitKey(q));
    return o?[{layer:w[2],from:w[0],to:w[1],experts:q.helpers[0][1],set:o.sets[0],gen:o.gen,prompt:o.prompt,own:o.own,help:o.help[0]}]:[];
  }));

  // A state is the number of layers per card, 0 for a card that takes no part.
  function build(counts) {
    let end=0;
    const own=[];
    for(const [i,count] of counts.entries()) {
      if(!count) {own.push(undefined);continue;}
      let b;
      try {b=budget(cards[i],end,end+count,settings,i===0);} catch {return;}
      own.push({first:end+1,last:end+=count,spare:cards[i].room-b.estimatedVramBytes});
    }
    if(end!==n||!counts[0]||sites.slice(1).some(s=>include.includes(s.id)&&!cards.some((c,i)=>c.site===s.id&&counts[i]))) return;
    return {counts,own,splits:new Map()};
  }
  // Free bytes per card, with the buffers of each pair and what stays free beside them.
  function spare(state,splits=state.splits) {
    const left=state.own.map(o=>o?.spare),pairs=new Set(),touched=new Set();
    for(const s of splits.values()) {
      left[s.from]+=s.experts*expertBytes;left[s.to]-=s.experts*expertBytes;
      if(!pairs.has(s.from+' '+s.to)) {pairs.add(s.from+' '+s.to);left[s.from]-=pairBytes;left[s.to]-=pairBytes;}
      touched.add(s.from).add(s.to);
    }
    return left.map((v,i)=>touched.has(i)?v-margin:v);
  }
  // Generation waits for one card after another. In the prompt a card can work for several
  // owners at once, so its GPU time adds up apart from the time that its own layers take.
  function score(state,splits=state.splits) {
    const gen=[],prompt=[],service=cards.map(()=>0);
    for(const [i,o] of state.own.entries()) if(o) {
      let g=0,p=0;
      for(let l=o.first;l<=o.last;l++) {
        const s=splits.get(l),w=s??of(i).whole.get(cards[i].deviceId)[l-1];
        g+=w.gen;p+=w.prompt;service[i]+=s?s.own:w.prompt;
        if(s) service[s.to]+=s.help;
      }
      gen.push(g/1000);prompt.push(p/1000);
    }
    const active=new Set(cards.filter((_,i)=>state.own[i]).map(c=>c.site)),busy=service.filter((_,i)=>state.own[i]).map(v=>v/1000);
    const estimate=estimatePipeline(machines.filter(m=>active.has(m.id)),gen,{rows,tile:flashGeometry.mtpDepth+1,depth,head:true,
      wireSize:flashCodec.wireSize,cardMs:handoffMs,expertPrefillMs:prompt,expertServiceMs:busy});
    return {score:layoutScore({},estimate,gen),estimate,gen,prompt,busy};
  }
  const layersOf=o=>Array.from({length:o.last-o.first+1},(_,i)=>o.first+i);
  const helpers=(state,i)=>cards.map((_,j)=>j).filter(j=>state.own[j]&&can(i,j));
  const triples=(state,i)=>layersOf(state.own[i]).filter(l=>!state.splits.has(l)).flatMap(l=>helpers(state,i).map(j=>[i,j,l]));
  const withSplit=(state,s)=>new Map(state.splits).set(s.layer,s);
  // Few large sets cost less than many small ones, because each split layer waits for its
  // helper once per batch. So one set that is large enough goes before several.
  function fit(state) {
    for(;;) {
      const now=spare(state),i=now.reduce((worst,v,k)=>v!==undefined&&v<0&&(worst<0||v<now[worst])?k:worst,-1);
      if(i<0) return {...state,...score(state)};
      let best;
      for(const s of prices(triples(state,i))) {
        const splits=withSplit(state,s),left=spare(state,splits);
        if(left[s.to]<0||left[i]<=now[i]) continue;
        const c={s,enough:left[i]>=0,left:left[i],score:score(state,splits).score};
        if(!best||(c.enough!==best.enough?c.enough:c.enough?c.score<best.score:c.left>best.left)) best=c;
      }
      if(!best) return;
      state.splits=withSplit(state,best.s);
    }
  }
  // Splits that no card needs, but that shorten the estimate.
  async function faster(state) {
    await load(state.counts.flatMap((c,i)=>c?triples(state,i):[]),maxSessionSplits);
    for(;;) {
      let best;
      for(const s of prices(state.counts.flatMap((c,i)=>c?triples(state,i):[]))) {
        const splits=withSplit(state,s);
        if(spare(state,splits).some(v=>v<0)) continue;
        const now=score(state,splits);
        if(now.score<(best?.score??state.score)-1e-3) best={...now,splits};
      }
      if(!best) return state;
      state={...state,...best};
    }
  }

  // Start: give each layer to the card that would finish it first, among those with room.
  // Once nobody has room, take the card that lacks least.
  function start(split) {
    const counts=cards.map((_,i)=>i===0?1:0),time=i=>of(i).whole.get(cards[i].deviceId).reduce((s,l)=>s+l.prompt,0)/n;
    const lack=i=>{
      try {return Math.max(0,budget(cards[i],i?1:0,(i?1:0)+counts[i]+1,settings,i===0).estimatedVramBytes-cards[i].room);} catch {return Infinity;}
    };
    for(let k=1;k<n;k++) {
      const pick=cards.map((_,i)=>({i,lack:lack(i),ms:(counts[i]+1)*time(i)})).filter(c=>c.lack<(split?Infinity:1))
        .sort((a,b)=>a.lack-b.lack||a.ms-b.ms||a.i-b.i)[0];
      if(!pick) return;
      counts[pick.i]++;
    }
    return counts;
  }
  // One layer from any card to any other, as long as the estimate gets better.
  async function climb(split) {
    const first=start(split);
    if(!first) return;
    const seen=new Set();
    let best;
    // One round: all layouts that are worth a look, with one exchange for all their prices.
    const round=async list=>{
      const states=[];
      for(const counts of list) {
        const key=counts.join(),state=!seen.has(key)&&build(counts);
        seen.add(key);
        if(!state) continue;
        state.tight=spare(state).some(v=>v<0);
        if(!state.tight||split&&(!best||score(state).score<=best.score+keep)) states.push(state);
      }
      await load(states.filter(s=>s.tight).flatMap(s=>spare(s).flatMap((v,i)=>v<0?triples(s,i):[])),forNeed);
      let found;
      for(const s of states) {
        const r=s.tight?fit(s):{...s,...score(s)};
        if(r&&(!found||r.score<found.score-1e-6)) found=r;
      }
      return found;
    };
    const step=counts=>counts.flatMap((c,i)=>c>(i?0:1)?counts.map((_,j)=>j).filter(j=>j!==i).map(j=>counts.map((v,k)=>v-(k===i)+(k===j))):[]);
    best=await round([first]);
    // The first guess counts whole layers only. A near neighbour may fit where it does not.
    for(let ring=[first],i=0;!best&&i<2;i++) best=await round(ring=ring.flatMap(step).slice(0,4000));
    while(best) {
      const next=await round(step(best.counts));
      if(!next||next.score>=best.score-1e-6) return best;
      best=next;
    }
  }

  // Whole layers always take part, and stay unless a split is needed or clearly pays.
  const plain=await climb(false),split=await climb(true),better=split&&await faster(split);
  let chosen=!better?plain:!plain||better.score<plain.score-keep?better:plain;
  if(!chosen) throw Error('No private Flash layout fits these cards');
  const old=previous&&await again(previous);
  if(old&&old.score<=chosen.score+keep) chosen=old;

  // The layout of the last session, if it still fits and its sets are still offered.
  async function again(route) {
    if(route.modelSha256!==modelSha256||route.layers.some(([id])=>!at.has(id))) return;
    const counts=cards.map(c=>route.layers.find(([id])=>id===c.id)?.[1]??0),state=build(counts);
    if(!state) return;
    for(const m of route.moves) {
      const key=[at.get(m.site+'/'+m.from),at.get(m.site+'/'+m.to),m.layer];
      if(!can(key[0],key[1])) return;
      await load([key],maxSessionSplits);
      const s=prices([key]).find(o=>o.set===m.set&&o.experts===m.experts);
      if(!s||state.splits.has(m.layer)) return;
      state.splits.set(m.layer,s);
    }
    return spare(state).some(v=>v<0)?undefined:{...state,...score(state)};
  }

  const moves=[...chosen.splits.values()].sort((a,b)=>a.layer-b.layer).map(s=>({site:cards[s.from].site,from:cards[s.from].deviceId,to:cards[s.to].deviceId,
    layer:s.layer,experts:s.experts,set:s.set}));
  const route=validatePrivateRoute({version:1,modelSha256,...(inexact&&{inexact}),
    layers:cards.map((c,i)=>[c.id,chosen.counts[i]]).filter(l=>l[1]),moves},'flash',modelSha256);
  const {estimate:{batchMs,roundMs}}=chosen,ms=v=>Math.round(v*1000)/1000;
  return {route,batchMs:ms(batchMs),roundMs:ms(roundMs),kept:chosen===old,expertCostMs:chosen.gen.map(ms),expertPrefillMs:chosen.prompt.map(ms),expertServiceMs:chosen.busy.map(ms),wholeRoundMs:plain?ms(plain.estimate.roundMs):null,
    trips,questions:Object.fromEntries([...caches].map(([s,c])=>[s,c.splits.size]))};
}
