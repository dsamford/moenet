// Chooses a Flash layout whose expert sets stay private. The coordinator runs this. It knows
// the cards, their memory and the prices that each machine answers, never an expert number.
// The result is an ordinary private route: every site checks it again against its own limits.
import {setImmediate as nextTurn} from 'node:timers/promises';
import {estimatePipeline} from './site-cost.mjs';
import {cardBudget,layoutScore} from './elastic-placement.mjs';
import {flashCodec} from './flash-codec.mjs';
import {flashPair} from './flash-experts.mjs';
import * as geometry from './flash-model.mjs';
import {planFlash} from './flash-placement.mjs';
import {privateQuotes,privateQuoteBudget} from './private-quotes.mjs';
import {kernelPolicy,poolWorker} from './expert-pool.mjs';
import {budget,expertBytes,inventory,pairBytes} from './flash-private-plan.mjs';
import {pipelineDepth} from './lanes.mjs';
import {residentKeepRatio} from './resident-experts.mjs';
import {maxSessionSplits,phaseUs,priceCounts,splitKey} from './private-prices.mjs';
import {validatePrivateRoute} from './private-experts.mjs';

const {flashGeometry,flashRouted,flashMaxOffers=geometry.flashMaxRemote}=geometry;
const n=flashRouted.length,margin=512*2**20,GiB=2**30;
const keep=Math.log(residentKeepRatio); // what a change has to gain before it is worth it
const sliceMs=50;

// `ask(site, request)` returns the answer of one machine. `machines` are the links to the
// workers as estimatePipeline() takes them. `handoffMs` is one step from card to card.
export async function choosePrivateFlash({sites,include=[],modelSha256,inexact=false,priced=()=>true,cache=()=>({whole:new Map(),splits:new Map()}),context=32768,rollback=7,mtp=true,returnHead=true,
  scratchBytes=GiB,rows=8,pipeline=5,machines=sites.slice(1).map(s=>({id:s.id})),handoffMs=1,previous,ask,peerCosts=[],log}) {
  const cards=inventory(sites).map(d=>({...d,room:cardBudget(d)})),settings={context,rollback,mtp,returnHead,scratchBytes};
  const at=new Map(cards.map((c,i)=>[c.id,i])),depth=pipelineDepth(pipeline,rows);
  if(cards.length>flashMaxOffers+1) throw Error('Too many remote GPU offers for private Flash');
  if(include.some(s=>!sites.some(v=>v.id===s))) throw Error('An included Flash site has no offer');
  if(!Array.isArray(machines)||machines.length!==sites.length-1||machines.some((m,i)=>m.id!==sites[i+1].id))
    throw Error('Private Flash link estimates must match the offered site order');
  const probes=new Map(sites.map(s=>[s.id,s.devices]));
  // A warm quote cache can make every await resolve in the same turn.
  // Let enrollment timers and sockets run during long searches. Time
  // only controls scheduling, never the candidates, order or result.
  let nextYield=performance.now()+sliceMs;
  const due=()=>performance.now()>=nextYield;
  async function yieldTurn() {
    await nextTurn();
    nextYield=performance.now()+sliceMs;
  }
  // Whole-only machines supply only the serving width. Comparing those
  // observations with much smaller verification batches biases the cut.
  const mixed=sites.some(s=>!priced(s.id))&&sites.some(s=>priced(s.id));
  if(mixed) log?.('Flash mixed price coverage. Comparing whole and split stages at the common prompt width.');
  const direct=new Map(),workers=new Set(machines.map(m=>m.id));
  if(!Array.isArray(peerCosts)||peerCosts.length>workers.size*(workers.size-1)) throw Error('Invalid Flash peer cost count');
  for(const link of peerCosts) {
    if(!Array.isArray(link?.ids)||link.ids.length!==2||link.ids[0]===link.ids[1]||!link.ids.every(id=>workers.has(id))||
      !Number.isFinite(link.rttMs)||link.rttMs<0||link.rttMs>60000||!['internet','local'].includes(link.link)||
      link.mbps!==undefined&&(!Number.isFinite(link.mbps)||link.mbps<.001||link.mbps>1e6)||
      link.directed!==undefined&&typeof link.directed!=='boolean') throw Error('Invalid Flash peer cost');
    const [a,b]=link.ids;
    if(direct.has(a+'/'+b)||!link.directed&&direct.has(b+'/'+a)) throw Error('Duplicate Flash peer cost');
    direct.set(a+'/'+b,link);
    if(!link.directed) direct.set(b+'/'+a,link);
  }

  // Raw vectors survive for this connection only. Derived prices and
  // unpriced cards' fallback measurements belong to this admission.
  const caches=new Map(sites.map(s=>[s.id,cache(s.id)]));
  const local=new Map(sites.map(s=>[s.id,{whole:new Map(),splits:new Map()}])),of=i=>local.get(cards[i].site);
  const trips=Object.fromEntries(sites.map(s=>[s.id,0]));
  async function question(site,request) {
    const c=local.get(site);
    const a=await privateQuotes({model:'flash',modelSha256,site,...request,probe:probes.get(site),
      cache:id=>caches.get(id),ask:(id,q)=>{
        trips[site]++;
        return ask(id,q);
      }});
    const us=(values,phase)=>phaseUs(a.shapes,values,mixed?'prefill':phase,rows);
    for(const w of a.whole) c.whole.set(w.card,w.us.map(l=>({gen:us(l,'verify'),prompt:us(l,'prefill')})));
    a.splits.forEach((o,i)=>{
      const part=k=>o.us.map(t=>t[k]);
      c.splits.set(splitKey(request.splits[i]),o&&{sets:o.sets,gen:us(part(0),'verify'),prompt:us(part(0),'prefill'),own:us(part(1),'prefill'),
        help:o.sets.map((_,k)=>us(part(k+2),'prefill'))});
    });
  }
  // A machine that gives no prices can still take whole layers, at its measured time.
  await Promise.all(sites.map(async s=>{
    if(priced(s.id)) return question(s.id,{cards:s.devices.map(d=>d.id),splits:[]});
    for(const d of s.devices) {
      const ms=d.flashLayerMs?.[rows]??d.layerMs;
      if(!Number.isFinite(ms)||ms<=0||ms>600000) throw Error(s.id+' gives no prices, and '+d.id+' has no measured layer time');
      local.get(s.id).whole.set(d.id,Array(n).fill({gen:ms*1000,prompt:ms*1000}));
    }
  }));
  const allowed=(a,b)=>{
    const [x,y]=[cards[a],cards[b]];
    if(a===b||x.site!==y.site||!priced(x.site)||!poolWorker(x.worker)||!poolWorker(y.worker)) return false;
    try {return flashPair(x,y,kernelPolicy(x.worker,y.worker,inexact).inexact)==='pool';} catch {return false;}
  };
  const allow=cards.map((_,a)=>cards.map((_,b)=>allowed(a,b))),can=(a,b)=>allow[a][b];
  // Splits with one helper, by cards and layer. `load` asks for all missing ones at once, in as
  // few frames as possible. Ask for required capacity before speed-only
  // alternatives. Earlier admissions might have used most of the budget,
  // so keep every remaining slot available for a feasible memory layout.
  const budgetCheck=privateQuoteBudget('Flash',log);
  const requests=([a,b,layer])=>priceCounts.map(experts=>({layer,from:cards[a].deviceId,helpers:[[cards[b].deviceId,experts]]}));
  async function load(wanted) {
    const bySite=new Map();
    for(const w of wanted) for(const q of requests(w)) {
      if(due()) await yieldTurn();
      const {site}=cards[w[0]],c=caches.get(site),id=splitKey(q);
      if(local.get(site).splits.has(id)) continue;
      if(!bySite.has(site)) bySite.set(site,{batch:new Map(),fresh:0});
      const todo=bySite.get(site);
      if(todo.batch.has(id)) continue;
      if(!c.splits.has(id)) {
        if(c.splits.size+todo.fresh>=maxSessionSplits) {
          budgetCheck.skip(site);
          continue;
        }
        todo.fresh++;
      }
      todo.batch.set(id,q);
    }
    await Promise.all([...bySite].map(async([site,{batch}])=>{
      if(batch.size) await question(site,{cards:[],splits:[...batch.values()]});
    }));
  }
  const prices=wanted=>wanted.flatMap(w=>requests(w).flatMap(q=>{
    const o=of(w[0]).splits.get(splitKey(q));
    return o?[{layer:w[2],from:w[0],to:w[1],experts:q.helpers[0][1],set:o.sets[0],gen:o.gen,prompt:o.prompt,own:o.own,help:o.help[0]}]:[];
  }));

  // The shape and current budget of a cut are constant for this admission.
  // Memoize at most n*(n+1)/2 intervals per card across the search.
  const cuts=cards.map(()=>new Map());
  function cut(i,start,end) {
    const key=start*(n+1)+end;
    if(!cuts[i].has(key)) {
      let size;
      try {size=budget(cards[i],start,end,settings,i===0).estimatedVramBytes;}
      catch(error) {
        if(!error.message.includes('has no room to download')) throw error;
        size=Infinity;
      }
      cuts[i].set(key,size);
    }
    return cuts[i].get(key);
  }
  // A state is the number of layers per card, 0 for a card that takes no part.
  function build(counts) {
    let end=0;
    const own=[];
    for(const [i,count] of counts.entries()) {
      if(!count) {own.push(undefined);continue;}
      const size=cut(i,end,end+count);
      if(!Number.isFinite(size)) return;
      own.push({first:end+1,last:end+=count,spare:cards[i].room-size});
    }
    if(end!==n||!counts[0]||counts[0]===n||sites.slice(1).some(s=>include.includes(s.id)&&!cards.some((c,i)=>c.site===s.id&&counts[i]))) return;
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
    const chain=machines.filter(m=>active.has(m.id));
    const links=chain.slice(1).map((m,i)=>direct.get(chain[i].id+'/'+m.id)).filter(Boolean);
    const estimate=estimatePipeline(chain,gen,{rows,tile:mtp?flashGeometry.mtpDepth+1:1,depth,head:returnHead,links,
      wireSize:flashCodec.wireSize,cardMs:handoffMs,expertPrefillMs:prompt,expertServiceMs:busy});
    return {score:layoutScore({},estimate,gen),estimate,gen,prompt,busy};
  }
  const layersOf=o=>Array.from({length:o.last-o.first+1},(_,i)=>o.first+i);
  const helpers=(state,i)=>cards.map((_,j)=>j).filter(j=>state.own[j]&&can(i,j));
  const triples=(state,i)=>layersOf(state.own[i]).filter(l=>!state.splits.has(l)).flatMap(l=>helpers(state,i).map(j=>[i,j,l]));
  const withSplit=(state,s)=>new Map(state.splits).set(s.layer,s);
  // Each new owner of a HIP helper can add another process's queues.
  // Keep one owner when possible. Reusing it for several layers is fine.
  const sharedHip=(state,s)=>cards[s.to].worker.backend==='hip'&&
    [...state.splits.values()].some(p=>p.to===s.to&&p.from!==s.from);
  async function fit(state,share=false) {
    for(;;) {
      const now=spare(state),i=now.reduce((worst,v,k)=>v!==undefined&&v<0&&(worst<0||v<now[worst])?k:worst,-1);
      if(i<0) return {...state,...score(state)};
      let best;
      for(const s of prices(triples(state,i))) {
        if(due()) await yieldTurn();
        if(!share&&sharedHip(state,s)) continue;
        const splits=withSplit(state,s),left=spare(state,splits);
        if(left[s.to]<0||left[i]<=now[i]) continue;
        const c={s,enough:left[i]>=0,left:left[i],score:score(state,splits).score};
        if(!best||(c.enough!==best.enough?c.enough:c.enough?c.score<best.score:c.left>best.left)) best=c;
      }
      if(!best) return share?undefined:fit({...state,splits:new Map()},true);
      state.splits=withSplit(state,best.s);
    }
  }
  // Splits that no card needs, but that shorten the estimate.
  async function faster(state) {
    await load(state.counts.flatMap((c,i)=>c?triples(state,i):[]));
    for(;;) {
      let best;
      for(const s of prices(state.counts.flatMap((c,i)=>c?triples(state,i):[]))) {
        if(due()) await yieldTurn();
        if(sharedHip(state,s)) continue;
        const splits=withSplit(state,s);
        if(spare(state,splits).some(v=>v<0)) continue;
        const now=score(state,splits);
        if(now.score<(best?.score??state.score)-1e-3) best={...now,splits};
      }
      if(!best) return state;
      state={...state,...best};
    }
  }

  // Reuse the ordinary hierarchical GPU search as a seed. Only the
  // coordinator uses the per-card times, never the private expert IDs.
  const means=cards.map((d,i)=>of(i).whole.get(d.deviceId).reduce((s,l)=>s+l.prompt,0)/n);
  function seed() {
    const offers=sites.map(s=>({id:s.id,devices:s.devices.map(d=>({...d,layerMs:means[at.get(s.id+'/'+d.id)]/1000}))}));
    const links=Object.fromEntries(machines.map(({id,link='internet',rttMs,upMbps,downMbps})=>
      [id,{class:link,...(rttMs!==undefined&&{rttMs}),...(upMbps!==undefined&&{upMbps}),...(downMbps!==undefined&&{downMbps})}]));
    let initial;
    try {
      initial=planFlash({sites:offers,include,...settings},{relay:true,rows,pipeline,links});
    } catch(e) {
      if(e.message.startsWith('Insufficient GPU memory')) return;
      throw e;
    }
    const active=initial.fits?initial.devices:initial.closest?.devices;
    if(!active) return;
    const counts=cards.map(()=>0);
    for(const d of active) counts[at.get(d.id)]=d.lastLayer-d.firstLayer+1;
    return counts;
  }
  if(due()) await yieldTurn();
  const baseline=seed();
  if(due()) await yieldTurn();
  // Independent second seed: allow a deficit that a private helper could
  // cover, and pin at least one GPU from every required remote site.
  function start(split) {
    const counts=cards.map((_,i)=>i===0?1:0);
    const pending=new Set(include);
    pending.delete(sites[0].id);
    const lack=i=>Math.max(0,cut(i,i?1:0,(i?1:0)+counts[i]+1)-cards[i].room);
    for(let k=1;k<n;k++) {
      const pick=cards.map((_,i)=>({i,lack:lack(i),ms:(counts[i]+1)*means[i]}))
        .filter(c=>c.lack<(split?Infinity:1)&&(n-k>pending.size||pending.has(cards[c.i].site)))
        .sort((a,b)=>a.lack-b.lack||a.ms-b.ms||a.i-b.i)[0];
      if(!pick) return;
      counts[pick.i]++;
      pending.delete(cards[pick.i].site);
    }
    return counts;
  }
  // One layer from any card to any other, as long as the estimate gets better.
  async function climb(split) {
    const seeds=[baseline,start(split)].filter(Boolean);
    if(!seeds.length) return;
    const seen=new Set();
    let best;
    // One round: all layouts that are worth a look, with one exchange for all their prices.
    const round=async list=>{
      const states=[];
      for(const counts of list) {
        if(due()) await yieldTurn();
        const key=counts.join(),state=!seen.has(key)&&build(counts);
        seen.add(key);
        if(!state) continue;
        state.tight=spare(state).some(v=>v<0);
        if(!state.tight||split&&(!best||score(state).score<=best.score+keep)) states.push(state);
      }
      // Many neighbouring cuts ask about the same owner/helper/layer.
      // Deduplicate before expanding each one into all its split sizes.
      const wanted=new Map();
      for(const s of states) if(s.tight) {
        if(due()) await yieldTurn();
        for(const [i,v] of spare(s).entries()) if(v<0)
          for(const t of triples(s,i)) wanted.set(t.join(),t);
      }
      if(wanted.size) await load(wanted.values());
      let found;
      for(const s of states) {
        if(due()) await yieldTurn();
        const r=s.tight?await fit(s):{...s,...score(s)};
        if(r&&(!found||r.score<found.score-1e-6)) found=r;
      }
      return found;
    };
    // Cap neighbour generation itself. Materializing a second ring
    // before truncating can exhaust memory for 128 offered GPUs.
    function step(list) {
      const out=[];
      for(const counts of list) for(const [i,c] of counts.entries()) if(c>(i?0:1))
        for(let j=0;j<counts.length;j++) if(j!==i) {
          const next=counts.slice();
          next[i]--;next[j]++;
          out.push(next);
          if(out.length===4000) return out;
        }
      return out;
    }
    best=await round(seeds);
    for(let ring=seeds,i=0;!best&&i<2;i++) best=await round(ring=step(ring));
    while(best) {
      const next=await round(step([best.counts]));
      if(!next||next.score>=best.score-1e-6) return best;
      best=next;
    }
  }

  // Whole layers always take part, and stay unless a split is needed or clearly pays.
  const plain=await climb(false),split=allow.some(row=>row.includes(true))&&await climb(true),better=split&&await faster(split);
  let chosen=!better?plain:!plain||better.score<plain.score-keep?better:plain;
  const old=previous&&await again(previous);
  if(old&&(!chosen||old.score<=chosen.score+keep)) chosen=old;
  const limits=budgetCheck.summary();
  if(!chosen) throw Object.assign(Error(limits.quoteBudget?
    'Private Flash search reached the split quote limit without finding a feasible layout':
    'No private Flash layout fits these cards'),{code:'PRIVATE_FLASH_NO_FIT',...limits});

  // The layout of the last session, if it still fits and its sets are still offered.
  async function again(route) {
    try {validatePrivateRoute(route,'flash',modelSha256);} catch {return;}
    // Layer boundaries depend on roster order. Reapplying counts by ID
    // after a reorder can silently change the owners of the priced sets.
    if(Boolean(route.inexact)!==inexact||route.layers.some(([id],i)=>!at.has(id)||
      (i===0?at.get(id)!==0:at.get(id)<=at.get(route.layers[i-1][0])))) return;
    const counts=cards.map(c=>route.layers.find(([id])=>id===c.id)?.[1]??0),state=build(counts);
    if(!state) return;
    for(const m of route.moves) {
      const key=[at.get(m.site+'/'+m.from),at.get(m.site+'/'+m.to),m.layer];
      if(!can(key[0],key[1])) return;
      await load([key]);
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
    trips,questions:Object.fromEntries([...caches].map(([s,c])=>[s,c.splits.size])),...limits};
}
