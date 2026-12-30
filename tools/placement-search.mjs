// Cost model and exact search for GPU placement. Offline planning only. This
// module never opens sockets, loads model weights or touches a device.
import {assignExperts,busiest} from './expert-balance.mjs';

const packetBytes=1448;

function keys(value,allowed,name) {
  if(!value||typeof value!=='object'||Array.isArray(value)) throw Error('Expected '+name+' object');
  for(const key of Object.keys(value)) if(!allowed.includes(key)) throw Error('Unexpected '+name+' option: '+key);
}

// Accept a bare number or {measured|assumed: number, note}. Remember the
// assumed ones so that every prediction can list what it rests on.
function reader(assumed) {
  return (value,name,{min=0,max=Infinity,open=false,fallback}={})=>{
    if(value===undefined&&fallback!==undefined) { assumed.push({name,value:fallback,note:'not given'}); return fallback; }
    let n=value;
    if(value&&typeof value==='object') {
      keys(value,['measured','assumed','note'],name);
      if(('measured' in value)===('assumed' in value)) throw Error('Expected measured or assumed at '+name);
      n=value.measured??value.assumed;
      if('assumed' in value) assumed.push({name,value:n,note:value.note??''});
    }
    if(typeof n!=='number'||!Number.isFinite(n)||n<min||(open&&n===min)||n>max) throw Error('Invalid number at '+name);
    return n;
  };
}

function perLayer(value,layers,name,num,assumed) {
  let list=value;
  if(value&&typeof value==='object'&&!Array.isArray(value)&&Array.isArray(value.assumed??value.measured)) {
    keys(value,['measured','assumed','note'],name);
    if('measured' in value&&'assumed' in value) throw Error('Expected measured or assumed at '+name);
    list=value.assumed??value.measured;
    if(value.assumed) assumed.push({name,value:'per layer',note:value.note??''});
  }
  if(!Array.isArray(list)) return Array(layers).fill(num(list,name));
  if(list.length!==layers) throw Error('Expected one value per layer at '+name);
  return list.map((n,i)=>num(n,name+'['+i+']'));
}

export function readInput(input) {
  const assumed=[],num=reader(assumed);
  keys(input,['kind','note','model','coordinator','pool','cards','links'],'placement');
  if(input.kind!=='moenet-placement-input-v1') throw Error('Expected moenet-placement-input-v1');
  const m=input.model;
  keys(m,['layers','experts','expertsPerToken','batchTokens','wireBytes','expertWireBytes','expertTimeFraction',
    'stateBytes','overheadBytes','cutEvery','formats'],'model');
  const whole=(key,max,fallback)=>{
    const n=num(m[key]??fallback,'model.'+key);
    if(!Number.isInteger(n)||n<1||n>max) throw Error('Invalid model.'+key);
    return n;
  };
  const model={layers:whole('layers',1024),experts:whole('experts',16384),expertsPerToken:whole('expertsPerToken',16384),
    batchTokens:whole('batchTokens',65536),cutEvery:whole('cutEvery',1024,1)};
  if(model.expertsPerToken>model.experts) throw Error('Invalid model.expertsPerToken');
  model.wireBytes=num(m.wireBytes,'model.wireBytes',{open:true});
  model.expertWireBytes=num(m.expertWireBytes,'model.expertWireBytes',{fallback:0});
  model.expertTimeFraction=num(m.expertTimeFraction,'model.expertTimeFraction',{max:1,fallback:1});
  model.stateBytes=perLayer(m.stateBytes,model.layers,'model.stateBytes',num,assumed);
  model.overheadBytes=num(m.overheadBytes,'model.overheadBytes');
  keys(m.formats,Object.keys(m.formats??{}),'model.formats');
  model.formats=Object.create(null);
  for(const [name,f] of Object.entries(m.formats)) {
    keys(f,['layerBytes','expertBytes'],'format '+name);
    const at='model.formats.'+name;
    const layerBytes=perLayer(f.layerBytes,model.layers,at+'.layerBytes',num,assumed);
    // Experts of one layer together. The rest of the layer stays on one card.
    const expertBytes=f.expertBytes===undefined?layerBytes:perLayer(f.expertBytes,model.layers,at+'.expertBytes',num,assumed);
    if(expertBytes.some((n,i)=>n<=0||n>layerBytes[i])) throw Error('Expert bytes exceed the layer at '+at);
    model.formats[name]={layerBytes,expertBytes};
  }
  if(!Object.keys(model.formats).length) throw Error('Expected at least one model format');

  const maxRttMs=num(input.pool?.maxRttMs??1,'pool.maxRttMs');
  if(input.pool) keys(input.pool,['maxRttMs','acrossSystems'],'pool');
  const acrossSystems=input.pool?.acrossSystems??false;
  if(typeof acrossSystems!=='boolean') throw Error('Expected true or false for pool.acrossSystems');
  if(!Array.isArray(input.cards)||!input.cards.length) throw Error('Expected at least one card');
  const cards=input.cards.map((c,i)=>{
    keys(c,['id','name','site','system','freeBytes','vramLimitBytes','reserveBytes','formats'],'card');
    if(typeof c.id!=='string'||!/^[\w.-]+$/.test(c.id)) throw Error('Invalid card id at '+i);
    if(c.system!==undefined&&(typeof c.system!=='string'||!c.system)) throw Error('Expected a name for '+c.id+'.system');
    keys(c.formats,Object.keys(c.formats??{}),c.id+'.formats');
    const formats=[];
    for(const [name,f] of Object.entries(c.formats)) {
      keys(f,['layerMs'],c.id+' format');
      const layerMs=num(f.layerMs,c.id+'.'+name+'.layerMs',{open:true});
      if(model.formats[name]) formats.push({name,layerMs});
    }
    formats.sort((a,b)=>a.layerMs-b.layerMs);
    const freeBytes=num(c.freeBytes,c.id+'.freeBytes');
    const vramLimitBytes=c.vramLimitBytes===undefined?undefined:num(c.vramLimitBytes,c.id+'.vramLimitBytes',{open:true});
    if(vramLimitBytes!==undefined&&!Number.isSafeInteger(vramLimitBytes))
      throw Error('Expected a positive safe integer at '+c.id+'.vramLimitBytes');
    const budgetBytes=Math.min(freeBytes,vramLimitBytes??freeBytes);
    return {id:c.id,name:c.name??c.id,site:c.site??c.id,system:c.system??null,formats,freeBytes,vramLimitBytes,budgetBytes,
      reserveBytes:num(c.reserveBytes??0,c.id+'.reserveBytes')};
  });
  const index=new Map(cards.map((c,i)=>[c.id,i]));
  if(index.size!==cards.length) throw Error('Card ids must be unique');
  const find=id=>{ if(!index.has(id)) throw Error('Unknown card: '+id); return index.get(id); };

  const links=cards.map(()=>cards.map(()=>null));
  for(const l of input.links??[]) {
    keys(l,['a','b','rttMs','jitterMs','loss','mbps','transferMs'],'link');
    const a=find(l.a),b=find(l.b),at=l.a+'-'+l.b;
    if(a===b||links[a][b]) throw Error('Invalid or repeated link '+at);
    if((l.mbps===undefined)===(l.transferMs===undefined)) throw Error('Expected mbps or transferMs at link '+at);
    const base={rttMs:num(l.rttMs,at+'.rttMs'),jitterMs:num(l.jitterMs,at+'.jitterMs',{fallback:0}),
      loss:l.loss===undefined&&l.mbps===undefined?0:num(l.loss,at+'.loss',{max:.5,fallback:0})};
    // A measured transfer time covers one batch and already contains loss.
    const field=l.mbps===undefined?'transferMs':'mbps',value=l[field];
    const split=value&&typeof value==='object'&&('ab' in value||'ba' in value);
    if(split) keys(value,['ab','ba'],at+'.'+field);
    for(const [from,to,key] of [[a,b,'ab'],[b,a,'ba']]) {
      links[from][to]={...base,[field]:num(split?value[key]:value,at+'.'+field+(split?'.'+key:''),{open:true})};
    }
  }
  const c=input.coordinator;
  keys(c,['card','fixedMs','bytes'],'coordinator');
  const coordinator={card:find(c.card),fixedMs:num(c.fixedMs,'coordinator.fixedMs'),bytes:num(c.bytes,'coordinator.bytes')};
  const unique=[...new Map(assumed.map(a=>[a.name,a])).values()];
  return {model,cards,links,coordinator,maxRttMs,acrossSystems,assumed:unique,find};
}

// Serialization of bytes on a link, plus the retransmission a lossy link is
// likely to need. The caller adds propagation and jitter.
export function transferMs(link,bytes,wireBytes) {
  if(link.transferMs!==undefined) return link.transferMs*bytes/wireBytes;
  const lost=1-(1-link.loss)**Math.ceil(bytes/packetBytes);
  return 8*bytes/link.mbps/1000/(1-link.loss)+lost*link.rttMs;
}

// A layer stays on one system unless pool.acrossSystems says otherwise. A card
// that names no system shares with nobody.
const together=(p,a,b)=>p.acrossSystems||(p.cards[a].system!==null&&p.cards[a].system===p.cards[b].system);
const near=(p,a,b)=>{ const l=p.links[a][b]; return together(p,a,b)&&!!l&&l.rttMs+l.jitterMs<=p.maxRttMs; };

// Every pair in a pool must be on one system and close. Report the largest such groups.
export function pools(p) {
  const all=cliques(p);
  return all.filter(g=>!all.some(h=>h.length>g.length&&g.every(i=>h.includes(i))));
}

function cliques(p) {
  const out=[];
  const grow=(g,from)=>{
    if(g.length) out.push(g);
    for(let i=from;i<p.cards.length;i++) if(g.every(j=>near(p,j,i))) grow([...g,i],i+1);
  };
  grow([],0);
  return out;
}

const kept=(p,i)=>p.cards[i].reserveBytes+p.model.overheadBytes+(i===p.coordinator.card?p.coordinator.bytes:0);
const available=(p,i)=>p.cards[i].budgetBytes-kept(p,i);

function sums(list) { const out=[0]; for(const n of list) out.push(out.at(-1)+n); return out; }

// One stage holds consecutive layers on one card, or on several cards of one
// pool that share each layer's experts. The lead card comes first and owns
// everything else.
function stageTable(p,cards,lead) {
  const {model}=p,L=model.layers,state=sums(model.stateBytes);
  const width=L+1,cost=new Float64Array(width*width).fill(Infinity);
  const sizes=Object.fromEntries(Object.entries(model.formats).map(([k,f])=>[k,
    {layer:sums(f.layerBytes),expert:sums(f.expertBytes)}]));
  const combos=cards.reduce((all,i)=>all.flatMap(c=>p.cards[i].formats.map(f=>[...c,f])),[[]]);
  const at=0,memo=new Map();
  const offsets=cards.map(i=>{
    if(i===lead) return 0;
    const out=p.links[lead][i],back=p.links[i][lead],w=model.expertWireBytes;
    return out.rttMs+2*out.jitterMs+transferMs(out,w,model.wireBytes)+transferMs(back,w,model.wireBytes);
  });
  const layerMs=(l,times,slots)=>{
    const key=l+'|'+times+'|'+slots;
    if(!memo.has(key)) {
      const expert=times.map(t=>t*model.expertTimeFraction);
      const fit=assignExperts(p.shares[l],expert,slots,offsets);
      memo.set(key,fit?times[at]*(1-model.expertTimeFraction)+
        busiest(fit.load,expert,offsets,model.batchTokens*model.expertsPerToken):Infinity);
    }
    return memo.get(key);
  };
  const slotsFor=(formats,s,e)=>formats.map((f,k)=>{
    const z=sizes[f.name],expert=z.expert[e]-z.expert[s];
    const rest=k===at?z.layer[e]-z.layer[s]-expert+state[e]-state[s]:0;
    return Math.max(-1,Math.min(model.experts,Math.floor((available(p,cards[k])-rest)*model.experts/expert)));
  });
  const option=(s,e)=>{
    let best={ms:Infinity};
    for(const formats of combos) {
      const slots=slotsFor(formats,s,e);
      if(cards.length===1) {
        // Combos start with the fastest format. Stop at the first that fits.
        if(slots[0]>=model.experts) return {ms:(e-s)*formats[0].layerMs,formats,slots};
        continue;
      }
      if(slots.some(n=>n<1)||slots.reduce((a,b)=>a+b,0)<model.experts) continue;
      let ms=0;
      for(let l=s;l<e;l++) ms+=layerMs(l,formats.map(f=>f.layerMs),slots);
      if(ms<best.ms) best={ms,formats,slots};
    }
    return best;
  };
  for(let s=0;s<L;s+=model.cutEvery) for(let e=s+1;e<=L;e++) {
    if(e<L&&e%model.cutEvery) continue;
    const {ms}=option(s,e);
    // More layers never need less memory.
    if(ms===Infinity) break;
    cost[s*width+e]=ms;
  }
  let most=0,pace=Infinity;
  for(let s=0;s<L;s++) for(let e=s+1;e<=L;e++) if(cost[s*width+e]<Infinity) {
    most=Math.max(most,e-s); pace=Math.min(pace,cost[s*width+e]/(e-s));
  }
  return {cards,lead,cost,option,offsets,most,pace};
}

export function prepare(input,{expertShares,sharing=true}={}) {
  const p=readInput(input);
  p.shares=expertShares??Array.from({length:p.model.layers},()=>new Float64Array(p.model.experts).fill(1/p.model.experts));
  if(p.shares.length!==p.model.layers||p.shares.some(s=>s.length!==p.model.experts)) throw Error('Expert shares do not match the model');
  p.uniform=!expertShares;
  const groups=sharing?cliques(p):p.cards.map((_,i)=>[i]);
  p.stages=groups.flatMap(g=>{
    if(g.some(i=>!p.cards[i].formats.length||available(p,i)<=0)) return [];
    return g.map(lead=>stageTable(p,[lead,...g.filter(i=>i!==lead)],lead)).filter(t=>t.most);
  });
  return p;
}

// A hop between sites occupies the sending and the receiving site's line.
function hop(p,a,b) {
  if(a===b) return {ms:0,serial:0,lines:[]};
  const l=p.links[a][b];
  if(!l) return null;
  const serial=transferMs(l,p.model.wireBytes,p.model.wireBytes),A=p.cards[a].site,B=p.cards[b].site;
  return {ms:l.rttMs/2+l.jitterMs+serial,serial,latency:l.rttMs/2+l.jitterMs,
    lines:A===B?[p.cards[a].id+'>'+p.cards[b].id]:['out:'+A,'in:'+B]};
}

// The machines and sites that hold a stage.
const places=(p,cards)=>new Set(cards.flatMap(i=>{
  const {site,system}=p.cards[i];
  return ['site '+site,...(system===null?[]:['system '+system])];
}));

// The layers on one machine, and on one site, always form one consecutive
// range. Returns the place that a next stage would enter for the second time.
function reentered(left,last,next) {
  for(const place of next) if(left.has(place)&&!last.has(place)) return place;
}

const eps=1e-9;

// Try every order of disjoint stages and every cut between them. A row holds
// the best compute time for the first e layers, so adding a stage reuses all
// earlier work. limit is the longest time that any one resource may be busy.
function walk(p,{minimax,limit=Infinity,must=[],budget}) {
  const L=p.model.layers,width=L+1,{card:home,fixedMs}=p.coordinator;
  const floor=Array.from({length:L},(_,l)=>Math.min(...p.stages.map(t=>{
    // Average cost of the cheapest range that covers this layer.
    let low=Infinity;
    for(let s=0;s<=l;s++) for(let e=l+1;e<=L;e++) low=Math.min(low,t.cost[s*width+e]/(e-s));
    return low;
  }))).reduce((a,b)=>a+b,0);
  const hops=p.cards.map((_,a)=>p.cards.map((_,b)=>hop(p,a,b)));
  // Fast stages first, so that good plans prune the rest early.
  const stages=p.stages.map(t=>({...t,places:places(p,t.cards)})).sort((a,b)=>a.pace-b.pace);
  let best={value:Infinity,cards:Infinity},visits=0,complete=true;
  const add=(lines,h)=>{
    if(!h.lines.length) return lines;
    const next={...lines};
    for(const k of h.lines) next[k]=(next[k]??0)+h.serial;
    return next;
  };
  const busy=lines=>Math.max(0,...Object.values(lines));
  const visit=(seq,used,at,travel,lines,row,seen,last)=>{
    for(const t of stages) {
      if(t.cards.some(i=>used.has(i))||reentered(seen,last,t.places)) continue;
      const h=hops[at][t.lead];
      if(!h) continue;
      if(++visits>budget) { complete=false; return; }
      const ms=travel+h.ms,load=add(lines,h),line=busy(load);
      if(line>limit+eps) continue;
      if(minimax?line>best.value+eps:fixedMs+ms+floor>best.value+eps) continue;
      const extra=t.cards.includes(home)?fixedMs:0;
      const next=new Float64Array(width).fill(Infinity),from=new Int16Array(width).fill(-1);
      for(let s=0;s<L;s++) {
        if(row[s]===Infinity) continue;
        for(let e=s+1;e<=L;e++) {
          const c=t.cost[s*width+e];
          if(c===Infinity) continue;
          if(c+extra>limit+eps) continue;
          const v=minimax?Math.max(row[s],c+extra):row[s]+c;
          if(v<next[e]) { next[e]=v; from[e]=s; }
        }
      }
      const order=[...seq,{t,from}],taken=new Set([...used,...t.cards]),end=hops[t.lead][home];
      if(next[L]<Infinity&&end&&must.every(i=>taken.has(i))) {
        const line=busy(add(load,end));
        const value=minimax?Math.max(fixedMs,line,next[L]):fixedMs+ms+end.ms+next[L];
        if(line<=limit+eps&&(value<best.value-eps||(value<best.value+eps&&taken.size<best.cards)))
          best={value,cards:taken.size,order};
      }
      if(!next.some((v,i)=>i<L&&v<Infinity&&(!minimax||v<=best.value+eps))) continue;
      visit(order,taken,t.lead,ms,load,next,new Set([...seen,...t.places]),t.places);
      if(!complete) return;
    }
  };
  const start=new Float64Array(width).fill(Infinity); start[0]=0;
  if(p.stages.length&&fixedMs<=limit+eps) visit([],new Set(),home,0,{},start,new Set(),new Set());
  if(!best.order) return {complete};
  const plan=[];
  for(let k=best.order.length-1,e=L;k>=0;k--) {
    const {t,from}=best.order[k];
    plan.unshift({cards:t.cards,lead:t.lead,start:from[e],end:e});
    e=from[e];
  }
  return {plan,value:best.value,complete};
}

// serial: one batch at a time, so the whole cycle counts.
// pipeline: many batches in flight, so only the busiest resource counts. Among
// equal plans take the shortest cycle.
export function search(p,mode,{must=[],budget=3e6}={}) {
  if(mode!=='serial'&&mode!=='pipeline') throw Error('Expected serial or pipeline mode');
  // The coordinator still runs when every routed layer is remote.
  if(available(p,p.coordinator.card)<0) return null;
  const first=walk(p,{minimax:mode==='pipeline',must,budget});
  if(!first.plan) {
    if(!first.complete) throw Error('Search limit reached before finding a placement. Feasibility is unknown.');
    return null;
  }
  if(mode==='serial') return {...evaluate(p,first.plan),complete:first.complete};
  const r=walk(p,{minimax:false,limit:first.value,must,budget});
  const complete=first.complete&&r.complete;
  return {...evaluate(p,r.plan??first.plan),complete};
}

// Predict one explicit placement. Stages list card indices, the lead first
// unless given, and a layer range.
export function evaluate(p,plan) {
  const {model,cards,coordinator:{card:home,fixedMs}}=p,L=model.layers;
  if(available(p,home)<0) throw Error('The coordinator and overhead do not fit on '+cards[home].id);
  let at=home,next=0,cycleMs=fixedMs,last=new Set();
  const lines={},stages=[],hops=[],used=new Set(),seen=new Set();
  const travel=to=>{
    const h=hop(p,at,to);
    if(!h) throw Error('No link between '+cards[at].id+' and '+cards[to].id);
    if(at!==to) hops.push({from:cards[at].id,to:cards[to].id,ms:h.ms,serialMs:h.serial,latencyMs:h.latency});
    for(const k of h.lines) lines[k]=(lines[k]??0)+h.serial;
    cycleMs+=h.ms; at=to;
  };
  for(const s of plan) {
    const lead=s.lead??s.cards[0];
    if(s.start!==next||!(s.end>s.start)||s.end>L) throw Error('Stages must cover consecutive layers');
    if(s.cards.some(i=>used.has(i))) throw Error('A card can hold one stage');
    const here=places(p,s.cards),again=reentered(seen,last,here);
    if(again) throw Error('Layers on one '+again.split(' ')[0]+' must be consecutive: '+again.slice(again.indexOf(' ')+1)+' appears twice');
    for(const place of here) seen.add(place);
    last=here;
    if((s.start%model.cutEvery)||(s.end<L&&s.end%model.cutEvery)) throw Error('Layers can only be cut every '+model.cutEvery);
    const names=s.cards.map(i=>cards[i].id).join('+');
    if(s.cards.some((a,i)=>s.cards.slice(i+1).some(b=>!together(p,a,b))))
      throw Error('Cards '+names+' are not on one system, so they cannot share a layer. pool.acrossSystems overrides this');
    if(s.cards.some((a,i)=>s.cards.slice(i+1).some(b=>!near(p,a,b))))
      throw Error('Cards '+names+' are too far apart to share a layer');
    const t=p.stages.find(t=>t.lead===lead&&t.cards.length===s.cards.length&&s.cards.every(i=>t.cards.includes(i)));
    const chosen=t?.option(s.start,s.end);
    if(!chosen||chosen.ms===Infinity) throw Error((s.end-s.start)+' layers do not fit on '+names);
    for(const i of s.cards) used.add(i);
    travel(lead);
    cycleMs+=chosen.ms; next=s.end;
    stages.push({...memory(p,t,s,chosen),start:s.start,end:s.end,layers:s.end-s.start,ms:chosen.ms,
      fixedMs:s.cards.includes(home)?fixedMs:0});
  }
  if(next!==L) throw Error('The placement covers '+next+' of '+L+' layers');
  travel(home);
  const work=[...stages.map(s=>({name:s.cards.map(c=>c.id).join('+')+' compute'+(s.fixedMs?' and coordinator':''),ms:s.ms+s.fixedMs})),
    ...Object.entries(lines).map(([name,ms])=>({name:'network '+name,ms}))];
  if(!used.has(home)) work.push({name:cards[home].id+' coordinator',ms:fixedMs});
  const bottleneck=work.reduce((a,b)=>b.ms>a.ms?b:a);
  const rate=ms=>1000*model.batchTokens/ms;
  return {plan,stages,hops,cycleMs,bottleneck,serialTokensPerSecond:rate(cycleMs),pipelineTokensPerSecond:rate(bottleneck.ms),
    inFlight:Math.max(1,Math.ceil(cycleMs/bottleneck.ms-eps))};
}

function memory(p,t,s,{formats,slots}) {
  const {model}=p,sum=list=>list.slice(s.start,s.end).reduce((a,b)=>a+b,0);
  const shared=t.cards.length>1,times=formats.map(f=>f.layerMs);
  const experts=shared?Array.from({length:s.end-s.start},(_,i)=>assignExperts(p.shares[s.start+i],
    times.map(x=>x*model.expertTimeFraction),slots,t.offsets)):null;
  const cards=t.cards.map((i,k)=>{
    const f=model.formats[formats[k].name],lead=i===t.lead;
    const rest=lead?sum(f.layerBytes)-sum(f.expertBytes):0;
    const expert=experts?experts.reduce((n,x,l)=>n+x.owner.reduce((c,o)=>c+Number(o===k),0)*f.expertBytes[s.start+l]/model.experts,0):sum(f.expertBytes);
    const c=p.cards[i],stateBytes=lead?sum(model.stateBytes):0;
    const spareBytes=available(p,i)-stateBytes-rest-expert;
    return {id:c.id,index:i,lead,format:formats[k].name,layerMs:formats[k].layerMs,offsetMs:t.offsets[k],
      weightBytes:rest+expert,stateBytes,keptBytes:kept(p,i),freeBytes:c.freeBytes,vramLimitBytes:c.vramLimitBytes,budgetBytes:c.budgetBytes,spareBytes,
      copySlots:shared?Math.max(0,Math.floor(spareBytes*model.experts/sum(f.expertBytes))):0};
  });
  return {cards,experts};
}

// Say why a card cannot take a layer, or how many it could take alone.
export function capacity(p) {
  return p.cards.map((c,i)=>{
    const alone=p.stages.find(t=>t.cards.length===1&&t.lead===i);
    const spare=available(p,i);
    const reason=!c.formats.length?'no format that this model offers':
      spare<=0?'no memory left after runtime overhead'+(i===p.coordinator.card?' and coordinator':''):
      !alone?'less than one cut of layers fits':undefined;
    return {id:c.id,layers:alone?.most??0,fastestMs:c.formats[0]?.layerMs,format:c.formats[0]?.name,
      freeBytes:c.freeBytes,vramLimitBytes:c.vramLimitBytes,budgetBytes:c.budgetBytes,spareBytes:spare,reason};
  });
}
