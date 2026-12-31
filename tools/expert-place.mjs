#!/usr/bin/env node
// Decides offline which experts of a block go to which card and writes the list for
// MOENET_EXPERT_PLACEMENT. Input: routed batches recorded by a worker (expert-*.json.rows)
// and the cards with their free memory. The router and its choices are never changed.
//
// Goal "cheap" (default): frees what the owner lacks at the lowest measured cost.
//  1. Nothing to do if the owner has room for everything.
//  2. A whole layer on another card first: the tool stops there while a helper has room for one.
//  3. For the rest the rarest experts of as few blocks as possible. The share of batches that need
//     a trip rises fast and then flattens, so many experts of one block beat a few of every block.
//  4. Each helper only up to the number that costs at most --limit-ms per batch by its figures.
// Goal "near": rare experts on slow cards, whatever that costs. The cost is printed.
//  1. The rarest experts go to the slowest card with room, up to --rare of all jobs.
//  2. Except a rare expert that is often used together with frequent ones: it stays with them.
//  3. All others stay on the block's own card while there is room. The overflow goes, most
//     used first, to the next card in this machine, then in this network, then elsewhere.
// Goal "balance": experts used together go to different cards, so that both finish together.
//
// With --move the block, the helper and the number are fixed, as in an approved route. Then the
// tool only chooses which experts: the rarest. The launcher takes no other lists.
import {closeSync,openSync,readFileSync,readSync,writeFileSync} from 'node:fs';
import {parseArgs} from 'node:util';
import {fileURLToPath} from 'node:url';
import {expertSetDigest} from '../runtime/wan/flash-pools.mjs';
import {flashRouted} from '../runtime/wan/flash-model.mjs';

const LEVELS=['box','lan','internet'];
const need=(ok,why)=>{if(!ok) throw Error(why);};

// Extra ms of a batch of 4 rows after a pause of 40 ms against no split, [moved, without a trip, with one].
// Owner: Radeon AI PRO R9700, one real Flash block, its rarest experts moved, both cards at work at the
// same time (MOENET_EXPERT_OVERLAP=1). Means of 16 starts for the R9700, 6 for the others. The tests
// didn't separate the two kinds of batch, so both have the same number. Gains count as 0: whether they
// hold elsewhere is not known. Prompts, where the helper has layers of its own to compute, were not measured.
const same=(...p)=>p.map(([n,ms])=>[n,ms,ms]);
export const measured={
  'R9700':{rows:4,points:same([64,.008],[256,0],[448,0])},
  'Arc Pro B70':{rows:4,points:same([64,.014],[256,0],[448,.122])},
  'Arc Pro B60':{rows:4,points:same([64,.038],[256,.058],[448,.391])},
  'Arc Pro B50':{rows:4,points:same([64,.063],[256,.134],[448,.748])},
};
// By default no helper may hold up a batch by more than this, however the sum comes out.
export const tolerableMs=.1;
// The largest number of experts within that, between the measured points on a straight line.
function tolerable({points,most},limit) {
  let n=0;
  for(const [i,p] of points.entries()) {
    const at=Math.max(p[1],p[2]),before=i?Math.max(points[i-1][1],points[i-1][2]):0,from=i?points[i-1][0]:0;
    if(at<=limit) {n=p[0];continue;}
    if(before<limit) n=Math.floor(from+(p[0]-from)*(limit-before)/(at-before));
    break;
  }
  return Math.min(n,most??Infinity);
}
const costOf=x=>x.cost??(x.card===undefined?undefined:measured[x.card]);

const PHASES=['prefill','verify','inference'];
// Reads a sample in pieces and keeps only the wanted blocks, so a prompt of a million tokens
// needs no memory for the others. `read(target)` fills a buffer and returns the bytes it got.
// Returns {meta, streams, batches:[{block,phase,stream,rows:[[ids]]}]}. Rolled-back drafts
// count: they were computed. A sample with a gap or without its last record is refused.
export function readSample(read,blocks) {
  let buffer=Buffer.alloc(1<<20),at=0,end=0;
  const more=n=>{
    if(end-at>=n) return;
    if(n>buffer.length) {const next=Buffer.alloc(n);buffer.copy(next,0,at,end);buffer=next;} else buffer.copy(buffer,0,at,end);
    end-=at;at=0;
    while(end<n) {
      const got=read(buffer.subarray(end));
      need(got>0,'The sample ends inside a record. It is not complete');
      end+=got;
    }
  };
  const ended=()=>{
    if(at<end) return false;
    at=end=0;
    end=read(buffer);
    return !end;
  };
  more(12);
  need(buffer.toString('latin1',at,at+8)==='MOEROWS2','Not a sample of selections, or one of an older version without its model');
  const length=buffer.readInt32LE(at+8);
  need(length>1&&length<=2**20,'Invalid sample');
  at+=12;more(length);
  const meta=JSON.parse(buffer.toString('utf8',at,at+length));
  at+=length;
  need(meta.kind==='moenet-expert-rows-v2'&&/^[a-f0-9]{32}$/.test(meta.runId)&&(meta.modelSha256===null||/^[a-f0-9]{64}$/.test(meta.modelSha256))&&
    Array.isArray(meta.layers)&&typeof meta.marked==='boolean','Invalid sample');
  const batches=[],wanted=blocks&&new Set(blocks);
  let stream=0,open=false,count=0,whole=false;
  while(!ended()) {
    need(!whole,'Data after the end of the sample');
    more(20);
    const [kind,value,rows,parts,phase]=[0,4,8,12,16].map(i=>buffer.readInt32LE(at+i));
    at+=20;
    need(kind!==3,'Batches are missing in this sample');
    need(kind>=0&&kind<=4&&(kind?!rows&&!parts:rows>0&&rows<=16&&parts>0&&parts<=64&&value>=0&&PHASES[phase]),'Invalid sample');
    if(kind===1) {stream++;open=true;}
    if(kind===2) open=false;
    if(kind===4) {need(value===count,'Batches are missing in this sample');whole=true;}
    if(kind) continue;
    count++;
    // Without the launcher's marks a stream starts at position 0.
    if(!meta.marked&&!value) {stream++;open=true;}
    need(open,'A batch outside of any stream');
    for(let b=0;b<parts;b++) {
      more(4);
      const block=buffer.readInt16LE(at),k=buffer.readInt16LE(at+2);
      at+=4;
      need(block>=0&&block<64&&k>0&&k<=10,'Invalid sample');
      more(rows*k*2);
      if(!wanted||wanted.has(block)) {
        const list=Array.from({length:rows},(_,r)=>Array.from({length:k},(_,i)=>buffer.readInt16LE(at+2*(r*k+i))));
        need(list.every(ids=>ids.every((e,i)=>e>=0&&e<512&&ids.indexOf(e)===i)),'Invalid sample');
        batches.push({block,phase:PHASES[phase],stream,rows:list});
      }
      at+=rows*k*2;
    }
  }
  need(whole,'The sample has no last record. The worker was stopped, or could not write it');
  return {meta,streams:stream,batches};
}
export function readSampleFile(path,blocks) {
  const file=openSync(path,'r');
  try {return readSample(b=>readSync(file,b,0,b.length,null),blocks);}
  finally {closeSync(file);}
}
// All samples must come from the same model, and each run may be used once: either to choose or to judge.
export function checkSamples(chosen,judged=[],model) {
  const all=[...chosen,...judged].map(s=>s.meta),name=m=>m.modelSha256??JSON.stringify(m.layers.map(l=>[l.block,l.fingerprint]));
  need(new Set(all.map(m=>m.runId)).size===all.length,'The same run is given twice. Judge a choice by another run');
  need(all.every(m=>m.model===all[0].model&&name(m)===name(all[0])),'The samples come from different models');
  need(model===undefined||all[0].modelSha256===model,'The samples do not come from the model given with --model');
}

// Per block: rows each expert was used in, and rows two experts shared.
export function usage(batches,experts=512) {
  const by=new Map();
  for(const {block,rows} of batches) {
    let u=by.get(block);
    if(!u) by.set(block,u={rows:0,count:new Float64Array(experts),pair:new Float64Array(experts*experts)});
    for(const ids of rows) {
      u.rows++;
      for(const a of ids) {
        need(a>=0&&a<experts,'Invalid expert number');
        u.count[a]++;
        for(const b of ids) if(a!==b) u.pair[a*experts+b]++;
      }
    }
  }
  return by;
}

// Extra ms per batch from the measured points [moved, without a trip, with one]. Never beyond them.
function extra(points,moved) {
  const i=points.findIndex(p=>p[0]>=moved);
  need(i>=0,'More experts than were measured');
  if(!i||points[i][0]===moved) return points[i].slice(1);
  const [a,b]=[points[i-1],points[i]],f=(moved-a[0])/(b[0]-a[0]);
  return [1,2].map(k=>a[k]+f*(b[k]-a[k]));
}
// Returns the same as place(), plus the expected ms per round and the choice for each block.
export function cheapest(batches,use,c,{step=8,work=2e7,limitMs=tolerableMs}={}) {
  checkCards(c);
  const nowhere=()=>new Map([...use].map(([b,u])=>[b,new Int16Array(u.count.length).fill(-1)]));
  if(lacking(use,c)===0) return {where:nowhere(),exempt:0,ms:0,picks:[],step};
  const helpers=[...c.cards.keys()].filter(k=>c.cards[k].level==='box'&&costOf(c.cards[k])),experts=[...use.values()][0].count.length;
  need(helpers.length,'Goal cheap needs a helper in this machine with "card" ('+Object.keys(measured).join(', ')+') or its own measured "cost"');
  const width=costOf(c.cards[helpers[0]]).rows;
  for(const k of helpers) {
    const {rows,points,most}=costOf(c.cards[k]);
    need(rows===width&&(most===undefined||Number.isSafeInteger(most)&&most>0)&&Array.isArray(points)&&points.length>0&&points.every((p,i)=>p.length===3&&p.every(Number.isFinite)&&p[0]>(i?points[i-1][0]:0)),'Invalid measured costs');
  }
  const room=c.cards.map(x=>Math.floor(x.freeBytes/c.expertBytes)),lack=lacking(use,c);
  const all=new Map([...use].map(([block,u])=>{
    const order=[...u.count.keys()].sort((a,b)=>u.count[a]-u.count[b]||b-a),rank=[];
    order.forEach((e,i)=>rank[e]=i);
    return [block,{order,rank,trips:new Float64Array(experts+1),batches:0}];
  }));
  for(const {block,rows} of batches) if(rows.length===width) {
    const a=all.get(block);
    let low=experts;
    for(const ids of rows) for(const e of ids) low=Math.min(low,a.rank[e]);
    a.trips[low+1]++;a.batches++;
  }
  const limits=c.cards.map((x,k)=>helpers.includes(k)?Math.min(room[k],tolerable(costOf(x),limitMs),experts-1):0),most=k=>limits[k];
  // Every state is a number of experts per helper, together at most what is lacking. With several
  // helpers larger steps keep the search short.
  const effort=()=>{
    let states=1,options=0;
    for(const k of helpers) {
      states*=2*(Math.floor(Math.min(room[k],lack,most(k)*use.size)/step)+1);
      options+=2*(Math.floor(most(k)/step)+1);
    }
    return states*options*use.size;
  };
  while(effort()>work&&step<128) step*=2;
  need(effort()<=work,'Too many helpers to try every split. Fix some with --move');
  // Best way to every number of experts per helper, block by block. At equal cost, fewer trips.
  const better=(a,b)=>a.ms<b.ms-1e-9||(a.ms<b.ms+1e-9&&a.trips<b.trips);
  let best=new Map([[c.cards.map(()=>0).join(),{ms:0,trips:0,used:c.cards.map(()=>0),picks:[]}]]);
  for(const [block,a] of all) {
    need(a.batches,'No batches of '+width+' rows for block '+block);
    const share=new Float64Array(experts+1);
    for(let n=1;n<=experts;n++) share[n]=share[n-1]+a.trips[n]/a.batches;
    const next=new Map(best);
    for(const state of best.values()) {
      const left=lack-state.used.reduce((x,y)=>x+y,0);
      // Multiples of the step, and one block takes what remains of the whole.
      for(const rest of new Set([0,left%step])) for(let n=rest||step;n<=left;n+=step) for(const k of helpers) {
        if(n>most(k)||state.used[k]+n>room[k]) continue;
        const [idle,trip]=extra(costOf(c.cards[k]).points,n),used=[...state.used];
        used[k]+=n;
        const o={block,k,n,share:share[n],ms:(1-share[n])*idle+share[n]*trip};
        const key=used.join(),way={ms:state.ms+o.ms,trips:state.trips+o.share,used},old=next.get(key);
        if(!old||better(way,old)) next.set(key,{...way,picks:[...state.picks,o]});
      }
    }
    best=next;
  }
  let plan;
  for(const state of best.values()) if(state.used.reduce((x,y)=>x+y,0)===lack&&(!plan||better(state,plan))) plan=state;
  need(plan,'The experts do not fit (in steps of '+step+', with at most '+limitMs+' ms per batch and helper)');
  const where=nowhere();
  for(const {block,k,n} of plan.picks) for(const e of all.get(block).order.slice(0,n)) where.get(block)[e]=k;
  return {where,exempt:0,ms:plan.ms,picks:plan.picks,step};
}

// Exactly `experts` of a block to a card, for each of `moves`: [{block, where, experts}]. The rarest
// leave. If several cards help one block, the slowest takes the rarest of them.
export function exactly(use,c,moves) {
  checkCards(c);
  const where=new Map([...use].map(([b,u])=>[b,new Int16Array(u.count.length).fill(-1)])),seen=new Set(),room=c.cards.map(x=>Math.floor(x.freeBytes/c.expertBytes));
  const list=moves.map(m=>({...m,k:c.cards.findIndex(x=>x.where===m.where)}));
  for(const m of list) {
    const key=m.block+' '+m.where;
    need(use.has(m.block),'No batches of block '+m.block);
    need(m.k>=0&&c.cards[m.k].level==='box','No helper '+m.where+' in this machine');
    need(Number.isSafeInteger(m.experts)&&m.experts>0&&!seen.has(key),'Invalid or repeated move '+key);
    need((room[m.k]-=m.experts)>=0,m.where+' has no room for that');
    seen.add(key);
  }
  for(const [block,u] of use) {
    const order=[...u.count.keys()].sort((a,b)=>u.count[a]-u.count[b]||b-a);
    let at=0;
    for(const m of list.filter(m=>m.block===block).sort((a,b)=>c.cards[a.k].speed-c.cards[b.k].speed)) {
      need(at+m.experts<order.length,'At least one expert of block '+block+' must stay');
      for(const e of order.slice(at,at+=m.experts)) where.get(block)[e]=m.k;
    }
  }
  return {where,exempt:0};
}
// Every set of experts a list moves, with its digest and the experts of the owner left out.
export const mappings=(where,c)=>[...where].sort((a,b)=>a[0]-b[0]).flatMap(([block,at])=>c.cards.flatMap((card,k)=>{
  const ids=[...at.keys()].filter(e=>at[e]===k);
  return ids.length?[{block,helper:card.where,level:card.level,ids,digest:expertSetDigest(block,card.where,ids)}]:[];
}));

// The same measured costs for any placement: what "near" or a list made by hand costs per round.
// Added up over blocks and helpers. Blocks with a helper that has no figure for that many experts are named.
export function price(batches,where,c) {
  let ms=0;
  const unknown=[];
  for(const [block,at] of where) for(const [k,card] of c.cards.entries()) {
    const n=at.reduce((s,x)=>s+(x===k),0),cost=costOf(card);
    if(!n) continue;
    const mine=cost?batches.filter(b=>b.block===block&&b.rows.length===cost.rows):[];
    if(!mine.length||n>cost.points.at(-1)[0]) {unknown.push({block,helper:card.where,moved:n});continue;}
    const share=mine.filter(b=>b.rows.some(ids=>ids.some(e=>at[e]===k))).length/mine.length,[idle,trip]=extra(cost.points,n);
    ms+=(1-share)*idle+share*trip;
  }
  return {ms,unknown};
}
// How many experts of these blocks have no room on their owner.
const lacking=(use,c)=>Math.max(0,use.size*[...use.values()][0].count.length-Math.floor(c.owner.freeBytes/c.expertBytes));
// Whole blocks that would fit on the helpers instead of the experts the owner lacks.
export function wholeBlocks(use,c) {
  const experts=[...use.values()][0].count.length,size=c.blockBytes??experts*c.expertBytes,lack=lacking(use,c);
  return Math.min(Math.floor(lack/experts),c.cards.filter(x=>x.level==='box').reduce((n,x)=>n+Math.floor(x.freeBytes/size),0));
}

function checkCards(c) {
  need(c&&Number.isSafeInteger(c.expertBytes)&&c.expertBytes>0&&c.owner&&Array.isArray(c.cards)&&c.cards.length>0,'Invalid card list');
  for(const x of [c.owner,...c.cards]) need(Number.isSafeInteger(x.freeBytes)&&x.freeBytes>=0&&x.speed>0,'Each card needs freeBytes and speed');
  for(const x of c.cards) need(LEVELS.includes(x.level)&&x.exchangeMs>=0&&typeof x.where==='string','Each helper needs where, level and exchangeMs');
}

// Returns block -> Int16Array: -1 for the owner, otherwise the index of the card.
export function place(use,c,{goal='near',rare=.05,lift=4,frequent=.25,together=5}={}) {
  checkCards(c);
  need(goal==='near'||goal==='balance','Unknown goal');
  const experts=[...use.values()][0].count.length,room=[c.owner,...c.cards].map(x=>Math.floor(x.freeBytes/c.expertBytes));
  const where=new Map([...use.keys()].map(b=>[b,new Int16Array(experts).fill(-2)]));
  const all=[];
  for(const [block,u] of use) for(let e=0;e<experts;e++) all.push({block,e,p:u.count[e]/u.rows});
  const put=(x,card)=>{where.get(x.block)[x.e]=card;room[card+1]--;};
  let exempt=0;
  if(goal==='balance') {
    // The busiest first, each to the card where it meets fewer of its companions.
    all.sort((a,b)=>b.p-a.p||a.block-b.block||a.e-b.e);
    for(const x of all) {
      const at=where.get(x.block),u=use.get(x.block),cost=[-1,...c.cards.keys()].filter(k=>room[k+1]>0&&(k<0||c.cards[k].level==='box')).map(k=>{
        const speed=k<0?c.owner.speed:c.cards[k].speed;
        let meet=0,load=0;
        for(let e=0;e<experts;e++) if(at[e]===k) {meet+=u.pair[x.e*experts+e];load+=u.count[e];}
        return {k,cost:(meet+load/experts)/speed};
      });
      need(cost.length,'The experts do not fit');
      put(x,cost.reduce((a,b)=>b.cost<a.cost?b:a).k);
    }
    return {where,exempt};
  }
  all.sort((a,b)=>a.p-b.p||b.e-a.e||a.block-b.block);
  const slow=[...c.cards.keys()].filter(k=>c.cards[k].speed<c.owner.speed).sort((a,b)=>c.cards[a].speed-c.cards[b].speed);
  const hot=new Map([...use].map(([b,u])=>[b,Array.from(u.count.keys()).sort((x,y)=>u.count[y]-u.count[x]||x-y).slice(0,Math.round(experts*frequent))]));
  const helps=x=>{
    const u=use.get(x.block),n=u.count[x.e];
    return n>0&&hot.get(x.block).some(f=>{const both=u.pair[x.e*experts+f];return f!==x.e&&both>=together&&both*u.rows/(n*u.count[f])>=lift;});
  };
  const jobs=all.reduce((s,x)=>s+x.p,0);
  let moved=0;
  for(const x of all) {
    const card=slow.find(k=>room[k+1]>0);
    if(card===undefined||moved+x.p>rare*jobs) break;
    if(helps(x)) {exempt++;continue;}
    put(x,card);moved+=x.p;
  }
  // Same card, then nearer before farther, then faster before slower.
  const order=[...c.cards.keys()].sort((a,b)=>LEVELS.indexOf(c.cards[a].level)-LEVELS.indexOf(c.cards[b].level)||c.cards[b].speed-c.cards[a].speed);
  for(const x of all.reverse()) if(where.get(x.block)[x.e]===-2) {
    const card=[-1,...order].find(k=>room[k+1]>0);
    need(card!==undefined,'The experts do not fit');
    put(x,card);
  }
  return {where,exempt};
}

// What a placement means for recorded batches. A round visits every block once, so the exchange
// counts once per block whose batch touches a card, so the means of the blocks add up, however many
// batches each has. Helpers of one block work at the same time.
export function judge(batches,where,c) {
  const widths=new Map();
  for(const {block,rows,phase=''} of batches) {
    const at=where.get(block);
    if(!at) continue;
    const kind=phase+'/'+rows.length;
    let w=widths.get(kind);
    if(!w) widths.set(kind,w={phase,rows:rows.length,batches:0,jobs:0,own:0,levels:LEVELS.map(level=>({level,jobs:0,touched:0})),busiest:0,distinct:0,blocks:new Map()});
    const seen=new Set(),load=new Map(),used=new Set();
    w.batches++;
    const own=w.blocks.get(block)??{batches:0,ms:0};
    w.blocks.set(block,own);
    own.batches++;
    for(const e of new Set(rows.flat())) load.set(at[e],(load.get(at[e])??0)+1/(at[e]<0?c.owner.speed:c.cards[at[e]].speed));
    for(const ids of rows) for(const e of ids) {
      w.jobs++;
      if(at[e]<0) {w.own++;continue;}
      const l=LEVELS.indexOf(c.cards[at[e]].level);
      w.levels[l].jobs++;seen.add(l);used.add(at[e]);
    }
    for(const l of seen) w.levels[l].touched++;
    own.ms+=Math.max(0,...[...used].map(k=>c.cards[k].exchangeMs));
    w.busiest+=Math.max(...load.values());
    w.distinct+=new Set(rows.flat()).size/c.owner.speed;
  }
  return [...widths.values()].sort((a,b)=>a.rows-b.rows||PHASES.indexOf(a.phase)-PHASES.indexOf(b.phase)).map(w=>({...(w.phase&&{phase:w.phase}),rows:w.rows,batches:w.batches,ownJobs:w.own/w.jobs,
    levels:w.levels.map(l=>({level:l.level,jobs:l.jobs/w.jobs,touched:l.touched/w.batches})),
    exchangeMsPerRound:[...w.blocks.values()].reduce((n,b)=>n+b.ms/b.batches,0),
    // Weights the slowest card reads, against one card reading all of them.
    slowestShare:w.busiest/w.distinct}));
}

// The entries of `expertPools.moves` in the settings of a route. Only digests, no expert numbers.
export function routeEntries(where,c) {
  const site=c.owner.id?.split('/')[0];
  need(site&&c.owner.id.includes('/'),'--entries needs "id":"SITE/VulkanN" for the owner and every helper in CARDS.json');
  return mappings(where,c).map(({block,helper,ids,digest})=>{
    const to=c.cards.find(x=>x.where===helper).id,layer=flashRouted.indexOf(block)+1;
    need(to?.startsWith(site+'/')&&layer>0,'No "id" on the same machine for '+helper+', or an unknown block');
    return {site,from:c.owner.id,to,layer,experts:ids.length,set:digest};
  });
}

// `made` names the model and the route the list is for. The launcher refuses a list without them.
export function listFile(where,c,made={}) {
  const lines=[];
  for(const key of ['model','route']) if(made[key]!==undefined) {
    need(/^[a-f0-9]{64}$/.test(made[key]),'--'+key+' needs a SHA-256 in lower case');
    lines.push(key+' '+made[key]);
  }
  lines.push('# block backend/pci experts');
  for(const {block,helper,level,ids} of mappings(where,c)) {
    need(level==='box','Experts on another machine cannot be run yet. This is a calculation only: leave --out away');
    lines.push(block+' '+helper+' '+ids.join(','));
  }
  return lines.join('\n')+'\n';
}

if(process.argv[1]===fileURLToPath(import.meta.url)) {
  const {values:o,positionals}=parseArgs({allowPositionals:true,options:{cards:{type:'string'},holdout:{type:'string',multiple:true},blocks:{type:'string'},
    goal:{type:'string',default:'cheap'},rare:{type:'string',default:'0.05'},lift:{type:'string',default:'4'},out:{type:'string'},model:{type:'string'},route:{type:'string'},move:{type:'string',multiple:true},phase:{type:'string'},'split-anyway':{type:'boolean'},json:{type:'boolean'},entries:{type:'boolean'},'limit-ms':{type:'string',default:String(tolerableMs)},help:{type:'boolean'}}});
  if(o.help||!positionals.length||!o.cards) {
    console.log('node tools/expert-place.mjs SAMPLE.rows... --cards CARDS.json [--holdout OTHER.rows] [--blocks 29,30] [--goal cheap|near|balance] [--rare 0.05] [--lift 4]\n'+
      '  [--move BLOCK:HELPER:EXPERTS ...] [--phase prefill|verify|inference] [--split-anyway] [--limit-ms 0.1] [--out LIST] [--model SHA256 --route SHA256] [--entries]\n'+
      'A list for the launcher needs --model, --route and one --move for each move of that route.\n'+
      '--entries prints the split as entries for "expertPools" in the settings of a route. It needs an "id" per card in CARDS.json.\n'+
      'CARDS.json: {"expertBytes":11698176,"owner":{"freeBytes":N,"speed":500},"cards":[{"where":"hip/0000:cc:00.0","level":"box|lan|internet","freeBytes":N,"speed":500,"exchangeMs":0.1}]}\n'+
      'Goal cheap also needs, per helper in this machine, "card" ('+Object.keys(measured).join(', ')+')\n'+
      '  or your own "cost":{"rows":4,"points":[[moved, extra ms of a batch without a trip, with one],...]}\n'+
      'freeBytes: memory for experts of these blocks. speed: GB/s that the expert kernels read.');
    process.exit(o.help?0:1);
  }
  const wanted=o.blocks?.split(',').map(Number),read=files=>files.map(f=>readSampleFile(f,wanted));
  const c=JSON.parse(readFileSync(o.cards,'utf8')),chosen=read(positionals),judged=o.holdout&&read(o.holdout);
  checkSamples(chosen,judged,o.model);
  need(!o.phase||PHASES.includes(o.phase),'Unknown phase');
  const only=samples=>samples?.flatMap(s=>s.batches).filter(b=>!o.phase||b.phase===o.phase);
  const first=only(chosen),second=only(judged);
  need(first.length&&(!second||second.length),'No batches of these blocks');
  // The outer colons separate. A PCI address has its own.
  const moves=o.move?.map(m=>{const [,block,where,experts]=/^(\d+):(.+):(\d+)$/.exec(m)??[];need(where,'--move needs BLOCK:HELPER:EXPERTS');return {block:Number(block),where,experts:Number(experts)};});
  need(o.route===undefined||(moves&&o.model),'A list for the launcher needs --model and one --move for each move of the route');
  const limitMs=Number(o['limit-ms']);
  need(limitMs>=0,'--limit-ms needs a time in ms');
  const use=usage(first),whole=moves?0:wholeBlocks(use,c);
  if(whole&&o.goal==='cheap'&&!o['split-anyway']) {
    if(o.json) console.log(JSON.stringify({goal:o.goal,wholeBlocksFirst:whole}));
    else console.log(`Move ${whole} whole block${whole>1?'s':''} to another card first. That needs no exchange inside a block. No list was made; --split-anyway makes one.`);
    process.exit(o.out?1:0);
  }
  const p=moves?exactly(use,c,moves):o.goal==='cheap'?cheapest(first.filter(b=>b.phase!=='prefill'),use,c,{limitMs}):place(use,c,{goal:o.goal,rare:Number(o.rare),lift:Number(o.lift)});
  const goal=moves?'exact moves':o.goal,cost=price(first.filter(b=>b.phase!=='prefill'),p.where,c);
  const result={goal,wholeBlocksFirst:whole,expectedMsPerRound:cost.ms,withoutFigure:cost.unknown,...(p.step&&{step:p.step}),...(p.picks&&{picks:p.picks.map(({k,...x})=>({...x,helper:c.cards[k].where}))}),
    mappings:mappings(p.where,c).map(({ids,level,...x})=>({...x,experts:ids.length})),keptWithFrequent:p.exempt,chosenOn:judge(first,p.where,c),...(second&&{judgedOn:judge(second,p.where,c)})};
  if(o.entries) console.log(JSON.stringify(routeEntries(p.where,c),null,1));
  else if(o.json) console.log(JSON.stringify(result));
  else {
    if(!result.mappings.length) console.log('The owner has room for everything. Nothing moves.');
    for(const x of result.mappings) console.log(`block ${x.block}: ${x.experts} experts to ${x.helper}, digest ${x.digest}`);
    for(const x of result.picks??[]) console.log(`block ${x.block}: ${x.n} rarest experts to ${x.helper}, trips in ${(100*x.share).toFixed(1)}% of batches, ${x.ms.toFixed(3)} ms`);
    console.log(`extra time ${cost.ms.toFixed(3)} ms per round of 4 rows (calculated from measured single blocks)`+
      (cost.unknown.length?', without '+cost.unknown.map(x=>`block ${x.block}: ${x.moved} experts on ${x.helper}`).join(', ')+' (never measured)':''));
  }
  if(!o.json&&!o.entries) for(const [name,rows] of [['chosen on',result.chosenOn],['judged on',result.judgedOn]]) if(rows) {
    console.log(name+' '+(name==='chosen on'?'these batches':'other batches')+', goal '+goal+', kept with frequent experts: '+p.exempt);
    for(const r of rows) console.log(`  ${r.phase?r.phase+', ':''}${r.rows} rows, ${r.batches} batches: own card ${(100*r.ownJobs).toFixed(1)}% of jobs`+
      r.levels.filter(l=>l.jobs).map(l=>`; ${l.level} ${(100*l.jobs).toFixed(1)}% of jobs in ${(100*l.touched).toFixed(1)}% of batches`).join('')+
      `; exchanges ${r.exchangeMsPerRound.toFixed(2)} ms per round (calculated); slowest card reads ${(100*r.slowestShare).toFixed(0)}%`);
  }
  need(!o.out||result.mappings.length,'There is nothing to put into a list');
  if(o.out) writeFileSync(o.out,listFile(p.where,c,{model:o.model,route:o.route}),{flag:'wx',mode:0o600});
}
