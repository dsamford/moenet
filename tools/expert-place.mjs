#!/usr/bin/env node
// Decides offline which experts of a block go to which card and writes the list for
// MOENET_EXPERT_PLACEMENT. Input: routed batches recorded by a worker (expert-*.json.rows)
// and the cards with their free memory. The router and its choices are never changed.
//
// Goal "cheap" (default): frees what the owner lacks at the lowest measured cost.
//  1. A whole layer on another card first: the tool says so while a helper has room for one.
//  2. For the rest the rarest experts of as few blocks as possible. The share of batches that need
//     a trip rises fast and then flattens, so many experts of one block beat a few of every block.
//  3. Each kind of helper only up to the number that cost little when measured (see `measured`).
// Goal "near": rare experts on slow cards, whatever that costs. The cost is printed.
//  1. The rarest experts go to the slowest card with room, up to --rare of all jobs.
//  2. Except a rare expert that is often used together with frequent ones: it stays with them.
//  3. All others stay on the block's own card while there is room. The overflow goes, most
//     used first, to the next card in this machine, then in this network, then elsewhere.
// Goal "balance": experts used together go to different cards, so that both finish together.
import {readFileSync,writeFileSync} from 'node:fs';
import {parseArgs} from 'node:util';
import {fileURLToPath} from 'node:url';

const LEVELS=['box','lan','internet'];
const need=(ok,why)=>{if(!ok) throw Error(why);};

// Extra ms of a batch of 4 rows after a pause of 40 ms against no split, [moved, without a trip, with one].
// Owner: Radeon AI PRO R9700, one real Flash block, its rarest experts moved, both cards at work at the
// same time (MOENET_EXPERT_OVERLAP=1). Means of 16 starts for the R9700, 6 for the others. The tests
// didn't separate the two kinds of batch, so both have the same number. Gains count as 0: whether they
// hold elsewhere is not known. `most` is a choice: beyond it a slower helper holds the batch up, and
// prompts, where the helper has layers of its own to compute, were not measured.
const same=(...p)=>p.map(([n,ms])=>[n,ms,ms]);
export const measured={
  'R9700':{rows:4,most:256,points:same([64,.008],[256,0],[448,0])},
  'Arc Pro B70':{rows:4,most:256,points:same([64,.014],[256,0],[448,.122])},
  'Arc Pro B60':{rows:4,most:128,points:same([64,.038],[256,.058],[448,.391])},
  'Arc Pro B50':{rows:4,most:128,points:same([64,.063],[256,.134],[448,.748])},
};
const costOf=x=>x.cost??(x.card===undefined?undefined:measured[x.card]);

// [{block, rows:[[ids]]}], one item per batch and block. Rolled-back drafts count: they were computed.
export function readBatches(buffer) {
  const v=new DataView(buffer.buffer,buffer.byteOffset,buffer.byteLength),out=[];
  let at=0;
  const more=n=>need(at+n<=v.byteLength,'The sample ends inside a batch');
  while(at<v.byteLength) {
    more(16);
    const [kind,position,rows,blocks]=[0,4,8,12].map(i=>v.getInt32(at+i,true));
    at+=16;
    need(kind>=0&&kind<=2&&position>=0&&rows>=0&&rows<=1024&&blocks>=0&&blocks<=4096,'Invalid sample');
    for(let b=0;b<blocks;b++) {
      more(4);
      const block=v.getInt16(at,true),k=v.getInt16(at+2,true);
      at+=4;
      need(block>=0&&k>0&&k<=64,'Invalid sample');
      more(rows*k*2);
      const list=Array.from({length:rows},(_,r)=>Array.from({length:k},(_,i)=>v.getInt16(at+2*(r*k+i),true)));
      at+=rows*k*2;
      if(kind===0&&rows) out.push({block,rows:list});
    }
  }
  return out;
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
export function cheapest(batches,use,c,{step=8}={}) {
  checkCards(c);
  const helpers=[...c.cards.keys()].filter(k=>c.cards[k].level==='box'&&costOf(c.cards[k])),experts=[...use.values()][0].count.length;
  need(helpers.length,'Goal cheap needs a helper in this machine with "card" ('+Object.keys(measured).join(', ')+') or its own measured "cost"');
  const width=costOf(c.cards[helpers[0]]).rows;
  for(const k of helpers) {
    const {rows,points,most}=costOf(c.cards[k]);
    need(rows===width&&(most===undefined||Number.isSafeInteger(most)&&most>0)&&Array.isArray(points)&&points.length>0&&points.every((p,i)=>p.length===3&&p.every(Number.isFinite)&&p[0]>(i?points[i-1][0]:0)),'Invalid measured costs');
  }
  const room=c.cards.map(x=>Math.floor(x.freeBytes/c.expertBytes)),lack=use.size*experts-Math.floor(c.owner.freeBytes/c.expertBytes);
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
  // Best way to every number of experts per helper, block by block. At equal cost, fewer trips.
  const better=(a,b)=>a.ms<b.ms-1e-9||(a.ms<b.ms+1e-9&&a.trips<b.trips);
  let best=new Map([[c.cards.map(()=>0).join(),{ms:0,trips:0,used:c.cards.map(()=>0),picks:[]}]]);
  for(const [block,a] of all) {
    need(a.batches,'No batches of '+width+' rows for block '+block);
    const options=[];
    let sum=0;
    for(let n=1;n<=experts;n++) {
      sum+=a.trips[n];
      // Every multiple of the step, and the exact remainder below.
      if(n%step&&n!==lack) continue;
      for(const k of helpers) if(n<=room[k]&&n<=(costOf(c.cards[k]).most??Infinity)&&n<=costOf(c.cards[k]).points.at(-1)[0]) {
        const [idle,trip]=extra(costOf(c.cards[k]).points,n),share=sum/a.batches;
        options.push({block,k,n,share,ms:(1-share)*idle+share*trip});
      }
    }
    const next=new Map(best);
    for(const state of best.values()) {
      if(state.used.reduce((x,y)=>x+y,0)>=lack) continue;
      for(const o of options) {
        const used=[...state.used];
        used[o.k]+=o.n;
        if(used[o.k]>room[o.k]) continue;
        const key=used.join(),way={ms:state.ms+o.ms,trips:state.trips+o.share,used},old=next.get(key);
        if(!old||better(way,old)) next.set(key,{...way,picks:[...state.picks,o]});
      }
    }
    best=next;
  }
  let plan;
  for(const state of best.values()) if(state.used.reduce((x,y)=>x+y,0)>=lack&&(!plan||better(state,plan))) plan=state;
  need(plan,'The experts do not fit');
  const where=new Map([...use.keys()].map(b=>[b,new Int16Array(experts).fill(-1)]));
  for(const {block,k,n} of plan.picks) for(const e of all.get(block).order.slice(0,n)) where.get(block)[e]=k;
  return {where,exempt:0,ms:plan.ms,picks:plan.picks};
}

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
// Whole blocks that would fit on the helpers instead of the experts the owner lacks.
export function wholeBlocks(use,c) {
  const experts=[...use.values()][0].count.length,size=c.blockBytes??experts*c.expertBytes;
  const lack=Math.max(0,use.size*experts-Math.floor(c.owner.freeBytes/c.expertBytes));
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
// counts once per block whose batch touches a card. Helpers of one block work at the same time.
export function judge(batches,where,c) {
  const widths=new Map();
  for(const {block,rows} of batches) {
    const at=where.get(block);
    if(!at) continue;
    let w=widths.get(rows.length);
    if(!w) widths.set(rows.length,w={rows:rows.length,batches:0,jobs:0,own:0,levels:LEVELS.map(level=>({level,jobs:0,touched:0})),ms:0,busiest:0,distinct:0,blocks:new Set()});
    const seen=new Set(),load=new Map(),used=new Set();
    w.batches++;w.blocks.add(block);
    for(const e of new Set(rows.flat())) load.set(at[e],(load.get(at[e])??0)+1/(at[e]<0?c.owner.speed:c.cards[at[e]].speed));
    for(const ids of rows) for(const e of ids) {
      w.jobs++;
      if(at[e]<0) {w.own++;continue;}
      const l=LEVELS.indexOf(c.cards[at[e]].level);
      w.levels[l].jobs++;seen.add(l);used.add(at[e]);
    }
    for(const l of seen) w.levels[l].touched++;
    w.ms+=Math.max(0,...[...used].map(k=>c.cards[k].exchangeMs));
    w.busiest+=Math.max(...load.values());
    w.distinct+=new Set(rows.flat()).size/c.owner.speed;
  }
  return [...widths.values()].sort((a,b)=>a.rows-b.rows).map(w=>({rows:w.rows,batches:w.batches,ownJobs:w.own/w.jobs,
    levels:w.levels.map(l=>({level:l.level,jobs:l.jobs/w.jobs,touched:l.touched/w.batches})),
    exchangeMsPerRound:w.ms/w.batches*w.blocks.size,
    // Weights the slowest card reads, against one card reading all of them.
    slowestShare:w.busiest/w.distinct}));
}

// `made` names the model and the route the list is for. The launcher refuses a list without them.
export function listFile(where,c,made={}) {
  const lines=[];
  for(const key of ['model','route']) if(made[key]!==undefined) {
    need(/^[a-f0-9]{64}$/.test(made[key]),'--'+key+' needs a SHA-256 in lower case');
    lines.push(key+' '+made[key]);
  }
  lines.push('# block backend/pci experts');
  for(const [block,at] of [...where].sort((a,b)=>a[0]-b[0])) for(const [k,card] of c.cards.entries()) {
    const ids=[...at.keys()].filter(e=>at[e]===k);
    if(!ids.length) continue;
    need(card.level==='box','Experts on another machine cannot be run yet. This is a calculation only: leave --out away');
    lines.push(block+' '+card.where+' '+ids.join(','));
  }
  return lines.join('\n')+'\n';
}

if(process.argv[1]===fileURLToPath(import.meta.url)) {
  const {values:o,positionals}=parseArgs({allowPositionals:true,options:{cards:{type:'string'},holdout:{type:'string',multiple:true},blocks:{type:'string'},
    goal:{type:'string',default:'cheap'},rare:{type:'string',default:'0.05'},lift:{type:'string',default:'4'},out:{type:'string'},model:{type:'string'},route:{type:'string'},json:{type:'boolean'},help:{type:'boolean'}}});
  if(o.help||!positionals.length||!o.cards) {
    console.log('node tools/expert-place.mjs SAMPLE.rows... --cards CARDS.json [--holdout OTHER.rows] [--blocks 29,30] [--goal cheap|near|balance] [--rare 0.05] [--lift 4] [--out LIST --model SHA256 --route SHA256]\n'+
      'CARDS.json: {"expertBytes":11698176,"owner":{"freeBytes":N,"speed":500},"cards":[{"where":"hip/0000:cc:00.0","level":"box|lan|internet","freeBytes":N,"speed":500,"exchangeMs":0.1}]}\n'+
      'Goal cheap also needs, per helper in this machine, "card" ('+Object.keys(measured).join(', ')+')\n'+
      '  or your own "cost":{"rows":4,"most":256,"points":[[moved, extra ms of a batch without a trip, with one],...]}\n'+
      'freeBytes: memory for experts of these blocks. speed: GB/s that the expert kernels read.');
    process.exit(o.help?0:1);
  }
  const wanted=o.blocks?.split(',').map(Number),load=files=>files.flatMap(f=>readBatches(readFileSync(f))).filter(b=>!wanted||wanted.includes(b.block));
  const c=JSON.parse(readFileSync(o.cards,'utf8')),first=load(positionals),second=o.holdout?load(o.holdout):undefined;
  need(first.length&&(!second||second.length),'No batches of these blocks');
  const p=o.goal==='cheap'?cheapest(first,usage(first),c):place(usage(first),c,{goal:o.goal,rare:Number(o.rare),lift:Number(o.lift)});
  const cost=price(first,p.where,c),whole=wholeBlocks(usage(first),c);
  const result={goal:o.goal,wholeBlocksFirst:whole,expectedMsPerRound:cost.ms,withoutFigure:cost.unknown,...(p.picks&&{picks:p.picks.map(({k,...x})=>({...x,helper:c.cards[k].where}))}),keptWithFrequent:p.exempt,chosenOn:judge(first,p.where,c),...(second&&{judgedOn:judge(second,p.where,c)})};
  if(o.json) console.log(JSON.stringify(result));
  else {
    if(whole) console.log(`Move ${whole} whole block${whole>1?'s':''} to another card first. That needs no exchange inside a block.`);
    for(const x of result.picks??[]) console.log(`block ${x.block}: ${x.n} rarest experts to ${x.helper}, trips in ${(100*x.share).toFixed(1)}% of batches, ${x.ms.toFixed(3)} ms`);
    console.log(`extra time ${cost.ms.toFixed(3)} ms per round of 4 rows (calculated from measured single blocks)`+
      (cost.unknown.length?', without '+cost.unknown.map(x=>`block ${x.block}: ${x.moved} experts on ${x.helper}`).join(', ')+' (never measured)':''));
  }
  if(!o.json) for(const [name,rows] of [['chosen on',result.chosenOn],['judged on',result.judgedOn]]) if(rows) {
    console.log(name+' '+(name==='chosen on'?'these batches':'other batches')+', goal '+o.goal+', kept with frequent experts: '+p.exempt);
    for(const r of rows) console.log(`  ${r.rows} rows, ${r.batches} batches: own card ${(100*r.ownJobs).toFixed(1)}% of jobs`+
      r.levels.filter(l=>l.jobs).map(l=>`; ${l.level} ${(100*l.jobs).toFixed(1)}% of jobs in ${(100*l.touched).toFixed(1)}% of batches`).join('')+
      `; exchanges ${r.exchangeMsPerRound.toFixed(2)} ms per round (calculated); slowest card reads ${(100*r.slowestShare).toFixed(0)}%`);
  }
  if(o.out) writeFileSync(o.out,listFile(p.where,c,{model:o.model,route:o.route}),{flag:'wx',mode:0o600});
}
