// Admission of an expert list (MOENET_EXPERT_PLACEMENT) for the Flash workers of this
// machine. The route stays in charge: it says which card keeps experts of which block on
// another card, how many, and on which one. A list only says which experts. Everything here
// runs before a worker starts, and the worker checks its part again before it opens
// a helper.
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pciAddress} from './gpu-memory.mjs';
import {flashGeometry,flashRouted} from './flash-model.mjs';
import {expertMatrixBytes} from './flash-expert-pins.mjs';
import {fixedFlash,siteRanges} from './flash-placement.mjs';
import {poolPair,poolWorker} from './expert-pool.mjs';

export const expertAdmission='moenet-expert-admission-v2';
const N=flashGeometry.experts,hex=/^[a-f0-9]{64}$/;
const sha=s=>createHash('sha256').update(s).digest('hex');
const need=(ok,why)=>{if(!ok) throw Error('Expert list: '+why);};

// The same text as in host/expert-place.hpp: "model SHA256", "route SHA256", then
// "block backend/pci id,id,..." per block and helper. # starts a comment.
export function parseExpertList(text,experts=N) {
  const out={lines:[]};
  for(const line of text.split(/\r?\n/)) {
    if(!line||line[0]==='#') continue;
    const words=line.trim().split(/\s+/);
    if(words[0]==='model'||words[0]==='route') {
      need(words.length===2&&hex.test(words[1])&&!out[words[0]],'one "'+words[0]+' SHA256" line is expected');
      out[words[0]]=words[1];
      continue;
    }
    const [block,where,list]=words,m=/^(hip|cuda|sycl)\/([a-f0-9]{4}:[a-f0-9]{2}:[a-f0-9]{2}\.[0-7])$/.exec(where??'');
    need(words.length===3&&/^\d{1,4}$/.test(block)&&m&&/^\d{1,4}(,\d{1,4})*$/.test(list),'expected "block backend/pci ids"');
    const ids=list.split(',').map(Number);
    need(ids.every((id,i)=>id<experts&&(!i||id>ids[i-1])),'expert numbers must ascend and exist');
    const item={block:Number(block),backend:m[1],pci:m[2],ids};
    for(const o of out.lines) if(o.block===item.block)
      need((o.backend!==item.backend||o.pci!==item.pci)&&!ids.some(id=>o.ids.includes(id)),'an expert or helper is named twice for block '+block);
    out.lines.push(item);
  }
  need(out.lines.length,'it is empty');
  return out;
}

export const expertSetDigest=(block,where,ids)=>sha([block,where,ids.join(',')].join(' '));

// Names everything an expert list depends on: the model, the context, which layers each
// card holds, the moves, and which physical cards of this machine are meant. Free memory
// and times are left out, so the same layout keeps its name. Never sent to other sites.
export function expertRouteRevision(plan,session,site,workers) {
  const cards=plan.devices.map(d=>[d.id,d.worker?.backend??null,d.worker?.arch??null,d.firstLayer,d.lastLayer,
    d.site===site?pciAddress(workers.find(w=>w.id===d.deviceId)?.pci)??null:null]);
  const moves=(plan.expertMoves??[]).map(m=>[m.site,m.from,m.to,m.layer,m.firstExpert,m.experts,m.bytes]);
  return sha(JSON.stringify(['moenet-expert-route-v1',plan.model,session.manifestSha256,session.context,session.rows,site,cards,moves,
    ...(plan.expertPools?[plan.expertPools]:[])]));
}

// A route can also split several blocks of a card, over several helpers. This list is
// part of the route that every site rebuilds, apart from `expertMoves`, which keeps its
// rule of one suffix per pair of cards:
// {version:1,modelSha256,layers:[[card,routed layers],...],moves:[{site,from,to,layer,experts,set},...],inexact}
// `set` is expertSetDigest of the chosen experts. Their numbers stay on the owner's machine.
// `inexact:true` accepts helpers that are not the same kind of card as the owner: the last
// bits of the output then differ from an unsplit block.
const only=(v,keys)=>v!==null&&typeof v==='object'&&!Array.isArray(v)&&Object.keys(v).every(k=>keys.includes(k));
const count=(v,most)=>Number.isInteger(v)&&v>=1&&v<=most;
const plan_=(ok,why)=>{if(!ok) throw Error('Expert pools: '+why);};
export const expertPoolIpcBytes=16*2**20,expertPoolMargin=512*2**20;
export const expertPoolMoves=256;
const poolBytes=40000; // an assignment has to fit a control frame of 64 KiB together with the inventory

export function validateExpertPools(pools,modelSha256) {
  plan_(only(pools,['version','modelSha256','layers','moves','inexact'])&&pools.version===1&&
    (pools.inexact===undefined||typeof pools.inexact==='boolean'),'unknown format');
  plan_(typeof pools.modelSha256==='string'&&hex.test(pools.modelSha256)&&(modelSha256===undefined||pools.modelSha256===modelSha256),'made for another model');
  const {layers,moves}=pools,seen=new Set(),left=new Map(),end=new Map();
  plan_(Array.isArray(layers)&&layers.length>1&&layers.every(l=>Array.isArray(l)&&l.length===2&&typeof l[0]==='string'&&count(l[1],flashRouted.length))&&
    new Set(layers.map(l=>l[0])).size===layers.length&&layers.reduce((n,l)=>n+l[1],0)===flashRouted.length,'every routed layer needs one owner');
  let last=0;
  for(const [id,n] of layers) end.set(id,[last+1,last+=n]);
  plan_(Array.isArray(moves)&&moves.length>0&&moves.length<=expertPoolMoves,'expected 1 to '+expertPoolMoves+' entries');
  for(const m of moves) {
    plan_(only(m,['site','from','to','layer','experts','set'])&&typeof m.site==='string'&&end.has(m.from)&&end.has(m.to)&&m.from!==m.to&&
      [m.from,m.to].every(id=>id.startsWith(m.site+'/'))&&count(m.layer,flashRouted.length)&&count(m.experts,N-1)&&typeof m.set==='string'&&hex.test(m.set),
    'an entry is incomplete or leaves its machine');
    const [a,b]=end.get(m.from),key=m.layer+' '+m.to;
    plan_(m.layer>=a&&m.layer<=b,m.from+' does not own layer '+m.layer);
    plan_(!seen.has(key),'layer '+m.layer+' names '+m.to+' twice');
    seen.add(key);
    left.set(m.layer,(left.get(m.layer)??N)-m.experts);
    plan_(left.get(m.layer)>0,'the owner of layer '+m.layer+' keeps no expert');
  }
  plan_(Buffer.byteLength(JSON.stringify(pools))<=poolBytes,'the list is longer than '+poolBytes+' bytes');
  return pools;
}

// The layout is the one that the pools were chosen for. Memory is counted per physical
// card: everything that comes in, everything that goes out, and buffers for each partner.
export function planExpertPools({expertPools,...input},trial={}) {
  plan_(input.expertPlan===undefined,'resident expert prices choose a layout of their own. Use one of the two');
  validateExpertPools(expertPools,trial.manifestSha256);
  const {devices,...plan}=fixedFlash(input,expertPools.layers);
  const cards=new Map(devices.map(d=>[d.id,d])),pairs=new Set();
  const moves=expertPools.moves.map(m=>{
    const a=cards.get(m.from),b=cards.get(m.to),bytes=m.experts*2*expertMatrixBytes;
    plan_(a.site===m.site&&b.site===m.site,'an entry leaves its machine');
    for(const d of [a,b]) plan_(poolWorker(d.worker),d.id+' has no library that can share experts');
    plan_(expertPools.inexact===true||sameKind(a.worker,b.worker),
      m.to+' is another kind of card than '+m.from+', so the output would not be bit-identical. Set "inexact":true to accept that');
    for(const [d,delta] of [[a,-bytes],[b,bytes]]) {
      const shared=pairs.has(m.from+' '+m.to)?0:expertPoolIpcBytes;
      d.weightBytes+=delta;
      d.ipcBytes=(d.ipcBytes??0)+shared;
      d.estimatedVramBytes+=delta+shared;
      d.spareBytes=d.budgetBytes-d.estimatedVramBytes;
    }
    pairs.add(m.from+' '+m.to);
    return {...m,bytes};
  });
  for(const d of devices) {
    const lack=(d.ipcBytes?expertPoolMargin:0)-d.spareBytes;
    plan_(lack<=0,d.id+' lacks '+lack+' bytes for this layout');
  }
  return {...plan,fits:true,devices,expertMoves:[],expertPools:{inexact:expertPools.inexact===true,moves},
    siteRanges:siteRanges(devices),policy:'expert-pools',bottleneckMs:null,linuxBottleneckMs:null};
}

// The same library on the same kind of card gives the same bits.
const sameKind=(a,b)=>!!a?.arch&&a.backend===b?.backend&&a.arch===b.arch&&a.path===b.path;

// Compares the whole list with the approved split of this site, one line per entry and nothing
// else. Returns what the worker of `device` may do, or undefined if it splits nothing.
export function admitExpertList(text,{plan,session,device,workers}) {
  const card=plan.devices.find(d=>d.id===device),pools=plan.expertPools;
  need(card,'unknown card '+device);
  const {model,route,lines}=parseExpertList(text),revision=expertRouteRevision(plan,session,card.site,workers);
  need(model===session.manifestSha256,'it was made for another model or names none');
  need(route===revision,'it was made for another route. This one is '+revision);
  const moves=(pools?.moves??plan.expertMoves??[]).filter(m=>m.site===card.site);
  need(moves.length,'this route splits no block on '+card.site);
  const cardOf=id=>{
    const d=plan.devices.find(v=>v.id===id),w=workers.find(v=>v.id===d?.deviceId),pci=pciAddress(w?.pci);
    need(pci&&w.backend===d.worker?.backend,'unknown card '+id);
    return {w,pci,backend:w.backend,where:w.backend+'/'+pci};
  };
  const mine=[];
  let owner;
  for(const m of moves) {
    const block=flashRouted[m.layer-1],to=cardOf(m.to),from=cardOf(m.from),at=lines.filter(l=>l.block===block);
    const wanted=moves.filter(o=>o.layer===m.layer).length;
    need(at.length===wanted,'the route keeps experts of block '+block+' on '+wanted+' other card'+(wanted>1?'s':''));
    const l=at.find(l=>l.backend===to.backend&&l.pci===to.pci);
    need(l,'block '+block+' belongs on '+to.where);
    need(l.ids.length===m.experts&&m.bytes===m.experts*2*expertMatrixBytes,'the route keeps '+m.experts+' experts of block '+block+' on '+to.where+', not '+l.ids.length);
    const digest=expertSetDigest(block,to.where,l.ids);
    if(pools) {
      need(digest===m.set,'other experts of block '+block+' than the route names');
      need(poolWorker(from.w),'the library of '+m.from+' cannot leave experts to other cards');
      need(poolWorker(to.w),'the library of '+m.to+' cannot hold experts of other cards');
      need(poolPair(from.w,to.w),m.from+' and '+m.to+' are the same card');
      need(pools.inexact||sameKind(from.w,to.w),m.to+' would not give bit-identical results');
    }
    if(m.from!==device) continue;
    need(pools||!mine.length,'one split block per card');
    owner=from.where;
    mine.push({to:m.to,block,backend:to.backend,pci:to.pci,where:to.where,experts:m.experts,bytes:m.bytes,digest,ids:l.ids});
  }
  need(lines.length===moves.length,'it names a block that this route does not split');
  if(!mine.length) return;
  return {moves:mine.map(({ids,where,...m})=>m),
    admission:[expertAdmission,model,route,owner,...mine.flatMap(m=>[m.block,m.where,m.ids.length,m.ids.join(',')])].join(' ')};
}

// What the worker says it did, before the first batch: one line per entry, one per helper.
// The experts must be exactly those approved. What a helper adds to them, such as the address
// tables of an Arc card, counts against its budget in flashAllocations.
export function placedMemory(lines,{moves}) {
  const wrong=()=>Error('The worker placed other experts than approved: '+lines.join(' '));
  const chosen=/^MOENET_EXPERT_PLACED BLOCK (\d+) TO (hip|cuda|sycl) (\S+) EXPERTS (\d+)$/;
  const pooled=/^MOENET_EXPERT_HELPER_MEMORY (hip|cuda|sycl) (\S+) PAYLOAD (\d+) WEIGHTS (\d+) SCRATCH (\d+) HOST (\d+)$/;
  const helpers=new Map(),said=new Set();
  for(const m of moves) {
    const key=m.backend+' '+m.pci,h=helpers.get(key)??{device:m.to,payload:0};
    if(!m.pci||h.device!==m.to) throw wrong();
    h.payload+=m.bytes;
    helpers.set(key,h);
  }
  if(lines.length!==moves.length+helpers.size) throw wrong();
  for(const line of lines.slice(0,moves.length)) {
    const [,block,backend,pci,experts]=chosen.exec(line)??[];
    const m=moves.find(m=>m.block===Number(block)&&m.backend===backend&&m.pci===pci);
    if(!m||said.has(m)||m.experts!==Number(experts)) throw wrong();
    said.add(m);
  }
  return lines.slice(moves.length).map(line=>{
    const [,backend,pci,...rest]=pooled.exec(line)??[],key=backend+' '+pci,h=helpers.get(key);
    const [payload,weights,scratch,host]=rest.map(Number);
    if(!h||![payload,weights,scratch,host].every(Number.isSafeInteger)||payload!==h.payload||weights<payload) throw wrong();
    helpers.delete(key);
    return {device:h.device,weights,scratch,host};
  });
}

// Everything other workers of this machine loaded onto this card.
export const incomingExperts=(stages,id)=>
  stages.flatMap(({memory:m})=>m.peers??(m.peer?[m.peer]:[])).filter(p=>p.device===id);

export function readExpertList(file) {
  const path=resolve(file),b=readFileSync(path);
  need(b.length<=2**20,'the file is too large');
  return {path,text:b.toString('utf8')};
}
