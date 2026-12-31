// Admission of an expert list (MOENET_EXPERT_PLACEMENT) for the Flash workers of this
// machine. The route stays in charge: it says which card gives up experts of which
// block, how many, and to which card. A list only says which ones. Everything here
// runs before a worker starts, and the worker checks its part again before it opens
// a helper.
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pciAddress} from './gpu-memory.mjs';
import {flashGeometry,flashRouted} from './flash-model.mjs';
import {expertMatrixBytes} from './flash-expert-pins.mjs';

export const expertAdmission='moenet-expert-admission-v1';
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
  return sha(JSON.stringify(['moenet-expert-route-v1',plan.model,session.manifestSha256,session.context,session.rows,site,cards,moves]));
}

// Compares the whole list with the moves of this site, one line per move and nothing else.
// Returns what the worker of `device` may do, or undefined if it moves nothing.
export function admitExpertList(text,{plan,session,device,workers}) {
  const card=plan.devices.find(d=>d.id===device);
  need(card,'unknown card '+device);
  const {model,route,lines}=parseExpertList(text),revision=expertRouteRevision(plan,session,card.site,workers);
  need(model===session.manifestSha256,'it was made for another model or names none');
  need(route===revision,'it was made for another route. This one is '+revision);
  const moves=(plan.expertMoves??[]).filter(m=>m.site===card.site);
  need(moves.length,'this route moves no experts on '+card.site);
  const cardOf=id=>{
    const d=plan.devices.find(v=>v.id===id),w=workers.find(v=>v.id===d?.deviceId),pci=pciAddress(w?.pci);
    need(pci&&w.backend===d.worker?.backend,'unknown card '+id);
    return {pci,backend:w.backend,where:w.backend+'/'+pci};
  };
  let mine;
  for(const m of moves) {
    const block=flashRouted[m.layer-1],to=cardOf(m.to),from=cardOf(m.from),at=lines.filter(l=>l.block===block);
    need(at.length===1,'the route moves experts of block '+block+' to one card');
    const [l]=at;
    need(l.backend===to.backend&&l.pci===to.pci,'block '+block+' belongs on '+to.where);
    need(l.ids.length===m.experts&&m.bytes===m.experts*2*expertMatrixBytes,'the route moves '+m.experts+' experts of block '+block+', not '+l.ids.length);
    if(m.from!==device) continue;
    need(!mine,'one move per card');
    mine={block,backend:to.backend,pci:to.pci,experts:m.experts,bytes:m.bytes,digest:expertSetDigest(block,to.where,l.ids),
      admission:[expertAdmission,model,route,from.where,block,to.where,l.ids.length,l.ids.join(',')].join(' ')};
  }
  need(lines.length===moves.length,'it names a block that this route does not split');
  return mine;
}

export function readExpertList(file) {
  const path=resolve(file),b=readFileSync(path);
  need(b.length<=2**20,'the file is too large');
  return {path,text:b.toString('utf8')};
}
