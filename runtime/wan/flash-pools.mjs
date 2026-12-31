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
import {routed} from './network.mjs';
import {checkPoolDevices} from './expert-pool.mjs';
import {exactExpertBytes} from './resident-exact.mjs';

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
  const moves=(plan.expertMoves??[]).map(m=>[m.site,m.from,m.to,m.layer,m.firstExpert,m.experts,m.bytes,
    ...(m.ids?[m.ids]:[]),...(m.inexact?[true]:[])]);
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

// The same #52 list format on either model. Send only a logical set in
// the assignment. Each owner gets its own list, resolved against this
// process's fresh inventory. There is no coordinator-supplied filename.
export function exactPoolEnv({model='flash',plan,session,device,workers}) {
  const scoped=(plan.expertMoves??[]).filter(m=>m.from===device);
  if(!scoped.some(m=>m.ids!==undefined)) return;
  const owner=plan.devices.find(d=>d.id===device),bytes=exactExpertBytes(model);
  need(owner&&hex.test(session.manifestSha256)&&Array.isArray(workers),'missing local identity');
  need(!process.env.MOENET_EXPERT_PLACEMENT,'cannot combine a resident assignment and a local expert list');
  const resolveCard=d=>{
    need(d?.site===owner.site&&d.id===d.site+'/'+d.deviceId,'wrong site or GPU identity');
    const matches=workers.filter(w=>w.id===d.deviceId),w=matches[0];
    need(matches.length===1&&w.expertAdmissionV2===true&&w.backend===d.worker?.backend&&w.arch===d.worker.arch&&
      w.path===d.worker.path&&w.expertIpc!==false&&d.expertIpc!==false&&
      [d.pci,d.worker.pci].every(p=>p===undefined||pciAddress(p)===w.pci)&&
      !workers.some(v=>v!==w&&(pciAddress(v.pci)===w.pci||v.backend===w.backend&&v.index===w.index)),
      'local device or path changed');
    return w;
  };
  const from=resolveCard(owner),where=w=>w.backend+'/'+w.pci;
  const revision=expertRouteRevision(plan,session,owner.site,workers),digest=session.manifestSha256;
  const lines=['model '+digest,'route '+revision],records=[],used=new Map();
  const placements=scoped.map(m=>{
    const block=(model==='nano'?routed:flashRouted)[m.layer-1];
    need(m.site===owner.site&&Number.isInteger(m.layer)&&m.layer>=owner.firstLayer&&m.layer<=owner.lastLayer&&
      Number.isInteger(block)&&m.firstExpert===undefined&&Array.isArray(m.ids)&&m.ids.length>0&&
      m.ids.length===m.experts&&m.bytes===bytes*m.experts,'invalid assigned block or weight budget');
    // Reuse the same two-endpoint identity checks as suffix launches.
    const to=resolveCard(plan.devices.find(d=>d.id===m.to));
    checkPoolDevices(from,to,m.inexact);
    if(!used.has(block)) used.set(block,new Set());
    const seen=used.get(block);
    for(const [k,id] of m.ids.entries()) {
      need(Number.isInteger(id)&&id>=0&&id<512&&(!k||m.ids[k-1]<id)&&!seen.has(id),'invalid or duplicate expert');
      seen.add(id);
    }
    need(seen.size<=480,'insufficient experts remaining on owner');
    lines.push([block,where(to),m.ids.join(',')].join(' '));
    records.push([block,where(to),m.experts,m.ids.join(','),to.path].join(' '));
    return {block,backend:to.backend,pci:to.pci,index:to.index,device:m.to,bytes:m.bytes,experts:m.experts,
      digest:expertSetDigest(block,where(to),m.ids)};
  });
  const text=lines.join('\n')+'\n';
  parseExpertList(text); // also enforces one record per helper and block
  const admission=['moenet-expert-admission-v2',digest,revision,where(from),records.join(';')].join(' ');
  need(admission.length<=30000&&text.length<=30000,'assignment exceeds launch limits');
  const env={MNB_EXPERT_LIST:text,MNB_MODEL_SHA256:digest,MOENET_EXPERT_ADMISSION:admission};
  if(process.env.MOENET_EXPERT_TIMES==='1') env.MOENET_EXPERT_TIMES='1';
  return {env,placements};
}

// A worker reports every placement and exactly one allocation per helper
// across all its layers. Other owners on the same host are charged separately.
export function parsePoolMemory(lines,placements) {
  const pending=new Set(),byCard=new Map(),out=[];
  for(const p of placements) {
    const key=p.backend+'/'+p.pci,tag=[p.block,key,p.experts].join(' ');
    need(!pending.has(tag),'duplicate helper assignment');
    pending.add(tag);
    const entry=byCard.get(key)??{device:p.device,bytes:0};
    need(entry.device===p.device,'conflicting helper identity');
    entry.bytes+=p.bytes;
    byCard.set(key,entry);
  }
  for(const line of lines) {
    const placed=/^MOENET_EXPERT_PLACED BLOCK (\d+) TO (hip|cuda|sycl) (\S+) EXPERTS (\d+)$/.exec(line);
    if(placed) {
      need(pending.delete(placed[1]+' '+placed[2]+'/'+placed[3]+' '+placed[4]),'wrong placed experts');
      continue;
    }
    const m=/^MOENET_EXPERT_HELPER_MEMORY (hip|cuda|sycl) (\S+) PAYLOAD (\d+) WEIGHTS (\d+) SCRATCH (\d+) HOST (\d+)$/.exec(line);
    need(m,'bad helper allocation record');
    const key=m[1]+'/'+m[2],p=byCard.get(key);
    const [payload,weights,scratch,host]=m.slice(3).map(Number);
    need(p&&[payload,weights,scratch,host,weights+scratch].every(Number.isSafeInteger)&&payload===p.bytes&&
      weights>=payload&&scratch>0&&weights-payload+scratch<=16*2**20,'incorrect helper allocation');
    out.push({device:p.device,weights,scratch,host});
    byCard.delete(key);
  }
  need(!pending.size&&!byCard.size,'missing helper allocation evidence');
  return out;
}
