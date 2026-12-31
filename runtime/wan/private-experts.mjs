// Fixed expert sets whose numbers never leave the machine of their owner and helper.
// The route names a set by a keyed digest. Everyone can check cards, layers, counts and
// memory from it. Only the owning machine holds the key and the numbers, and fills them
// in just before it starts its workers. Nothing here falls back to sending numbers.
import {createHmac,randomBytes} from 'node:crypto';
import {readListFile,writeListFile} from './private-list-file.mjs';
import {flashRouted} from './flash-model.mjs';
import {routed} from './network.mjs';

export const privateListKind='moenet-private-experts-v1';
const N=512,most=480,maxMoves=256,maxRecord=40000;
const layersOf={flash:flashRouted.length,nano:routed.length};
const hex=/^[a-f0-9]{64}$/,name=/^[A-Za-z0-9_.:-]{1,96}$/,device=/^Vulkan(0|[1-9]\d{0,4})$/;
const need=(ok,why)=>{if(!ok) throw Error('Private experts: '+why);};
const only=(v,keys)=>v!==null&&typeof v==='object'&&!Array.isArray(v)&&Object.keys(v).every(k=>keys.includes(k));
const count=(v,hi)=>Number.isInteger(v)&&v>=1&&v<=hi;
const text=(re,v)=>typeof v==='string'&&re.test(v);
const ascending=ids=>Array.isArray(ids)&&ids.length>0&&ids.length<=most&&
  ids.every((id,i)=>Number.isInteger(id)&&id>=0&&id<N&&(!i||ids[i-1]<id));

export const newPrivateKey=()=>randomBytes(32).toString('hex');

// Without the key nobody can test a guess, however small or likely the set is. The
// machine's addresses stay out of it: the route already says which cards are meant.
export function privateSet(key,modelSha256,layer,ids) {
  need(text(hex,key)&&text(hex,modelSha256)&&count(layer,64)&&ascending(ids),'a set needs a key, a model, a layer and ascending expert numbers');
  return createHmac('sha256',Buffer.from(key,'hex')).update(JSON.stringify([privateListKind,modelSha256,layer,ids])).digest('hex');
}

// {kind,modelSha256,key,sets:[{layer,ids},...]}. `layer` counts routed layers from 1.
// Returns the numbers by digest. Errors name no numbers and no key.
export function parsePrivateList(value,model,modelSha256) {
  need(only(value,['kind','modelSha256','key','sets'])&&value.kind===privateListKind&&text(hex,value.key),'the list has an unknown format');
  need(value.modelSha256===modelSha256,'the list was made for another model');
  need(Array.isArray(value.sets)&&value.sets.length>0&&value.sets.length<=4096,'the list is empty or too long');
  const sets=new Map();
  for(const s of value.sets) {
    need(only(s,['layer','ids'])&&count(s.layer,layersOf[model])&&ascending(s.ids),'the list holds an invalid set');
    sets.set(privateSet(value.key,modelSha256,s.layer,s.ids),{layer:s.layer,ids:[...s.ids]});
  }
  return sets;
}

// The file belongs to one machine and one account. A message must not quote its content.
export function readPrivateDocument(file,model,modelSha256) {
  need(file,'this machine has no list. Set MOENET_EXPERT_PRIVATE to its file');
  const text=readListFile(file);
  let value;
  try {value=JSON.parse(text);} catch {need(false,'the list file is not valid JSON');}
  const sets=parsePrivateList(value,model,modelSha256);
  return {value,sets};
}

export function readPrivateList(file,model,modelSha256) {
  return readPrivateDocument(file,model,modelSha256).sets;
}

export function writePrivateDocument(file,model,value) {
  parsePrivateList(value,model,value.modelSha256);
  writeListFile(file,JSON.stringify(value)+'\n');
}

// The part of a route that every site may see:
// {version:1,modelSha256,inexact?,layers:[["site/Vulkan0",routed layers],...],
//  moves:[{site,from,to,layer,experts,set},...]}
// `to` is a card of `site`. Version 2, for Flash, also has moves with `toSite`: `to` is then the last card of
// the machine right before, and `layer` the first of `from`, the two halves of a border layer.
// `padding` belongs to such a move only: 'bucket16', also without it, or 'none'.
// The digest covers neither machine nor card, so both machines keep the set with the same key.
export function validatePrivateRoute(route,model,modelSha256) {
  need(only(route,['version','modelSha256','inexact','layers','moves'])&&(route.version===1||(route.version===2&&model==='flash'))&&
    (route.inexact===undefined||typeof route.inexact==='boolean'),'unknown route format');
  need(text(hex,route.modelSha256)&&(modelSha256===undefined||route.modelSha256===modelSha256),'the route was made for another model');
  const {layers,moves}=route,last=layersOf[model],range=new Map(),bank=new Map(),used=new Set();
  need(Array.isArray(layers)&&layers.length>1&&layers.length<=72,'the route needs every card and its layers');
  let end=0;
  for(const l of layers) {
    need(Array.isArray(l)&&l.length===2&&typeof l[0]==='string'&&count(l[1],last),'the route holds an invalid card');
    const [site,id,...rest]=l[0].split('/');
    need(!rest.length&&text(name,site)&&text(device,id)&&!range.has(l[0]),'the route holds an invalid or repeated card');
    range.set(l[0],[end+1,end+=l[1]]);
  }
  need(end===last,'the layers of the route add up to '+end+', not '+last);
  let borders=0;
  // No sets at all is a valid choice too: whole layers, still checked and fixed by this route.
  need(Array.isArray(moves)&&moves.length<=maxMoves,'the route needs at most '+maxMoves+' sets');
  for(const m of moves) {
    // Nothing else may travel. In particular this refuses `ids`.
    const far=route.version===2&&m?.toSite!==undefined,helper=far?m.toSite+'/'+m.to:m?.to;
    need(only(m,['site','from','to','layer','experts','set',...(far?['toSite','padding']:[])])&&text(name,m.site)&&text(device,m.from)&&text(device,m.to)&&
      (far?text(name,m.toSite)&&m.toSite!==m.site&&(m.padding===undefined||m.padding==='bucket16'||m.padding==='none'):m.from!==m.to)&&
      count(m.layer,last)&&count(m.experts,most)&&text(hex,m.set),'the route holds an invalid set');
    const own=range.get(m.site+'/'+m.from);
    need(own&&range.has(far?helper:m.site+'/'+m.to),'a set names a card outside the route');
    need(m.layer>=own[0]&&m.layer<=own[1],m.site+'/'+m.from+' does not own layer '+m.layer);
    if(far) {
      const other=range.get(helper);
      need(m.layer===own[0]&&other[1]===m.layer-1,'layer '+m.layer+' does not lie between '+helper+' and '+m.site+'/'+m.from);
      need(other[0]>1,'the coordinator cannot share a layer with the next machine yet');
      borders++;
    }
    const b=bank.get(m.layer)??{experts:0,helpers:new Set()};
    need(!b.helpers.has(helper),'layer '+m.layer+' names a helper twice');
    need(!used.has(m.set),'a set is named twice');
    b.helpers.add(helper);used.add(m.set);
    need((b.experts+=m.experts)<=most,'the owner of layer '+m.layer+' keeps too few experts');
    bank.set(m.layer,b);
  }
  // One format per meaning, so an ordinary route keeps its version and its fingerprint.
  need(route.version===1||borders,'version 2 needs a layer between two machines');
  need(Buffer.byteLength(JSON.stringify(route))<=maxRecord,'the route is longer than '+maxRecord+' bytes');
  return route;
}

export const hasPrivate=(plan,site)=>!!plan?.expertMoves?.some(m=>m.set!==undefined&&(site===undefined||m.site===site));

// Numbers for the moves of one site, in a copy that only this process sees. Refuses the
// whole route if one set is unknown, has another size or belongs to another layer.
export function fillPrivate(plan,site,sets) {
  const seen=new Map();
  return {...plan,expertMoves:plan.expertMoves.map(m=>{
    if(m.site!==site) return m;
    need(m.set!==undefined&&m.ids===undefined&&m.firstExpert===undefined,'a route cannot mix private and other splits');
    const found=sets.get(m.set);
    need(found&&found.layer===m.layer,'the list of this machine has no set that matches layer '+m.layer+' of the route');
    need(found.ids.length===m.experts,'the set for layer '+m.layer+' has another size than the route says');
    const taken=seen.get(m.layer)??new Set();
    need(found.ids.every(id=>!taken.has(id)),'two sets of layer '+m.layer+' share an expert');
    found.ids.forEach(id=>taken.add(id));
    seen.set(m.layer,taken);
    const {set,...rest}=m;
    return {...rest,ids:[...found.ids]};
  })};
}

// The same for a whole launch: reads the file only if this site owns sets.
export function localMoves(plan,site,model,modelSha256,{source=process.env}={}) {
  if(!hasPrivate(plan,site)) return plan;
  need(!source.MOENET_EXPERT_PLACEMENT,'MOENET_EXPERT_PLACEMENT cannot be combined with a private route');
  return fillPrivate(plan,site,readPrivateList(source.MOENET_EXPERT_PRIVATE,model,modelSha256));
}

// Border layers of this site, on either side: routed layer -> numbers. Both machines hold the set.
export function localBorders(plan,site,model,modelSha256,{source=process.env}={}) {
  const own=(plan.borders??[]).filter(b=>b.site===site||b.toSite===site);
  if(!own.length) return new Map();
  need(!source.MOENET_EXPERT_PLACEMENT,'MOENET_EXPERT_PLACEMENT cannot be combined with a private route');
  const sets=readPrivateList(source.MOENET_EXPERT_PRIVATE,model,modelSha256);
  const near=fillPrivate({...plan,expertMoves:plan.expertMoves??[]},site,sets).expertMoves.filter(m=>m.site===site);
  return new Map(own.map(b=>{
    // The same rules as for a set inside one machine, with the same words.
    const [{ids}]=fillPrivate({expertMoves:[{site,layer:b.layer,experts:b.experts,set:b.set}]},site,sets).expertMoves;
    need(!near.some(m=>m.layer===b.layer&&m.ids.some(id=>ids.includes(id))),'two sets of layer '+b.layer+' share an expert');
    return [b.layer,ids];
  }));
}

// Counts per expert would tell the coordinator what the digest hides.
export function sharesCounts(source=process.env) {
  return source.MOENET_EXPERT_SHARE==='1'&&(!source.MOENET_EXPERT_PRIVATE||source.MOENET_EXPERT_SHARE_PRIVATE==='1');
}

// A private set identifies the same choice across runs. Keep it on the
// approved route only, never in reports or a printed plan.
export const publicMoves=moves=>(moves??[]).map(({site,from,to,layer,experts,bytes,ids,set,inexact})=>({
  ...(site!==undefined&&{site}),from,to,layer,experts,bytes,
  kind:set!==undefined?'private':ids!==undefined?'list':'suffix',
  sameKernel:inexact!==true}));
