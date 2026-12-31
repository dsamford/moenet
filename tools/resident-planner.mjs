// Private, coordinator-only compilation. Freeze a representative workload at
// server start. Probe live memory independently at every cold admission.
import {readFile} from 'node:fs/promises';
import {dirname,resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import nano from './nano-profile.json' with {type:'json'};
import {flashGeometry,flashRouted} from '../runtime/wan/flash-model.mjs';
import {flashCodec} from '../runtime/wan/flash-codec.mjs';
import {wireSize} from '../runtime/wan/link-format.mjs';
import {routed} from '../runtime/wan/network.mjs';
import {residentDemand} from './resident-demand.mjs';
import {compileExact,selectExact} from './resident-exact.mjs';
import {phaseWeights} from '../runtime/wan/resident-exact.mjs';
import {poolPair} from '../runtime/wan/expert-pool.mjs';
import {fitsResidentFrame,priceCardLimit,validResidentUs,validateExpertPlan,validateLocalPrices} from '../runtime/wan/resident-experts.mjs';

function check(ok,what) {
  if(!ok) throw Error('Invalid resident expert '+what);
}
const named=v=>typeof v==='string'&&/^[A-Za-z0-9_.:-]{1,96}$/.test(v);
const positive=v=>Number.isFinite(v)&&v>0&&v<=1e6;
const keys=(v,allowed)=>v&&typeof v==='object'&&!Array.isArray(v)&&Object.keys(v).every(k=>allowed.includes(k));
const sum=xs=>xs.reduce((s,n)=>s+n,0);
const micros=ms=>Math.max(1,Math.round(ms*1000));
const mean=(xs,cost)=>sum(xs.map(b=>b.count*cost(b)))/sum(xs.map(b=>b.count));

// Use measured effective rates, never marketing peak throughput. One weight
// read per distinct expert per batch is an estimate. A compute-bound kernel
// still processes every selected row, including later rejected drafts.
function geometry(model) {
  const flash=model==='flash',{latent,topK}=flash?flashGeometry:nano;
  const matrix=latent*(flash?flashGeometry.expertWidth:nano.expertHidden);
  const bytes=2*matrix*17/32,ops=4*matrix;
  return {
    blocks:flash?flashRouted:routed,
    transfer:rows=>(flash?flashCodec.wireSize:wireSize)(rows,false,'float32'),
    // The legacy HIP split stages all jobs. The pool stages only helper
    // jobs (ID, input, product, return slot and product). Both read the
    // owner's latent and topK IDs once per row, even on a miss.
    staging:(rows,jobs)=>jobs===undefined?4*rows*(latent+topK*(2+3*latent)):
      4*(rows*(latent+topK)+jobs*(2+3*latent)),
    execution:(card,distinct,jobs)=>Math.max(bytes*distinct/(card.memoryGBps*1e6),ops*jobs/(card.computeTops*1e9))
  };
}

// Build the same workload mix for all blocks. A partial set of snapshots
// must not make an unobserved block free or invent its split dispatch rate.
function workload(demand,minimum) {
  const byShape=new Map();
  for(const samples of demand.values()) for(const b of samples) {
    if(b.count<minimum) continue;
    const key=b.phase+'/'+b.rows;
    if(!byShape.has(key)) byShape.set(key,[]);
    byShape.get(key).push(b);
  }
  check(byShape.size,'profiles (no non-warm-up batch shape has enough samples)');
  const reference=Array.from(byShape.values(),xs=>({
    phase:xs[0].phase,rows:xs[0].rows,count:sum(xs.map(x=>x.count)),
    distinct:mean(xs,x=>x.distinct),jobs:xs[0].jobs,cuts:null
  }));
  return block=>reference.map(base=>{
    const b=demand.get(block)?.find(s=>s.phase===base.phase&&s.rows===base.rows&&s.count>=minimum);
    return b?{...b,count:base.count}:base;
  });
}

export function compileResidentPlan(model,settings,profiles,reference=[],poolSplits,byRows) {
  return compile(model,settings,profiles,reference,poolSplits,byRows,validateExpertPlan);
}

// A private pricer answers bounded questions, never sends this table.
export function compileOwnerPrices(model,settings,profiles,reference) {
  return compile(model,settings,profiles,reference,undefined,undefined,validateLocalPrices);
}

const phaseKey=(rows,verifyRows)=>'phases/'+rows+'/'+verifyRows;

// Keep only compiled prices after startup. A tagged phase must have been
// observed at the requested width. Adaptive verification (zero) uses the
// recorded mix of verification widths, never the prompt distribution.
function compilePhases(byRows,model,settings,profiles,demand) {
  const prefill=new Set(),verify=new Set();
  for(const samples of demand.values()) for(const b of samples) {
    if(b.count<(settings.minBatches??20)) continue;
    if(b.phase==='prefill'&&(b.rows===8||b.rows===16)) prefill.add(b.rows);
    if(b.phase==='verify') verify.add(b.rows);
  }
  if(!verify.size) return;
  if(verify.size>1) verify.add(0);
  for(const rows of prefill) for(const verifyRows of verify) {
    const selected=new Map([...demand].map(([block,xs])=>[block,xs.filter(x=>
      x.phase==='prefill'&&x.rows===rows||x.phase==='verify'&&(!verifyRows||x.rows===verifyRows))]));
    const reference=[],poolSplits=[],poolPrefillSplits=[];
    const plan=compilePrices(model,settings,profiles,selected,reference,poolSplits,poolPrefillSplits);
    const entry={plan,bindings:settings.cards,reference,poolSplits,poolPrefillSplits};
    byRows.set(phaseKey(rows,verifyRows),entry);
    if(verify.size===1) byRows.set(phaseKey(rows,0),entry);
  }
}

function compile(model,settings,profiles,reference,poolSplits,byRows,validate) {
  check(['flash','nano'].includes(model)&&keys(settings,['modelSha256','profiles','cards','links','minBatches','exact','inexact'])&&
    (settings.inexact===undefined||typeof settings.inexact==='boolean'),'settings');
  const {cards,links=[],modelSha256,minBatches=20}=settings;
  check(Number.isSafeInteger(minBatches)&&minBatches>=1,'minBatches');
  check(Array.isArray(cards)&&cards.length>=2&&cards.length<=priceCardLimit(model)&&Array.isArray(links)&&links.length<=512,'hardware inventory');
  const demand=residentDemand(model,modelSha256,profiles);
  const plan=compilePrices(model,settings,profiles,demand,reference,poolSplits);
  // At admission the serving width is known. Keep variants private to
  // the coordinator and send only the selected one. Widths with no
  // evidence fall back to the full observed prefill distribution.
  const prefill=plan.exact?.shapes?.filter(s=>s.phase==='prefill')??[];
  if(byRows&&prefill.length>1) for(const {rows} of prefill) {
    if(rows!==8&&rows!==16) continue;
    const selected=new Map([...demand].map(([block,xs])=>[block,xs.filter(x=>x.phase!=='prefill'||x.rows===rows)]));
    const ref=[];
    const priced=compilePrices(model,settings,profiles,selected,ref);
    byRows.set(rows,{plan:validateExpertPlan(priced,model,modelSha256),reference:ref,bindings:cards});
  }
  if(byRows) compilePhases(byRows,model,settings,profiles,demand);
  // A coordinator that has both serving widths never sends the combined
  // table. Keep an independently validated default for discovery instead
  // of failing on the size of an unused, all-width control frame.
  if(prefill.length>1&&byRows?.has(8)&&byRows.has(16)&&!fitsResidentFrame(plan)) {
    const primary=byRows.get(8);
    reference.splice(0,reference.length,...primary.reference);
    return primary.plan;
  }
  return validate(plan,model,modelSha256);
}

function compilePrices(model,settings,profiles,demand,reference,poolSplits,poolPrefillSplits) {
  const {cards,links=[],modelSha256,minBatches=20}=settings;
  const {blocks,execution,transfer,staging}=geometry(model);
  const shapes=workload(demand,minBatches),loads=blocks.map(shapes);
  const multi=(settings.exact||poolPrefillSplits)&&loads[0].length>1;
  const gen=multi&&phaseWeights(loads[0],'verify'),prompt=multi&&phaseWeights(loads[0],'prefill');
  const average=(xs,fn,w)=>w?sum(xs.map((x,k)=>fn(x)*w[k])):mean(xs,fn);
  const devices=new Map();
  const prices=cards.map(card=>{
    check(keys(card,['site','id','memoryGBps','computeTops','baseMs','pci','arch'])&&
      named(card.site)&&named(card.id)&&positive(card.memoryGBps)&&positive(card.computeTops)&&
      (card.baseMs===undefined||card.baseMs===0||positive(card.baseMs))&&
      (card.pci===undefined||named(card.pci))&&(card.arch===undefined||typeof card.arch==='string'&&card.arch.trim().length>0),
      'GPU rates or binding');
    const {site,id,baseMs=0}=card,key=site+'/'+id;
    check(!devices.has(key),'duplicate GPU');
    devices.set(key,card);
    // Layer benchmarks are indexed by width. Keep these subtotals local to
    // the compiler so mixed decode/prefill demand cannot inflate the residual.
    const widths=new Map();
    for(const x of loads[0]) {
      if(widths.has(x.rows)) continue;
      const atWidth=loads.map(xs=>{
        const matches=xs.filter(b=>b.rows===x.rows);
        return average(matches,b=>execution(card,b.distinct,b.jobs),multi&&phaseWeights(matches,'prefill'));
      });
      widths.set(x.rows,sum(atWidth)/blocks.length);
    }
    reference.push(widths);
    const times=w=>loads.map(xs=>micros(baseMs+average(xs,b=>execution(card,b.distinct,b.jobs),w)));
    return {site,id,us:times(gen),...(multi&&{prefillUs:times(prompt)})};
  });
  const plan={model,modelSha256,cards:prices,links:[],splits:[],...(settings.inexact&&{inexact:true})};
  for(const link of links) {
    check(keys(link,['site','from','to','latencyUs','bandwidthGBps','split'])&&
      named(link.site)&&named(link.from)&&named(link.to)&&link.from!==link.to&&positive(link.bandwidthGBps)&&
      (link.latencyUs===0||positive(link.latencyUs))&&(link.split===undefined||typeof link.split==='boolean'),'local link');
    const {site,from,to,latencyUs,bandwidthGBps}=link;
    const a=devices.get(site+'/'+from),b=devices.get(site+'/'+to);
    check(a&&b,'link endpoint');
    const copy=bytes=>bytes/(bandwidthGBps*1e6);
    const time=w=>micros(latencyUs/1000+average(loads[0],x=>copy(transfer(x.rows)),w));
    plan.links.push({site,from,to,us:time(gen),...(multi&&{prefillUs:time(prompt)})});
    if(!link.split||settings.exact) continue;
    for(const [i,xs] of loads.entries()) {
      if(xs.some(x=>!x.cuts)) continue;
      // Keep both sets of prices private until the roster is known. Send
      // exactly one price per cut, for the kernel the site will actually use.
      const before=w=>micros(average(xs,x=>execution(a,x.distinct,x.jobs),w));
      const serial=before(gen),prefill=multi&&before(prompt);
      const deltas=(pool,w,base)=>xs[0].cuts.map((_,k)=>{
        const combined=average(xs,x=>{
          const part=x.cuts[k];
          const local=execution(a,x.distinct-part.distinct,x.jobs-part.jobs);
          const helper=execution(b,part.distinct,part.jobs);
          // Pool v1 submits both queues regardless of mixer overlap. Nano
          // offers legacy HIP only with overlap on. Flash does not confirm
          // that switch on the owner, so allow for a fence after each side.
          const compute=pool||model==='nano'?Math.max(local,helper):local+helper;
          return compute+copy(staging(x.rows,pool?part.jobs:undefined))+part.touch*latencyUs/1000;
        },w);
        return micros(combined)-base;
      });
      plan.splits.push({site,from,to,layer:i+1,deltaUs:deltas(false,gen,serial),
        ...(multi&&{prefillDeltaUs:deltas(false,prompt,prefill)})});
      poolSplits?.push(deltas(true,gen,serial));
      poolPrefillSplits?.push(deltas(true,prompt,prefill));
    }
  }
  if(settings.exact!==undefined&&settings.exact!==false) plan.exact=compileExact(model,settings,profiles,demand);
  return plan;
}

// Hardware identity and private paths never come from the network. Never
// apply a two-site alias to a different named machine in a multi-host plan.
export function priceRoster(source,modelSha256,sites,{single,log=()=>{},rows,verifyRows,phaseCosts=false}={}) {
  if(!source) return;
  const original=source;
  const variant=phaseCosts===true&&Number.isInteger(rows)&&Number.isInteger(verifyRows)&&
    source.byRows?.get(phaseKey(rows,verifyRows));
  // Negotiation can remove exact support for an older worker. A local
  // variant must never re-enable it.
  if(variant&&!!variant.plan.exact===!!source.plan.exact) source=variant;
  else if(source.plan.exact) source=source.byRows?.get(rows)??source;
  const {plan,bindings}=source;
  check(plan.modelSha256===modelSha256,'calibration for the active model digest');
  const selected=[],ids=new Map(),bindingIndices=[];
  const siteName=site=>single&&site===single?'remote':site;
  const namedWorker=single&&bindings.some(c=>c.site===single);
  for(const {id,devices} of sites) for(const d of devices) {
    const site=single&&id===single&&!namedWorker?'remote':id;
    const i=bindings.findIndex(c=>c.site===site&&c.id===d.id),binding=bindings[i];
    const pci=d.pci??d.worker?.pci;
    const reason=!binding?'device missing from calibration':binding.pci!==undefined&&binding.pci!==pci?
      (pci===undefined?'PCI identity absent from probe':'PCI identity changed'):
      binding.arch!==undefined&&binding.arch!==d.worker?.arch?'architecture mismatch':undefined;
    if(reason) {
      check(!plan.exact?.fixed.length,'fixed map roster or binding ('+reason+')');
      log('Resident expert placement unavailable for this roster ('+reason+'). Using standard automatic placement.');
      return;
    }
    // A full-layer measurement already includes its expert work. Use only
    // the residual as a fixed cost, and never scale down the physical floor.
    const {us,prefillUs}=plan.cards[i],observed=d.layerMs??d.flashLayerMs?.[rows];
    const reference=source.reference?.[i]?.get(rows);
    const base=binding.baseMs===undefined&&positive(observed)&&reference!==undefined?
      Math.max(0,Math.round((observed-reference)*1000)):0;
    selected.push({...plan.cards[i],site:siteName(site),us:us.map(v=>v+base),
      ...(prefillUs&&{prefillUs:prefillUs.map(v=>v+base)})});
    ids.set(site+'/'+d.id,d.worker);
    bindingIndices.push(i);
  }
  const subset=xs=>xs.filter(x=>ids.has(x.site+'/'+x.from)&&ids.has(x.site+'/'+x.to))
    .map(x=>({...x,site:siteName(x.site)}));
  const splits=plan.splits.map((s,i)=>{
    const a=ids.get(s.site+'/'+s.from),b=ids.get(s.site+'/'+s.to);
    if(!source.poolSplits?.[i]||!poolPair(a,b)) return s;
    return {...s,deltaUs:source.poolSplits[i],...(source.poolPrefillSplits?.[i]&&{prefillDeltaUs:source.poolPrefillSplits[i]})};
  });
  const priced={...plan,cards:selected,splits:subset(splits),links:subset(plan.links??[])};
  if(plan.exact) priced.exact=selectExact(plan,selected,siteName,bindingIndices);
  // The source passed validation at compile time. A live residual may push
  // either a price or the control frame past its limit. Do not partly price it.
  const byId=new Map(selected.map(c=>[c.site+'/'+c.id,c]));
  const invalid=s=>{
    const owner=byId.get(s.site+'/'+s.from),bad=(xs,base)=>xs.some(delta=>!validResidentUs(base[s.layer-1]+delta));
    return bad(s.deltaUs,owner.us)||owner.prefillUs&&bad(s.prefillDeltaUs??s.deltaUs,owner.prefillUs);
  };
  if(!fitsResidentFrame(priced)||selected.some(c=>!c.us.every(validResidentUs)||c.prefillUs&&!c.prefillUs.every(validResidentUs))||
    (priced.links??[]).some(l=>!validResidentUs(l.us)||l.prefillUs!==undefined&&!validResidentUs(l.prefillUs))||
    priced.splits.some(invalid)) {
    if(source===variant) {
      log('Phase-specific prices exceed the supported range or frame. Using the original resident prices.');
      return priceRoster(original,modelSha256,sites,{single,log,rows});
    }
    check(!plan.exact?.fixed.length,'fixed map exceeds price or control frame range');
    log('Live expert prices exceeded the supported range. Using standard automatic placement.');
    return;
  }
  return validateExpertPlan(priced,plan.model,modelSha256);
}

async function json(file) {
  return JSON.parse((await readFile(file,'utf8')).replace(/^\uFEFF/,''));
}
export async function loadResidentPricing(file) {
  if(file===undefined) return {};
  const settings=await json(file),out={};
  check(keys(settings,['nano','flash'])&&Object.keys(settings).length,'configuration');
  for(const [model,config] of Object.entries(settings)) {
    check(Array.isArray(config?.profiles)&&config.profiles.length>0&&
      config.profiles.every(s=>typeof s==='string'&&s.trim()),'profile paths');
    const profiles=[];
    for(const path of config.profiles) profiles.push(await json(resolve(dirname(file),path)));
    const reference=[],poolSplits=[],byRows=new Map();
    const plan=compileResidentPlan(model,config,profiles,reference,poolSplits,byRows);
    out[model]={plan,bindings:config.cards,reference,poolSplits,byRows};
  }
  return out;
}

// Offline preflight shows coverage only. No profile or placement costs on stdout.
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href) {
  if(process.argv.length!==3) throw Error('Usage: node tools/resident-planner.mjs SETTINGS.json');
  for(const {plan} of Object.values(await loadResidentPricing(process.argv[2]))) {
    console.log(plan.model+' '+plan.cards.length+' GPU profiles, '+plan.links.length+' local links, '+
      (plan.exact?plan.exact.blocks.length+' exact layers, '+plan.exact.edges.length+' directed links':
        plan.splits.length+' directional layer split estimates'));
  }
}
