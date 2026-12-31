// Coordinator only. No paths, row traces, or per-expert counts travel to
// a worker. The tile map is workload-derived, so sharing it is opt-in.
import {routed} from '../runtime/wan/network.mjs';
import {deflateRawSync} from 'node:zlib';
import {flashRouted} from '../runtime/wan/flash-model.mjs';
import {residentDemand} from './resident-demand.mjs';
import {validateExact} from '../runtime/wan/resident-exact.mjs';

const need=(ok,reason)=>{if(!ok) throw Error('Invalid exact expert placement: '+reason);};
const shape=(o,keys)=>o&&typeof o==='object'&&!Array.isArray(o)&&Object.keys(o).every(k=>keys.includes(k));
const sum=(ids,values)=>ids.reduce((v,id)=>v+values[id],0);

// Match the shape mix used by the whole-layer price compiler. Presence
// counts are additive for distinct weight reads, not for dispatch events.
export function compileExact(model,config,profiles,demand=residentDemand(model,config.modelSha256,profiles)) {
  const {cards,links=[],minBatches=20}=config;
  const opt=config.exact===true?{}:config.exact;
  need(shape(opt,['maxHelpers','maxExperts','layers','fixed']),'settings');
  const {maxHelpers=2,maxExperts=480,fixed=[],layers}=opt;
  const native=model==='nano'?routed:flashRouted;
  need(Array.isArray(fixed)&&fixed.every(m=>shape(m,['site','from','to','layer','ids'])&&
    Array.isArray(m.ids)&&m.ids.length>0&&m.ids.length<=480),'fixed assignments');
  need(layers===undefined||Array.isArray(layers)&&layers.length&&new Set(layers).size===layers.length&&
    layers.every(l=>Number.isInteger(l)&&l>=1&&l<=native.length),'layers');
  const rates=cards.map(c=>[c.memoryGBps,c.computeTops]);
  const index=(site,id)=>cards.findIndex(c=>c.site===site&&c.id===id);
  const edges=links.filter(l=>l.split).map(l=>[index(l.site,l.from),index(l.site,l.to),l.latencyUs,l.bandwidthGBps]);
  need(edges.length,'no measured split link');
  const shapes=new Map(),key=x=>x.phase+'/'+x.rows;
  for(const entries of demand.values()) for(const b of entries)
    if(b.count>=minBatches) shapes.set(key(b),(shapes.get(key(b))??0)+b.count);
  const mix=[...shapes].map(([key,count])=>{
    const [phase,rows]=key.split('/');
    return {phase,rows:Number(rows),count};
  });
  const multi=mix.length>1,indexOf=new Map([...shapes.keys()].map((k,i)=>[k,i]));
  const total=[...shapes.values()].reduce((a,b)=>a+b,0),blocks=[],chosen=[];
  for(const [at,block] of native.entries()) {
    const layer=at+1;
    if(layers&&!layers.includes(layer)||fixed.length&&!fixed.some(m=>m.layer===layer)) continue;
    const samples=profiles.flatMap(p=>p.blocks.filter(b=>b.block===block&&shapes.has(key(b))));
    const counts=new Map();
    for(const b of samples) counts.set(key(b),(counts.get(key(b))??0)+b.count);
    if(!total||samples.some(b=>!b.batchPresence)||[...shapes.keys()].some(k=>!(counts.get(k)>=minBatches))) continue;
    // One stable ranking per resident bank. Preserve the joint owner/helper
    // demand at each width for pricing; the slower branch can change sides.
    const loads=mix.map(()=>({jobs:new Float64Array(512),reads:new Float64Array(512)}));
    const jobs=new Float64Array(512),reads=new Float64Array(512);
    for(const b of samples) {
      const n=counts.get(key(b)),load=loads[indexOf.get(key(b))];
      const scale=shapes.get(key(b))/total/n;
      for(let i=0;i<512;i++) {
        jobs[i]+=b.activationCounts[i]*scale;
        reads[i]+=b.batchPresence[i]*scale;
        load.jobs[i]+=b.activationCounts[i]/n;
        load.reads[i]+=b.batchPresence[i]/n;
      }
    }
    // Four bits per ID encode its rank group, not a lossy count or a
    // numerical ID interval. Equal counts break ties by model ID.
    const order=Array.from(jobs.keys()).sort((a,b)=>jobs[a]-jobs[b]||reads[a]-reads[b]||a-b);
    const tiles=Buffer.alloc(256),usage=Buffer.alloc(128*mix.length);
    for(let i=0;i<16;i++) {
      const group=order.slice(i*32,i*32+32);
      for(const id of group) tiles[id>>1]|=i<<((id&1)*4);
      for(const [k,load] of loads.entries()) {
        usage.writeUInt32LE(Math.round(sum(group,load.jobs)*1e6),128*k+8*i);
        usage.writeUInt32LE(Math.round(sum(group,load.reads)*1e6),128*k+8*i+4);
      }
    }
    blocks.push({layer,tiles:tiles.toString('base64'),usage:(multi?deflateRawSync(usage):usage).toString('base64')});
    const totals=(ids,field)=>multi?loads.map(load=>sum(ids,load[field])):sum(ids,loads[0][field]);
    for(const m of fixed) if(m.layer===layer)
      chosen.push({...m,jobs:totals(m.ids,'jobs'),distinct:totals(m.ids,'reads')});
  }
  need(blocks.length&&chosen.length===fixed.length&&(!layers||layers.every(l=>blocks.some(b=>b.layer===l))),
    'missing layer or insufficient activation and batch-presence coverage');
  const exact={version:multi?2:1,...(multi&&{shapes:mix}),maxExperts,maxHelpers,rates,edges,blocks,fixed:chosen};
  validateExact(exact,model,cards);
  return exact;
}

// Reindex after choosing a site alias or limiting a pricing file to the
// active machines. Fixed maps may never silently lose an endpoint.
export function selectExact(plan,selected,alias,indices) {
  const x=plan.exact;
  need(x.fixed.every(m=>indices.some(i=>plan.cards[i].site===m.site&&plan.cards[i].id===m.from)&&
    indices.some(i=>plan.cards[i].site===m.site&&plan.cards[i].id===m.to)),'missing fixed endpoint');
  const remap=new Map(indices.map((id,i)=>[id,i]));
  const edges=x.edges.filter(([a,b])=>remap.has(a)&&remap.has(b))
    .map(([a,b,...rest])=>[remap.get(a),remap.get(b),...rest]);
  const result={...x,edges,rates:indices.map(i=>x.rates[i]),fixed:x.fixed.map(m=>({...m,site:alias(m.site)}))};
  validateExact(result,plan.model,selected);
  return result;
}
