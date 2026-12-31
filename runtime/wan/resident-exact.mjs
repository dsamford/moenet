// Fixed expert sets for the lifetime of a resident assignment. Prices are
// microseconds per observed batch. This module never opens a file or a GPU.
import {inflateRawSync} from 'node:zlib';
import {kernelPolicy,poolAllowed,poolPair} from './expert-pool.mjs';

const MiB=2**20,margin=512*MiB,ipcBytes=16*MiB;
const integer=(v,lo,hi)=>Number.isSafeInteger(v)&&v>=lo&&v<=hi;
const positive=n=>Number.isFinite(n)&&n>0&&n<=1e6;
const keys=(v,names)=>v&&typeof v==='object'&&!Array.isArray(v)&&
  Object.keys(v).length===names.length&&names.every(k=>Object.hasOwn(v,k));
const requireExact=(ok,why)=>{if(!ok) throw Error('Invalid exact expert placement: '+why);};
const device=(s,id)=>s+'/'+id;
const sum=xs=>xs.reduce((a,b)=>a+b,0);
const units=1e6;
// Bound the local native launch text before promising a layout. Reserve
// room for the digest header and one block/backend/PCI prefix per record.
// Include a separator for every ID, even the last one on a line.
const maxText=30000,header=180,prefix=44;
const idBytes=ids=>ids.reduce((n,id)=>n+(id<10?2:id<100?3:4),0);
export function exactExpertBytes(model) {
  if(model==='nano') return 2*768*4096*17/32;
  if(model==='flash') return 2*1536*7168*17/32;
  throw Error('Unknown exact expert model');
}

function bytesOf(text,n) {
  requireExact(typeof text==='string'&&text.length===4*Math.ceil(n/3),'malformed cost data');
  const bytes=Buffer.from(text,'base64');
  requireExact(bytes.length===n&&bytes.toString('base64')===text,'malformed cost data');
  return bytes;
}
// A missing phase in an older trace falls back to unmarked inference,
// then to the available observations. Never weight verification by prompt length.
export function phaseWeights(shapes,phase) {
  const tag=[phase,'inference'].find(t=>shapes.some(s=>s.phase===t));
  const counts=shapes.map(s=>!tag||s.phase===tag?s.count:0),total=sum(counts);
  return counts.map(n=>n/total);
}

const decoded=new WeakMap();
function unpack(b,shapes) {
  const widths=shapes?.map(s=>s.rows)??[0],key=widths.join(',');
  const cached=decoded.get(b);
  if(cached&&cached.key===key&&cached.tiles===b.tiles&&cached.usage===b.usage) return cached.value;
  const packed=bytesOf(b.tiles,256);
  let use;
  if(!shapes) use=bytesOf(b.usage,128);
  else {
    const n=128*widths.length;
    requireExact(typeof b.usage==='string'&&b.usage.length<=4*Math.ceil((n+128)/3),'malformed width data');
    const data=Buffer.from(b.usage,'base64');
    requireExact(data.toString('base64')===b.usage,'malformed width data');
    let result;
    try {result=inflateRawSync(data,{maxOutputLength:n,info:true});} catch {requireExact(false,'invalid width data');}
    requireExact(result.buffer.length===n&&result.engine.bytesWritten===data.length,'invalid width data');
    use=result.buffer;
  }
  const groups=Array.from({length:16},(_,i)=>({ids:[],
    jobs:widths.map((_,k)=>use.readUInt32LE(128*k+8*i)/units),
    distinct:widths.map((_,k)=>use.readUInt32LE(128*k+8*i+4)/units)}));
  for(let i=0;i<512;i++) groups[(packed[i>>1]>>((i&1)*4))&15].ids.push(i);
  const jobs=widths.map((_,k)=>sum(groups.map(x=>x.jobs[k])));
  const distinct=widths.map((_,k)=>sum(groups.map(x=>x.distinct[k])));
  for(const [k,rows] of widths.entries()) {
    requireExact(groups.every(g=>g.ids.length===32&&g.distinct[k]<=g.jobs[k]&&g.distinct[k]<=32&&
      (!rows||g.jobs[k]<=rows*g.distinct[k]+1e-5))&&jobs[k]>=9.99999&&jobs[k]<=160.00001&&
      (!rows||Math.abs(jobs[k]-10*rows)<=1e-5)&&distinct[k]>=9.99999&&distinct[k]<=jobs[k]+1e-5,'invalid group counts');
  }
  const value={groups,jobs,distinct};
  decoded.set(b,{key,tiles:b.tiles,usage:b.usage,value});
  return value;
}
function fixedLoad(m,shapes) {
  const jobs=shapes?m.jobs:[m.jobs],distinct=shapes?m.distinct:[m.distinct];
  const n=shapes?.length??1;
  requireExact(Array.isArray(jobs)&&Array.isArray(distinct)&&jobs.length===n&&distinct.length===n,'fixed widths');
  for(let k=0;k<n;k++) requireExact(Number.isFinite(jobs[k])&&Number.isFinite(distinct[k])&&
    jobs[k]>=distinct[k]-1e-8&&distinct[k]>=0&&distinct[k]<=m.ids.length+1e-8&&
    (!shapes||jobs[k]<=shapes[k].rows*distinct[k]+1e-8),'fixed group');
  return {ids:m.ids,jobs,distinct};
}

// Every Flash site reconstructs the same map. Validate all nested input
// before evaluating costs, including maps from a remote coordinator.
export function validateExact(x,model,cards) {
  const count=model==='flash'?36:28;
  const fields=['version','maxHelpers','maxExperts','rates','edges','blocks','fixed'];
  if(x?.version===2) {
    fields.push('shapes');
    requireExact(Array.isArray(x.shapes)&&integer(x.shapes.length,2,48),'shapes');
    const seen=new Set();
    for(const s of x.shapes) {
      requireExact(keys(s,['phase','rows','count'])&&['verify','prefill','inference'].includes(s.phase)&&
        integer(s.rows,1,16)&&integer(s.count,1,Number.MAX_SAFE_INTEGER)&&!seen.has(s.phase+'/'+s.rows),'shape');
      seen.add(s.phase+'/'+s.rows);
    }
  }
  requireExact(keys(x,fields)&&(x.version===1||x.version===2)&&integer(x.maxHelpers,1,count-1)&&integer(x.maxExperts,1,480)&&
    Array.isArray(x.rates)&&x.rates.length===cards.length&&Array.isArray(x.edges)&&x.edges.length<=512&&
    Array.isArray(x.blocks)&&integer(x.blocks.length,1,count)&&Array.isArray(x.fixed)&&x.fixed.length<=count*x.maxHelpers,'policy');
  for(const r of x.rates) requireExact(Array.isArray(r)&&r.length===2&&positive(r[0])&&positive(r[1]),'card rates');
  const links=new Set(),blocks=new Map();
  for(const edge of x.edges) {
    requireExact(Array.isArray(edge)&&edge.length===4,'link');
    const [i,j,latency,bandwidth]=edge;
    requireExact(integer(i,0,cards.length-1)&&integer(j,0,cards.length-1)&&i!==j&&cards[i].site===cards[j].site&&
      !links.has(i+'/'+j)&&(latency===0||positive(latency))&&positive(bandwidth),'directed link');
    links.add(i+'/'+j);
  }
  for(const b of x.blocks) {
    requireExact(keys(b,['layer','tiles','usage'])&&integer(b.layer,1,count)&&!blocks.has(b.layer),'layer');
    blocks.set(b.layer,unpack(b,x.shapes));
  }
  const owners=new Map(),targets=new Map();
  for(const m of x.fixed) {
    requireExact(keys(m,['site','from','to','layer','ids','jobs','distinct'])&&blocks.has(m.layer)&&
      Array.isArray(m.ids)&&integer(m.ids.length,1,x.maxExperts),'fixed group');
    const load=fixedLoad(m,x.shapes);
    const index=id=>cards.findIndex(c=>c.site===m.site&&c.id===id);
    const i=index(m.from),j=index(m.to);
    requireExact(links.has(i+'/'+j),'missing fixed link');
    if(!owners.has(m.layer)) owners.set(m.layer,{i,ids:new Set(),helpers:new Set(),jobs:load.jobs.map(()=>0),distinct:load.jobs.map(()=>0)});
    const o=owners.get(m.layer),b=blocks.get(m.layer);
    requireExact(o.i===i&&!o.helpers.has(j),'ambiguous owner or helper');
    o.helpers.add(j);
    if(!targets.has(i)) targets.set(i,new Set());
    targets.get(i).add(j);
    for(const [k,id] of m.ids.entries()) {
      requireExact(integer(id,0,511)&&(!k||m.ids[k-1]<id)&&!o.ids.has(id),'duplicate or unordered ID');
      o.ids.add(id);
    }
    for(let k=0;k<b.jobs.length;k++) {
      o.jobs[k]+=load.jobs[k];o.distinct[k]+=load.distinct[k];
      requireExact(o.ids.size<=x.maxExperts&&targets.get(i).size<=x.maxHelpers&&o.jobs[k]<=b.jobs[k]+1e-5&&
        o.distinct[k]<=b.distinct[k]+1e-5,'fixed assignments exceed policy');
    }
  }
}

// Models owner work and each helper queue as parallel; host transfers
// contend. Batch presence sums bound the chance of needing a helper.
// Never use the suffix histogram for a different set of experts.
export function exactLayout(options) {
  // The R9700 lab saw a queue cliff with several processes on a device.
  // Avoid creating a second owner for a HIP helper. If that prevents a
  // memory fit, allow sharing for capacity but prefer a new helper. Greedy
  // relief can consume the only helper reachable by a later owner. Retain
  // the original unrestricted capacity retry as a last resort.
  const trial=placeExact(options,'avoid');
  if(!trial?.retrySharedHip) return trial;
  const preferred=placeExact(options,'prefer');
  return preferred.fits?preferred:placeExact(options,'capacity');
}
function placeExact({model,cards,plan,partial=false,diagnostics=false},hip) {
  const x=plan?.exact;
  if(!x) return;
  const failed={fits:false};
  const hipDiagnostics=diagnostics===true?{blockedOwners:0,bestSingleSavingUs:0}:undefined;
  const bytes=exactExpertBytes(model),latent=model==='nano'?768:1536;
  const ids=new Map(plan.cards.map((c,i)=>[device(c.site,c.id),i]));
  const idx=cards.map(d=>ids.get(device(d.site,d.id)));
  if(idx.some(i=>i===undefined)||new Set(idx).size!==cards.length||cards.some(c=>!Number.isSafeInteger(c.spareBytes))) return failed;
  const available=new Map(idx.map((v,k)=>[v,k])),links=cards.map(()=>new Map());
  for(const [a,b,latency,bandwidth] of x.edges) {
    const i=available.get(a),j=available.get(b);
    if(i===undefined||j===undefined) continue;
    const from=cards[i],to=cards[j];
    if(from.site!==to.site||!poolPair(from.worker,to.worker)||!poolAllowed(from.worker,to.worker,plan.inexact)||
      from.expertIpc===false||to.expertIpc===false||
      from.worker.expertIpc===false||to.worker.expertIpc===false||
      model==='nano'&&(!from.nanoSplit||!to.nanoSplit)) continue;
    links[i].set(j,{latency,bandwidth});
  }
  const blocks=new Map(x.blocks.map(b=>[b.layer,unpack(b,x.shapes)]));
  const work=(i,distinct,jobs)=>{
    const [bw,tops]=x.rates[idx[i]];
    return Math.max(distinct*bytes/(1000*bw),jobs*bytes*(64/17)/(1e6*tops));
  };
  const shapes=x.shapes??[{phase:'inference',count:1}];
  const gen=phaseWeights(shapes,'verify'),prompt=phaseWeights(shapes,'prefill');
  const rates=idx.map(i=>plan.cards[i]),batch=rates.map(c=>c.prefillUs??c.us);
  // Keep queue occupancy separate from owner elapsed time. A helper can
  // serve several owners and can itself delegate some of its own work.
  const service=cards.map((c,i)=>sum(batch[i].slice(c.firstLayer-1,c.lastLayer))+
    (c.firstLayer<=c.lastLayer?rates[i].prefillFixedUs??0:0));
  const elapsed=service.map((us,i)=>{
    const a=rates[i-1],b=rates[i];
    const link=a?.site===b.site&&plan.links?.find(l=>l.site===b.site&&l.from===a.id&&l.to===b.id);
    return us+(link?.prefillUs??link?.us??0);
  });
  function price(i,layer,b,groups) {
    const result={serial:0,prefill:0,retained:0,helpers:new Map()};
    if(!groups.size) return result;
    for(let k=0;k<shapes.length;k++) {
      let jobs=b.jobs[k],reads=b.distinct[k],helper=0,transfer=0,slowest=Infinity;
      for(const [j,p] of groups) {
        const {latency,bandwidth}=links[i].get(j);
        jobs-=p.jobs[k];reads-=p.distinct[k];
        const use=work(j,p.distinct[k],p.jobs[k]);
        result.helpers.set(j,(result.helpers.get(j)??0)+prompt[k]*use);
        helper=Math.max(helper,use);
        transfer+=Math.min(1,p.distinct[k])*latency+4*p.jobs[k]*(3*latent+2)/(1000*bandwidth);
        slowest=Math.min(slowest,bandwidth);
      }
      transfer+=4*(b.jobs[k]/10)*(latent+10)/(1000*slowest);
      const own=work(i,Math.max(0,reads),Math.max(0,jobs)),before=work(i,b.distinct[k],b.jobs[k]);
      // Which branch finishes last may change with width. Combine queues
      // before averaging, and charge the common staging copy just once.
      const delta=Math.max(own,helper)+transfer-before;
      result.serial+=gen[k]*delta;
      result.prefill+=prompt[k]*delta;
      result.retained+=prompt[k]*(own-before);
    }
    result.serial=Math.max(1-rates[i].us[layer-1],Math.round(result.serial));
    result.prefill=Math.max(1-batch[i][layer-1],Math.round(result.prefill));
    result.retained=Math.max(-batch[i][layer-1],result.retained);
    return result;
  }
  const zeros=()=>cards.map(()=>0),deltas=zeros(),ipc=zeros(),costUs=zeros(),prefillUs=zeros(),serviceDeltaUs=zeros();
  const peak=()=>Math.max(...cards.map((_,i)=>Math.max(elapsed[i]+prefillUs[i],service[i]+Math.round(serviceDeltaUs[i]))));
  const empty=()=>({jobs:shapes.map(()=>0),distinct:shapes.map(()=>0)});
  function accumulate(group,p) {
    for(let k=0;k<shapes.length;k++) {
      group.jobs[k]+=p.jobs[k];
      group.distinct[k]+=p.distinct[k];
    }
  }
  const owned=cards.map(()=>new Map()),partners=cards.map(()=>new Set());
  const text=cards.map(()=>header);
  const room=i=>cards[i].spareBytes-deltas[i]-ipc[i]-(ipc[i]?margin:0);
  const add=(i,j,layer,p)=>{
    const bank=owned[i].get(layer)??new Map();
    const charge=(bank.has(j)?0:prefix)+idBytes(p.ids);
    if(text[i]+charge>maxText) return false;
    if(!partners[i].has(j)) {
      if(partners[i].size>=x.maxHelpers) return false;
      ipc[i]+=ipcBytes;ipc[j]+=ipcBytes;
      partners[i].add(j);
    }
    const block=blocks.get(layer),prior=price(i,layer,block,bank);
    const group=bank.get(j)??{ids:[],...empty()};
    group.ids.push(...p.ids);
    accumulate(group,p);
    bank.set(j,group);owned[i].set(layer,bank);
    const after=price(i,layer,block,bank);
    if(![after.serial,after.prefill].every(n=>Number.isSafeInteger(n)&&Math.abs(n)<=600000000)) return false;
    costUs[i]+=after.serial-prior.serial;
    prefillUs[i]+=after.prefill-prior.prefill;
    serviceDeltaUs[i]+=after.retained-prior.retained;
    serviceDeltaUs[j]+=after.helpers.get(j)-(prior.helpers.get(j)??0);
    text[i]+=charge;
    deltas[i]-=p.ids.length*bytes;deltas[j]+=p.ids.length*bytes;
    return true;
  };
  if(x.fixed.length) {
    for(const m of x.fixed) {
      if(partial&&!cards.some(c=>c.site===m.site)) continue;
      const i=cards.findIndex(c=>c.site===m.site&&c.id===m.from),j=cards.findIndex(c=>c.site===m.site&&c.id===m.to);
      if(i>=0&&j>=0&&poolPair(cards[i].worker,cards[j].worker)&&!poolAllowed(cards[i].worker,cards[j].worker,plan.inexact))
        throw Error('Fixed mixed expert kernels require inexact:true in resident pricing');
      if(i<0||!links[i].has(j)||cards[i].firstLayer>m.layer||cards[i].lastLayer<m.layer||!add(i,j,m.layer,fixedLoad(m,x.shapes))) return failed;
    }
  } else {
    // Resolve memory deficits before considering speed-only improvements.
    // Consider a range of tile counts per edge, including several layers
    // on the same pair. Re-evaluate contention after each allocation.
    const next=new Map(),blocked=hipDiagnostics&&new Set();
    let skippedHip=false;
    function choice(i,required,{minimum=0,via,credit=0,audit=false}={}) {
      let best,blockedSaving=0;
      // Earlier cuts can lower the bottleneck. Price each new owner
      // against the remaining prefill capacity, even on backends that
      // permit multiple owners of a helper.
      const limitUs=peak();
      for(const [layer,b] of blocks) {
        if(layer<cards[i].firstLayer||layer>cards[i].lastLayer) continue;
        const start=next.get(layer)??0,bank=owned[i].get(layer)??new Map(),prior=price(i,layer,b,bank);
        if((start+1)*32>x.maxExperts) continue;
        for(const j of links[i].keys()) {
          if(via!==undefined&&j!==via) continue;
          const fresh=!partners[i].has(j);
          if(fresh&&partners[i].size>=x.maxHelpers) continue;
          const shared=fresh&&cards[j].worker.backend==='hip'&&partners.some(targets=>targets.has(j));
          if(audit&&!shared) continue;
          if(shared&&(required?hip==='avoid':!audit)) {
            if(required) skippedHip=true;
            else blocked?.add(i);
            continue;
          }
          const extraOwners=Number(shared&&hip==='prefer');
          const free=room(j)+credit-(fresh?ipcBytes:0)-(ipc[j]?0:margin);
          const limit=Math.min(Math.floor(x.maxExperts/32)-start,Math.floor(free/(32*bytes)));
          if(limit<1) continue;
          const old=bank.get(j),rows=empty(),total=empty();
          if(old) accumulate(total,old);
          let length=text[i]+(old?0:prefix);
          const trial=new Map(bank);
          trial.set(j,total);
          for(let size=1;size<=limit;size++) {
            const t=b.groups[start+size-1];
            length+=idBytes(t.ids);
            if(length>maxText) break;
            accumulate(rows,t);accumulate(total,t);
            const after=price(i,layer,b,trial),us=after.serial-prior.serial;
            if(!required&&us>=0) continue;
            const incoming=after.helpers.get(j)-(prior.helpers.get(j)??0);
            const helperUs=service[j]+Math.round(serviceDeltaUs[j]+incoming);
            const projected=Math.max(elapsed[i]+prefillUs[i]+after.prefill-prior.prefill,helperUs);
            if(!required&&projected>limitUs) continue;
            const relief=size*32*bytes-(fresh?ipcBytes:0);
            const need=minimum||-room(i)+(ipc[i]?0:margin);
            if(relief<minimum||!required&&relief<need) continue;
            if(audit) {
              blockedSaving=Math.max(blockedSaving,-us);
              continue;
            }
            // A saturated helper is still valid for mandatory VRAM relief.
            // Penalize a new throughput bottleneck only while ranking cuts.
            const penalty=us+Math.max(0,projected-limitUs);
            const score=required&&penalty>=0?penalty/Math.min(need,relief):penalty;
            // At equal cost and tile count leave headroom on busy helpers.
            // Their work is already included in the owner's serial time.
            if(!best||extraOwners<best.extraOwners||extraOwners===best.extraOwners&&
              (score<best.score||score===best.score&&(size<best.size||size===best.size&&helperUs<best.helperUs)))
              best={extraOwners,score,size,helperUs,j,layer,start,relief,jobs:[...rows.jobs],distinct:[...rows.distinct]};
          }
        }
      }
      if(blockedSaving) {
        hipDiagnostics.blockedOwners++;
        hipDiagnostics.bestSingleSavingUs=Math.max(hipDiagnostics.bestSingleSavingUs,blockedSaving);
      }
      return best;
    }
    function apply(i,best) {
      const {j,layer,start,size,jobs,distinct}=best;
      next.set(layer,start+size);
      const ids=blocks.get(layer).groups.slice(start,start+size).flatMap(t=>t.ids);
      return add(i,j,layer,{ids,jobs,distinct});
    }
    // One extra hop, only after direct placement stalls. For A -> B,
    // move B's own experts to C if that makes room for at least one
    // more tile on B. There is no recursion, and each accepted choice
    // consumes a new tile. C cannot be A because A is over budget.
    function makeRoom(i) {
      let best;
      for(const j of links[i].keys()) {
        const fresh=!partners[i].has(j);
        if(fresh&&partners[i].size>=x.maxHelpers) continue;
        const minimum=32*bytes+(fresh?ipcBytes:0)+(ipc[j]?0:margin)-room(j);
        if(minimum<=0) continue;
        const move=choice(j,true,{minimum});
        if(!move) continue;
        const incoming=choice(i,true,{via:j,credit:move.relief});
        if(!incoming) continue;
        const score=move.score+incoming.score,extraOwners=move.extraOwners+incoming.extraOwners;
        if(!best||extraOwners<best.extraOwners||extraOwners===best.extraOwners&&score<best.score)
          best={extraOwners,score,j,move,incoming};
      }
      return best;
    }
    const order=cards.map((_,i)=>i).sort((a,b)=>room(a)-room(b)||a-b);
    for(const i of order) while(room(i)<0) {
      const move=choice(i,true);
      const via=(!move||move.extraOwners)&&makeRoom(i);
      const placed=via&&(!move||via.extraOwners<move.extraOwners)?
        apply(via.j,via.move)&&apply(i,via.incoming):move&&apply(i,move);
      if(!placed) return skippedHip&&hip==='avoid'?{retrySharedHip:true}:failed;
    }
    // Optional generation gains may use spare prefill capacity, but
    // cannot unwind a previous cut's reduction in the pipeline period.
    for(const i of order) {
      let move;
      while((move=choice(i,false))) if(!apply(i,move)) return failed;
    }
    // Later cuts can consume the headroom that would have allowed a
    // second HIP owner. Reprice skipped candidates on the final layout.
    // Report the largest single saving, never a sum of alternatives.
    if(blocked) for(const i of blocked) choice(i,false,{audit:true});
  }
  if(cards.some((_,i)=>room(i)<0)) return failed;
  const moves=[];
  for(const [i,layers] of owned.entries()) for(const [layer,groups] of layers) {
    for(const [j,p] of groups) moves.push({site:cards[i].site,from:cards[i].id,to:cards[j].id,layer,
      ...kernelPolicy(cards[i].worker,cards[j].worker,plan.inexact),
      ids:p.ids.sort((a,b)=>a-b),experts:p.ids.length,bytes:bytes*p.ids.length});
  }
  for(const field of [costUs,prefillUs,serviceDeltaUs])
    if(field.some(us=>!Number.isFinite(us)||Math.abs(us)>600000000*blocks.size)) return failed;
  return {fits:true,moves,deltas,ipc,costUs,prefillUs,serviceDeltaUs:serviceDeltaUs.map(v=>Math.round(v)||0),
    ...(hipDiagnostics&&{hipDiagnostics})};
}
