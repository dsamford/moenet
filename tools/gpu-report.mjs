// One report per request, the same on every site. Combine the parts, print a
// report and compare two. The parts come from runtime/wan/run-report.mjs.
import {randomBytes} from 'node:crypto';
import fs,{open,readdir,writeFile,mkdir} from 'node:fs/promises';
import {setTimeout as delay} from 'node:timers/promises';
import {join} from 'node:path';
import {pathToFileURL} from 'node:url';
import {parseArgs} from 'node:util';
import {maxGpuDraft} from '../runtime/wan/context.mjs';
import {reportedFormats,wireSize} from '../runtime/wan/link-format.mjs';
import {linkName,reasonText} from '../runtime/wan/link-class.mjs';
import {phaseSamples} from '../runtime/wan/phase-samples.mjs';
import {phaseRates} from '../runtime/wan/phase-costs.mjs';
import {finishExperts,saveExperts,shareExpertCounts} from './expert-report.mjs';
import {RunRecorder,aheadStates,checkParts,checkPart,maxReportBytes,maxSites,p99,readParts,reportKind,reportWorkerSlots,round,spread} from '../runtime/wan/run-report.mjs';

const sum=values=>values.reduce((s,x)=>s+x,0);
const mean=values=>values.length?round(sum(values)/values.length):null;
const group=(items,key)=>Map.groupBy?Map.groupBy(items,key):items.reduce((m,x)=>{
  const k=key(x);
  return m.set(k,[...(m.get(k)??[]),x]);
},new Map());

// Column tables back to one object per batch or round.
function records(table) {
  if(!table) return [];
  const names=Object.keys(table.columns),length=table.columns[names[0]]?.length??0;
  return Array.from({length},(_,i)=>Object.fromEntries(names.map(n=>[n,table.columns[n][i]])));
}

// Preserve original column positions when a late worker omits all of
// its samples. Filtering a middle slot would attribute the next card's
// timings to the wrong device. Older reports can omit all extra slots.
function slotted(part) {
  const columns=part.batches?.columns;
  let end=part.gpus.length;
  while(end>reportWorkerSlots&&!['service','gpu','idle','queue','join'].some(k=>columns?.[k+(end-1)+'Ms'])) end--;
  return part.gpus.slice(0,end);
}

// A Flash worker never learns the length of the prompt. The coordinator's part has it.
// Only the coordinator knows the length of an own prompt. The other sites know
// the size of the session, which can be larger.
function batchesOf(part,promptTokens=part.options?.promptTokens) {
  const rows=records(part.batches),workers=slotted(part);
  return rows.map((b,i)=>({...b,output:promptTokens!==null&&promptTokens!==undefined&&b.pos>=promptTokens,
    changed:i>0?b.rows!==rows[i-1].rows:null,
    workers:workers.map((g,k)=>({index:g.index,idle:b['idle'+k+'Ms']??null,queue:b['queue'+k+'Ms']??null,
      service:b['service'+k+'Ms']??null,gpu:b['gpu'+k+'Ms']??null}))}));
}

function workerTimes(batches,k) {
  const key='join'+k;
  // A joined execution repeats its width on each wire frame. Its segment
  // GPU time is a share, and waiting on earlier frames can inflate service.
  // Preserve the wire timeline while keeping these out of single-frame stats.
  const invalid=batches.some(b=>b[key+'Invalid']);
  const of=(items,key)=>spread(items.map(b=>b.workers[k][key]??NaN));
  const phase=items=>{
    if(!items.length) return null;
    const single=items.filter(b=>b[key+'Rows']!=null?b[key+'Rows']===b.rows:b.output||!invalid);
    const filtered=single.length!==items.length;
    const first=items[0],last=items.at(-1),busy=sum(items.map(b=>b.workers[k].service??0));
    // Downstream GPUs start later than batch arrival. Measure utilization
    // on each GPU's own pipe timeline when the whole phase was sampled.
    const contiguous=items.every((b,i)=>Number.isFinite(b.workers[k].service)&&
      (!i||b.seq===items[i-1].seq+1&&Number.isFinite(b.workers[k].idle)));
    const elapsed=contiguous?busy+sum(items.slice(1).map(b=>b.workers[k].idle)):
      last.startMs-first.startMs+(last.workers[k].service??0);
    return {batches:items.length,...(filtered&&{singleFrames:single.length}),gpuMs:of(single,'gpu'),
      pipeMs:spread(single.map(b=>b.workers[k].gpu===null||b.workers[k].service===null?NaN:b.workers[k].service-b.workers[k].gpu)),
      queueMs:of(items,'queue'),idleMs:of(items,'idle'),busyPercent:!filtered&&elapsed>0?round(Math.min(100,100*busy/elapsed),1):null,
      byRows:[...group(single,b=>b.rows)].sort(([a],[b])=>a-b).map(([rows,list])=>({rows,gpuMs:of(list,'gpu'),
        // A row count that differs from the batch before can cost extra time.
        unchangedMs:of(list.filter(b=>b.changed===false),'gpu'),changedMs:of(list.filter(b=>b.changed),'gpu')}))};
  };
  const promptFrames=batches.filter(b=>!b.output),prompt=phase(promptFrames);
  // Count a native execution once, even when it spans several wire frames.
  // A remote Flash report may learn the prompt boundary only at this point.
  const last=promptFrames.at(-1);
  const heads=promptFrames.filter(b=>b[key+'Seq']===b.seq&&b.pos+b[key+'Rows']<=last.pos+last.rows);
  if(heads.length) prompt.joined=[...group(heads,b=>b[key+'Rows'])].sort(([a],[b])=>a-b)
    .map(([rows,list])=>({rows,groups:list.length,gpuMs:spread(list.map(b=>b[key+'Ms'])),
      serviceMs:spread(list.map(b=>b[key+'ServiceMs'])),waitMs:spread(list.map(b=>b[key+'WaitMs'])),
      queuedMs:spread(list.map(b=>b[key+'QueuedMs']))}));
  return {prompt,output:phase(batches.filter(b=>b.output))};
}

// Split a round into parts that add up. Every part is a difference on one
// clock: the wait for the other sites, less the time each says it held the
// batch, is what the links and the operating systems took, both ways together.
function roundParts(step,batch,held) {
  const know=(...v)=>v.every(Number.isFinite);
  const {ms,draftMs,targetMs,commitMs,headMs,submitMs,waitMs,tailMs,syncMs,hashMs}=step;
  if(!know(ms,draftMs,targetMs,commitMs)) return null;
  const parts={drafting:draftMs};
  const local=batch?.workers??[];
  const away=know(batch?.localMs,batch?.writeMs,batch?.replyMs)?batch.localMs+batch.writeMs+batch.replyMs+(batch.checkMs??0):null;
  if(away!==null) {
    const gpu=sum(local.map(w=>w.gpu??0));
    parts['coordinator GPU worker']=gpu;
    parts['its pipe and queue']=batch.localMs-gpu;
    if(held.every(Boolean)&&held.length) {
      for(const h of held) {
        for(const w of h.workers) parts['worker W'+w.index]=w.gpu??w.service;
        const known=sum(h.workers.map(w=>w.gpu??w.service));
        parts['pipes and queues, site '+h.site]=h.heldMs-known;
      }
      parts.links=batch.writeMs+batch.replyMs-sum(held.map(h=>h.heldMs));
      parts['checking replies']=batch.checkMs??0;
    } else parts['links and other sites']=batch.writeMs+batch.replyMs+(batch.checkMs??0);
  }
  if(know(headMs,submitMs,waitMs,tailMs)) {
    parts['first blocks']=headMs;
    parts['last blocks and head']=tailMs;
    if(away!==null) parts['decoder pipe']=submitMs+waitMs-away;
    else parts['routed layers']=submitMs+waitMs;
    parts['rest of the target pass']=targetMs-headMs-submitMs-waitMs-tailMs;
  } else parts['first and last blocks, head, pipe']=targetMs-(away??0);
  if(know(syncMs)) {
    parts['MTP sync']=syncMs;
    parts.rollback=commitMs-syncMs;
  } else parts['MTP sync and rollback']=commitMs;
  const rest=ms-draftMs-targetMs-commitMs;
  if(know(hashMs)) {
    parts['token choice']=rest-hashMs;
    parts['output hashes']=hashMs;
  } else parts['token choice and hashes']=rest;
  return parts;
}

// Everything a request waited for at least this long is listed by itself.
export const pauseMs=1000;
const largest=(parts,limit=0)=>[...parts].filter(([,ms])=>ms>limit).sort((a,b)=>b[1]-a[1]);

// A pause is a time in which no batch came back to the coordinator. Its own clock
// gives the start and the length. The intervals of the batch that ended it, on the
// clocks of all sites, say what everyone waited for.
function pausesOf(main,batches,steps,held) {
  const out=[],seen=new Set();
  let before=0,waited;
  for(const b of batches) {
    const {localMs,writeMs,replyMs,startMs}=b;
    const isNew=!seen.has(b.rows);
    seen.add(b.rows);
    if(![localMs,writeMs,replyMs,startMs].every(Number.isFinite)) return out;
    const end=startMs+localMs+writeMs+replyMs+(b.checkMs??0),length=end-before;
    // The bounded recorder keeps the start and end of a long request. The
    // time between nonconsecutive rows includes unobserved replies.
    const consecutive=waited?b.seq===waited.seq+1:!main.batches.omitted||b.seq===1;
    if(consecutive&&length>=pauseMs) {
      // From the end back, as long as the pause reaches.
      let left=length;
      const parts=new Map(),add=(name,ms)=>{
        const part=Math.min(left,Math.max(0,ms??0));
        left-=part;
        if(part>0) parts.set(name,(parts.get(name)??0)+part);
      };
      const away=held(b.seq),links=writeMs+replyMs-sum(away.map(h=>h?.heldMs??0)),known=away.length&&away.every(Boolean);
      const stage=w=>{
        if(w.gpu===null) add('W'+w.index,w.service);
        else {
          add('pipe of W'+w.index,w.service-w.gpu);
          add('W'+w.index,w.gpu);
        }
        add('queue of W'+w.index,w.queue);
      };
      add('checking replies',b.checkMs);
      if(known) {
        // Nobody can tell the two directions apart without a common clock.
        add('links',links/2);
        for(const h of away.toReversed()) {
          const inside=sum(h.workers.map(w=>(w.queue??0)+(w.service??0)));
          add('reply queue of site '+h.site,h.heldMs-inside);
          for(const w of h.workers.toReversed()) stage(w);
        }
        add('links',links/2);
      } else add('links and other sites',writeMs+replyMs);
      for(const w of b.workers.toReversed()) stage(w);
      // The rest is before this batch: the decoder had not sent it yet.
      if(left>0) {
        const step=steps.get(b.seq),prior=steps.get(b.seq-1);
        const own=[['drafting',step?.draftMs],['first blocks',step?.headMs],['last blocks and head',prior?.tailMs],['MTP sync',prior?.syncMs],
          ['rollback',(prior?.commitMs??0)-(prior?.syncMs??0)],['token choice and hashes',prior?prior.ms-prior.draftMs-prior.targetMs-prior.commitMs:0]]
          .filter(([,ms])=>ms>0);
        for(const [name,ms] of largest(own)) add('decoder, '+name,ms);
        add(b.output&&!prior?'decoder, first token and MTP sync after the prompt':b.output?'decoder, other':'decoder',left);
      }
      const [[name,ms],...rest]=largest(parts);
      out.push({atMs:round(before),ms:round(length),seq:b.seq,pos:b.pos,rows:b.rows,output:b.output,firstWithRows:isNew,
        waitedFor:name,waitedMs:round(ms),also:rest.filter(([,x])=>x>=.1*length).slice(0,3).map(([k,x])=>({name:k,ms:round(x)}))});
    }
    before=Math.max(before,end);
    waited=b;
  }
  return out;
}
// Without the coordinator's part, a site only knows its own cards and how long
// nothing came in.
function ownPauses(batches) {
  const out=[],seen=new Set();
  let before,previous;
  for(const b of batches) {
    const isNew=!seen.has(b.rows);
    seen.add(b.rows);
    if(!Number.isFinite(b.startMs)||!Number.isFinite(b.heldMs)) return out;
    const note=(atMs,ms,waitedFor)=>out.push({atMs:round(atMs),ms:round(ms),seq:b.seq,pos:b.pos,rows:b.rows,output:b.output,firstWithRows:isNew,waitedFor,waitedMs:round(ms),also:[]});
    if(before!==undefined&&b.seq===previous+1&&b.startMs-before>=pauseMs) note(before,b.startMs-before,'the coordinator or the link');
    let at=b.startMs;
    for(const w of b.workers) {
      at+=w.queue??0;
      if(w.service>=pauseMs) note(at,w.service,'W'+w.index);
      at+=w.service??0;
    }
    before=b.startMs+b.heldMs;
    previous=b.seq;
  }
  return out;
}
// A failed request can end long after its last batch.
function lastPause(part,batches,pauses) {
  const b=batches.at(-1);
  if(part.status==='ok'||part.status==='ended'||!part.started||!part.ended||!b) return;
  const end=b.startMs+(b.heldMs??((b.localMs??0)+(b.writeMs??0)+(b.replyMs??0))),ms=Date.parse(part.ended)-Date.parse(part.started)-end;
  if(ms>=pauseMs) pauses.push({atMs:round(end),ms:round(ms),seq:null,pos:null,rows:null,output:null,firstWithRows:null,waitedFor:'a batch that never came back, until the request failed',waitedMs:round(ms),also:[]});
}

const meanParts=list=>{
  const names=[...new Set(list.flatMap(p=>Object.keys(p)))];
  return Object.fromEntries(names.map(n=>[n,mean(list.map(p=>p[n]??0))]));
};

export function summarize(parts,missing=[]) {
  const main=parts.find(p=>p.role==='coordinator');
  const tables=new Map(parts.map(p=>[p.site,batchesOf(p,main?.options?.promptTokens??p.options?.promptTokens)]));
  const workers=parts.flatMap(p=>slotted(p).map((g,k)=>({index:g.index,site:p.site,...workerTimes(tables.get(p.site),k)})))
    .sort((a,b)=>a.index-b.index);
  if(!main) {
    const pauses=ownPauses(tables.get(parts[0].site));
    lastPause(parts[0],tables.get(parts[0].site),pauses);
    return {speed:null,rounds:null,workers,link:null,pauses};
  }
  // A missing site, dropped table or absent batch leaves the network and
  // remote work inseparable, even on a direct worker-to-worker edge.
  const batches=tables.get(main.site),others=[...parts.filter(p=>p!==main),...missing];
  const bySeq=others.map(p=>({site:p.site,at:new Map(tables.get(p.site)?.map(b=>[b.seq,b]))}));
  const heldFor=seq=>bySeq.map(({site,at})=>{
    const b=at.get(seq);
    return Number.isFinite(b?.heldMs)?{site,heldMs:b.heldMs,workers:b.workers}:null;
  });
  const {promptTokens,rows:tile}=main.options??{},r=main.result;
  const rate=(n,ms)=>n>0&&ms>0?round(n*1000/ms,1):null;
  // Between a tenth and nine tenths of the prompt, without start and end.
  const prompt=batches.filter(b=>!b.output),a=prompt[Math.floor(prompt.length*.1)],z=prompt[Math.floor(prompt.length*.9)];
  const speed=r?{promptTokensPerSecond:rate(r.promptTokens,r.firstTokenMs),
    promptSteadyTokensPerSecond:a&&z&&z.pos>a.pos?rate(z.pos-a.pos,z.startMs-a.startMs):null,
    outputTokensPerSecond:Number.isFinite(r.firstTokenMs)?rate(r.outputTokens-1,r.wallMs-r.firstTokenMs):null,firstTokenMs:round(r.firstTokenMs)}:null;
  const steps=records(main.rounds);
  let rounds=null;
  const bySequence=new Map();
  // The final abandoned tail has no following round to charge it to.
  const thrown=r?.ahead?.discardedBatches??sum(steps.map(s=>s.discarded??0));
  if(steps.length) {
    const omitted=main.batches?.omitted??0,skipped=main.rounds.omitted,prefill=Math.ceil(promptTokens/tile);
    const joined=steps.map((s,i)=>{
      const batch=batches[(s.batch??prefill+skipped+i+1)-1-omitted];
      if(batch) bySequence.set(batch.seq,s);
      // A chained verification can use the next batch's first proposal.
      // Its actual width then equals draft, not draft+1.
      const sent=s.ahead!=null&&s.batch!=null;
      const same=batch?.output&&(batch.rows===s.draft+1||sent&&batch.rows===s.draft)?batch:undefined;
      return {...s,width:same?.rows??(sent?null:s.draft+1),changed:same?same.changed:null,at:same,overlap:(s.ahead??0)>0||(s.discarded??0)>0};
    });
    // Rounds sent ahead overlap. Their parts have no sum, so leave them out.
    const split=joined.filter(s=>!s.overlap).map(s=>({s,parts:roundParts(s,s.at,s.at?heldFor(s.at.seq):[])})).filter(x=>x.parts);
    const describe=list=>({rounds:list.length,ms:spread(list.map(s=>s.ms)),meanMs:mean(list.map(s=>s.ms)),
      tokensPerRound:mean(list.map(s=>s.committed)),tokensPerSecond:rate(sum(list.map(s=>s.committed)),sum(list.map(s=>s.ms)))});
    // Keep the allocation bounded even for callers that bypass checkPart.
    if(steps.some(s=>!Number.isInteger(s.draft)||s.draft<0||s.draft>maxGpuDraft)) throw Error('Invalid run report draft');
    const deepest=Math.max(...steps.map(s=>s.draft));
    rounds={...describe(joined),p99Ms:p99(joined.map(s=>s.ms)),
      acceptance:Array.from({length:deepest},(_,p)=>{
        const offered=steps.filter(s=>s.draft>p).length,accepted=steps.filter(s=>s.accepted>p).length;
        return {position:p+1,offered,accepted,rate:round(accepted/offered)};
      }),
      partsMs:split.length?meanParts(split.map(x=>x.parts)):null,partsRounds:split.length,partsMeanMs:mean(split.map(x=>x.s.ms)),
      byRows:[...group(joined.filter(s=>s.width!=null),s=>s.width)].sort(([x],[y])=>x-y).map(([rows,list])=>({rows,...describe(list),
        unchangedMs:spread(list.filter(s=>s.changed===false).map(s=>s.ms)),changedMs:spread(list.filter(s=>s.changed).map(s=>s.ms))})),
      ahead:steps.some(s=>s.ahead!==undefined&&s.ahead!==null)?
        {...Object.fromEntries(aheadStates.map((name,i)=>[name,steps.filter(s=>s.ahead===i).length])),batchesDiscarded:thrown}:null};
  }
  // Wait for all other sites less the time they held each batch.
  const transit=phase=>spread(batches.filter(b=>b.output===phase).map(b=>{
    const held=heldFor(b.seq);
    return held.length&&held.every(Boolean)?b.writeMs+b.replyMs-sum(held.map(h=>h.heldMs)):NaN;
  }));
  const pauses=pausesOf(main,batches,bySequence,heldFor);
  lastPause(main,batches,pauses);
  return {speed,rounds,workers,pauses,transitMs:{prompt:transit(false),output:transit(true)}};
}

const worst=parts=>['failed','stopped'].find(s=>parts.some(p=>p.status===s))??parts[0].status;
export function combineParts(parts,missing=[]) {
  const sites=[...parts].sort((a,b)=>a.site-b.site);
  const main=sites.find(p=>p.role==='coordinator')??sites[0];
  return {kind:reportKind,id:main.id,started:main.started,status:worst([main,...sites]),complete:!missing.length,missing,
    summary:summarize(sites,missing),
    // Every measured connection, for any number of sites in chain order.
    links:sites.flatMap(p=>p.links),
    sites:sites.map(({links:_,...p})=>p)};
}

// Validate a saved report by its parts and derive everything else again.
export function readReport(text) {
  if(typeof text!=='string'||Buffer.byteLength(text)>maxReportBytes) throw Error('Invalid run report size');
  const saved=JSON.parse(text);
  if(saved?.kind!==reportKind||!Array.isArray(saved.sites)||!saved.sites.length||saved.sites.length>maxSites||
    !Array.isArray(saved.links)||saved.links.length>maxSites*maxSites) throw Error('Expected a moenet run report');
  const sites=saved.sites.map(p=>({...p,links:saved.links.filter(l=>l?.from===p?.site)}));
  const {parts,missing}=checkParts(sites,saved.missing,{local:true});
  if(parts.reduce((n,p)=>n+p.links.length,0)!==saved.links.length) throw Error('Invalid run report links');
  return combineParts(parts,missing);
}

// A scanner or reader can briefly deny a Windows rename or unlink. Keep the
// pending report in place until the atomic replacement succeeds. Never fall
// back to overwriting another request's file or retry a name collision.
async function publishFile(operation,maxDelay=160) {
  for(let wait=10;;wait*=2) {
    try {return await operation();}
    catch(error) {
      if(wait>maxDelay||!['EBUSY','EACCES','EPERM'].includes(error.code)) throw error;
      await delay(wait);
    }
  }
}

// One complete prompt can calibrate an older native peer that sent no
// timings. Use service (GPU and local handoff), excluding queueing, WAN,
// speculative rounds and setup. Never mix units across the two sites.
export function promptLayerSample(report) {
  if(!report?.complete||report.status!=='ok'||report.sites?.length!==2) return;
  const {rows,promptTokens}=report.sites[0].options??{};
  const count=promptTokens/rows;
  if(![8,16].includes(rows)||!Number.isSafeInteger(count)||count<32) return;
  const devices=[];
  for(const [site,part] of report.sites.entries()) {
    const c=part.batches?.columns;
    if(part.site!==site||!c||part.batches.omitted||!part.gpus?.length||
       part.options?.rows!==rows||part.options?.promptTokens!==promptTokens||!c.seq||!c.rows||c.rows.length<count) return;
    for(let i=0;i<count;i++) {
      if(c.rows?.[i]!==rows||c.pos?.[i]!==i*rows||c.seq?.[i]!==report.sites[0].batches.columns.seq?.[i]) return;
    }
    for(const [k,g] of part.gpus.entries()) {
      // Only the phase-aware observer knows how to price combined batches.
      if(c['join'+k+'Seq']||c['join'+k+'Invalid']) return;
      const values=c['service'+k+'Ms']?.slice(0,count);
      if(g.index!==devices.length||!Number.isSafeInteger(g.layers)||g.layers<1||values?.length!==count||
         !values.every(x=>Number.isFinite(x)&&x>0&&x<600000)) return;
      devices.push({id:g.device,layers:g.layers,layerMs:spread(values).p50/g.layers});
    }
  }
  return {rows,devices};
}

// The recorder of a running site: writes its own part as soon as a request
// ends, and the combined report over it when the other parts arrive.
export class RunReporter extends RunRecorder {
  #pids=new Set();
  #sources=new Map();
  #localExperts;
  #phaseObserved=false;
  #received=[];
  #file;
  #part;
  constructor({dir,log=console.error,sites=2,peer=false,print=false,onPhaseSample,...options}) {
    super(options);
    // With `print` the finished report also goes to the log.
    Object.assign(this,{dir,log,sites,peer,print,onPhaseSample,waiting:false});
  }
  attach(sampler) {
    this.sampler?.close();
    this.sampler=sampler;
    sampler.pids=()=>[...this.#pids];
    if(this.open) sampler.begin();
  }
  process(pid) {if(Number.isSafeInteger(pid)) this.#pids.add(pid);}
  expertSource(index,source) {
    if(this.open&&this.gpus.has(index)) this.#sources.set(index,source);
  }
  begin(phase) {
    this.#sources.clear();
    this.#localExperts=undefined;
    this.#received=[];
    this.promptSample=undefined;
    this.phaseSample=undefined;
    this.#phaseObserved=false;
    if(this.role==='coordinator') this.id=randomBytes(8).toString('hex');
    super.begin(phase);
  }
  // An open request with its whole prompt, not a warm-up.
  get whole() {
    const {promptTokens,rows}=this.options;
    // The bounded trace evicts batches from the middle of long prompts.
    // Those rows still count at a resident boundary without a report frame.
    return this.open&&this.batches.length+this.omitted>=Math.ceil(promptTokens/rows);
  }
  // Position zero on a site that is not the coordinator: a new request, or the
  // first one after a warm-up, which is not a request of its own.
  async restart() {
    if(this.whole) await this.conclude('ended');
    this.begin();
  }
  async conclude(status,details={}) {
    await this.settle();
    const last=this.batches.at(-1);
    const at=details.at??(this.phase!=='request'||!last||!this.options.promptTokens?this.phase:last.pos<this.options.promptTokens?'prompt':'output');
    // A report must never end a run, so fall back to the bare facts.
    try {this.#part=this.finish(status,{...details,at});}
    catch(e) {
      this.log('Run report shortened. '+e.message);
      this.options={};this.gpus.clear();this.links.clear();this.software={};this.batches=[];
      this.#part=this.finish(status,{at});
    }
    for(const d of this.#part.dropped) this.log('Run report without '+leftOut(d));
    if(this.#sources.size) {
      try {
        this.#localExperts=await finishExperts(this.#sources,this.#part,details.finalPosition,shareExpertCounts());
        if(this.role==='worker'&&this.#localExperts) this.#part.expertTotals=this.#localExperts;
      } catch {this.log('Expert totals unavailable for this request.');}
      this.#sources.clear();
    }
    this.#file=undefined;
    await this.lacking(this.peer?'pending':'not-offered');
    return this.#part;
  }
  // This site's part, with the link times measured since it was concluded.
  part() {return checkPart({...this.#part,links:[...this.links.values()]});}
  // Says why the other parts are missing.
  async lacking(reason) {
    this.phaseSample=undefined;
    const missing=Array.from({length:this.sites},(_,site)=>site).filter(s=>s!==this.site).map(site=>({site,reason}));
    this.waiting=reason==='pending';
    await this.#write(combineParts([this.part()],missing));
  }
  async combine(body,received=[]) {
    // Contents only: the frame itself was complete.
    let read;
    try {
      // It must still describe this request and preserve our measurements.
      read=readParts(body,this.part());
      const {parts,missing}=read;
      if(!parts[0].id||!parts[0].started||parts.length+missing.length!==this.sites||
        [...parts,...missing].some(p=>p.site>=this.sites)) return this.lacking('invalid');
    } catch {return this.lacking('invalid');}
    this.waiting=false;
    const report=combineParts(read.parts,read.missing);
    if(this.role==='coordinator') {
      this.promptSample=promptLayerSample(report);
      this.#received=received;
      // Calibration is local and optional. A bad sample or an observer
      // failure cannot prevent publication of the report to the workers.
      this.phaseSample=undefined;
      try {
        this.phaseSample=phaseSamples(report);
        // Repeating a report exchange is still one request.
        if(this.phaseSample&&!this.#phaseObserved) {
          this.#phaseObserved=true;
          this.onPhaseSample?.(this.phaseSample);
        }
      } catch {this.log('Automatic phase calibration unavailable for this request.');}
    }
    await this.#write(report);
  }
  // A full disk or a removed folder must not end a run.
  async #write(report) {
    try {
      const stamp=report.started.replace(/[-:.]/g,'');
      const path=report.id?join(this.dir,'run-'+stamp+'-'+report.id+'.json'):
        this.#file??join(this.dir,'run-'+stamp+'-site'+this.site+randomBytes(8).toString('hex')+'.json');
      await mkdir(this.dir,{recursive:true,mode:0o700});
      const temp=path+'.'+randomBytes(4).toString('hex')+'.tmp';
      await writeFile(temp,JSON.stringify(report)+'\n',{mode:0o600,flag:'wx'});
      try {
        // Only replace a file we created for this request. A replayed id
        // and timestamp must never overwrite an earlier report.
        // Give an open pending file up to 2.55 s of retry delays. A long
        // scan must not leave only the incomplete copy on the coordinator.
        if(path===this.#file) await publishFile(()=>fs.rename(temp,path),1280);
        else await publishFile(()=>fs.link(temp,path));
      } finally {await publishFile(()=>fs.unlink(temp)).catch(()=>{});}
      if(this.#file&&this.#file!==path) await publishFile(()=>fs.unlink(this.#file)).catch(()=>{});
      this.#file=path;
      if(this.role==='coordinator'&&!report.missing.some(m=>m.reason==='pending')&&
          (this.#localExperts||this.#received.some(p=>p.expertTotals))) {
        try {await saveExperts(path,report,this.#localExperts,this.#received);}
        catch {this.log('Coordinator expert totals could not be saved.');}
      }
      if(!report.missing.some(m=>m.reason==='pending'))
        this.log((this.print?render(report)+'\n':'')+'Run report '+(report.complete?'complete':'without '+report.missing.map(m=>'site '+m.site+' ('+m.reason+')').join(', '))+'. '+path);
    } catch(e) {
      if(e.code==='EEXIST'&&this.#file&&this.role==='worker'&&report.id) return this.lacking('invalid');
      this.log('Run report not written. '+[e.syscall,e.code??e.message].filter(Boolean).join(' '));
    }
  }
  async close() {
    this.sampler?.close();
    if(this.waiting) await this.lacking('connection-lost');
  }
}

// Printing. Medians with the 95th percentile after a slash.
const f=(n,digits=1)=>Number.isFinite(n)?n.toFixed(digits):'-';
const pair=(s,digits=1)=>s?f(s.p50,digits)+' / '+f(s.p95,digits):'-';
const gib=n=>Number.isFinite(n)?(n/2**30).toFixed(1):'-';
const seconds=ms=>Number.isFinite(ms)?ms/1000:null;
function columns(rows) {
  const width=rows[0].map((_,i)=>Math.max(...rows.map(r=>String(r[i]??'').length)));
  return rows.map(r=>'  '+r.map((c,i)=>i?String(c??'').padStart(width[i]):String(c??'').padEnd(width[i])).join('  ').trimEnd());
}
const siteName=p=>'site '+p.site+' ('+(p.role==='coordinator'?'coordinator, ':'')+(p.platform==='win32'?'Windows':p.platform==='linux'?'Linux':'other')+')';

// The rollback window is what the session reserved. The policy may guess less.
const guessLimit=o=>Number(/^fixed-(\d)$/.exec(o.policy??'')?.[1]??o.maxDraft)||null;
const drafting=o=>(o.policy??o.draftMode??'-')+' (up to '+(guessLimit(o)??'-')+' guesses, rollback window '+(o.maxDraft??'-')+')';

const leftOut=d=>'the '+d.table+' table'+(d.column?', impossible value in '+d.column:', unreadable');

// One report is evidence, not a decision to recalibrate. Show even
// short windows with the sample count. Do not normalize a split owner's
// elapsed time or an assisting GPU's service into a whole-layer price.
function placementRows(report) {
  const sample=phaseSamples(report,{minBatches:1});
  if(!sample) return [];
  const rates=new Map(phaseRates(sample).map(r=>[[r.index,r.phase,r.rows].join('/'),r]));
  const rows=[['','phase','rows','batches','stage','dispatch','per layer','final extra','split owner','owners helped']];
  for(const d of sample.devices) for(const phase of ['prefill','generation']) for(const p of d[phase]) {
    const r=rates.get([d.index,phase,p.rows].join('/'));
    rows.push(['W'+d.index,phase,p.rows,p.batches,f(p.serviceMs,3),
      p.dispatchMs===null?'-':f(p.dispatchMs,3),
      r?.isolated?f(r.layerUs/1000,3):'-',r?.isolated&&d.tail?f(r.tailUs/1000,3):'-',
      d.splits.length?'yes':'no',d.helperOwners.length]);
  }
  return ['Placement observations in ms, one request. Final extra is estimated from local peers.',...columns(rows)];
}

export function render(report) {
  const {summary:s,sites,links}=report,out=[],main=sites.find(p=>p.role==='coordinator');
  // A lone part of a Flash worker can't tell the prompt from the output.
  const length=sites.map(p=>p.options?.promptTokens).find(Number.isFinite)??null;
  const o=(main??sites[0]).options??{},r=main?.result;
  out.push('Run '+(report.id??'without id')+', '+report.started+', '+report.status+(report.complete?'':'. INCOMPLETE'));
  for(const m of report.missing) out.push('  Missing: site '+m.site+' ('+m.reason+')');
  for(const p of sites) if(p.error) out.push('  Error on '+siteName(p)+' in phase '+p.error.phase+': '+[p.error.reason?.replaceAll('-',' ')??'no reason given',
    p.error.worker===null?null:'worker W'+p.error.worker,p.error.code].filter(Boolean).join(', '));
  for(const p of sites) for(const d of p.dropped) out.push('  Left out on '+siteName(p)+': '+leftOut(d));
  out.push('  '+[o.profile,o.rows+' rows','pipeline '+o.pipeline,'draft '+drafting(o),'return '+(o.returnMode??'full'),
    'layers '+(o.layerCounts?.length?o.layerCounts:sites.flatMap(p=>p.gpus.map(g=>g.layers))).join('/'),'request '+(o.request??'-')].join(', '));
  if(o.sessionTokens) out.push('  Own prompt in a session for up to '+o.sessionTokens+' tokens');
  if(r) out.push('Speed','  Prompt '+r.promptTokens+' tokens, '+f(s.speed.promptTokensPerSecond)+' tok/s (steady '+f(s.speed.promptSteadyTokensPerSecond)+')',
    '  First token after '+f(seconds(s.speed.firstTokenMs),2)+' s',
    '  Output '+r.outputTokens+' tokens, '+f(s.speed.outputTokensPerSecond)+' tok/s'+(r.stop?', stop '+r.stop:''),
    ...(r.hashMs>0&&r.outputTokens?['  Output hashes '+f(r.hashMs/r.outputTokens,2)+' ms per token, on a side thread']:[]));
  const n=s.rounds;
  if(n) {
    out.push('Rounds: '+n.rounds+', '+f(n.tokensPerRound,2)+' tokens each, '+pair(n.ms)+' / '+f(n.p99Ms)+' ms (median / p95 / p99)',
      '  Accepted by guess: '+n.acceptance.map(a=>f(100*a.rate,0)+'% of '+a.offered).join(', '));
    if(n.ahead) out.push('  Sent ahead: '+n.ahead.used+' used, '+n.ahead.discarded+' discarded, '+n.ahead.none+' not sent. '+n.ahead.batchesDiscarded+' batches thrown away');
    if(n.partsMs) out.push('One round, mean of '+n.partsRounds+(n.partsRounds<n.rounds?' that did not overlap':'')+', ms',
      ...columns([...Object.entries(n.partsMs).map(([k,v])=>[k,f(v),n.partsMeanMs?f(100*v/n.partsMeanMs,0)+'%':'']),['total',f(n.partsMeanMs),'']]));
    out.push('Rounds by row count, ms (median / p95)',...columns([['rows','rounds','tok/s','all','same as before','changed'],
      ...n.byRows.map(x=>[x.rows,x.rounds,f(x.tokensPerSecond),pair(x.ms),pair(x.unchangedMs),pair(x.changedMs)])]));
  }
  if(s.pauses.length) {
    const shown=[...s.pauses].sort((a,b)=>b.ms-a.ms).slice(0,20).sort((a,b)=>a.atMs-b.atMs);
    out.push('Pauses of 1 s or more: '+s.pauses.length+', '+f(sum(s.pauses.map(p=>p.ms))/1000)+' s in all'+(shown.length<s.pauses.length?'. The longest '+shown.length:''),
      ...shown.map(p=>'  At '+f(p.atMs/1000,2)+' s for '+f(p.ms/1000,2)+' s'+(p.seq===null?'':', batch '+p.seq+' ('+(length===null?'':p.output?'output, ':'prompt, ')+p.rows+' rows'+
        (p.firstWithRows?', the first of this size':'')+')')+'. Waited for '+p.waitedFor+(p.seq===null?'':' '+f(p.waitedMs/1000,2)+' s')+p.also.map(a=>', '+a.name+' '+f(a.ms/1000,2)+' s').join('')));
  } else if(sites.some(p=>p.batches?.columns.seq.length)) out.push('Pauses of 1 s or more: none');
  for(const phase of ['prompt','output']) {
    const w=s.workers.filter(x=>x[phase]);
    if(!w.length) continue;
    out.push('GPU workers, '+(length===null?'prompt and output':phase)+', ms per batch (median / p95)',...columns([['','GPU','pipe','queue','idle before','busy'],
      ...w.map(x=>['W'+x.index,pair(x[phase].gpuMs),pair(x[phase].pipeMs,2),pair(x[phase].queueMs,2),pair(x[phase].idleMs),x[phase].busyPercent==null?'-':f(x[phase].busyPercent,0)+'%'])]));
    if(w.some(x=>x[phase].singleFrames!==undefined))
      out.push('  GPU and pipe times include only single-frame executions. Busy percentage is unavailable for overlapping frames.');
    if(phase==='prompt'&&w.some(x=>x.prompt.joined))
      out.push('Joined prompt batches and single-frame runs, ms per execution (median / p95)',
        ...columns([['','rows','runs','service','decode','wait','queued incl. wait'],
          ...w.flatMap(x=>(x.prompt.joined??[]).map(j=>['W'+x.index,j.rows,j.groups,pair(j.serviceMs),
            pair(j.gpuMs),pair(j.waitMs),pair(j.queuedMs)]))]));
    if(phase==='output') out.push('GPU ms by row count (same as before | changed)',...columns([['rows',...w.map(x=>'W'+x.index)],
      ...[...new Set(w.flatMap(x=>x.output.byRows.map(b=>b.rows)))].sort((a,b)=>a-b).map(rows=>[rows,...w.map(x=>{
        const b=x.output.byRows.find(y=>y.rows===rows);
        return b?f(b.unchangedMs?.p50)+' | '+f(b.changedMs?.p50):'-';
      })])]));
  }
  out.push(...placementRows(report));
  const cards=sites.flatMap(p=>p.gpus.map(g=>({p,g})));
  if(cards.length) out.push('Cards, memory in GiB (request start / peak / end), sensors as medians',...columns([['','site','worker','checked','layers','memory','MHz','C','W','busy','late shaders'],
    ...cards.map(({p,g})=>['W'+g.index+' '+(g.name??g.device),p.site,g.backend?g.backend+(g.path?' '+g.path:''):'-',{known:'known card',here:'self-tested here'}[g.tested]??'-',g.layers??'-',
      [g.usedBytes?.start,g.usedBytes?.peak,g.usedBytes?.end].map(gib).join(' / '),f(g.coreMHz?.p50,0),f(g.celsius?.p50,0),f(g.watts?.p50,0),
      g.busyPercent?f(g.busyPercent.p50,0)+'%':'-',g.lateShaders??'-'])]));
  const paths=cards.filter(({g})=>g.handoff);
  if(paths.length) out.push('Hand-over from the card before: '+paths.map(({g})=>'W'+g.index+' '+(g.handoff==='shared'?'shared memory':'pipes')).join(', '));
  for(const {g} of cards) {
    if(Number.isFinite(g.decoderBytes)) out.push('  W'+g.index+' also holds the decoder with its draft model, '+gib(g.decoderBytes)+' GiB');
    if(g.moved&&!g.splits?.length) out.push('  W'+g.index+' keeps '+gib(g.moved.weightBytes)+' GiB of its experts of layer '+g.moved.layer+' on W'+g.moved.to+'. Their time is part of W'+g.index);
  }
  const splits=cards.flatMap(({g})=>(g.splits??[]).map(m=>['W'+g.index,'W'+m.to,m.layer,m.experts,gib(m.bytes),
    {suffix:'highest numbers',list:'list',private:'private list'}[m.kind],m.sameKernel?'yes':'no, may differ slightly']));
  if(splits.length) out.push('Experts on a second card, fixed at the start. Their time is part of the owner\'s',
    ...columns([['','on','layer','experts','GiB','chosen by','same arithmetic'],...splits]));
  const allocated=cards.filter(({g})=>Number.isFinite(g.scratchBytes));
  if(allocated.length) out.push('Allocated by the native workers, GiB',...columns([['','weights','state','scratch','of'],
    ...allocated.map(({g})=>['W'+g.index,gib(g.weightBytes),gib(g.stateBytes),gib(g.scratchBytes),gib(g.totalBytes)])]));
  const tested=links.filter(l=>l.startup);
  if(tested.length) out.push('Flash startup probes before the first activation',...columns([
    ['','probe bytes','up Mb/s','down Mb/s','round trip ms'],
    ...tested.map(l=>[l.from+' to '+l.to,l.startup.batchBytes,f(l.startup.upMbps,1),f(l.startup.downMbps,1),pair(l.rttMs?.start)])]));
  if(links.length) out.push('Links',...columns([['','round trip start','end','up Mb/s','down Mb/s','TCP RTT ms','TCP min ms','retransmits','data segments','out of order'],
    ...links.map(l=>[l.from+' to '+l.to,pair(l.rttMs?.start),pair(l.rttMs?.end),f(l.upMbps,0),f(l.downMbps,0),
      f(l.tcp?.rttMs),f(l.tcp?.minRttMs),l.tcp?.retransmits??'-',l.tcp?.segments??'-',l.tcp?.outOfOrder??'-'])]));
  for(const {from,to,network:n} of links) if(n?.class) out.push('  '+from+' to '+to+': '+linkName(n.class)+', '+reasonText(n.reason)+(n.by&&n.reason!=='sites-differ'?' (decided by '+(n.by==='both'?'both sites':'site '+(n.by==='this'?from:to))+')':'')+
    (n.reason==='sites-differ'&&n.own?'. Site '+from+' says '+linkName(n.own)+' ('+reasonText(n.ownReason)+')':''));
  for(const l of links) if(l.path&&l.from<l.to) out.push('  '+l.from+' to '+l.to+': '+(l.standby?'standby connection, no activation traffic':l.path==='direct'?'direct connection':'through the coordinator'+(l.fallback?', because '+relayText(l.fallback):'')));
  for(const {from,to,...l} of links) if(l.format) out.push('  '+from+' to '+to+': '+(l.border?'activation ':'')+'values as '+l.format+', '+f(l.sentBytes/1e6)+' MB sent, '+f(l.receivedBytes/1e6)+' MB received'+
    (l.packMs||l.unpackMs?', '+f(l.packMs)+' ms packing, '+f(l.unpackMs)+' ms unpacking in all':''));
  for(const {from,to,border:b} of links) if(b) {
    const t=b.timing,outgoing=b.side==='first';
    out.push('  Site '+from+' border layer '+b.layer+(outgoing?' sent to ':' received from ')+to+' (rounded): '+
      b.phases.map(p=>p.phase+' '+p.bytes+' bytes in '+p.batches+' batches').join(', ')+
      (t?', '+t.samples+' timed batches, '+(outgoing?f(t.routeMs)+' ms routing, '+f(t.expertsMs)+' ms experts':f(t.waitMs)+' ms waiting')+' in all':''));
  }
  for(const l of links) if(l.format?.includes('+')) {
    const [prefill,decode]=l.format.split('+');
    if(links.some(p=>p.from===l.to&&p.to===l.from&&p.format===decode))
      out.push('  Site '+l.from+' recorded '+prefill+' prefill and '+decode+' generation. Site '+l.to+' reported only the final format.');
  }
  if(r&&typeof r.tokensMatch==='boolean'&&links.some(l=>l.format&&l.format!=='float32'))
    out.push('  Reference: different link format, hashes not comparable. Tokens '+(r.tokensMatch?'match':'differ'));
  if(s.transitMs?.output||s.transitMs?.prompt) out.push('  Both ways together with a batch: prompt '+pair(s.transitMs.prompt)+' ms, output '+pair(s.transitMs.output)+' ms');
  out.push('Machines',...columns([['','version','processor busy','moenet part','memory free GiB'],
    ...sites.map(p=>[siteName(p),p.software?.version??'-',pair(p.machine?.cpuPercent,0)+'%',p.machine?.ownCpuPercent?pair(p.machine.ownCpuPercent,0)+'%':'-',gib(p.machine?.freeMemoryBytes?.low)])]));
  for(const p of sites) if(p.batches?.omitted) out.push('  '+siteName(p)+' left out '+p.batches.omitted+' prompt batches of the per-batch data');
  return out.join('\n');
}

const relayWords={'routers':'their routers do not allow a direct connection','not-enabled':'not both machines were started with --peer-links','no-address':'neither machine has a --peer-address',
  unreachable:'no connection came about',refused:'the other side was not the introduced machine',shorter:'the way through the coordinator is shorter'};
export const relayText=r=>relayWords[r]??'a direct connection was not possible';

// What decides the arithmetic. Two runs that differ here did different work:
// their speeds can be compared, their logit hashes and exact tokens cannot.
export function workloadDifferences(a,b) {
  const facts=r=>{
    const main=r.sites.find(p=>p.role==='coordinator')??r.sites[0];
    const out={profile:main.options?.profile,model:main.software?.modelSha256,'draft head':main.software?.headSha256};
    for(const g of r.sites.flatMap(p=>p.gpus)) Object.assign(out,{['W'+g.index+' backend']:g.backend,['W'+g.index+' kernel path']:g.path,
      ['W'+g.index+' expert format']:g.experts,['W'+g.index+' library']:g.librarySha256});
    // Reports from before the choice existed used float32.
    for(const l of r.links) out['link '+l.from+' to '+l.to+' format']=l.format??'float32';
    return out;
  };
  const [p,q]=[facts(a),facts(b)];
  const show=v=>v?/^[a-f0-9]{64}$/.test(v)?v.slice(0,8):v:'not reported';
  return [...new Set([...Object.keys(p),...Object.keys(q)])].filter(k=>(p[k]??null)!==(q[k]??null))
    .map(k=>k+': '+show(p[k])+' against '+show(q[k]));
}

export function compare(a,b) {
  const chain=[a,b].some(r=>r.sites.length+(r.missing?.length??0)>2);
  const worker=(site,index)=>(chain?'site '+site+' ':'')+'W'+index;
  // Compare matching observations even if a card or path was added or
  // removed. A missing observation is never a zero-time measurement.
  function* matched(left,right,key) {
    const [p,q]=[left,right].map(items=>new Map(items.map(v=>[key(v),v])));
    for(const k of new Set([...p.keys(),...q.keys()])) yield [k,p.get(k),q.get(k)];
  }
  const change=(x,y)=>Number.isFinite(x)&&Number.isFinite(y)&&x?(y>=x?'+':'')+(100*(y-x)/x).toFixed(1)+'%':'';
  // No percentage between two values that are printed as zero.
  const row=(name,x,y,digits=1)=>[name,f(x,digits),f(y,digits),Number(f(x,digits))||Number(f(y,digits))?change(x,y):''];
  const rows=[['','A','B','B against A']],facts=r=>{
    const main=r.sites.find(p=>p.role==='coordinator')??r.sites[0],{draftMode,policy,maxDraft,request,...o}=main.options??{};
    return {status:r.status,complete:r.complete,'draft policy':policy??draftMode,'most guesses':guessLimit({policy,maxDraft}),'rollback window':maxDraft,
      ...Object.fromEntries(Object.entries(o).map(([k,v])=>[k,Array.isArray(v)?v.join('/'):v])),
      ...(chain&&Object.fromEntries(r.links.map(l=>['link '+l.from+' to '+l.to+' path',l.standby?'standby':l.path]))),
      ...Object.fromEntries(r.sites.flatMap(p=>[['site '+p.site+' version',p.software?.version],['site '+p.site+' decoder',p.software?.decoderSha256?.slice(0,12)],
        ...p.gpus.map(g=>[worker(p.site,g.index),[g.name??g.device,g.backend,g.path,g.experts,g.layers+' layers',g.librarySha256?.slice(0,8)].filter(Boolean).join(' ')])]))};
  };
  const x=a.summary,y=b.summary;
  rows.push(row('prompt tok/s',x.speed?.promptTokensPerSecond,y.speed?.promptTokensPerSecond),
    row('prompt tok/s, steady',x.speed?.promptSteadyTokensPerSecond,y.speed?.promptSteadyTokensPerSecond),
    row('output tok/s',x.speed?.outputTokensPerSecond,y.speed?.outputTokensPerSecond),
    row('tokens per round',x.rounds?.tokensPerRound,y.rounds?.tokensPerRound,2),
    row('ms per round, mean',x.rounds?.meanMs,y.rounds?.meanMs),row('ms per round, p95',x.rounds?.ms?.p95,y.rounds?.ms?.p95),
    row('first token, s',seconds(x.speed?.firstTokenMs),seconds(y.speed?.firstTokenMs),2),
    row('pauses of 1 s or more',x.pauses.length,y.pauses.length,0));
  for(const name of new Set([x,y].flatMap(s=>Object.keys(s.rounds?.partsMs??{}))))
    rows.push(row('  '+name,x.rounds?.partsMs?.[name],y.rounds?.partsMs?.[name]));
  for(const {position} of (x.rounds?.acceptance.length??0)>=(y.rounds?.acceptance.length??0)?x.rounds?.acceptance??[]:y.rounds.acceptance)
  {
    // Percentage points, with the number of tries: late guesses are often few.
    const [p,q]=[x,y].map(s=>s.rounds?.acceptance[position-1]),show=v=>v?f(100*v.rate,0)+'% of '+v.offered:'-';
    rows.push(['guess '+position+' accepted',show(p),show(q),p&&q?(q.rate>=p.rate?'+':'')+(100*(q.rate-p.rate)).toFixed(0)+' points':'']);
  }
  for(const [name,p,q] of matched(x.workers,y.workers,w=>worker(w.site,w.index))) {
    for(const phase of ['prompt','output']) {
      rows.push(row(name+' GPU ms, '+phase,p?.[phase]?.gpuMs?.p50,q?.[phase]?.gpuMs?.p50));
      rows.push(row(name+' idle ms, '+phase,p?.[phase]?.idleMs?.p50,q?.[phase]?.idleMs?.p50));
      if(chain) rows.push(row(name+' queue ms, '+phase,p?.[phase]?.queueMs?.p50,q?.[phase]?.queueMs?.p50,2));
    }
    for(const rows_ of new Set([p,q].flatMap(w=>w?.output?.byRows.map(z=>z.rows)??[]))) {
      const [m,n]=[p,q].map(w=>w?.output?.byRows.find(z=>z.rows===rows_)?.gpuMs?.p50);
      if(m!==undefined&&n!==undefined) rows.push(row('  '+name+' GPU ms, output, '+rows_+' rows',m,n));
    }
  }
  for(const [name,p,q] of matched(a.links,b.links,l=>'link '+l.from+' to '+l.to)) {
    rows.push(row(name+' round trip ms',p?.rttMs?.start?.p50,q?.rttMs?.start?.p50));
    if(!chain) continue;
    rows.push(row(name+' final round trip ms',p?.rttMs?.end?.p50,q?.rttMs?.end?.p50));
    for(const dir of ['up','down']) {
      const key=dir+'Mbps';
      rows.push(row(name+' startup '+dir+' Mb/s',p?.startup?.[key],q?.startup?.[key]),
        row(name+' '+dir+' Mb/s',p?.[key],q?.[key]));
    }
    rows.push(row(name+' sent bytes',p?.sentBytes,q?.sentBytes,0),row(name+' received bytes',p?.receivedBytes,q?.receivedBytes,0));
  }
  const [p,q]=[facts(a),facts(b)];
  const different=[...new Set([...Object.keys(p),...Object.keys(q)])].filter(k=>p[k]!==q[k]);
  const work=workloadDifferences(a,b);
  return [...(work.length?['DIFFERENT MODELS, KERNELS OR LINK FORMATS. Compare speed only. Output hashes of these runs do not have to match.',...work.map(w=>'  '+w)]:[]),
    'A  '+a.id+' '+a.started,'B  '+b.id+' '+b.started,
    different.length?'Different settings':'Same settings, versions and cards',
    ...(different.length?columns([['','A','B'],...different.map(k=>[k,p[k]??'-',q[k]??'-'])]):[]),
    ...columns(rows.filter((r,i)=>!i||r[1]!=='-'||r[2]!=='-')),
    'One run each. Repeat runs before trusting a small difference.'].join('\n');
}

// Turn a complete report back into the timing lines of both sites, so the
// existing analysis can read it: node tools/gpu-telemetry.mjs --run FILE.
export function timingLines(report) {
  const [main,other]=[report.sites.find(p=>p.role==='coordinator'),report.sites.find(p=>p.site===1)];
  if(!report.complete||report.sites.length!==2||!main||!other) throw Error('Expected a complete report of two sites. A longer chain is in the report itself');
  if(main.options?.profile?.startsWith('flash')) throw Error('Timing export is for Nano. A Flash report has all batches in its own tables');
  if([main,other].some(p=>!p.batches||p.batches.omitted))
    throw Error('Expected all batches for timing export');
  const id='MOENET_GPU_TIMING_ID '+report.id.repeat(2);
  // The sizes follow from the row count. A report does not repeat them.
  const formats=reportedFormats(report.links.find(l=>l.from===main.site)?.format??'float32');
  const windows=records(main.batches).map(b=>{
    const format=b.pos<main.options.promptTokens?formats.prefill:formats.decode;
    return 'MOENET_GPU_EXCHANGE '+JSON.stringify({...b,
      bytes:wireSize(b.rows,false,format),replyBytes:wireSize(b.rows,main.options.returnMode==='head',format)});
  });
  const linux=batchesOf(other).flatMap(b=>[...b.workers.map(w=>'W'+w.index+' MOENET_GPU_SEGMENT '+[b.seq,b.pos,b.rows,w.gpu].join(' ')),
    'MOENET_GPU_REMOTE '+JSON.stringify({seq:b.seq,pos:b.pos,rows:b.rows,remoteMs:b.heldMs,replyQueueMs:b.replyQueueMs,
      workers:b.workers.map(w=>({index:w.index,queueMs:w.queue,serviceMs:w.service}))})]);
  return {windows:[id,...windows].join('\n'),linux:[id,...linux].join('\n')};
}

export async function reportFiles(dir) {
  const names=await readdir(dir).catch(()=>[]);
  return names.filter(n=>/^run-\d{8}T\d{6}(?:\d{3})?Z-[a-z0-9]+\.json$/.test(n)).sort().map(n=>join(dir,n));
}

export async function loadReport(path) {
  const file=await open(path,'r');
  try {
    const stat=await file.stat();
    if(!stat.isFile()||stat.size>maxReportBytes) throw Error('Invalid run report size');
    // A concurrent append cannot grow the allocation after the size check.
    const bytes=Buffer.allocUnsafe(stat.size);
    let offset=0;
    while(offset<bytes.length) {
      const {bytesRead}=await file.read(bytes,offset,bytes.length-offset,offset);
      if(!bytesRead) throw Error('Incomplete run report');
      offset+=bytesRead;
    }
    return readReport(bytes.toString('utf8'));
  } finally {await file.close();}
}
export async function reportMain({files=[],dir,json=false,compare:both=false}) {
  const wanted=both?2:1;
  const chosen=files.length?files:(await reportFiles(dir)).slice(-wanted);
  if(chosen.length!==wanted) throw Error(both?'Expected two run reports to compare':'Expected one run report');
  const reports=await Promise.all(chosen.map(loadReport));
  return json?JSON.stringify(both?reports.map(r=>r.summary):reports[0].summary,null,2):both?compare(...reports):render(reports[0]);
}

if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url) {
  const {values,positionals}=parseArgs({allowPositionals:true,options:{compare:{type:'boolean'},json:{type:'boolean'}}});
  if(!positionals.length) throw Error('Usage: node tools/gpu-report.mjs [--json] REPORT | --compare REPORT_A REPORT_B');
  console.log(await reportMain({files:positionals,...values}));
}
