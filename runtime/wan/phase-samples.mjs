// Local calibration only. The joined run report has already gone through
// readParts. Its timing columns are indexed within each site, while card
// indices and layer ranges refer to the entire chain.
import {flashRouted} from './flash-model.mjs';
import {routed} from './network.mjs';
import {spread} from './run-report.mjs';

const positive=n=>Number.isSafeInteger(n)&&n>0;
const timed=n=>Number.isFinite(n)&&n>0&&n<600000;
const same=(a,b)=>Array.isArray(a)&&a.length===b.length&&a.every((x,i)=>x===b[i]);

// Select the same batches on every card. Sequence numbers can start above
// one in a resident session. Decoder batch numbers restart on each request.
function windows(main,rows,promptTokens,minBatches) {
  const c=main.batches?.columns,r=main.rounds?.columns;
  const prompt=Math.ceil(promptTokens/rows);
  if(!c||!Array.isArray(c.seq)||c.seq.length<prompt||!positive(c.seq[0])||
     c.seq.some((n,i)=>n!==c.seq[0]+i)||c.pos?.length!==c.seq.length||c.rows?.length!==c.seq.length||
     main.rounds?.omitted||main.result?.promptTokens!==promptTokens) return;
  const prefill=[],generation=new Map();
  for(let i=0;i<prompt;i++) {
    if(c.pos[i]!==i*rows||c.rows[i]!==Math.min(rows,promptTokens-i*rows)) return;
    if(c.rows[i]===rows) prefill.push(i);
  }
  // A discarded send-ahead batch is not a target verification. Rejected
  // proposals in a verified batch still cost the full width of that batch.
  let position=promptTokens,previous=prompt-1;
  for(let j=0;j<(r?.draft?.length??0);j++) {
    const i=r.batch?r.batch[j]-1:prompt+j;
    const width=c.rows[i],draft=r.draft[j],kept=r.committed?.[j];
    if(!Number.isSafeInteger(i)||i<=previous||c.pos[i]!==position||!positive(width)||width>rows||
       !(width===draft+1||r.batch&&r.ahead&&width===draft)||!positive(kept)||kept>draft+1) return;
    if(!generation.has(width)) generation.set(width,[]);
    generation.get(width).push(i);
    position+=kept;
    previous=i;
  }
  if(position!==promptTokens+main.result.outputTokens-1||(!r?.batch&&previous+1!==c.seq.length)) return;
  const groups=[['prefill',rows,prefill],...[...generation].sort(([a],[b])=>a-b).map(([n,list])=>['generation',n,list])];
  return groups.filter(([,,indices])=>indices.length>=minBatches);
}

// Joined timings repeat on every wire frame of one native invocation.
// Check the entire sequence (including discarded drafts) before sampling.
// A join may end on the short last prompt frame but never in generation.
function joins(c,slot,prompt) {
  const fields=['Seq','Rows','Ms','ServiceMs','WaitMs'].map(k=>c['join'+slot+k]);
  if(fields.every(a=>a===undefined)) return [];
  if(fields.some(a=>!Array.isArray(a)||a.length!==c.seq.length)) return;
  const [seq,rows,gpu,service,wait]=fields,groups=[];
  for(let i=0;i<seq.length;) {
    if(seq[i]===null) {
      if(fields.some(a=>a[i]!==null)) return;
      i++;
      continue;
    }
    if(seq[i]!==c.seq[i]||!positive(rows[i])||rows[i]>1024||!timed(gpu[i])||
       service[i]!==null&&!timed(service[i])||wait[i]!==null&&wait[i]!==0&&!timed(wait[i])) return;
    let end=i+1,n=c.rows[i];
    while(end<seq.length&&seq[end]===seq[i]) {
      if(fields.some(a=>a[i]!==a[end])) return;
      n+=c.rows[end++];
    }
    if(end>prompt||end-i<2||end-i>128||n!==rows[i]) return;
    groups.push({i,end,rows:n,native:gpu[i],service:service[i]});
    i=end;
  }
  return groups;
}

function joinedPrefill(device,joined,indices,service,gpu,shared,minBatches) {
  const byWidth=new Map();
  const add=(rows,frames,native,ms)=>{
    if(!byWidth.has(rows)) byWidth.set(rows,[]);
    byWidth.get(rows).push({frames,native,ms});
  };
  // Include unjoined full frames at their own GPU width. Ignore ordinary
  // per-frame times inside a join, which may include a queue or a wait.
  let j=0;
  for(const i of indices) {
    if(i<joined[j-1]?.end) continue;
    if(i===joined[j]?.i) {
      const g=joined[j++];
      add(g.rows,g.end-i,g.native,g.service);
    } else {
      if(!timed(service[i])||shared&&!timed(gpu?.[i])) return false;
      add(device.frameRows,1,gpu?.[i],service[i]);
    }
  }
  if(j!==joined.length) return false;
  // A rare remainder still consumes service. Keep its measured cost in
  // the mix, but count independent launches, never the duplicated frames.
  const widths=[...byWidth].sort(([a],[b])=>a-b);
  if(widths.reduce((n,[,a])=>n+a.length,0)<minBatches) return true;
  for(const [rows,a] of widths) {
    const native=a.every(p=>timed(p.native));
    const paired=native&&a.every(p=>p.ms!==null);
    const elapsed=a.map(p=>p.ms===null?p.native:
      (shared||p.frames>1)?Math.max(p.ms,p.native):p.ms);
    device.prefill.push({rows,batches:a.length,frames:a.reduce((n,p)=>n+p.frames,0),
      serviceMs:spread(elapsed).p50,
      dispatchMs:paired?spread(elapsed.map((ms,i)=>Math.max(0,ms-a[i].native))).p50:null,
      gpuMs:native?spread(a.map(p=>p.native)).p50:null});
  }
  return true;
}

function measure(device,columns,slot,groups,shared,prompt,minBatches) {
  const service=columns['service'+slot+'Ms'],gpu=columns['gpu'+slot+'Ms'];
  const joined=joins(columns,slot,prompt);
  if(!joined||!Array.isArray(service)||service.length!==columns.seq.length||
     (gpu&&(!Array.isArray(gpu)||gpu.length!==service.length))) return false;
  for(const [phase,rows,indices] of groups) {
    if(phase==='prefill'&&joined.length) {
      device.frameRows=rows;
      if(!joinedPrefill(device,joined,indices,service,gpu,shared,minBatches)) return false;
      continue;
    }
    const native=indices.map(i=>gpu?.[i]);
    const allNative=native.every(timed);
    // With a shared handoff the previous worker can start this GPU before
    // JS begins waiting for its reply. Never learn that shorter wait as
    // the cost of the work. No idle, queue or network columns enter either
    // median. Keep the native observation distinct from worker service.
    if(!indices.every(i=>timed(service[i]))||shared&&!allNative) return false;
    const elapsed=indices.map((i,k)=>shared?Math.max(service[i],native[k]):service[i]);
    device[phase].push({rows,batches:indices.length,serviceMs:spread(elapsed).p50,
      // Pair by sequence before taking the median. Service and native
      // time can have different outliers in the same request.
      dispatchMs:allNative?spread(elapsed.map((ms,k)=>Math.max(0,ms-native[k]))).p50:null,
      gpuMs:allNative?spread(native).p50:null});
  }
  return true;
}

// An owner pays for the split in its measured service. Its helper also
// sees contention. Mark both roles, once per distinct owner, without
// retaining private set commitments, expert IDs or per-batch observations.
function exposure(devices) {
  for(const d of devices) {
    for(const {layer,to,experts} of d.splits) {
      const helper=devices[to];
      if(!Number.isInteger(to)||!helper||helper===d||helper.site!==d.site||
         !positive(layer)||layer<d.firstLayer||layer>d.lastLayer||!positive(experts)||experts>=512) return false;
      if(!helper.helperOwners.includes(d.index)) helper.helperOwners.push(d.index);
    }
  }
  return true;
}

export function phaseSamples(report,{minBatches=3}={}) {
  if(!positive(minBatches)||report?.complete!==true||report.status!=='ok'||report.missing?.length||
     !Array.isArray(report.sites)||!report.sites.length) return;
  const [main]=report.sites;
  const {rows,promptTokens,profile,returnMode}=main?.options??{};
  const model=profile==='flash-mxfp4'?'flash':'nano';
  const count=model==='flash'?flashRouted.length:routed.length;
  if(model==='nano'&&!['iq2','mxfp4','mxfp4-q8'].includes(profile)||
     ![8,16].includes(rows)||!positive(promptTokens)||!['head','full'].includes(returnMode)) return;
  const groups=windows(main,rows,promptTokens,minBatches);
  if(!groups?.length) return;
  const devices=[],modelSha256=main.software?.modelSha256;
  const base=main.batches.columns;
  let firstLayer=1;
  for(const [site,part] of report.sites.entries()) {
    const o=part?.options,c=part?.batches?.columns;
    // Flash workers need not know the prompt length. If they do report
    // one, it must agree with the coordinator's own request.
    if(part?.site!==site||part.status!=='ok'||part.role!==(site?'worker':'coordinator')||
       o?.profile!==profile||o.rows!==rows||o.returnMode!==returnMode||
       o.promptTokens!=null&&o.promptTokens!==promptTokens||
       modelSha256&&part.software?.modelSha256!==modelSha256||
       !c||part.batches.omitted||!['seq','rows','pos'].every(k=>same(c[k],base[k]))||
       !Array.isArray(part.gpus)||!part.gpus.length) return;
    const ids=new Set();
    for(const [slot,g] of part.gpus.entries()) {
      const {index,device:id,arch,path,backend,experts,librarySha256,layers,lastLayer,moved}=g??{};
      if(index!==devices.length||!id||ids.has(id)||!positive(layers)||g.firstLayer!==firstLayer||
         lastLayer!==firstLayer+layers-1||lastLayer>count) return;
      ids.add(id);
      const splits=(g.splits??[]).map(({layer,to,experts})=>({layer,to,experts}));
      if(!splits.length&&moved) splits.push({layer:moved.layer,to:moved.to,experts:512-moved.firstExpert});
      // In full-return Nano the decoder executes the final blocks outside
      // every worker's service interval. Only head return adds a tail here.
      const device={index,site,id,arch,path,backend,experts,librarySha256,layers,firstLayer,lastLayer,coordinator:index===0,
        tail:returnMode==='head'&&lastLayer===count,helperOwners:[],splits,prefill:[],generation:[]};
      if(!measure(device,c,slot,groups,g.handoff==='shared',Math.ceil(promptTokens/rows),minBatches)) return;
      devices.push(device);
      firstLayer=lastLayer+1;
    }
  }
  const layers=devices.map(d=>d.layers);
  if(firstLayer!==count+1||!exposure(devices)||
     report.sites.some(({options:o})=>o.layerCounts?.length&&!same(o.layerCounts,layers))) return;
  const {draftMode,policy}=main.options;
  return {model,profile,modelSha256,rows,returnMode,devices,...(model==='nano'&&{draftMode,policy})};
}
