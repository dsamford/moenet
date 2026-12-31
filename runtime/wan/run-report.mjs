// What one site knows about one request, and how sites hand it to each other.
// A part holds numbers and a few fixed words only: never text, token ids, host
// names, addresses, user names, paths or enrollment codes. Another site's part
// is untrusted data. Only the fields below survive, each with a type and limit.
import {gunzipSync,gzipSync} from 'node:zlib';
import {limit,send} from './peer.mjs';
import {maxContext} from './network.mjs';
import {maxBoxes,maxCards} from './layer-files.mjs';
import {maxGpuDraft} from './context.mjs';
import {frameLimit,maxJoinedRows,maxPrefillRows} from './lanes.mjs';
import {linkClasses,linkDeciders,linkReasons} from './link-class.mjs';
import {cleanExpertSite} from '../../tools/expert-report.mjs';

export const partKind='moenet-run-part-v1',reportKind='moenet-run-report-v1';
export const maxSites=maxBoxes+1,maxBatches=12288,maxRounds=8192;
// Older Nano readers accept eight timing slots. All report readers
// must agree to wider timing tables before a chain sends them.
export const reportWorkerSlots=8,maxWorkerSlots=Math.max(maxCards,maxBoxes);
export function nanoReportSlots(peers) {
  return peers.every(p=>!p.shareReports||p.reportSlots===maxWorkerSlots)?maxWorkerSlots:reportWorkerSlots;
}
const maxPart=4*2**20,maxAll=16*2**20;
// Allow room for derived summaries in saved, uncompressed reports.
export const maxReportBytes=maxAll*4+8*2**20;
export const maxEcho=16+16*36864;

const fail=what=>{throw Error('Invalid run report '+what);};
export const round=(n,digits=3)=>Number.isFinite(n)?Number(n.toFixed(digits)):null;

// Small validators. Each returns a clean copy or throws.
const num=(min=-1e15,max=1e15)=>(v,at)=>v===null||v===undefined?null:
  typeof v==='number'&&Number.isFinite(v)&&v>=min&&v<=max?v:fail(at);
const int=(max=Number.MAX_SAFE_INTEGER)=>(v,at)=>v===null||v===undefined?null:
  Number.isSafeInteger(v)&&v>=0&&v<=max?v:fail(at);
const flag=(v,at)=>v===null||v===undefined?null:typeof v==='boolean'?v:fail(at);
const match=re=>(v,at)=>v===null||v===undefined?null:typeof v==='string'&&re.test(v)?v:fail(at);
const oneOf=(...words)=>(v,at)=>v===null||v===undefined?null:words.includes(v)?v:fail(at);
const need=check=>(v,at)=>v===null||v===undefined?fail(at):check(v,at);
const list=(item,max)=>(v,at)=>v===null||v===undefined?[]:
  Array.isArray(v)&&v.length<=max?v.map((x,i)=>item(x,at+'['+i+']')):fail(at);
const object=fields=>(v,at)=>v===null||v===undefined?null:
  typeof v==='object'&&!Array.isArray(v)?Object.fromEntries(Object.entries(fields).map(([key,check])=>
    [key,check(Object.hasOwn(v,key)?v[key]:undefined,at+'.'+key)])):fail(at);
// Equal-length arrays of numbers. Timings may be absent or signed. Counts
// are bounded integers even when a future peer adds more columns.
const positive=max=>(v,at)=>Number.isSafeInteger(v)&&v>=1&&v<=max?v:fail(at);
const maxJoinedFrames=frameLimit(8);
const count={
  seq:positive(0xffffffff),pos:need(int(maxContext-1)),rows:positive(64),inFlight:positive(maxJoinedFrames),
  batch:positive(0xffffffff),draft:need(int(maxGpuDraft)),accepted:need(int(maxGpuDraft)),
  committed:positive(maxGpuDraft+1),trimmed:need(int(maxGpuDraft)),ahead:need(int(2)),discarded:need(int(maxBatches))
};
const timing=num();
const table=(names,max)=>(v,at)=>{
  if(v===null||v===undefined) return null;
  if(typeof v!=='object'||Array.isArray(v)||!v.columns||typeof v.columns!=='object'||Array.isArray(v.columns)) fail(at);
  const columns={};
  let length;
  for(const name of names) {
    const column=Object.hasOwn(v.columns,name)?v.columns[name]:undefined;
    if(column===undefined) continue;
    if(!Array.isArray(column)||column.length>max||(length??=column.length)!==column.length) fail(at+'.'+name);
    const check=count[name]??timing,field=at+'.'+name;
    columns[name]=column.map(x=>check(x,field));
  }
  return {omitted:int(0xffffffff)(v.omitted,at+'.omitted')??0,columns};
};

const word=match(/^[A-Za-z0-9][A-Za-z0-9 ()+.,_-]{0,63}$/);
const hash=match(/^[a-f0-9]{64}$/),time=match(/^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z$/);
const span=object({n:int(),min:num(),p50:num(),p95:num(),max:num()});
const statuses=['ok','failed','stopped','ended'];
// Why a site's part is missing.
export const reasons=['pending','not-offered','connection-lost','timeout','invalid'];
const absence=object({site:need(int(maxSites-1)),reason:need(oneOf(...reasons))});

// The same allowlist applies to local exceptions, older peers and disk.
// Exception text and arbitrary "codes" can include prompt data or hostnames.
const phases=new Set(['setup','load','warm-up','prompt','output','request']);
const codes=new Set(['EACCES','EADDRINUSE','ECONNREFUSED','ECONNRESET','EHOSTUNREACH','EIO','ENETUNREACH',
  'ENOENT','ENOMEM','ENOSPC','ENOTFOUND','EPIPE','ETIMEDOUT','ERR_ASSERTION','ERR_STREAM_DESTROYED',
  'ERR_STREAM_PREMATURE_CLOSE','ERR_TLS_CERT_ALTNAME_INVALID','ERR_TLS_HANDSHAKE_TIMEOUT','ABORT_ERR']);
// Why a site failed. Its worker number and the site of the part say where.
export const failures=['worker-exited','decoder-exited','device-lost','out-of-memory','connection-lost','timeout',
  'protocol-error','wrong-file','assertion','stopped','other-site','other'];
// Our own messages and the drivers' words, most telling first. A pattern only
// selects one of the words above. The text it matched is never kept.
const clues=[
  ['device-lost',/device[ _-]?(?:was |is |_)?lost/i],
  ['out-of-memory',/out[ _-]?of[ _-]?(?:device|host|gpu|video)?[ _-]?memory|bad_alloc|bad allocation|(?:unable|failed|cannot) to allocate|insufficient gpu memory/i],
  ['other-site',/^The other GPU site failed|^The coordinator stopped before/],
  ['other-site',/^The (?:request|decoder|GPU stage)(?: failed)? on the coordinator/],
  ['stopped',/^GPU (?:site|run) stopped|^Stopped by the operator|^The registration server is stopping|^The coordinator (?:released|revoked)/],
  ['worker-exited',/^The Flash stage on \S+ stopped/],
  ['timeout',/timed out|deadline exceeded/i],
  ['decoder-exited',/^Decoder exited|^Flash decoder pipe closed/],
  ['wrong-file',/wrong (?:GPU shard|model artifact|MXFP4 output stage)|checksum mismatch|hash mismatch/i],
  ['protocol-error',/wrong expert reply|hand-off|nonfinite|(?:wrong|invalid|incomplete|unexpected) Flash (?:request|reply|sequence|frame|drain|prefill)|wrong GPU (?:return|frame) length|wrong GPU deployment|(?:wrong|unknown|invalid|nonfinite) (?:value for the )?link|unexpected GPU|unexpected run report|expected a run report|invalid run report|wrong run report|mismatched peer|stale peer/i],
  ['connection-lost',/unexpected EOF|connection (?:ended|closed)|listener closed/i]
];
const lostCodes=new Set(['ECONNRESET','ECONNREFUSED','EHOSTUNREACH','ENETUNREACH','EPIPE','ERR_STREAM_DESTROYED','ERR_STREAM_PREMATURE_CLOSE']);
function reasonOf({message,code,worker}) {
  const text=typeof message==='string'?message.slice(0,65536):'';
  const found=code==='ERR_ASSERTION'?'assertion':code==='ENOMEM'?'out-of-memory':code==='ETIMEDOUT'?'timeout':
    clues.find(([,re])=>re.test(text))?.[0]??(lostCodes.has(code)||/\b(?:EPIPE|ECONNRESET)\b/.test(text)?'connection-lost':'other');
  // The pipe of a local worker closes when its process ends.
  return found==='connection-lost'&&worker!==null?'worker-exited':found;
}
const publicFields=(phase,code,reason,worker)=>{
  const safe=phases.has(phase)?phase:'request';
  return {phase:safe,code:codes.has(code)?code:null,reason,
    worker:Number.isSafeInteger(worker)&&worker>=0&&worker<=64?worker:null,message:'Failed during '+safe};
};
// What a site says about its own exception.
export function publicError(e,phase) {
  // A foreign exception can even have a throwing getter.
  const get=key=>{try {return e?.[key];} catch {return undefined;}};
  const {code,worker}=publicFields(phase,get('code'),null,get('gpuWorker'));
  return publicFields(phase,code,reasonOf({message:get('message'),code,worker}),worker);
}
// What another site or a saved file says. An older one gives no reason.
function failure(v,at) {
  if(v===undefined||v===null) return null;
  if(typeof v!=='object'||Array.isArray(v)) fail(at);
  const {phase,code,reason,worker}=v;
  return publicFields(phase,code,reason===undefined||reason===null?null:failures.includes(reason)?reason:'other',worker);
}
// Names the local GPU worker behind an exception, for its report.
export function blame(error,worker) {
  try {if(error instanceof Error) error.gpuWorker??=worker;} catch { /* A frozen error stays as it is. */ }
  return error;
}

const commonBatchColumns=['seq','pos','rows','startMs',
  // Coordinator: time since the last batch, the way out and back, and the pipeline.
  'gapMs','localMs','writeMs','replyMs','tailMs','maxGapMs','checkMs','queueMs','cycleMs','inFlight',
  // Other sites: from the complete header to just before the reply is written.
  'heldMs','replyQueueMs'];
const frameColumns=[...commonBatchColumns,
  // serviceMs includes the pipe to the worker.
  ...Array.from({length:maxWorkerSlots},(_,i)=>['idle','queue','service','gpu'].map(k=>k+i+'Ms')).flat()];
const joinFields=['Seq','Rows','Ms','ServiceMs','WaitMs','QueuedMs'];
const joinColumns=Array.from({length:maxWorkerSlots},(_,i)=>joinFields.map(field=>'join'+i+field));
// The lab's original reports repeat the ID, width and frame count, but
// store the four times only on the first frame. Order them like joinFields
// for conversion. Keep these columns on the echo of a lab worker's part.
const executionColumns=joinColumns.map((_,i)=>['execution'+i,'computeRows'+i,'decode'+i+'Ms',
  'execution'+i+'Ms','gather'+i+'Ms','backlog'+i+'Ms','frames'+i]);
const joinInvalid=joinColumns.map((_,i)=>'join'+i+'Invalid');
export const batchColumns=[...frameColumns,...joinColumns.flat(),...executionColumns.flat(),...joinInvalid];

// Frame positions are the common clock across workers. Each worker may combine
// a different set of consecutive prompt frames. Retain a group only if every
// member is present and agrees, including across a truncated prompt table.
// Bad optional data must never cost the frame timings or another card's joins.
function readJoined(source,{batches,gpus,options}) {
  const c=batches.columns,n=c.seq.length;
  if(!n) return;
  const timed=x=>Number.isFinite(x)&&x>0&&x<600000;
  for(const [slot,names] of joinColumns.slice(0,gpus.length).entries()) {
    // If a group is damaged, keep the diagnostics but never train on
    // run_ms / frames as though it were an independent GPU measurement.
    const old=executionColumns[slot],lab=old.some(key=>Object.hasOwn(source,key));
    const flag=joinInvalid[slot];
    const reject=()=>{(c[flag]??=Array(n).fill(null))[0]=1;};
    if(Object.hasOwn(source,flag)) reject();
    const values=(lab?old:names).map(key=>Object.hasOwn(source,key)?source[key]:undefined);
    if(values.every(v=>v===undefined)) continue;
    if(values.some((v,j)=>(lab||j<3||v!==undefined)&&(!Array.isArray(v)||v.length!==n))) {reject();continue;}
    const [seq,rows,ms,service,wait,queued,frames]=values;
    for(let i=0,end;i<n;i=end) {
      end=i+1;
      if(seq[i]!==c.seq[i]) {
        if(values.some(v=>v?.[i]!=null)) reject();
        continue;
      }
      while(end<n&&seq[end]===seq[i]) end++;
      // BATCH also describes standalone executions. An unmarked Flash
      // worker knows no prompt boundary, but verification never has 16 rows.
      if(end-i===1&&queued?.[i]!=null&&rows[i]===c.rows[i]&&
         (options?.promptTokens==null?c.rows[i]!==16:c.pos[i]>=options.promptTokens)) continue;
      if((end-i===1&&queued?.[i]==null)||end-i>(options?.pipeline??maxJoinedFrames)||
         !Number.isSafeInteger(rows[i])||rows[i]<1||rows[i]>maxJoinedRows||
         (options?.promptTokens!=null&&c.pos[i]+rows[i]>options.promptTokens)||
         !timed(ms[i])||(service?.[i]!=null&&!timed(service[i]))||
         [wait?.[i],queued?.[i]].some(t=>t!=null&&t!==0&&!timed(t))||
         (lab&&queued[i]==null)||(queued?.[i]!=null&&(wait?.[i]==null||service?.[i]==null||
          service[i]<ms[i]||queued[i]<wait[i]))) {reject();continue;}
      let total=0;
      for(let j=i;j<end;j++) {
        if(c.seq[j]!==seq[i]+j-i||c.pos[j]!==c.pos[i]+total||(lab&&frames[j]!==end-i)||
           values.some((v,k)=>lab&&k>=2&&k<6&&j>i?v[j]!==null:v?.[j]!==v?.[i])) {total=-1;break;}
        total+=c.rows[j];
      }
      if(total!==rows[i]) {reject();continue;}
      names.forEach((name,k)=>{
        if(values[k]) (c[name]??=Array(n).fill(null)).fill(values[k][i]??null,i,end);
        else if(k<5) c[name]??=Array(n).fill(null);
      });
      if(lab) old.forEach((name,k)=>(c[name]??=Array(n).fill(null)).fill(values[k][i],i,k>=2&&k<6?i+1:end));
    }
  }
}
export const roundColumns=['batch','draft','accepted','committed','trimmed','ms','draftMs','targetMs','commitMs',
  'headMs','submitMs','waitMs','tailMs','syncMs','hashMs',
  // Sending the next draft before the reply: 0 none, 1 used, 2 discarded. Steps
  // then overlap, so their parts no longer add up. `discarded` counts batches
  // thrown away since the step before.
  'ahead','discarded'];
export const aheadStates=['none','used','discarded'];
// One decoder step without its tokens.
export const reportRounds=steps=>steps.map(({draft,accepted,committed,trimmed,ms,draftMs,targetMs,commitMs,headMs,submitMs,waitMs,tailMs,syncMs,hashMs,batch,ahead,discarded})=>
  ({batch,draft,accepted,committed,trimmed,ms,draftMs,targetMs,commitMs,headMs,submitMs,waitMs,tailMs,syncMs,hashMs,
    ahead:ahead===undefined?undefined:Math.max(0,aheadStates.indexOf(ahead)),discarded}));

// Border telemetry is separate from activation bytes. Keep it optional
// so old sessions and direct links without a shared layer stay unchanged.
const coarse=check=>(v,at)=>{
  const n=check(v,at);
  return n===null?null:Number(n.toPrecision(2));
};
const borderSummary=object({
  layer:positive(64),side:need(oneOf('first','second')),
  phases:list(need(object({phase:need(oneOf('prefill','decode','unknown')),batches:positive(maxContext),bytes:need(coarse(int(1e13)))})),2),
  timing:object({samples:positive(maxContext),routeMs:coarse(num(0)),expertsMs:coarse(num(0)),waitMs:coarse(num(0))})
});
const linkFields=object({from:need(int(maxSites-1)),to:need(int(maxSites-1)),
  rttMs:object({start:span,end:span}),
  startup:object({upMbps:need(num(0)),downMbps:need(num(0)),batchBytes:positive(16+16*67584)}),
  upMbps:num(0),downMbps:num(0),batchBytes:int(),
  // Local network or internet: the result, which site decided it, and what this site said.
  network:object({class:oneOf(...linkClasses),reason:oneOf(...linkReasons),by:oneOf(...linkDeciders),own:oneOf(...linkClasses),ownReason:oneOf(...linkReasons)}),
  // Between two machines of a longer chain: the way that the frames took, and why not directly.
  path:oneOf('direct','relay'),fallback:word,standby:flag,
  // Values and headers of model frames only. A newer site can name a newer format.
  format:word,sentBytes:int(),receivedBytes:int(),packMs:num(0),unpackMs:num(0),
  tcp:object({rttMs:num(0),minRttMs:num(0),retransmits:int(),segments:int(),outOfOrder:int()})});
function link(v,at) {
  const clean=linkFields(v,at);
  if(clean?.path==='direct'&&v.border!=null) {
    const b=borderSummary(v.border,at+'.border');
    if(!b.phases.length||new Set(b.phases.map(p=>p.phase)).size!==b.phases.length||
       (b.phases.length>1&&b.phases.some(p=>p.phase==='unknown'))||
       (b.side==='first'?clean.to!==clean.from+1:clean.from!==clean.to+1)) fail(at+'.border');
    clean.border=b;
  }
  return clean;
}
const gpu=object({index:need(int(64)),device:match(/^(Vulkan\d{1,3}|CPU)$/),name:word,backend:word,path:word,experts:word,
  arch:word,driver:word,librarySha256:hash,workerSha256:hash,tested:oneOf('known','here'),firstLayer:int(64),lastLayer:int(64),layers:int(64),
  loadMs:num(0),weightBytes:int(),stateBytes:int(),scratchBytes:int(),totalBytes:int(),freeAtLaunchBytes:int(),
  usedBytes:object({start:int(),peak:int(),end:int()}),coreMHz:span,celsius:span,watts:span,busyPercent:span,
  lateShaders:int(),newGraphs:int(),
  // Flash decoder with its draft model. A moved suffix on either model is
  // described on its owner, and charged to the card that holds it.
  // `handoff` is how batches reach this worker: from its parent, or from the worker before.
  handoff:oneOf('pipe','shared'),decoderBytes:int(),moved:object({to:int(64),layer:int(64),firstExpert:int(4096),weightBytes:int(),scratchBytes:int()}),
  // Drop private set digests too, including those from older peers or files.
  splits:list(object({to:int(64),layer:int(64),experts:int(511),bytes:int(),kind:word,sameKernel:flag}),256)});
// The large tables. One bad value costs its own table, never the whole part.
const tables={
  batches:{names:batchColumns,read:table(frameColumns,maxBatches),check(b,options) {
    for(const name of ['seq','pos','rows']) if(!b[name]) fail('batches.'+name);
    if(b.seq.some((seq,i)=>i&&seq<=b.seq[i-1])) fail('batches.seq');
    if(b.pos.some((pos,i)=>pos+b.rows[i]>maxContext)) fail('batches.pos');
    if(b.inFlight?.some((depth,i)=>depth*(options?.rows??b.rows[i])>maxPrefillRows)) fail('batches.inFlight');
  }},
  rounds:{names:roundColumns,read:table(roundColumns,maxRounds),check(r,options) {
    if(!Object.keys(r).length) return;
    for(const name of ['draft','accepted','committed']) if(!r[name]) fail('rounds.'+name);
    for(let i=0;i<r.draft.length;i++) {
      const d=r.draft[i],a=r.accepted[i],c=r.committed[i];
      // A forced replay may commit multiple rows without accepting a draft.
      if(d>(options?.maxDraft??maxGpuDraft)) fail('rounds.draft');
      if(a>d||a>c) fail('rounds.accepted');
      if(c>d+1) fail('rounds.committed');
      if((r.trimmed?.[i]??0)>d+1-c) fail('rounds.trimmed');
    }
  }}
};
function readTables(value,part) {
  // A peer may already have discarded a table. Compare names as strings
  // without using a wire value as an object key. At most one reason per
  // missing table survives, and a local validation error takes precedence.
  const dropped=Array.isArray(value.dropped)?value.dropped.slice(0,16):[];
  part.dropped=[];
  for(const [name,{names,read,check}] of Object.entries(tables)) {
    part[name]=null;
    try {
      const rows=read(Object.hasOwn(value,name)?value[name]:undefined,name);
      if(rows) check(rows.columns,part.options);
      else {
        const prior=dropped.find(d=>d?.table===name);
        if(prior) part.dropped.push({table:name,column:names.includes(prior.column)?prior.column:null});
      }
      part[name]=rows;
    } catch(e) {
      // Only fixed column names leave this site, not the value.
      const column=/ (?:batches|rounds)\.(\w+)$/.exec(e.message)?.[1];
      part.dropped.push({table:name,column:names.includes(column)?column:null});
    }
  }
}
const partFields=object({
  kind:need(oneOf(partKind)),id:match(/^[a-f0-9]{16}$/),site:need(int(maxSites-1)),role:need(oneOf('coordinator','worker')),
  platform:oneOf('win32','linux','other'),status:need(oneOf(...statuses)),
  error:failure,
  started:time,ended:time,
  software:object({version:word,node:word,modelSha256:hash,headSha256:hash,decoderSha256:hash}),
  options:object({profile:word,context:int(maxContext),promptTokens:int(maxContext),sessionTokens:int(maxContext),outputCap:int(maxContext),capacity:int(maxContext),rows:int(64),pipeline:int(maxJoinedFrames),
    draftMode:word,policy:word,maxDraft:int(maxGpuDraft),returnMode:oneOf('full','head'),warmup:flag,warmPrefix:int(),resident:flag,
    request:int(),reused:flag,layerCounts:list(int(64),64)}),
  result:object({promptTokens:int(),outputTokens:int(),stop:oneOf('cap','eog'),firstTokenMs:num(0),wallMs:num(0),hashMs:num(0),requestMs:num(0),
    preflightMs:num(0),routeStartupMs:num(0),decoderReadyMs:num(0),warmupMs:num(0),
    checkpoints:int(),localParity:flag,tokensMatch:flag,
    // Batches and rows of the output phase, with those sent ahead for nothing.
    ahead:object({pattern:word,batches:int(),rows:int(),discardedBatches:int(),discardedRows:int()}),
    // The first tokens compared with a reference stay on this site's own report.
    upBytes:int(),downBytes:int()}),
  timing:flag,
  gpus:list(need(gpu),64),
  machine:object({cpus:int(4096),cpuPercent:span,ownCpuPercent:span,memoryBytes:int(),freeMemoryBytes:object({start:int(),low:int(),end:int()}),samples:int()}),
  links:list(need(link),maxSites*maxSites),
  shaders:object({count:int(),ms:num(0),events:list(object({pos:int(),rows:int(64),count:int(),ms:num(0),worker:int(64)}),64)})
});

export function checkPart(value) {
  const part=partFields(value,'part')??fail('part');
  if((part.site===0)!==(part.role==='coordinator')) fail('site role');
  if(part.options?.rows===0||part.options?.pipeline===0||part.options?.rows*part.options?.pipeline>maxPrefillRows) fail('options');
  if(part.links.some(l=>l.from!==part.site||l.to===part.site)||new Set(part.links.map(l=>l.to)).size!==part.links.length) fail('links');
  readTables(value,part);
  if(new Set(part.gpus.map(g=>g.index)).size!==part.gpus.length) fail('gpus');
  if(part.batches) readJoined(value.batches.columns,part);
  return part;
}

// Frames of the report exchange. Each has the size of a native header, so both
// kinds can share the stream between two requests. Never sent unless negotiated.
const tag=Buffer.from('MNT1').readUInt32LE();
// `beat` is a sign of life and `ask` with value 1 ends a failed run. Only sites
// that can be part of a longer chain get either.
export const frames={ping:1,pong:2,ask:3,part:4,reports:5,beat:6,leave:7,expertAsk:8,expertPrompt:9};
// A successful, negotiated report request can carry the final evaluated
// position. Older workers and all interrupted requests use the original ask.
export function askReport(part,supported,cut=false) {
  const {promptTokens,outputTokens}=part?.result??{};
  const finalPosition=promptTokens+outputTokens-1;
  if(supported===true&&!cut&&part?.status==='ok'&&Number.isSafeInteger(promptTokens)&&promptTokens>0&&
     Number.isSafeInteger(outputTokens)&&outputTokens>0&&finalPosition<=maxContext)
    return reportFrame(frames.expertAsk,undefined,finalPosition);
  return reportFrame(frames.ask,undefined,Number(cut));
}
export function reportFrame(kind,body=Buffer.alloc(0),value=0) {
  const b=Buffer.alloc(16);
  b.writeUInt32LE(tag);
  b.writeUInt32LE(kind,4);
  b.writeUInt32LE(value,8);
  b.writeUInt32LE(body.length,12);
  return body.length?Buffer.concat([b,body]):b;
}
export const isReportFrame=raw=>raw.length>=16&&raw.readUInt32LE()===tag;
export const isBeat=raw=>isReportFrame(raw)&&raw.readUInt32LE(4)===frames.beat;
export function readReportHeader(raw) {
  if(!isReportFrame(raw)) throw Error('Expected a run report frame');
  const [kind,value,length]=[4,8,12].map(at=>raw.readUInt32LE(at));
  if(kind===frames.expertAsk&&length===0&&value>0&&value<=maxContext)
    return {kind:frames.ask,value:0,length:0,finalPosition:value};
  if(kind===frames.expertPrompt&&length===0&&value>0&&value<=maxContext)
    return {kind,value,length};
  const most={[frames.ping]:maxEcho,[frames.pong]:maxEcho,[frames.ask]:0,[frames.beat]:0,[frames.part]:maxPart,[frames.reports]:maxAll}[kind];
  if(most===undefined||length>most||value>(kind===frames.ping?maxEcho:Number(kind===frames.ask))) throw Error('Invalid run report frame');
  return {kind,value,length};
}

// The summary always fits. Give up the per-batch data before the report.
function pack(value,shorter,most,withoutExtra) {
  const encode=v=>{
    const text=JSON.stringify(v);
    if(Buffer.byteLength(text)>most*4) return null;
    const body=gzipSync(text);
    return body.length<=most?body:null;
  };
  return encode(value)??(withoutExtra?encode(withoutExtra):null)??encode(shorter())??fail('size');
}
const short=part=>({...part,batches:null,rounds:null});
export function packPart(part) {
  const clean=checkPart(part);
  const extra=clean.role==='worker'&&cleanExpertSite(part.expertTotals,clean);
  // One hop only. Preserve the full ordinary timing table in preference
  // to optional counters if they would push a part over its size limit.
  if(extra) return pack({...clean,expertTotals:extra},()=>short(clean),maxPart,clean);
  return pack(clean,()=>short(clean),maxPart);
}
export function packParts(parts,missing=[]) {
  const clean=checkParts(parts,missing);
  return pack(clean,()=>({...clean,parts:clean.parts.map(short)}),maxAll);
}
const unpack=(body,most)=>{
  if(!(body instanceof Uint8Array)||!body.length||body.length>most) fail('size');
  return JSON.parse(gunzipSync(body,{maxOutputLength:most*4}).toString('utf8'));
};
export async function readBody(read,length) {
  if(!Number.isSafeInteger(length)||length<0||length>maxAll) fail('size');
  const pieces=[];
  for(let left=length;left>0;left-=2**20) pieces.push(await read(Math.min(left,2**20)));
  return Buffer.concat(pieces);
}

// A peer's part that breaks a rule is dropped. The stream itself stays in step.
export function readPart(body,site) {
  const value=unpack(body,maxPart),part=checkPart(value);
  if(part.site!==site||part.role!=='worker') throw Error('Unexpected run report part');
  const extra=cleanExpertSite(value.expertTotals,part);
  if(extra) part.expertTotals=extra; // checkParts strips this before rebroadcast
  return part;
}
export function checkParts(parts,missing,{local=false}={}) {
  if(!Array.isArray(parts)||!parts.length||parts.length>maxSites) fail('list');
  const clean=parts.map(checkPart),absent=list(need(absence),maxSites)(missing,'missing');
  const sites=[...clean,...absent].map(p=>p.site);
  if((!local&&clean[0].role!=='coordinator')||new Set(sites).size!==sites.length||sites.some(s=>s>=sites.length)) fail('order');
  return {parts:clean,missing:absent};
}
// Compare both sides in the same schema. Unknown future fields disappear
// during validation, but a known measurement cannot be added or removed.
// Only explicitly versioned extensions may be absent on older coordinators.
export function readParts(body,own) {
  const {parts,missing}=unpack(body,maxAll),clean=checkParts(parts,missing);
  if(own) {
    const sent=checkPart(own),index=parts.findIndex(p=>p.site===sent.site),back=parts[index];
    if(!back||['kind','id','site','role','status','started','ended'].some(key=>back[key]!==sent[key])) fail('own part');
    if(!Object.hasOwn(back,'dropped')) sent.dropped=[];
    if(sent.error&&back.error) for(const key of ['reason','worker'])
      if(!Object.hasOwn(back.error,key)) sent.error[key]=null;
    sent.gpus.forEach((g,i)=>{if(back.gpus?.[i]&&!Object.hasOwn(back.gpus[i],'handoff')) g.handoff=null;});
    // The size fallback explicitly nulls both tables together.
    if(back.batches===null&&back.rounds===null) sent.batches=sent.rounds=null;
    if(JSON.stringify(clean.parts[index])!==JSON.stringify(sent)) fail('own part');
  }
  return clean;
}

const quantile=(sorted,q)=>sorted[Math.max(0,Math.ceil(q*sorted.length)-1)];
// Not a part of spread(), whose fields travel in the parts.
export function p99(values) {
  const v=values.filter(Number.isFinite).sort((a,b)=>a-b);
  return v.length?round(quantile(v,.99)):null;
}
export function spread(values) {
  const v=values.filter(Number.isFinite).sort((a,b)=>a-b);
  return v.length?{n:v.length,min:round(v[0]),p50:round(v.length%2?v[v.length>>1]:(v[v.length/2-1]+v[v.length/2])/2),
    p95:round(quantile(v,.95)),max:round(v.at(-1))}:null;
}

// Measure one connection before the first request and briefly after the last
// reply. `ask(bytes,back)` sends that many bytes and waits for `back` bytes.
export async function measureLink(ask,{small=10,large=3,bytes=0,now=()=>performance.now()}={}) {
  const timed=async(up,down)=>{const t=now();await ask(up,down);return now()-t;};
  const times=[],up=[],down=[];
  for(let i=0;i<small;i++) times.push(await timed(0,0));
  const base=Math.min(...times);
  if(bytes) for(let i=0;i<large;i++) {
    up.push(await timed(bytes,0));
    down.push(await timed(0,bytes));
  }
  // The best of a few transfers. TCP is still opening its window, so the link
  // can be faster than this, not slower.
  const rate=values=>values.length?round(bytes*8/1000/Math.max(Math.min(...values)-base,.001),1):null;
  return {rttMs:spread(times),batchBytes:bytes||null,upMbps:rate(up),downMbps:rate(down)};
}

export async function sendFrame(socket,kind,body,value,ms) {
  await limit(send(socket,reportFrame(kind,body,value)),ms);
}

// One marker per *native* execution. Unlike the usual segment lines this is
// not a per-frame timing, so never silently substitute it for a segment.
const joinMarker=/^MOENET_GPU_JOIN (\d+) (\d+) (\d+) (\d+(?:\.\d+)?) (\d+(?:\.\d+)?) (\d+(?:\.\d+)?)$/;
const batchMarker=/^MOENET_GPU_BATCH (\d+) (\d+) (\d+) (\d+(?:\.\d+)?) (\d+(?:\.\d+)?) (\d+(?:\.\d+)?) (\d+(?:\.\d+)?)$/;
function writeJoined(columns,index,slot,samples,markers) {
  if(!markers.size&&!samples.some(w=>w?.joined)) return;
  let current;
  const joined=samples.map((w,i)=>{
    const seq=columns.seq[i],marker=markers.get(index+'/'+seq);
    if(marker) {
      if(columns.seq[i+marker.frames-1]===seq+marker.frames-1) current=marker;
      else (columns[joinInvalid[slot]]??=Array(samples.length).fill(null))[0]=1;
    }
    if(current&&seq>=current.seq+current.frames) current=undefined;
    return w?.joined??current;
  });
  if(!joined.some(Boolean)) return;
  const names=joinColumns[slot];
  for(const [i,key] of ['seq','rows','ms','serviceMs','waitMs','queuedMs'].entries())
    columns[names[i]]=joined.map(g=>i<2?g?.[key]??null:round(g?.[key]));
}

// Collects one site's side of a request where the timing lines are printed.
// Every method is cheap: it stores numbers and does no input or output.
export class RunRecorder {
  constructor({id=null,site=0,role='coordinator',version=null,sampler,slots=reportWorkerSlots,joinedBatches=false,now=()=>new Date()}={}) {
    Object.assign(this,{id,site,role,version,sampler,slots,joinedBatches,now,gpus:new Map(),options:{},software:{},links:new Map(),open:false,phase:'setup',timing:true});
    this.#reset();
  }
  #reset() {
    this.batches=[];this.gpuMs=new Map();this.joins=new Map();this.invalidJoins=new Set();
    this.origin=performance.now();this.started=this.now();
    this.shaders=[];this.graphs=new Map();this.omitted=0;this.omittedFrom=null;this.omittedThrough=0;
  }
  set(fields) {Object.assign(this.options,fields);}
  // Called for a request by the coordinator, and at position zero elsewhere.
  begin(phase='request') {
    this.#reset();
    this.open=true;
    this.phase=phase;
    this.sampler?.begin();
  }
  gpu(index,fields) {
    // Names from a driver. Keep plain words only.
    for(const key of ['name','driver','arch','path']) if(typeof fields[key]==='string')
      fields={...fields,[key]:fields[key].replace(/[^A-Za-z0-9 ()+.,_-]+/g,' ').trim().slice(0,64)||undefined};
    this.gpus.set(index,{...this.gpus.get(index),index,...Object.fromEntries(Object.entries(fields).filter(([,v])=>v!==undefined))});
  }
  link(from,to,fields) {
    const key=from+'>'+to,old=this.links.get(key);
    this.links.set(key,{...old,from,to,...fields,rttMs:{...old?.rttMs,...fields.rttMs}});
  }
  batch(record) {
    this.sampler?.touch();
    // Keep the start of a very long prompt and everything recent.
    if(this.batches.length>=maxBatches) {
      const removed=this.batches.splice(maxBatches>>2,1024);
      // Native timestamps can arrive on stderr before or after the batch.
      // Evict them with the corresponding rows on every local worker.
      this.omittedFrom??=removed[0].seq;
      this.omittedThrough=removed.at(-1).seq;
      for(const index of this.gpus.keys()) for(const {seq} of removed) {
        this.gpuMs.delete(index+'/'+seq);
        this.joins.delete(index+'/'+seq);
      }
      this.omitted+=1024;
    }
    this.batches.push({...record,startMs:record.at-this.origin});
  }
  // The worker prints these lines whether or not a report is made.
  line(index,line) {
    const batch=line.startsWith('MOENET_GPU_BATCH ');
    if(batch||line.startsWith('MOENET_GPU_JOIN ')) {
      if(this.joinedBatches!==true) return;
      const match=line.length<=256&&(batch?batchMarker:joinMarker).exec(line);
      if(!match||this.joins.size>=maxBatches*maxWorkerSlots) {this.invalidJoins.add(index);return;}
      const [,seq,frames,rows,a,b,waitMs,queuedMs]=match.map(Number);
      // BATCH prints total worker service before the backend decode time.
      // Neither interval includes time spent waiting or queued before start.
      const [ms,serviceMs]=batch?[b,a]:[a,b];
      if(this.omitted&&seq>=this.omittedFrom&&seq<=this.omittedThrough) return;
      if(seq<1||seq+frames-1>0xffffffff||frames<(batch?1:2)||frames>maxJoinedFrames||rows<frames||rows>maxJoinedRows||
         ![ms,serviceMs,waitMs,queuedMs??0].every(Number.isFinite)) {this.invalidJoins.add(index);return;}
      this.joins.set(index+'/'+seq,{seq,frames,rows,ms,serviceMs,waitMs,queuedMs});
      return;
    }
    const m=/^MOENET_GPU_SEGMENT (\d+) (\d+) (\d+) (\d+(?:\.\d+)?)$/.exec(line);
    if(m) {
      const seq=Number(m[1]);
      if(this.omitted&&seq>=this.omittedFrom&&seq<=this.omittedThrough) return;
      this.gpuMs.set(index+'/'+seq,Number(m[4]));
      return;
    }
    const slice=/ WEIGHT_BYTES (\d+) CACHE_BYTES (\d+)$/.exec(line);
    if(slice&&this.gpus.has(index)) this.gpu(index,{weightBytes:Number(slice[1]),stateBytes:Number(slice[2])});
    const native=/^MOENET_GPU_MEMORY WEIGHTS (\d+) STATE (\d+) SCRATCH (\d+) /.exec(line);
    if(native) this.gpu(index,{weightBytes:Number(native[1]),stateBytes:Number(native[2]),scratchBytes:Number(native[3])});
    if(line.startsWith('MOENET_GPU_GRAPH ')) this.graphs.set(index,(this.graphs.get(index)??0)+1);
    if(line.startsWith('MOENET_GPU_SHADERS {')) {
      try {
        const {pos,rows,count,shadercMs,driverMs}=JSON.parse(line.slice('MOENET_GPU_SHADERS '.length));
        if([pos,rows,count].every(Number.isSafeInteger)) this.shaders.push({pos,rows,count,ms:round(shadercMs+driverMs,1),worker:index});
      } catch { /* A diagnostic line cut short is not an error of the run. */ }
    }
  }
  // Standard error can lag behind the last reply.
  async settle(ms=250) {
    if(!this.timing) return;
    const until=performance.now()+ms,last=this.batches.at(-1);
    const indexes=last?.workers?.map(w=>w.index)??[];
    while(performance.now()<until&&indexes.some(i=>!this.gpuMs.has(i+'/'+last.seq))) await new Promise(r=>setTimeout(r,10));
  }
  // Ends the request and returns this site's part. Keeps loaded state for the next.
  finish(status,{error,result,rounds,at=this.phase}={}) {
    this.open=false;
    const {gpus={},machine}=this.sampler?.finish()??{};
    const slots=[...this.gpus.keys()].sort((a,b)=>a-b);
    const pick=(b,name)=>b[name]===undefined?null:round(b[name]);
    const columns=Object.fromEntries(commonBatchColumns.map(name=>[name,this.batches.map(b=>pick(b,name))]));
    slots.slice(0,this.slots).forEach((index,i)=>{
      const samples=this.batches.map(b=>b.workers?.find(w=>w.index===index));
      for(const [key,name] of [['idleMs','idle'],['queueMs','queue'],['serviceMs','service']])
        columns[name+i+'Ms']=samples.map(sample=>round(sample?.[key]));
      columns['gpu'+i+'Ms']=this.batches.map(b=>this.gpuMs.get(index+'/'+b.seq)??null);
      // Old coordinators discard unknown columns, breaking the own-part
      // echo check. Only emit on an explicitly negotiated session.
      if(this.joinedBatches===true&&i<maxWorkerSlots) {
        writeJoined(columns,index,i,samples,this.joins);
        if(this.invalidJoins.has(index)&&samples.length) (columns[joinInvalid[i]]??=Array(samples.length).fill(null))[0]=1;
      }
    });
    for(const name of Object.keys(columns)) if(columns[name].every(x=>x===null)&&!['seq','pos','rows'].includes(name)) delete columns[name];
    const logged=process.env.MOENET_GPU_SHADERS==='1';
    const shaders=logged?{count:this.shaders.reduce((s,x)=>s+x.count,0),ms:round(this.shaders.reduce((s,x)=>s+x.ms,0),1),events:this.shaders.slice(0,64)}:null;
    const kept=rounds?.slice(-maxRounds);
    return checkPart({kind:partKind,id:this.id,site:this.site,role:this.role,
      platform:['win32','linux'].includes(process.platform)?process.platform:'other',status,
      error:error?publicError(error,at):null,
      started:this.started.toISOString(),ended:this.now().toISOString(),
      software:{version:this.version,node:process.version.slice(1),...this.software},options:this.options,result,timing:this.timing,
      gpus:slots.map(index=>({...this.gpus.get(index),...gpus[index],
        ...(logged&&{lateShaders:this.shaders.filter(s=>s.worker===index).reduce((s,x)=>s+x.count,0),newGraphs:this.graphs.get(index)??0})})),
      machine,links:[...this.links.values()],shaders,
      batches:{omitted:this.omitted,columns},
      ...(kept&&{rounds:{omitted:rounds.length-kept.length,columns:Object.fromEntries(roundColumns
        .filter(name=>kept.some(r=>r[name]!==undefined&&r[name]!==null))
        .map(name=>[name,kept.map(r=>r[name]===undefined?null:round(r[name]))]))}})
    });
  }
}
