// What one site knows about one request, and how sites hand it to each other.
// A part holds numbers and a few fixed words only: never text, token ids, host
// names, addresses, user names, paths or enrollment codes. Another site's part
// is untrusted data. Only the fields below survive, each with a type and limit.
import {gunzipSync,gzipSync} from 'node:zlib';
import {limit,send} from './peer.mjs';

export const partKind='moenet-run-part-v1',reportKind='moenet-run-report-v1';
export const maxSites=16,maxBatches=12288,maxRounds=8192;
const maxPart=4*2**20,maxAll=16*2**20;
const maxEcho=16+16*36864;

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
// Equal-length arrays of numbers. Unknown columns of a newer site are dropped.
const table=(names,max)=>(v,at)=>{
  if(v===null||v===undefined) return null;
  if(typeof v!=='object'||Array.isArray(v)||!v.columns||typeof v.columns!=='object') fail(at);
  const columns={};
  let length;
  for(const name of names) {
    const column=Object.hasOwn(v.columns,name)?v.columns[name]:undefined;
    if(column===undefined) continue;
    if(!Array.isArray(column)||column.length>max||(length??=column.length)!==column.length) fail(at+'.'+name);
    for(const x of column) if(x!==null&&!(typeof x==='number'&&Number.isFinite(x)&&Math.abs(x)<=1e15)) fail(at+'.'+name);
    columns[name]=[...column];
  }
  return {omitted:int()(v.omitted,at+'.omitted')??0,columns};
};

const word=match(/^[A-Za-z0-9][A-Za-z0-9 ()+.,_-]{0,63}$/);
const hash=match(/^[a-f0-9]{64}$/),time=match(/^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z$/);
const sentence=match(/^[\x20-\x7e]{1,240}$/);
const span=object({n:int(),min:num(),p50:num(),p95:num(),max:num()});
const statuses=['ok','failed','stopped','ended'];
// Why a site's part is missing.
export const reasons=['pending','not-offered','connection-lost','timeout','invalid'];
const absence=object({site:need(int(maxSites-1)),reason:need(oneOf(...reasons))});

export const batchColumns=['seq','pos','rows','startMs',
  // Coordinator: time since the last batch, the way out and back, and the pipeline.
  'gapMs','localMs','writeMs','replyMs','tailMs','maxGapMs','checkMs','queueMs','cycleMs','inFlight',
  // Other sites: from the complete header to just before the reply is written.
  'heldMs','replyQueueMs',
  // Up to eight local GPU workers. serviceMs includes the pipe to the worker.
  ...Array.from({length:8},(_,i)=>['idle','queue','service','gpu'].map(k=>k+i+'Ms')).flat()];
export const roundColumns=['batch','draft','accepted','committed','trimmed','ms','draftMs','targetMs','commitMs',
  'headMs','submitMs','waitMs','tailMs','syncMs','hashMs',
  // Sending the next draft before the reply: 0 none, 1 used, 2 discarded. Steps
  // then overlap, so their parts no longer add up. `discarded` counts batches
  // thrown away since the step before.
  'ahead','discarded'];
export const aheadStates=['none','used','discarded'];

const link=object({from:need(int(maxSites-1)),to:need(int(maxSites-1)),
  rttMs:object({start:span,end:span}),
  upMbps:num(0),downMbps:num(0),batchBytes:int(),
  tcp:object({rttMs:num(0),minRttMs:num(0),retransmits:int(),segments:int(),outOfOrder:int()})});
const gpu=object({index:need(int(64)),device:match(/^(Vulkan\d{1,3}|CPU)$/),name:word,backend:word,path:word,experts:word,
  arch:word,driver:word,librarySha256:hash,workerSha256:hash,firstLayer:int(64),lastLayer:int(64),layers:int(64),
  loadMs:num(0),weightBytes:int(),stateBytes:int(),scratchBytes:int(),totalBytes:int(),freeAtLaunchBytes:int(),
  usedBytes:object({start:int(),peak:int(),end:int()}),coreMHz:span,celsius:span,watts:span,busyPercent:span,
  lateShaders:int(),newGraphs:int()});
const partFields=object({
  kind:need(oneOf(partKind)),id:match(/^[a-f0-9]{16}$/),site:need(int(maxSites-1)),role:need(oneOf('coordinator','worker')),
  platform:oneOf('win32','linux','other'),status:need(oneOf(...statuses)),
  error:object({phase:oneOf('setup','load','warm-up','prompt','output','request'),code:match(/^[A-Z][A-Z0-9_]{0,39}$/),message:sentence}),
  started:time,ended:time,
  software:object({version:word,node:word,modelSha256:hash,headSha256:hash}),
  options:object({profile:word,context:int(),promptTokens:int(),outputCap:int(),capacity:int(),rows:int(64),pipeline:int(64),
    draftMode:word,policy:word,maxDraft:int(64),returnMode:oneOf('full','head'),warmup:flag,warmPrefix:int(),resident:flag,
    request:int(),reused:flag,layerCounts:list(int(64),64)}),
  result:object({promptTokens:int(),outputTokens:int(),stop:word,firstTokenMs:num(0),wallMs:num(0),hashMs:num(0),requestMs:num(0),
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
  shaders:object({count:int(),ms:num(0),events:list(object({pos:int(),rows:int(64),count:int(),ms:num(0),worker:int(64)}),64)}),
  batches:table(batchColumns,maxBatches),rounds:table(roundColumns,maxRounds)
});

export function checkPart(value) {
  const part=partFields(value,'part')??fail('part');
  if(part.batches&&!['seq','pos','rows'].every(k=>part.batches.columns[k])) fail('batches');
  if(new Set(part.gpus.map(g=>g.index)).size!==part.gpus.length) fail('gpus');
  return part;
}

// Free text from an exception can name a file, host or user. Keep the words up
// to the first one that could, and nothing from the operating system but its code.
export function publicError(e,phase) {
  const code=typeof e?.code==='string'&&/^[A-Z][A-Z0-9_]{0,39}$/.test(e.code)?e.code:null;
  let message=null;
  if(!e?.syscall&&!e?.generatedMessage&&!(code&&/^(E[A-Z]+|CERT|ERR_(TLS|SSL|DNS))/.test(code))) {
    const words=[];
    for(const w of String(e?.message??e).split(/\s+/)) {
      if(/[\\/@~$%<>"`{}]|\w[.:]\w|[^\x21-\x7e]|::|[0-9a-f]{12}/i.test(w)) {words.push('...');break;}
      words.push(w);
    }
    message=words.join(' ').slice(0,240).trim()||null;
  }
  return {phase,code,message};
}

// Frames of the report exchange. Each has the size of a native header, so both
// kinds can share the stream between two requests. Never sent unless negotiated.
const tag=Buffer.from('MNT1').readUInt32LE();
export const frames={ping:1,pong:2,ask:3,part:4,reports:5};
export function reportFrame(kind,body=Buffer.alloc(0),value=0) {
  const b=Buffer.alloc(16);
  b.writeUInt32LE(tag);
  b.writeUInt32LE(kind,4);
  b.writeUInt32LE(value,8);
  b.writeUInt32LE(body.length,12);
  return body.length?Buffer.concat([b,body]):b;
}
export const isReportFrame=raw=>raw.length>=16&&raw.readUInt32LE()===tag;
export function readReportHeader(raw) {
  if(!isReportFrame(raw)) throw Error('Expected a run report frame');
  const [kind,value,length]=[4,8,12].map(at=>raw.readUInt32LE(at));
  const most={[frames.ping]:maxEcho,[frames.pong]:maxEcho,[frames.ask]:0,[frames.part]:maxPart,[frames.reports]:maxAll}[kind];
  if(most===undefined||length>most||value>(kind===frames.ping?maxEcho:0)) throw Error('Invalid run report frame');
  return {kind,value,length};
}

// The summary always fits. Give up the per-batch data before the report.
const zip=value=>gzipSync(JSON.stringify(value));
const short=part=>({...part,batches:null,rounds:null});
export function packPart(part) {
  const body=zip(part);
  return body.length>maxPart?zip(short(part)):body;
}
export function packParts(parts,missing=[]) {
  const body=zip({parts,missing});
  return body.length>maxAll?zip({parts:parts.map(short),missing}):body;
}
const unpack=(body,most)=>JSON.parse(gunzipSync(body,{maxOutputLength:most*4}).toString('utf8'));
export async function readBody(read,length) {
  const pieces=[];
  for(let left=length;left>0;left-=2**20) pieces.push(await read(Math.min(left,2**20)));
  return Buffer.concat(pieces);
}

// A peer's part that breaks a rule is dropped. The stream itself stays in step.
export function readPart(body,site) {
  const part=checkPart(unpack(body,maxPart));
  if(part.site!==site||part.role!=='worker') throw Error('Unexpected run report part');
  return part;
}
export function readParts(body) {
  const {parts,missing}=unpack(body,maxAll);
  if(!Array.isArray(parts)||!parts.length||parts.length>maxSites) throw Error('Invalid run report list');
  const clean=parts.map(checkPart);
  if(clean[0].role!=='coordinator'||new Set(clean.map(p=>p.site)).size!==clean.length) throw Error('Invalid run report order');
  return {parts:clean,missing:list(need(absence),maxSites)(missing,'missing')};
}

const quantile=(sorted,q)=>sorted[Math.max(0,Math.ceil(q*sorted.length)-1)];
export function spread(values) {
  const v=values.filter(Number.isFinite).sort((a,b)=>a-b);
  return v.length?{n:v.length,min:round(v[0]),p50:round(v.length%2?v[v.length>>1]:(v[v.length/2-1]+v[v.length/2])/2),
    p95:round(quantile(v,.95)),max:round(v.at(-1))}:null;
}

// Measure one connection before the first request and briefly after the last
// reply. `ask(bytes,back)` sends that many bytes and waits for `back` bytes.
export async function measureLink(ask,{small=10,large=3,bytes=0}={}) {
  const timed=async(up,down)=>{const t=performance.now();await ask(up,down);return performance.now()-t;};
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

// Collects one site's side of a request where the timing lines are printed.
// Every method is cheap: it stores numbers and does no input or output.
export class RunRecorder {
  constructor({id=null,site=0,role='coordinator',version=null,sampler,now=()=>new Date()}={}) {
    Object.assign(this,{id,site,role,version,sampler,now,gpus:new Map(),options:{},software:{},links:new Map(),open:false,phase:'setup',timing:true});
    this.#reset();
  }
  #reset() {
    this.batches=[];this.gpuMs=new Map();this.origin=performance.now();this.started=this.now();
    this.shaders=[];this.graphs=new Map();this.omitted=0;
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
      this.batches.splice(maxBatches>>2,1024);
      this.omitted+=1024;
    }
    this.batches.push({...record,startMs:record.at-this.origin});
  }
  // The worker prints these lines whether or not a report is made.
  line(index,line) {
    const m=/^MOENET_GPU_SEGMENT (\d+) (\d+) (\d+) (\d+(?:\.\d+)?)$/.exec(line);
    if(m) {
      this.gpuMs.set(index+'/'+m[1],Number(m[4]));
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
    const columns=Object.fromEntries(batchColumns.map(name=>[name,this.batches.map(b=>pick(b,name))]));
    slots.slice(0,8).forEach((index,i)=>{
      for(const [key,name] of [['idleMs','idle'],['queueMs','queue'],['serviceMs','service']])
        columns[name+i+'Ms']=this.batches.map(b=>round(b.workers?.find(w=>w.index===index)?.[key]));
      columns['gpu'+i+'Ms']=this.batches.map(b=>this.gpuMs.get(index+'/'+b.seq)??null);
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
