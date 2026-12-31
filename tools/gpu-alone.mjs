// A session whose layers are all on the coordinator's own cards. One process
// drives the decoder and every worker, so nothing passes through a socket and
// there is no other site to wait for. The weights stay loaded between requests.
import {gpuWarmReserve,maxGpuDraft,maxRows} from '../runtime/wan/context.mjs';
import {mtp} from '../runtime/wan/decoder.mjs';
import {requireTimings} from '../runtime/wan/gpu-cards.mjs';
import {gpuModel} from '../runtime/wan/gpu-model.mjs';
import {maxPipeline} from '../runtime/wan/lanes.mjs';
import {linkFormats} from '../runtime/wan/link-format.mjs';
import {limit} from '../runtime/wan/peer.mjs';
import {checkReuse,residentSettings} from './gpu-benchmark.mjs';
import {chooseGpuLayout,gpuPlan} from './gpu-plan.mjs';
import {stageCap} from './native-long.mjs';

// This computer's own limits, in the form that a connected machine announces.
const own={limits:{rows:maxRows,depth:maxPipeline,drafts:maxGpuDraft,ahead:true},formats:linkFormats,extended:true,resident:true,link:{class:'local'}};
const problem=e=>e?.message??String(e);

// `claim` reserves the coordinator and returns what frees it. `open` checks the
// model files and gives the parts of the session that never change.
export function aloneDesk({profile,cards,idleMs,log,settle,coordinator,claim,open,run}) {
  let current,last;
  const layers={localCards:cards.length,alone:true};

  async function start(message) {
    const {tokens,outputTokens=stageCap,returnMode}=message;
    for(const key of ['id','wanFormat','lanFormat']) if(message[key]) throw Error('run --alone uses no other machine and no link format');
    if(message.with?.length||message.without?.length) throw Error('run --alone uses no other machine. Leave out --with and --without');
    if(cards.length<2) throw Error('run --alone needs several GPUs here. Start the server with --coordinator-device Vulkan0,Vulkan1');
    if(returnMode!==undefined&&!['full','head'].includes(returnMode)) throw Error('Choose --return full or head');
    if(returnMode==='head'&&!gpuModel(profile).tail) throw Error('Head return requires MXFP4');
    const session=current?.session;
    if(current&&current.status!=='resident') throw Error('Need an idle coordinator');
    const {rows,draftMode,policy,depth,prime,task}=await settle([{...own,session}],message);
    if((returnMode??session?.returnMode)==='head'&&depth<=1) throw Error('Head return requires pipeline depth > 1');
    // Another command can have come first while the settings were checked.
    if(current&&(current.session!==session||current.status!=='resident')) throw Error('Need an idle coordinator');
    task.linkFormat='float32';
    const said=tokens+' input tokens, '+rows+' rows per batch and up to '+depth+' batches in flight, '+(policy??draftMode)+' drafting';
    if(current) {
      checkReuse(session,tokens,outputTokens,depth,prime,rows,draftMode);
      if(returnMode!==undefined&&returnMode!==session.returnMode) throw Error('Release the loaded session to change --return');
      current.wake(task);
      return 'Starting the loaded session on this computer, '+said;
    }
    const free=claim(),began=performance.now();
    const mine=current={status:'starting',requests:0};
    const release=()=>{if(current===mine) current=undefined;free();};
    try {
      const settings=mine.session={...residentSettings(gpuPlan(tokens,0,profile,undefined,outputTokens,rows,draftMode,false,[],undefined,layers),depth,prime,true),
        draftPolicy:policy??(draftMode==='adaptive'?'wan-v1':draftMode),returnMode:returnMode??'full'};
      const {file,cache,channel}=await open(),{cards:devices,held}=await coordinator(rows);
      if(held.length!==28) throw Error('This computer has only '+held.length+' of 28 layer files. Run layers split');
      requireTimings(devices,rows);
      // The planner places the decoder's card first and the others behind it, as if
      // they were another machine's. Only the memory and the times of the cards count.
      const placement=chooseGpuLayout({tokens,profile,devices,outputCap:settings.capacity,rows,draftMode,flexible:true,layers:{localCards:1},returnHead:settings.returnMode==='head'});
      mine.layerCounts=placement.layerCounts;
      log('Placement on this computer '+JSON.stringify({layerCounts:placement.layerCounts,devices:placement.devices.map(({id,estimatedVramBytes,spareBytes})=>({id,estimatedVramBytes,spareBytes}))}));
      const {capacity,context}=settings;
      mine.channel={...channel,alone:true,cache,layerFiles:true,placement,layerCounts:placement.layerCounts,returnMode:settings.returnMode,
        peerWorkers:[],transfer:null,requestedAt:began,placementMs:performance.now()-began,
        capacity,warmPrefix:prime&&tokens>2048?Math.min(tokens,context-gpuWarmReserve(draftMode==='fixed'?mtp.width:maxGpuDraft)):0,
        rows,pipeline:depth,draftMode,resident:true,completed:0,nextRequest:out=>next(mine,out)};
      if(mine.stopped) throw Error('The registration server is stopping');
      mine.status='running';
      mine.done=Promise.resolve(run({...task,config:file,execute:true},mine.channel)).catch(e=>{
        last=problem(e);
        log('Session on this computer failed. '+last);
      }).finally(release);
    } catch(e) {
      last=problem(e);
      release();
      throw e;
    }
    return 'Starting on this computer with layers '+mine.layerCounts.join('/')+' on '+cards.join(', ')+', '+said;
  }

  async function next(mine,out) {
    mine.requests++;
    last='Report written to '+out;
    log('Finished on this computer, report '+out);
    if(mine.stopped) return null;
    const {promise,resolve}=Promise.withResolvers();
    mine.wake=task=>{
      mine.status=task?'running':'releasing';
      delete mine.idleUntil;
      resolve(task&&{...task,requestedAt:performance.now()});
    };
    mine.idleUntil=Date.now()+idleMs;
    mine.status='resident';
    const timer=setTimeout(()=>mine.wake(null),idleMs);
    try {return await promise;}
    finally {clearTimeout(timer);}
  }

  return {
    run:start,
    get idle() {return current?.status==='resident';},
    status() {
      if(!current&&last===undefined) return undefined;
      const {status='offline',layerCounts,requests,idleUntil,session}=current??{};
      return {status,devices:cards,layerCounts,requests,idleUntil,session,last};
    },
    release() {
      if(current?.status!=='resident') throw Error('Release requires an idle loaded session');
      current.wake(null);
      return 'Releasing the session on this computer';
    },
    async close() {
      const mine=current;
      if(!mine) return;
      mine.stopped=true;
      if(mine.status==='resident') mine.wake(null);
      else mine.channel?.stop?.();
      if(mine.done) await limit(mine.done,15000).catch(()=>{});
    }
  };
}
