import {gpuModel} from './gpu-model.mjs';
import {spawn} from 'node:child_process';
import {batchRows,contextSize,coordinatorRows as configuredRows,defaultRows,requestDeadline,gpuDraftWindow,gpuWarmReserve,maxGpuDraft,aheadPattern} from './context.mjs';
import {wanMarginal} from './wan-marginal.mjs';
import {aheadSuffix,lookupProposal} from './wan-history.mjs';
import {validateTape,replaySummary} from './gpu-experiment.mjs';
import {wanDepth} from './wan-depth.mjs';
import {wanCost,wanCostFormat} from './wan-cost.mjs';
export {maxGpuDraft};
import {cpuProfile} from './native-profile.mjs';
import {createInterface} from 'node:readline';
import {join} from 'node:path';
import {decoderDirectory,decoderProgram,checkCoordinator,checkDraftStats,coordinatorRows,cudaDecoderEnvironment,flashMtpRows} from './cuda-coordinator.mjs';
import {cardEnvironment,coordinatorEnvironment,nativeEnvironment} from './gpu-env.mjs';
import {readFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {once} from 'node:events';
import {extend,validateCost} from './net-cost.mjs';
import {replayPrice,responsiveExtend} from './online-cost.mjs';
import {frameLimit,maxPipeline,maxPrefillRows,pipelineDepth} from './lanes.mjs';
import {checkIds,rebuildForPrompts} from './own-prompt.mjs';

export const prompts={
  copy:'Copy the following record exactly. Record: north south east west frost mist rain sleet sun moon stars silver gold bronze red green blue black white. Copy: north south east',
  rejection:'A cat is a cat and a cat is a',
  prose:'A simple explanation of how clouds form is that',
  code:'Write a Python function that returns the squares of even numbers in a list. Code: def even_squares(numbers):',
  arithmetic:'A library had 120 books, lent out 35, then received 18 more. To find the number now on the shelf,',
  summary:'Summarize in one sentence. The city added two bus routes in April. Ridership rose 15 percent while fares stayed unchanged. Summary:'
};
export const general=['prose','code','arithmetic','summary'];
// Native stdin is line delimited. The report deliberately contains these public
// prompts and completions so arbitrary suites can be replayed and compared.
export function publicPrompts(inputs) {
  if(!inputs||typeof inputs!=='object'||Array.isArray(inputs)||
     !Object.keys(inputs).length||Object.keys(inputs).length>64) throw Error('Expected 1..64 named prompts');
  for(const [id,value] of Object.entries(inputs)) {
    if(!/^[a-z][a-z0-9_-]{0,47}$/.test(id)||Object.hasOwn(Object.prototype,id)||
       typeof value!=='string'||!value.trim()||/[\x00-\x1f\x7f]/.test(value)||
       Buffer.byteLength(value)>16*1024*1024||value!==Buffer.from(value).toString('utf8'))
      throw Error('Invalid public prompt name or single-line text');
    if(Object.hasOwn(prompts,id)&&value!==prompts[id]) throw Error('Cannot redefine built-in prompt '+id);
  }
  return inputs;
}
const {sha256,bytes}=gpuModel().head;
export const mtp={sha256,bytes,width:3};
export const calibrated=k=>k==='online'||k==='responsive';
export const usesCost=k=>k==='net'||calibrated(k);
const deep=k=>aheadPattern(k)!==null||k==='cost'||k==='extend'||k==='wan'||k==='marginal'||k==='history'||k==='prefix-replay';
export const methodFor=k=>aheadPattern(k)?'ahead':deep(k)||calibrated(k)?k:k==='net'?'network':k==='auto'?'adaptive':k==='probe'?'probe':k?'mtp':'greedy';
export const maxDepth=k=>deep(k)?maxGpuDraft:calibrated(k)||['net','auto','probe'].includes(k)?mtp.width:k;

export function validatePrefixes(row,n) {
  if(row.promptTokens!==n||!Array.isArray(row.prefixes)||row.prefixes.length!==Math.ceil(n/64))
    throw Error('Incomplete prefill checkpoints');
  for(const [i,entry] of row.prefixes.entries()) {
    if(!Array.isArray(entry)||entry.length!==3||entry[0]!==Math.min(64*(i+1),n)||
       !Number.isInteger(entry[1])||entry[1]<0||entry[1]>=262144||
       typeof entry[2]!=='string'||!/^[a-f0-9]{64}$/.test(entry[2]))
      throw Error('Bad prefill checkpoint at batch '+i);
  }
  const [,token,digest]=row.prefixes.at(-1);
  if(token!==row.tokens[0]||digest!==row.logitHashes[0])
    throw Error('Last prefix does not match first generated token');
}

export function validate(row,k,cap,rollback=mtp.width,returnHead=false,costFormat) {
  const {steps,tokens,generatedTokens:n}=row;
  const mode=methodFor(k);
  const pattern=aheadPattern(k);
  const extending=mode==='extend';
  // Archived v1 reports omitted this field. A live v2 decoder must echo it.
  const extensionVersion=row.extendPolicyVersion===undefined?1:row.extendPolicyVersion;
  if(extending?![1,2].includes(extensionVersion):row.extendPolicyVersion!==undefined)
    throw Error('Unexpected history extension version');
  if(extending&&rollback!==maxGpuDraft) throw Error('Extend policy requires seven rollback slots');
  if(mode==='cost'&&rollback!==maxGpuDraft) throw Error('Cost policy requires seven rollback slots');
  const wan=mode==='cost'?wanCost(returnHead,costFormat):mode==='wan'?wanDepth():mode==='marginal'||mode==='history'?wanMarginal(returnHead):null;
  k=maxDepth(k);
  if(!Number.isInteger(k)||k<0||k>16||!Number.isInteger(cap)||cap<2||cap>4096||
     !Number.isInteger(row.promptTokens)||row.promptTokens<1||!Array.isArray(steps)||
     !Number.isInteger(n)||n<1||n>cap||!Array.isArray(tokens)||tokens.length!==n||
     !tokens.every(x=>Number.isInteger(x)&&x>=0&&x<262144)||!Number.isFinite(row.wallMs)||
     !Number.isFinite(row.firstTokenMs)||!(row.wallMs>=row.firstTokenMs && row.firstTokenMs>0))
    throw Error('Incomplete target result');
  const native=row.method!==undefined;
  if(native && ((!wan&&k>gpuDraftWindow(rollback))||row.method!==mode||row.checkpointBytes!==0||
      ![row.draftMs,row.syncMs].every(t=>Number.isFinite(t)&&t>=0) ||
      row.draftMs+row.syncMs>row.wallMs+.01)) throw Error('Invalid learned decoder evidence');
  const audited=Boolean(row.logitHashes);
  const online=calibrated(mode),responsive=mode==='responsive';
  if((wan||extending||online||['ahead','adaptive','probe','network'].includes(mode))&&(!native||!audited)) throw Error('Missing target evidence');
  if(mode==='network'||online) validateCost(row.cost);
  else if(row.cost!==undefined) throw Error('Unexpected network policy evidence');
  if(audited && (!Array.isArray(row.logitHashes)||row.logitHashes.length!==n||
      !row.logitHashes.every(h=>typeof h==='string'&&/^[a-f0-9]{64}$/.test(h))||
      !Array.isArray(row.eog)||!row.eog.length||
      row.eog.some((t,i)=>!Number.isInteger(t)||t<0||t>=262144||i>0&&t<=row.eog[i-1])||
      tokens.slice(0,-1).some(t=>row.eog.includes(t))||
      row.stop!==(row.eog.includes(tokens.at(-1))?'eog':'cap')||row.stop==='cap'&&n!==cap))
    throw Error('Invalid target logit or stop evidence');
  if(mode==='ahead') return validateAhead(row,pattern,cap);
  if(row.pattern!==undefined||steps.some(s=>s.batch!==undefined)) throw Error('Unexpected send-ahead evidence');
  const trust=[2,2,2];
  const history=[];
  let emitted=1,drafted=0,accepted=0,passes=0,replayRows=0,trimmed=0;
  for(const [i,s] of steps.entries()){
    const continuing=i<steps.length-1;
    if(!extending&&(s.extendProposed!==undefined||s.extendAccepted!==undefined)) throw Error('Unexpected extending evidence');
    if(![s.draft,s.accepted,s.committed,s.replay].every(x=>Number.isInteger(x)&&x>=0)||
       s.draft>Math.min(k,cap-emitted-1)||s.accepted>s.draft||s.committed<1||
       (s.committed!==s.accepted+1 && !(i===steps.length-1 && s.committed===s.accepted))||
       s.replay!==(!native && continuing && s.accepted<s.draft?s.committed:0))
      throw Error('Invalid acceptance or rollback accounting');
    if(native) {
      const price=online?replayPrice(row.cost,history,s,responsive):row.cost;
      if(responsive&&price.change) history.splice(0,history.length-2);
      if(!online&&s.quote!==undefined) throw Error('Unexpected online quote');
      const guesses=s.proposals;
      if(!Array.isArray(guesses)||guesses.length!==s.draft||
         !guesses.every(x=>Number.isInteger(x)&&x>=0&&x<262144)||
         s.trimmed!==(continuing?s.draft-s.accepted:0)||
         (k>0 && cap-emitted>1 && s.draft===0)||
         guesses.slice(0,s.accepted).some((t,j)=>t!==tokens[emitted+j])||
         (s.accepted<s.draft && s.committed>s.accepted && guesses[s.accepted]===tokens[emitted+s.accepted]))
        throw Error('Invalid MTP proposals or retained prefix');
      if(audited) {
        if(!Number.isFinite(s.ms)||s.ms<0||guesses.slice(0,-1).some(t=>row.eog.includes(t))||
            (s.accepted>0&&row.eog.includes(guesses[s.accepted-1])&&s.committed!==s.accepted)||
            (s.committed===s.accepted&&(row.stop!=='eog'||s.accepted!==s.draft)))
          throw Error('Invalid end of generation');
        if(k && mode!=='probe') {
          const limit=Math.min(k,cap-emitted-1);
          let fromHistory=false;
          if(mode==='history') {
            const candidate=lookupProposal(tokens.slice(0,emitted),cap);
            fromHistory=candidate.length>0;
            if(s.source!==(fromHistory?'history':'mtp')||
                fromHistory&&(candidate.length!==s.draft||candidate.some((t,j)=>t!==guesses[j])||
                  s.draftUs!==0||s.draftMs!==0))
              throw Error('Draft inconsistent with verified history');
            if(!Number.isSafeInteger(s.lookupUs)||s.lookupUs<0||!Number.isFinite(s.targetMs)||s.targetMs<0||
                s.lookupUs+s.draftUs+1000*s.targetMs>s.elapsedUs+1.01)
              throw Error('Invalid history lookup timing');
          } else if(s.source!==undefined||s.lookupUs!==undefined) throw Error('Unexpected history evidence');
          const mtpRows=extending?Math.min(4,s.draft):s.draft;
          if(extending) {
            const prefix=guesses.slice(0,mtpRows);
            const suffix=row.eog.includes(prefix.at(-1))?[]:aheadSuffix(tokens.slice(0,emitted),prefix,limit,extensionVersion);
            if(s.extendProposed!==suffix.length||s.extendAccepted!==Math.max(0,s.accepted-mtpRows)||
               s.draft!==mtpRows+suffix.length||suffix.some((t,j)=>guesses[mtpRows+j]!==t))
              throw Error('Draft inconsistent with verified extending suffix');
          }
          if(!Array.isArray(s.gaps)||s.gaps.length!==(fromHistory?0:mtpRows)||
              s.gaps.some(g=>!Number.isInteger(g)||g<0||g>100000)) throw Error('Invalid confidence gaps');
          for(const [j,g] of s.gaps.entries()) {
            const stop=j+1===(extending?Math.min(4,limit):limit)||row.eog.includes(guesses[j])||
              (wan&&!wan.extend(s.gaps.slice(0,j+1)))||
              (mode==='adaptive' && g<1500+300*j-250*trust[j])||
              (price && !(responsive?responsiveExtend(price,s.gaps.slice(0,j+1),trust,cap-emitted):
                extend(price,s.gaps.slice(0,j+1),trust)));
            if(Boolean(stop)!==(j+1===mtpRows)) throw Error('Draft depth inconsistent with policy');
          }
          if(wan||extending) {
            if(!Number.isSafeInteger(s.elapsedUs)||!Number.isSafeInteger(s.draftUs)||s.elapsedUs<0||
               s.draftUs<0||s.draftUs>s.elapsedUs+1||Math.abs(s.elapsedUs-s.ms*1000)>1.01||
               !Number.isFinite(s.draftMs)||Math.abs(s.draftUs-s.draftMs*1000)>.51)
              throw Error('Invalid WAN depth timing evidence');
            if(wan&&!fromHistory) wan.observe(s);
          } else if(mode!=='mtp') {
            for(let j=0;j<s.accepted;j++) trust[j]=Math.min(4,trust[j]+1);
            if(s.accepted<s.draft) trust[s.accepted]=Math.max(0,trust[s.accepted]-1);
          }
        }
      }
      trimmed+=s.trimmed;
      if(online&&continuing&&s.draft) history.push(s);
    }
    emitted+=s.committed; drafted+=s.draft; accepted+=s.accepted;
    passes+=1+Number(s.replay>0); replayRows+=s.replay;
  }
  if(emitted!==n) throw Error('Token count mismatch');
  if((wan||extending||online)&&Math.abs(steps.reduce((sum,s)=>sum+s.draftUs,0)-1000*row.draftMs)>steps.length*.5+1)
    throw Error('Online draft clock does not reconcile');
  if((wan||extending||online)&&row.firstTokenMs+steps.reduce((sum,s)=>sum+s.elapsedUs,0)/1000>row.wallMs+.01)
    throw Error('Online step clocks exceed request time');
  if(online&&row.draftMs+row.syncMs+steps.reduce((sum,s)=>sum+s.targetUs,0)/1000>row.wallMs+.01)
    throw Error('Online head and target clocks exceed request time');
  if(native && (row.syncRows!==(k?row.promptTokens+n-1-(steps.at(-1)?.committed??0):0) ||
      (drafted>0)!==(row.draftMs>0) || (k>0)!==(row.syncMs>0))) throw Error('Missing MTP work');
  return {drafted,accepted,acceptance:drafted?accepted/drafted:null,replayRows,passes,...(native?{trimmed}:{}),
    committedPerPass:passes?(n-1)/passes:null,tps:1000*n/row.wallMs,
    tokenHash:createHash('sha256').update(JSON.stringify(tokens)).digest('hex')};
}

// One step per confirmed batch. A chain goes on while every guess is right,
// including the first one of the next batch, and ends with the target's token.
function validateAhead(row,pattern,cap) {
  const {steps,tokens,generatedTokens:n}=row;
  if(row.pattern?.length!==2||row.pattern[0]!==pattern.first||row.pattern[1]!==pattern.next||
     !Number.isInteger(row.abandoned)||row.abandoned<0) throw Error('Wrong send-ahead pattern');
  const count=x=>Number.isInteger(x)&&x>=0;
  let emitted=1,drafted=0,accepted=0,going=false,batch,chain=0,synced=row.promptTokens,discarded=0,rows=0;
  for(const [i,s] of steps.entries()) {
    const last=i===steps.length-1,guesses=s.proposals;
    if(![s.batch,s.discarded,s.rows,s.draft,s.accepted,s.committed].every(count)||s.replay!==0||s.batch<2||
       (batch!==undefined&&s.batch!==batch+1+s.discarded)||!Number.isFinite(s.ms)||s.ms<0||
       s.ahead!==(going?'used':s.discarded?'discarded':'none')||(going&&s.discarded)||(i===0&&s.discarded))
      throw Error('Invalid order of batches sent ahead');
    const most=(going?pattern.next:pattern.first+1);
    if(s.rows<1||s.rows>most||(s.draft!==s.rows-1&&s.draft!==s.rows)||s.accepted>s.draft||s.committed>s.rows||s.committed<1||
       !Array.isArray(guesses)||guesses.length!==s.draft||!guesses.every(t=>Number.isInteger(t)&&t>=0&&t<262144)||
       guesses.slice(0,s.accepted).some((t,j)=>t!==tokens[emitted+j]))
      throw Error('Invalid acceptance of a batch sent ahead');
    const ended=s.committed===s.accepted+1; // a wrong guess, or no guess for this row
    if(!ended&&s.committed!==s.accepted) throw Error('Invalid acceptance of a batch sent ahead');
    if(ended?s.accepted<s.draft?guesses[s.accepted]===tokens[emitted+s.accepted]:s.draft===s.rows:
       !last&&(s.accepted!==s.draft||s.draft!==s.rows)) throw Error('Invalid end of a send-ahead chain');
    emitted+=s.committed; drafted+=s.draft; accepted+=s.accepted; rows+=s.rows; discarded+=s.discarded;
    chain+=s.committed; batch=s.batch; going=!ended;
    if(ended&&!last) {synced+=chain;chain=0;}
  }
  if(emitted!==n||row.syncRows!==synced||(drafted>0)!==(row.draftMs>0)||!(row.syncMs>0)) throw Error('Token count or MTP work mismatch');
  return {drafted,accepted,acceptance:drafted?accepted/drafted:null,replayRows:0,passes:steps.length,trimmed:rows-(n-1),
    sendAhead:{pattern:row.pattern,used:steps.length,discarded:discarded+row.abandoned},
    committedPerPass:steps.length?(n-1)/steps.length:null,tps:1000*n/row.wallMs,
    tokenHash:createHash('sha256').update(JSON.stringify(tokens)).digest('hex')};
}

export function validateRecovery(ref,row) {
  if(!ref||ref.k!==0||row.workload!==ref.workload||row.promptTokens!==ref.promptTokens||
      row.k!=='probe'||row.cap!==14||row.generatedTokens!==14||row.stop!=='cap'||
      JSON.stringify(row.eog)!==JSON.stringify(ref.eog)||
      row.steps.length<5||[0,1,2,3].some(i=>{
        const s=row.steps[i];
        const offset=1+i*(i+1)/2;
        return s.draft!==3||s.accepted!==i||s.trimmed!==3-i||s.committed!==i+1||
          s.proposals.some((t,j)=>{
            const expected=ref.tokens[offset+j];
            return t!==(j<i?expected:expected===1032?1033:1032);
          });
      })||row.tokens.some((t,i)=>ref.tokens[i]!==t||ref.logitHashes?.[i]!==row.logitHashes[i]))
    throw Error('Forced recovery did not reproduce local greedy decisions');
}

const decoderPath=(bin,replayLab)=>join(bin,replayLab?'moenet-replay.exe':decoderProgram());
// The first extended decoder supports 1,024 rows, enough for 128 frames
// at eight rows but only 64 at sixteen. Never enlarge an older binary's cap.
const decoderWindows=[maxPrefillRows,1024];
function decoderLimit(rows,program) {
  const capacity=decoderWindows.find(n=>program.includes('MOENET_PREFILL_WINDOW_'+n));
  return capacity?Math.min(frameLimit(rows),capacity/rows):maxPipeline;
}

// Inspect the same binary openDecoder will launch, without opening any GPU
// or loading weights. Missing binaries retain the usual launch-time error.
export async function decoderPipelineLimit(rows,{cuda,flashBin,replayLab=false}={}) {
  frameLimit(rows);
  try {
    return decoderLimit(rows,await readFile(decoderPath(flashBin??decoderDirectory(cuda),replayLab)));
  } catch(error) {
    if(error.code==='ENOENT') return maxPipeline;
    throw error;
  }
}

export function checkPrefill(ready,pipeline,warmup,rows) {
  pipelineDepth(pipeline,rows);
  if(rows!==undefined&&(ready.batchRows??defaultRows)!==rows) throw Error('Rebuild the native decoder for '+rows+' prompt rows per batch');
  if((ready.pipeline??1)!==pipeline) throw Error('Rebuild the native decoder for pipelined prefill');
  if(pipeline>maxPipeline&&(!decoderWindows.includes(ready.prefillWindowRows)||pipeline*rows>ready.prefillWindowRows))
    throw Error('Native decoder did not confirm the extended prefill window');
  if((ready.warmup??false)!==warmup) throw Error('Native decoder did not confirm the requested warm-up setting');
}

export function checkCoordinatorMemory(ready,flash,context,tile) {
  if(!flash&&tile<=16) return;
  const expected=flash?flashMtpRows(context,tile):tile;
  if(ready.mtpRows!==expected||!Number.isSafeInteger(ready.computeBytes)||ready.computeBytes<=0)
    throw Error('Missing '+(flash?'Flash':'Nano')+' MTP tile or compute memory evidence');
}

// The registration server keeps the first 300 characters of a failure.
// Put the final native error ahead of graph setup noise and omit build
// paths from assertion failures.
export function flashDecoderExit(diag,code,signal) {
  const status=signal??(code==null?'unknown':String(code));
  const last=diag.trimEnd().split(/\r?\n/).pop()??'';
  const assertion=last.indexOf('GGML_ASSERT(');
  return 'Decoder exited ('+status+'): '+(assertion<0?last.slice(-240):last.slice(assertion,assertion+240));
}

export async function openDecoder(file,threads,cluster,head,inputs=prompts,context=4096,{demand=false,longCheck=false,prefixCheck,strictDevice,card,cuda,pipeline=1,returnHead=false,warmup=false,warmPrefix=0,rows=defaultRows,maxDraft=mtp.width,sendAhead=false,headLimit=mtp.bytes,observe,replayLab=false,flashBin,flashResident=false,signal}={}) {
  contextSize(context);
  const strict=strictDevice!==undefined;
  if(gpuDraftWindow(maxDraft)!==mtp.width&&!strict) throw Error('Deep speculation needs strict GPU workers');
  if(batchRows(rows,context)!==defaultRows&&!strict) throw Error('Only the strict GPU decoder accepts 16 prompt rows');
  if(warmup&&(!head||!cluster)) throw Error('Warm-up needs MTP and a segment route');
  if(pipelineDepth(pipeline,strict?rows:undefined)>1&&(!head||!cluster?.bridge.chain||cluster.depth!==pipeline))
    throw Error('Pipelining needs MTP and a chain route of the same depth');
  if(strict) {
    const bridge=cluster?.bridge;
    if(!head||!bridge?.chain||!/^Vulkan(0|[1-9]\d*)$/.test(strictDevice))
      throw Error('Strict decoder needs a Vulkan device, a chain and MTP');
    if(typeof bridge.pipe!=='string'||!(process.platform==='win32'?/^\\\\\.\\pipe\\moenet-[0-9a-f]{32}$/:/^\/.*\/moenet-[0-9a-f]{32}$/).test(bridge.pipe)||
       typeof bridge.key!=='string'||!/^[0-9a-f]{32}$/.test(bridge.key))
      throw Error('Strict decoder needs an authenticated local coordinator pipe');
  }
  if(cuda&&(!strict||!/^CUDA(0|[1-9]\d*)$/.test(cuda.device)||
    !/^[a-f0-9]{4}:[a-f0-9]{2}:[a-f0-9]{2}\.[0-7]$/.test(cuda.pci)||typeof cuda.overlap!=='boolean'))
    throw Error('Invalid CUDA coordinator binding');
  const tile=cuda?coordinatorRows(cuda,rows,pipeline):strict?configuredRows(rows,pipeline)??rows:rows;
  if(flashBin && tile>16 && !cuda) throw Error('Wide Flash prefill requires a CUDA coordinator');
  if(flashResident&&!flashBin) throw Error('Flash residency requires a Flash decoder');
  if(flashBin!==undefined&&(!strict||!returnHead||!head||!flashBin||sendAhead||replayLab))
    throw Error('Flash requires a strict head-return MTP chain');
  const bin=flashBin??decoderDirectory(cuda),exe=decoderPath(bin,replayLab);
  // Names the build in reports: the program, then the engine it loads.
  const build=createHash('sha256');
  if(head) {
    const program=await readFile(exe);
    if(pipeline>maxPipeline&&pipeline>decoderLimit(rows,program))
      throw Error('Rebuild the native decoder for the extended prefill window');
    if(strict&&tile>16&&!program.includes('MOENET_COORDINATOR_ROWS')) throw Error('Rebuild the decoder for MOENET_COORDINATOR_ROWS');
    if(flashBin&&(warmup||flashResident)&&!program.includes('MOENET_FLASH_RESIDENT'))
      throw Error('Rebuild Flash for local warm-up and resident requests');
    if(flashBin&&prefixCheck!==undefined&&!program.includes('MOENET_FLASH_FILL'))
      throw Error('Rebuild the Flash decoder for exact context fill');
    build.update(program);
    // A stale patched DLL can load the head but lack the reference-mode
    // switch. Check that this engine contains the CPU hook before timing it.
    // The Linux program contains the whole engine.
    const dll=process.platform==='win32'?await readFile(join(bin,'llama.dll')):program;
    if(dll!==program) build.update(dll);
    if(cuda) build.update(await readFile(join(bin,'ggml-cuda.dll')));
    if(!dll.includes('MOENET_MTP_REF')||!dll.includes('ggml_backend_cpu_set_use_ref'))
      throw Error('Rebuild the decoder for reference CPU arithmetic');
    if(strict&&!dll.includes('MOENET_PIPE'))
      throw Error('Rebuild the decoder for the local GPU coordinator pipe');
  }
  const env=nativeEnvironment(cuda?.device??strictDevice);
  if(strict&&!cuda&&card) Object.assign(env,cardEnvironment(card),coordinatorEnvironment(card));
  Object.assign(env,cudaDecoderEnvironment(cuda,rows,pipeline));
  if(returnHead) {
    if(!strict||pipeline<=1||!cluster?.bridge?.chain) throw Error('Head return requires pipelined GPU inference');
    env.MOENET_RETURN_HEAD='1';
  }
  if(maxDraft===maxGpuDraft) env.MOENET_GPU_DRAFTS=String(maxDraft);
  if(sendAhead) {
    if(!strict||maxDraft!==maxGpuDraft||pipeline<=1) throw Error('Sending ahead needs strict GPU workers, a pipeline and the deep rollback window');
    env.MOENET_SEND_AHEAD='1';
  }
  // Preserve the same Vulkan enumeration used by preflight and the worker.
  if(!strict) env.GGML_VK_VISIBLE_DEVICES='';
  if(cluster) {
    const {port,pipe,key,mask}=cluster.bridge;
    if(cluster.bridge.segments) env.MOENET_SEGMENTS='1';
    if(cluster.bridge.compact) env.MOENET_COMPACT='1';
    if(cluster.bridge.chain) env.MOENET_CHAIN='1';
    if(strict) env.MOENET_PIPE=pipe;
    else env.MOENET_PORT=String(port);
    Object.assign(env,{MOENET_KEY:key,MOENET_MASK:mask,MOENET_THIN:'1'});
  }
  if(demand) env.MOENET_DEMAND_MMAP='1';
  if(longCheck) env.MOENET_LONG_CHECK='1';
  if(prefixCheck!==undefined) {
    env.MOENET_PREFIX_CHECK=String(prefixCheck);
    if(flashBin) env.MOENET_FLASH_FILL='1';
  }
  env.MOENET_CONTEXT=String(context);
  if(warmup) env.MOENET_WARMUP='1';
  if(flashResident) env.MOENET_FLASH_RESIDENT='1';
  if(warmPrefix) {
    if(!warmup||!strict||!Number.isSafeInteger(warmPrefix)||warmPrefix<=2048||
       warmPrefix>Math.min(prefixCheck??context,context-gpuWarmReserve(maxDraft))) throw Error('Invalid long warm-up prefix');
    env.MOENET_WARM_PREFIX=String(warmPrefix);
  }
  if(pipeline>1) env.MOENET_PIPELINE=String(pipeline);
  if(rows!==defaultRows) env.MOENET_GPU_ROWS=String(rows);
  if(strict&&tile>16) env.MOENET_COORDINATOR_ROWS=String(tile);
  signal?.throwIfAborted();
  const child=spawn(exe,[file,String(threads),...(head?[head]:[])],{env,stdio:'pipe',windowsHide:true,signal});
  let diag='',busy=false;
  const closed=new Promise(res=>child.once('close',res));
  child.on('error',e=>{diag+=e.message;});
  child.stderr.on('data',b=>{diag=(diag+b).slice(-2000);});
  let pendingDeadline,completed=0,expected=prefixCheck;
  if(longCheck) createInterface({input:child.stderr,crlfDelay:Infinity}).on('line',line=>{
    if(strictDevice&&/^MOENET_(GPU_|WARMUP )/.test(line)) {
      observe?.(line);
      console.error('Coordinator',line);
    }
    const match=/^MOENET_PREFILL (\d+)\/(\d+)$/.exec(line);
    if(!match) return;
    const pos=Number(match[1]),total=Number(match[2]);
    if(expected===total&&pos===Math.min(total,completed+512)&&pos>completed) {
      // Extend only a live staged request making forward progress.
      completed=pos;
      pendingDeadline?.refresh();
    }
    console.error(cluster?'Mixed':'Local',line);
  });
  child.stdin.on('error',e=>{diag+=e.message;});
  const lines=createInterface({input:child.stdout,crlfDelay:Infinity})[Symbol.asyncIterator]();
  async function read(){
    let timeout;
    const deadline=longCheck?Math.max(7200000,requestDeadline(context)):requestDeadline(context);
    try{
      const line=await Promise.race([lines.next(),new Promise((_,reject)=>{
        pendingDeadline=timeout=setTimeout(()=>reject(Error('Decoder deadline exceeded')),deadline);
      })]);
      if(line.done) {
        if(cluster?.error) throw cluster.error;
        if(flashBin) {
          // stdout can close before the last stderr chunk or exit status.
          // Bound the wait even if the child closed only its stdout.
          let fallback;
          try {
            await Promise.race([closed,new Promise(res=>{fallback=setTimeout(res,1000);})]);
          } finally {clearTimeout(fallback);}
          throw cluster?.error??Error(flashDecoderExit(diag,child.exitCode,child.signalCode));
        }
        throw Error('Decoder exited: '+diag);
      }
      return JSON.parse(line.value);
    } finally {clearTimeout(timeout);pendingDeadline=undefined;}
  }
  async function close(){
    child.stdin.end();
    // The Flash CUDA decoder can take over three seconds to release the
    // spine and MTP on a 5090, even with long-prefix warm-up disabled.
    const t=setTimeout(()=>child.kill(),flashBin&&cuda?10000:3000);
    try{await closed;}finally{clearTimeout(t);}
  }
  try {
    const ready=await read();
    if(ready.flashProtocol!==(flashBin?1:undefined)) throw Error('Unexpected Flash decoder version');
    if(flashBin) {
      if(flashResident&&ready.flashResidentVersion!==1) throw Error('Rebuild Flash for resident decoder requests');
      if(warmup&&(ready.flashLocalWarmupVersion!==1||ready.warmupBatches!==(warmPrefix?7:6)))
        throw Error('Rebuild Flash for local decoder and MTP warm-up');
    }
    if((ready.sendAhead??false)!==sendAhead||(sendAhead&&ready.trueAheadVersion!==1)) throw Error('Rebuild the native decoder to send batches ahead');
    checkCoordinator(ready,cuda,pipeline,strict?rows:undefined);
    if(strict&&tile>16&&ready.coordinatorRows!==tile) throw Error('Native decoder did not confirm its coordinator rows');
    if(flashBin||cuda) checkCoordinatorMemory(ready,!!flashBin,context,tile);
    if((ready.returnHead??false)!==returnHead) throw Error('Native decoder return mode mismatch');
    if(ready.context!==context) throw Error('Rebuild the decoder for the requested context');
    checkPrefill(ready,pipeline,warmup,strict?rows:undefined);
    if(warmPrefix&&(ready.warmupPrefix!==warmPrefix||(!flashBin&&ready.warmupBatches!==maxDraft+4)))
      throw Error('Native decoder did not confirm the long warm-up prefix');
    if(strictDevice&&(ready.gpuGuard!==1||ready.cpuProfile!=='automatic'||ready.reference!==false))
      throw Error('Strict GPU decoder required. Rebuild the native engine.');
    if(head&&!strictDevice&&ready.cpuProfile!==cpuProfile) throw Error('Rebuild decoder for matched CPU arithmetic');
    if(!Number.isSafeInteger(ready.weightBytes)||ready.weightBytes<=0) throw Error('Bad model evidence');
    if(head && (!Number.isSafeInteger(ready.headBytes)||ready.headBytes<=0||ready.headBytes>headLimit||
        ready.rollbackWindow!==maxDraft||ready.reference!==(!strictDevice))) throw Error('Missing MTP sidecar or rollback support');
    return {pid:child.pid,...(flashBin&&{closed}),...(cuda?.draftKernels==='native-q8'&&{nativeDraft:true}),
      ...(strict&&{coordinatorRows:tile,targetMicroRows:ready.targetMicroRows}),...(ready.computeBytes!==undefined&&{computeBytes:ready.computeBytes}),
      ...(ready.mtpRows!==undefined&&{mtpRows:ready.mtpRows}),
      sha256:head?build.digest('hex'):undefined,warmupBatches:ready.warmupBatches,warmupPrefix:ready.warmupPrefix??0,
      pipeline:ready.pipeline??1,warmup:ready.warmup??false,warmupMs:ready.warmupMs??null,weightBytes:ready.weightBytes,headBytes:ready.headBytes,cacheBytes:ready.cacheBytes,
      headCacheBytes:ready.headCacheBytes,cpuProfile:ready.cpuProfile,close,
      // `ids` replaces the built-in text by a list of token ids of any length.
      async run(workload,cap,k,profile,oracle,price,costFormat='float32',ids) {
      const depth=maxDepth(k);
      const shadow=k==='prefix-replay'&&oracle?.shadowDraft===true;
      if(replayLab&&k!=='prefix-replay') throw Error('Replay probe requires a replay tape');
      if(shadow&&ready.shadowReplayVersion!==1) throw Error('Rebuild the decoder for shadow replay');
      if(k==='extend'&&ready.extendPolicyVersion!==2) throw Error('Rebuild the decoder for --draft extend');
      if(k==='cost'&&ready.costPolicyVersion!==2)
        throw Error('Rebuild the decoder for --draft cost');
      if(busy||!Object.hasOwn(inputs,workload)||!Number.isInteger(depth)||depth<0||depth>(head?maxDraft:16)||
         (head&&!strict&&(deep(k)||depth>mtp.width))||(aheadPattern(k)&&!sendAhead)||
         (!head&&typeof k!=='number')||
         !Number.isInteger(cap)||cap<2||cap>4096) throw Error('Invalid decoder request');
      const instructed=!ids&&inputs[workload].startsWith('[MODEL_SETTINGS]');
      if(instructed&&ready.instructionTemplateVersion!==1) throw Error('Rebuild the decoder for Nano instruction templates');
      if(ids) {
        if(ready.promptIds!==1) throw Error(rebuildForPrompts);
        if(!strict||!head||!checkIds(ids)||ids.length+cap>context||
           (typeof k!=='number'&&!aheadPattern(k)&&!['wan','marginal','history','cost','extend'].includes(k)))
          throw Error('Invalid token prompt request');
      }
      busy=true;
      completed=0;
      expected=ids?ids.length:prefixCheck;
      try{
        cluster?.begin(profile);
        const start=performance.now();
        if(k==='probe' && (cap!==14||!Array.isArray(oracle)||oracle.length!==cap||
           !oracle.every(t=>Number.isInteger(t)&&t>=0&&t<262144&&!ready.eog.includes(t))))
          throw Error('Invalid recovery oracle');
        const pattern=aheadPattern(k),command=pattern?'-12':k==='extend'?'-13':k==='cost'?'-10':k==='history'?'-9':k==='prefix-replay'?'-8':k==='marginal'?'-7':k==='wan'?'-6':k==='responsive'?'-5':k==='online'?'-4':k==='net'?'-3':k==='auto'?'-1':k==='probe'?'-2':String(k);
        let args='';
        if(k==='cost') args=wanCostFormat(costFormat)+' ';
        else if(usesCost(k)) {
          const {fixedUs,rowUs,baseUs,extraUs}=validateCost(price);
          args=[fixedUs,rowUs,baseUs,extraUs].join(' ')+' ';
        } else if(k==='prefix-replay') args=validateTape(oracle,cap,prefixCheck,context);
        else if(pattern) args=pattern.first+' '+pattern.next+' ';
        else if(k==='probe') args=oracle.join(' ')+' ';
        const line=(ids?'ids ':'')+(shadow?'-11':command)+' '+cap+' '+args+(ids?ids.length+' '+ids.join(' '):inputs[workload])+'\n';
        if(!child.stdin.write(line)) await once(child.stdin,'drain');
        const row=await read();
        if(k==='extend'&&row.extendPolicyVersion!==2) throw Error('Missing extension policy evidence');
        if(row.instructionTemplateVersion!==(instructed?1:undefined)) throw Error('Invalid instruction template evidence');
        checkDraftStats(row,cuda);
        if(usesCost(k)&&Object.keys(price).some(key=>price[key]!==row.cost?.[key]))
          throw Error('Native cost input mismatch');
        if(Boolean(head)!==(row.method!==undefined)) throw Error('Decoder mode mismatch');
        if(head) {
          if(!row.logitHashes) throw Error('Rebuild decoder for target logit evidence');
          row.eog=ready.eog;
        }
        row.hostMs=performance.now()-start;
        if(ids&&(row.promptTokens!==ids.length||row.prefixes!==undefined)) throw Error('Native decoder used another prompt');
        const stats=k==='prefix-replay'?{diagnostic:replaySummary(oracle,row)}:validate(row,k,cap,maxDraft,returnHead,costFormat);
        const network=cluster?.end(row);
        const {hex,...metrics}=row;
        // A cap can cut a character in half, so an answer file gets the bytes.
        const answer=Buffer.from(hex,'hex');
        return {...metrics,...stats,k,workload,cap,text:answer.toString('utf8'),...(ids&&{answer}),network};
      } finally {busy=false;}
    }};
  } catch(e) {await close();throw e;}
}
