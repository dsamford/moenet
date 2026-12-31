import {isDeepStrictEqual} from 'node:util';
import {chooseGpuLayout,gpuStageCosts,nanoResidentStages,repriceNanoLayout} from './gpu-plan.mjs';
import {residentKeepRatio,residentPeaks,residentPrices} from '../runtime/wan/resident-experts.mjs';
import {matchesResidentSlot,ResidentMemory} from '../runtime/wan/resident-memory.mjs';

// Native durations exclude process startup. Prefill produces the first output.
// Count whole verification sweeps only so the reported tail never splits a batch.
export function gpuRates(row) {
  const {promptTokens,tokens,firstTokenMs,wallMs,steps}=row;
  const generated=tokens.length,decodeMs=wallMs-firstTokenMs;
  const rate=(n,ms)=>n>0&&Number.isFinite(ms)&&ms>0?n*1000/ms:null;
  let before=1,tailMs=0,tailTokens=0,tailSweeps=0;
  for(const s of steps) {
    if(before>=32) {
      tailTokens+=s.committed;
      tailMs+=s.ms;
      tailSweeps++;
    }
    before+=s.committed;
  }
  if(before!==generated) throw Error('Incomplete GPU token timing trace');
  return {
    promptTokensPerSecond:rate(promptTokens,firstTokenMs),
    decodeTokens:generated-1,decodeMs,decodeTokensPerSecond:rate(generated-1,decodeMs),
    outputIncludingPromptPerSecond:rate(generated,wallMs),
    sustained:{excludedTokens:generated-tailTokens,tokens:tailTokens,sweeps:tailSweeps,
      ms:tailMs,tokensPerSecond:rate(tailTokens,tailMs)},
    draftMs:row.draftMs,commitMs:row.syncMs,drafted:row.drafted,accepted:row.accepted,trimmed:row.trimmed,
    acceptedFraction:row.drafted?row.accepted/row.drafted:null,
    committedPerSweep:steps.length?(generated-1)/steps.length:null
  };
}

// Reserve only the context already selected for the first request. Nothing
// may change the context, prompt length, placement or kernels on a live route.
export function residentSettings(plan,pipeline,warmup,resident) {
  const {promptTokens,context,outputCap,prefillRows:rows,draftMode}=plan;
  const capacity=resident?Math.min(4096,context-promptTokens):outputCap;
  if(outputCap>capacity) throw Error('Output exceeds GPU session capacity');
  return {tokens:promptTokens,capacity,context,pipeline,warmup,rows,draftMode};
}

export function checkReuse(settings,tokens,outputCap,pipeline,warmup,rows=settings.rows,draftMode=settings.draftMode) {
  if(tokens!==settings.tokens||outputCap>settings.capacity||
     pipeline!==settings.pipeline||rows!==settings.rows||draftMode!==settings.draftMode||warmup!==settings.warmup)
    throw Error('Resident session requires the same prompt length, pipeline, rows, draft mode and warm-up within its output capacity. Release it to change the plan.');
}

// Between requests the free counter excludes this session's own allocations.
// Use what it holds only to decide whether a reload is worth attempting. A move
// always requires a second, unadjusted measurement after unloading both sites.
const margin=512*2**20;

// One review per completed request, shared across reloads of this session.
// Always probe and validate before consulting this gate. The first worthwhile
// balance change is immediate. Repeated reloads wait 2, 4, 8, then 16 requests.
// A quiet interval or a mandatory reload starts the sequence over.
const maxCooldown=16;
export class BalanceCooldown {
  #window=0;
  #remaining=0;
  #quiet=0;
  review(decision) {
    if(!decision.reload) {
      if(this.#remaining) this.#remaining--;
      if(this.#window&&++this.#quiet>=maxCooldown) this.#window=0;
      return decision;
    }
    this.#quiet=0;
    if(decision.reason!=='balance') {
      this.#window=this.#remaining=0;
      return decision;
    }
    if(this.#remaining) return {...decision,reload:false,to:decision.from,reason:'balance-cooldown',
      cooldownRequests:this.#remaining--};
    this.#remaining=this.#window=Math.min(maxCooldown,this.#window*2||2);
    return {...decision,cooldownRequests:this.#remaining};
  }
}

// A pool can omit cards, so compare the loaded workers in placement order.
// The trial adds back resident allocations. Pressure must use the live probe.
export function reviewInventory(options,pool,trial) {
  const {devices}=options;
  const from=pool.plan.layerCounts,to=trial.plan.layerCounts;
  let reason='keep';
  if(trial.changed&&!trial.sameOffer) reason='membership';
  else if(trial.moved) {
    const live=pool.active.map((d,i)=>i?devices.find((c,j)=>j&&c.id===d.id):devices[0]);
    if(live.some((c,i)=>c.vramLimitBytes!==pool.active[i].vramLimitBytes)||
       trial.sameOffer&&devices.some((c,i)=>c.vramLimitBytes!==pool.inventory[i].vramLimitBytes)) reason='limits';
    else if(live.some(c=>c.freeBytes<margin)) reason='memory-pressure';
    else if(!trial.retainable) reason='invalid-placement';
    else reason='balance';
  }
  return {from,to,reload:trial.moved,reason,freeBytes:devices.map(d=>d.freeBytes)};
}

export function reviewResident(options,placement,memory=new ResidentMemory()) {
  if(options.devices.length!==placement.devices.length) throw Error('GPU count changed while resident');
  for(const [i,d] of options.devices.entries())
    if(d.id!==placement.devices[i].id||!matchesResidentSlot(placement,i,d)||!Number.isSafeInteger(d.freeBytes)||d.freeBytes<0||
       (d.totalBytes!==undefined&&(!Number.isSafeInteger(d.totalBytes)||d.totalBytes<d.freeBytes)))
      throw Error('Invalid resident GPU probe');
  const available=memory.unloaded(placement,options.devices,placement.devices);
  const cards=options.devices.map((d,i)=>({...d,freeBytes:available[i]}));
  const capsChanged=cards.some((d,i)=>d.vramLimitBytes!==placement.devices[i].vramLimitBytes);
  const pressured=options.devices.some(d=>d.freeBytes<margin);
  const candidate=chooseAfterUnload({...options,devices:cards,previous:placement});
  const from=placement.layerCounts,to=candidate.layerCounts;
  const different=to.some((n,i)=>n!==from[i])||!isDeepStrictEqual(candidate.expertMoves,placement.expertMoves);
  // Spread and spare bytes break cold-placement ties. They cannot justify
  // paying for a reload and another full long-context warm-up.
  const stages=candidate.expertCostMs&&nanoResidentStages(options,cards);
  const incumbent=placement.expertMoves&&repriceNanoLayout({...options,devices:cards},candidate,placement);
  const invalid=Boolean(placement.expertMoves&&!incumbent);
  const worst=(layout,plan)=>Math.max(...(stages?residentPeaks(plan??residentPrices(stages,layout)).slice(candidate.windowsRange?0:1):
    gpuStageCosts(cards,layout,Boolean(candidate.windowsRange),options.layers?.localCards)));
  const better=worst(to,candidate)*(stages?residentKeepRatio:1)<worst(from,incumbent);
  const reload=different&&(invalid||pressured||capsChanged||better);
  return {from,to:reload?to:from,reload,reason:!reload?'keep':capsChanged?'limits':pressured?'memory-pressure':invalid?'invalid-placement':'balance',
    freeBytes:options.devices.map(d=>d.freeBytes),marginBytes:margin};
}

// Keep a half-GiB cushion when reloading a busy device if a split fits.
// Never relax the operator's cap or the actual free-memory limit.
export function chooseAfterUnload(options,place=chooseGpuLayout) {
  const devices=options.devices.map(d=>({...d,freeBytes:Math.max(0,d.freeBytes-margin)}));
  const budget=d=>Math.min(d.freeBytes,d.vramLimitBytes??d.freeBytes);
  // A tighter configured cap can absorb some or all of the physical
  // cushion. Never double-charge it or assume it was fully withheld.
  const reserved=devices.map((d,i)=>budget(options.devices[i])-budget(d));
  let plan;
  try {plan=place({...options,devices,reserved});}
  catch(error) {
    if(!error.message.startsWith('Insufficient GPU memory')) throw error;
    return place(options);
  }
  plan.devices=plan.devices.map((d,i)=>{
    const freeBytes=options.devices[i].freeBytes;
    const budgetBytes=Math.min(freeBytes,d.vramLimitBytes??freeBytes);
    return {...d,freeBytes,budgetBytes,spareBytes:budgetBytes-d.estimatedVramBytes};
  });
  return plan;
}
