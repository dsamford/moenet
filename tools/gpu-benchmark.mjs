import {chooseGpuLayout} from './gpu-plan.mjs';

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
  const {promptTokens,context,outputCap}=plan;
  const capacity=resident?Math.min(4096,context-promptTokens):outputCap;
  if(outputCap>capacity) throw Error('Output exceeds GPU session capacity');
  return {tokens:promptTokens,capacity,context,pipeline,warmup};
}

export function checkReuse(settings,tokens,outputCap,pipeline,warmup) {
  if(tokens!==settings.tokens||outputCap>settings.capacity||
     pipeline!==settings.pipeline||warmup!==settings.warmup)
    throw Error('Resident session requires the same prompt length, pipeline and warm-up within its output capacity. Release it to change the plan.');
}

// Between requests the free counter excludes this session's own allocations.
// Use estimates only to decide whether a reload is worth attempting. A move
// always requires a second, unadjusted measurement after unloading both sites.
const margin=512*2**20;

export function reviewResident(options,placement) {
  if(options.devices.length!==placement.devices.length) throw Error('GPU count changed while resident');
  const cards=options.devices.map((d,i)=>{
    const old=placement.devices[i];
    if(d.id!==old.id||!Number.isSafeInteger(d.freeBytes)||d.freeBytes<0||
       (d.totalBytes!==undefined&&(!Number.isSafeInteger(d.totalBytes)||d.totalBytes<d.freeBytes)))
      throw Error('Invalid resident GPU probe');
    const available=Math.min(d.totalBytes??Number.MAX_SAFE_INTEGER,d.freeBytes+old.estimatedVramBytes);
    return {...d,freeBytes:available};
  });
  const capsChanged=cards.some((d,i)=>d.vramLimitBytes!==placement.devices[i].vramLimitBytes);
  const pressured=options.devices.some(d=>d.freeBytes<margin);
  const candidate=chooseAfterUnload({...options,devices:cards});
  const from=placement.layerCounts,to=candidate.layerCounts;
  const different=to.some((n,i)=>n!==from[i]);
  // A different tie-break on spare bytes alone shouldn't evict a warm model.
  const speed=cards.map(d=>d.layerMs??1);
  if(cards[0].layerMs===undefined&&cards.slice(1).every(d=>d.layerMs!==undefined))
    speed[0]=cards.slice(1).reduce((sum,d)=>sum+d.layerMs,0)/(cards.length-1);
  const cost=layout=>layout.map((n,i)=>n*speed[i]);
  const worst=layout=>Math.max(...cost(layout));
  const spread=layout=>worst(layout)-Math.min(...cost(layout));
  const better=worst(to)<worst(from)||(worst(to)===worst(from)&&spread(to)<spread(from));
  const reload=different&&(pressured||capsChanged||better);
  return {from,to:reload?to:from,reload,reason:!reload?'keep':capsChanged?'limits':pressured?'memory-pressure':'balance',
    freeBytes:options.devices.map(d=>d.freeBytes),marginBytes:margin};
}

// Keep a half-GiB cushion when reloading a busy device if a split fits.
// Never relax the operator's cap or the actual free-memory limit.
export function chooseAfterUnload(options) {
  const devices=options.devices.map(d=>({...d,freeBytes:Math.max(0,d.freeBytes-margin)}));
  let plan;
  try {plan=chooseGpuLayout({...options,devices});}
  catch(error) {
    if(!error.message.startsWith('Insufficient GPU memory')) throw error;
    return chooseGpuLayout(options);
  }
  plan.devices=plan.devices.map((d,i)=>{
    const freeBytes=options.devices[i].freeBytes;
    const budgetBytes=Math.min(freeBytes,d.vramLimitBytes??freeBytes);
    return {...d,freeBytes,budgetBytes,spareBytes:budgetBytes-d.estimatedVramBytes};
  });
  return plan;
}
