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
