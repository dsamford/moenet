// Bounded, ordered pipelining for one session. Every stage handles frames one
// at a time and in admission order. The first failure is final: nothing queued
// behind it may start or complete, so a stage never sees a gap.
export const maxPipeline=16;
// The old depth is a frame count. A negotiated window is a row budget.
export const maxJoinedRows=1024;
export const maxPrefillRows=2*maxJoinedRows;
export function frameLimit(rows) {
  if(rows!==8&&rows!==16) throw Error('Expected 8 or 16 rows per frame');
  return maxPrefillRows/16; // Up to 128 frames. Native joining requires 16-row tiles.
}
// Peers that do not state their own limits accept this depth and 8 rows.
export const legacyPipeline=8;
// Both direct and registered GPU trials use this prompt policy.
export const defaultGpuPipeline='auto';
export function gpuPipeline(value=defaultGpuPipeline,most=maxPipeline,rows) {
  const depth=pipelineDepth(value==='auto'?most:typeof value==='string'?Number(value):value,rows);
  return Math.min(depth,most);
}
export function pipelineDepth(value=1,rows) {
  const max=rows===undefined?maxPipeline:frameLimit(rows);
  if(!Number.isInteger(value)||value<1||value>max)
    throw Error('Pipeline depth must be an integer from 1 to '+max);
  return value;
}

// A worker must confirm native joining before we can queue full prompt
// tiles ahead of replies. Both orders are fixed. Small verification frames
// and request boundaries wait for earlier replies in both directions.
export function stageLane(flow,joining) {
  const drain=flow.lane();
  if(!joining) return drain;
  const submit=flow.lane();
  let barrier;
  return (job,prompt)=>{
    if(!prompt) return barrier=drain(job);
    const before=barrier;
    const sent=submit(async()=>{
      if(before) await before;
      const result=job();
      result.catch(flow.fail);
      return {result};
    });
    return drain(async()=>(await sent).result);
  };
}

// Hands over one frame at a time. A stream joins the writes that wait into one and
// reports them together, so a frame's success or failure would arrive with the last one's.
export function orderedWriter(write) {
  let prior=Promise.resolve();
  return frame=>prior=prior.then(()=>write(frame));
}

// Replies come in order. Each read waits for the one before, never for a write to be
// reported complete: a worker can answer first, and it takes no more frames while its
// replies wait. A failure in either direction ends every request that still waits.
export function orderedReader(read) {
  const flow=lanes(),line=flow.lane();
  return (sent,size)=>{
    sent.catch(flow.fail);
    return line(()=>read(size));
  };
}

export function lanes() {
  // Pending rejections. Racing against one session-long promise would keep
  // every completed frame reachable until the session ends.
  const waiting=new Set();
  let error;
  function fail(e) {
    if(!error) {
      error=e;
      for(const reject of waiting) reject(e);
      waiting.clear();
    }
    return error;
  }
  // Settles with the job, or as soon as any stage of the session fails.
  function guard(job) {
    return new Promise((resolve,reject)=>{
      if(error) {
        job.catch(()=>{});
        return reject(error);
      }
      waiting.add(reject);
      job.then(resolve,reject).finally(()=>waiting.delete(reject));
    });
  }
  return {
    fail,
    guard,
    get error(){return error;},
    // Returns enter(job). Callers must enter in frame order.
    lane() {
      let last=Promise.resolve();
      return job=>{
        const result=last.then(async()=>{
          if(error) throw error;
          return guard(job());
        }).catch(e=>{throw fail(e);});
        result.catch(()=>{});
        // Keep the order, never the previous frame.
        last=result.then(()=>{},()=>{});
        return result;
      };
    }
  };
}
