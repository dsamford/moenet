// Bounded, ordered pipelining for one session. Every stage handles frames one
// at a time and in admission order. The first failure is final: nothing queued
// behind it may start or complete, so a stage never sees a gap.
export const maxPipeline=64;
// What 'auto' takes at most. A deeper queue also needs a decoder that accepts it.
export const autoPipeline=16;
// Peers that do not state their own limits accept this depth and 8 rows.
export const legacyPipeline=8;
// Both direct and registered GPU trials use this prompt policy.
export const defaultGpuPipeline=5;
export function gpuPipeline(value=defaultGpuPipeline,most=maxPipeline) {
  const depth=pipelineDepth(value==='auto'?Math.min(most,autoPipeline):typeof value==='string'?Number(value):value);
  return Math.min(depth,most);
}
export function pipelineDepth(value=1) {
  if(!Number.isInteger(value)||value<1||value>maxPipeline)
    throw Error('Pipeline depth must be an integer from 1 to '+maxPipeline);
  return value;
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
