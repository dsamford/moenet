// Keep a GPU's clocks up for the next small generation batch. Between rounds
// the cards idle for tens of milliseconds, clock down, and then need almost
// twice as long for a 4-row batch. A worker can put a short separate load on
// its own GPU while it waits. The load ends when its next frame arrives.
//
// The second local GPU always gets notice, since the first computes before it.
// Nothing announces a round to the first GPU, so its start is predicted from
// the recent times between a sent reply and the next frame header.
export const wakeLeadMs=20;    // Load needed before a batch to reach full speed.
export const wakeTimerMs=45;   // Longest predicted load per round.
export const wakeFrameMs=15;   // Covers the payload that follows a header.
export const wakeLimitMs=wakeTimerMs+wakeFrameMs; // Limit per GPU and round.
const history=8,minimum=3,verifyRows=4;

export function gpuWakeEnabled(source=process.env,platform=process.platform) {
  return platform==='linux'&&source.MOENET_GPU_WAKE==='1';
}

export function gpuWake(workers,{promptTokens=0,enabled=gpuWakeEnabled,now=()=>performance.now(),
  later=setTimeout,cancel=clearTimeout}={}) {
  const stats={rounds:0,hits:0,early:0,late:0,idle:0};
  // The window predicted for the current wait, and whether it is being used.
  let waits=[],outcomes=[],timer,replied,window,generating=false;
  function stop() {
    if(timer!==undefined) cancel(timer);
    timer=window=undefined;
  }
  function reset() {
    stop();
    waits=[];
    outcomes=[];
    replied=undefined;
  }
  return {
    stats,
    // Call as soon as a frame header arrives, before its payload.
    header({position,rows}) {
      generating=enabled()&&position>0&&position>=promptTokens&&rows<=verifyRows;
      if(!generating) return reset();
      if(replied!==undefined) {
        const wait=now()-replied;
        stats.rounds++;
        if(window) {
          const hit=wait>=window.start&&wait<window.start+wakeTimerMs;
          // Judge skipped predictions too, so a steadier link resumes the timer.
          outcomes=[...outcomes,hit].slice(-history);
          if(!window.used) stats.idle++;
          else if(hit) stats.hits++;
          else if(wait<window.start) stats.early++;
          else stats.late++;
        } else stats.idle++;
        waits=[...waits,wait].slice(-history);
      }
      stop();
      replied=undefined;
      workers[0].wake?.(wakeFrameMs);
      for(const worker of workers.slice(1)) worker.wake?.(wakeLimitMs);
    },
    // Call once the reply to the latest frame has been sent.
    replied() {
      if(!generating) return;
      stop();
      replied=now();
      if(waits.length<minimum) return;
      const sorted=waits.toSorted((a,b)=>a-b);
      const start=Math.max(0,sorted[Math.floor(sorted.length/4)]-wakeLeadMs);
      // Stop spending power when almost every recent prediction was wrong.
      const used=outcomes.length<history||outcomes.filter(Boolean).length>=2;
      window={start,used};
      if(used) {
        timer=later(()=>{timer=undefined;workers[0].wake?.(wakeTimerMs);},start);
        timer?.unref?.();
      }
    },
    close: reset
  };
}
