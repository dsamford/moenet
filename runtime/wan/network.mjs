import {setTimeout as delay, setImmediate as tick} from 'node:timers/promises';

// The GGUF merges mixer/FFN sublayers into 40 numbered blocks.
export const routed=Object.freeze([3,4,5,7,8,9,10,12,13,14,15,17,18,19,20,22,23,24,25,27,28,29,30,32,33,34,36,37]);
// Legacy MSG1 and MSG2 streams only start at a seven-layer shard boundary.
// Negotiated GPU routes supply the exact starting block from the session.
const segmentStarts=routed.filter((_,i)=>i%7===0);
export const segmentRowBytes=36864;
export const headRowBytes=3072*4;
export const replySize=(rows,head)=>16+rows*(head?headRowBytes:segmentRowBytes);
export const maxContext=1048576;
export const profiles={
  loopback:{rttMs:0,upMbps:null,downMbps:null},
  fiber:{rttMs:12,upMbps:1000,downMbps:1000},
  cable:{rttMs:30,upMbps:25,downMbps:300},
  fastCable:{rttMs:30,upMbps:100,downMbps:300},
  gig8:{rttMs:12,upMbps:8000,downMbps:8000},
  surge:{rttMs:12,upMbps:8000,downMbps:8000,surge:true},
  slow:{rttMs:60,upMbps:5,downMbps:50},
  latency:{rttMs:30,upMbps:null,downMbps:null},
  bandwidth:{rttMs:0,upMbps:25,downMbps:300}
};

// Group numbers start at 1 and include prefill. The temporary 20 ms RTT
// increase applies to decode passes 7 through 14 only. Keep it out of the
// baseline path estimate supplied to the draft policy.
export function extraRttMs(profile,groupNumber,prefillGroups=profile.prefillGroups??1) {
  if(!Number.isSafeInteger(groupNumber)||groupNumber<1||
     !Number.isSafeInteger(prefillGroups)||prefillGroups<1) throw Error('Invalid group count');
  const pass=groupNumber-prefillGroups;
  return profile.surge===true&&pass>=7&&pass<=14?20:0;
}

export function assign(devices,blocks=routed) {
  if(!devices.length || devices.length>blocks.length || new Set(blocks).size!==blocks.length ||
    blocks.some(b=>!routed.includes(b)) || devices.some(d=>! /^(CPU|Vulkan\d+)$/.test(d)))
    throw Error('Bad device list or block assignment');
  return devices.map((device,i)=>({device,blocks:blocks.filter((_,j)=>j%devices.length===i)}));
}

function validSegment(block,rows,position,first) {
  const expected=first===undefined?segmentStarts.includes(block):first===block&&routed.includes(block);
  return expected && Number.isInteger(rows) && rows>=1 && rows<=64 &&
    Number.isInteger(position) && position>=0 && position+rows<=maxContext;
}

// exp-zstd leaves three of every four bytes uncompressed. The remaining
// stream is nonempty, with a raw payload fallback at the upper bound.
function checkWireSize(bytes,rows) {
  const raw=segmentRowBytes*rows;
  if(!Number.isSafeInteger(bytes) || bytes<=24+raw*3/4 || bytes>24+raw)
    throw Error('Invalid exp-zstd wire size');
}

export function header(b,seq,first) {
  if(b.length!==16 || b.readUInt32LE(4)!==seq) throw Error('Bad frame or out-of-order sequence');
  const magic=b.readUInt32LE(),block=b.readUInt32LE(8),packed=b.readUInt32LE(12);
  const extended=magic===0x3247534d; // MSG2
  if(magic===0x3147534d || extended) {
    // The starting position determines the canonical format, even for
    // an MSG1 microbatch crossing the 16-bit position boundary.
    const position=extended?packed>>>6:packed>>>16;
    const rows=extended?(packed&63)+1:packed&0xffff;
    if((extended&&position<65536)||!validSegment(block,rows,position,first))
      throw Error('Invalid segment, position or microbatch');
    const bytes=16+rows*segmentRowBytes;
    return {block,rows,upBytes:bytes,downBytes:bytes,segment:true,position};
  }
  if(magic!==0x31454f4d) throw Error('Bad frame or out-of-order sequence'); // MOE1
  const rows=packed;
  if(!routed.includes(block) || rows<1 || rows>64) throw Error('Invalid Nano block or microbatch');
  return {block,rows,upBytes:16+rows*3152,downBytes:16+rows*3072};
}

export function cost(profile,{upBytes,downBytes}) {
  const {rttMs,upMbps,downMbps}=profile;
  if(!Number.isFinite(rttMs)||rttMs<0||rttMs>2000 ||
    ![upMbps,downMbps].every(v=>v===null || (Number.isFinite(v)&&v>=.1&&v<=1e6)))
    throw Error('Invalid RTT or directional bandwidth');
  const upSerialMs=upMbps===null?0:8*upBytes/(upMbps*1000);
  const downSerialMs=downMbps===null?0:8*downBytes/(downMbps*1000);
  return {upMs:rttMs/2+upSerialMs,downMs:rttMs/2+downSerialMs,serialMs:upSerialMs+downSerialMs};
}

// Effective directional bandwidth includes the far end of each connection.
// Banks are ordered as in the manifest. No concurrent bandwidth is assumed.
export function residential({client,workers,interWorkerRttMs,interWorkerMbps}) {
  const rates=[client,...workers].flatMap(x=>[x.upMbps,x.downMbps]);
  if(!workers.length||workers.length>28||rates.some(x=>!Number.isFinite(x)||x<1||x>8000) ||
     workers.some(x=>!Number.isFinite(x.rttMs)||x.rttMs<0||x.rttMs>1000))
    throw Error('Invalid residential paths');
  if(interWorkerRttMs!==undefined && (workers.length!==4 || !Array.isArray(interWorkerRttMs) ||
      interWorkerRttMs.length!==3 || [0,1,2].some(i=>!Number.isFinite(interWorkerRttMs[i]) ||
        interWorkerRttMs[i]<0 || interWorkerRttMs[i]>2000)))
    throw Error('Expected three valid inter-worker RTTs');
  if(interWorkerMbps!==undefined && (workers.length!==4||!Array.isArray(interWorkerMbps)||
     interWorkerMbps.length!==3||[0,1,2].some(i=>!Number.isFinite(interWorkerMbps[i])||
       interWorkerMbps[i]<1||interWorkerMbps[i]>8000))) throw Error('Invalid measured peer bandwidth');
  return {client,workers,...(interWorkerRttMs===undefined?{}:{interWorkerRttMs}),
    ...(interWorkerMbps===undefined?{}:{interWorkerMbps}),paths:workers.map(w=>({rttMs:w.rttMs,
    upMbps:Math.min(client.upMbps,w.downMbps),downMbps:Math.min(client.downMbps,w.upMbps)}))};
}

// Application frame store-and-forward. The graph awaits each response, so
// there is only one outstanding frame and a single shared uplink budget.
export async function shape(ms) {
  if(ms===0) return 0;
  const start=performance.now(), end=start+ms;
  // A Windows sleep can round up by an entire scheduler tick (~15.6 ms).
  // Yield to the event loop during that final interval. Count overshoot.
  const margin=process.platform==='win32'?17:2;
  if(ms>margin+1) await delay(Math.floor(ms-margin));
  while(performance.now()<end) await tick();
  return performance.now()-start;
}

// Supply the exact prompt batch count before timing a multi-batch surge
// run. A short prefill and a speculative verification can have equal widths.
export function ledger(owners,profile,prefillGroups=profile.prefillGroups??1) {
  if(profile.paths && profile.paths.length!==owners.length) throw Error('Expected one path per bank');
  const segments=owners.some(o=>o.segment===true);
  if(segments && (owners.length!==segmentStarts.length || owners.some((o,i)=>
    o.segment!==true || o.blocks.length!==7 || o.blocks.some((b,j)=>b!==routed[7*i+j]))))
    throw Error('Invalid segment ownership');
  const compressed=owners.some(o=>o.codec!==undefined);
  if(compressed && (!segments || owners.some(o=>o.codec!=='exp-zstd')))
    throw Error('Expected exp-zstd on every segment worker');
  const blocks=segments?segmentStarts:owners.flatMap(o=>o.blocks).sort((a,b)=>a-b);
  const expected=routed.filter(b=>blocks.includes(b));
  if(!blocks.length || expected.length!==blocks.length) throw Error('Invalid layer ownership');
  const workers=owners.map(({device,blocks,codec})=>({device,blocks,...(segments?{segment:true}:{}),
    ...(compressed?{codec}:{}),calls:0,rows:0,serviceMs:0}));
  const report={profile,workers,calls:0,siteRows:0,upBytes:0,downBytes:0,propagationMs:0,
    serializationMs:0,shapedMs:0,serviceMs:0,prefillCalls:0,decodeCalls:0,groupRows:[],groupTimings:[]};
  if(segments) Object.assign(report,{groupPositions:[],expertCalls:0});
  if(compressed) report.wireBytes=[];
  let active=null,extra=0;
  return {
    admit(frame,wireUpBytes) {
      const {block,rows}=frame,index=report.calls%blocks.length;
      if(segments!==(frame.segment===true)) throw Error('Wrong frame protocol for worker');
      if(segments && (!validSegment(block,rows,frame.position) || frame.upBytes!==16+rows*segmentRowBytes ||
         frame.downBytes!==frame.upBytes || (index && frame.position!==report.groupPositions.at(-1))))
        throw Error('Invalid segment position or payload');
      if(active || block!==blocks[index] || (index && rows!==report.groupRows.at(-1)))
        throw Error('Missing, duplicate or misordered expert site');
      if(compressed) {
        checkWireSize(wireUpBytes,rows);
        // Keep the native frame untouched. The reply length is unknown
        // until the worker finishes and encodes the output.
        frame={...frame,upBytes:wireUpBytes,downBytes:0};
      } else if(wireUpBytes!==undefined) throw Error('Unexpected wire size for raw frame');
      if(!index) {
        if(segments) report.groupPositions.push(frame.position);
        report.groupRows.push(rows);
        report.groupTimings.push({shapedMs:0,serviceMs:0});
        extra=extraRttMs(profile,report.groupRows.length,prefillGroups);
      }
      const worker=owners.findIndex(o=>o.blocks.includes(block));
      const path=profile.paths?.[worker]??profile;
      const budget=cost(path,frame);
      budget.upMs+=extra/2;
      budget.downMs+=extra/2;
      active={frame,worker,path,budget,rttMs:path.rttMs+extra};
      return compressed?{worker,upMs:budget.upMs}:{worker,...budget};
    },
    reply(wireDownBytes) {
      if(!compressed || !active || active.frame.downBytes!==0) throw Error('Unexpected compressed reply');
      checkWireSize(wireDownBytes,active.frame.rows);
      active.frame.downBytes=wireDownBytes;
      const {downMs,serialMs}=cost(active.path,active.frame);
      active.budget.serialMs=serialMs;
      active.budget.downMs=downMs+extra/2;
      return active.budget.downMs;
    },
    record(shapedMs,serviceMs) {
      if(!active || (compressed && !active.frame.downBytes)) throw Error('Missing worker reply');
      const {frame,worker,budget,rttMs}=active;
      if(![shapedMs,serviceMs].every(v=>Number.isFinite(v)&&v>=0) || shapedMs+1e-5<budget.upMs+budget.downMs)
        throw Error('Invalid network or worker timer');
      const w=workers[worker];
      w.calls++; w.rows+=frame.rows; w.serviceMs+=serviceMs;
      if(segments) report.expertCalls+=w.blocks.length;
      report.calls++; report.siteRows+=frame.rows;
      if(compressed) report.wireBytes.push([frame.upBytes,frame.downBytes]);
      for(const k of ['upBytes','downBytes']) report[k]+=frame[k];
      report.propagationMs+=rttMs;
      report.serializationMs+=budget.serialMs;
      report.shapedMs+=shapedMs;
      report.serviceMs+=serviceMs;
      const group=report.groupTimings.at(-1);
      group.shapedMs+=shapedMs;
      group.serviceMs+=serviceMs;
      active=null;
    },
    finish(row) {
      if(active) throw Error('Incomplete distributed inference');
      return finishLedger(report,row,blocks.length,segments,prefillGroups);
    }
  };
}

// Sending ahead: a step names the batch its result came from. The others were
// thrown away. Batches of one chain follow each other, a new one starts right
// after the last confirmed row, and no batch reaches past the rollback window.
function aheadLedger(report,promptTokens,generatedTokens,steps,evaluated,segments,abandoned) {
  if(!segments||report.prefillCalls+report.decodeCalls!==report.calls||report.prefillCalls+evaluated.length!==report.groupRows.length)
    throw Error('Sending ahead needs one segment call per batch');
  let batch=report.prefillCalls,position=promptTokens,thrown=abandoned;
  const check=(number,wanted)=>{
    if(report.groupPositions[number-1]!==wanted) throw Error('Unexpected position of a batch sent ahead');
  };
  // Thrown-away batches continue the chain that ended with the previous step.
  const skip=n=>{
    let next=report.groupPositions[batch-1]+report.groupRows[batch-1];
    for(let i=0;i<n;i++) {
      check(++batch,next);
      next+=report.groupRows[batch-1];
      if(next-position>8) throw Error('A batch sent ahead left the rollback window');
    }
  };
  for(const s of steps) {
    skip(s.discarded);
    batch++;
    thrown+=s.discarded;
    if(s.batch!==batch||report.groupRows[batch-1]!==s.rows||s.committed>s.rows) throw Error('Worker trace does not match the reported batches');
    check(batch,position);
    position+=s.committed;
  }
  skip(abandoned);
  if(position!==promptTokens+generatedTokens-1||thrown!==evaluated.length-steps.length) throw Error('Worker trace does not match the emitted tokens');
  report.targetPasses=evaluated.length;
  report.decodeRows=evaluated.reduce((a,b)=>a+b,0);
  report.discardedBatches=thrown;
  report.discardedRows=report.decodeRows-steps.reduce((sum,s)=>sum+s.rows,0);
}

// Shared by the per-site, segmented and direct worker transports.
export function finishLedger(report,{promptTokens,generatedTokens,steps,abandoned=0},callsPerPass,segments,
                             prefillGroups=report.profile.prefillGroups??1) {
  const {profile,workers}=report;
  if(!report.calls || report.calls%callsPerPass || !Number.isInteger(promptTokens) ||
     !Number.isInteger(generatedTokens)|| promptTokens<1 || generatedTokens<1)
    throw Error('Incomplete distributed inference');
  let remaining=promptTokens;
  const evaluated=[];
  for(const [i,n] of report.groupRows.entries()) {
    if(remaining>0) {
      if(segments && report.groupPositions[i]!==promptTokens-remaining)
        throw Error('Unexpected segment prefill position');
      remaining-=n;
      if(remaining<0) throw Error('Unexpected prefill batch');
      report.prefillCalls+=callsPerPass;
    } else {
      if(!steps && n!==1) throw Error('Expected single-token decode');
      evaluated.push(n);
      report.decodeCalls+=callsPerPass;
    }
  }
  if(profile.surge&&report.prefillCalls!==prefillGroups*callsPerPass)
    throw Error('Surge prefill group count does not match the prompt');
  if(steps?.[0]?.batch!==undefined) aheadLedger(report,promptTokens,generatedTokens,steps,evaluated,segments,abandoned);
  else if(steps) {
    const expected=steps.flatMap(s=>s.replay?[s.draft+1,s.replay]:[s.draft+1]);
    if(evaluated.length!==expected.length || evaluated.some((n,i)=>n!==expected[i]) ||
       steps.reduce((a,s)=>a+s.committed,1)!==generatedTokens)
      throw Error('Worker trace does not match verified batches or replay');
    report.targetPasses=evaluated.length;
    report.decodeRows=evaluated.reduce((a,b)=>a+b,0);
  }
  if(segments&&steps?.[0]?.batch===undefined) {
    // A verification can run past a later rollback. A checkpoint replay
    // starts at the same position. Only committed rows advance the KV.
    let i=report.prefillCalls/callsPerPass,position=promptTokens;
    for(const step of steps??evaluated.map(()=>({committed:1}))) {
      if(report.groupPositions[i++]!==position || (step.replay && report.groupPositions[i++]!==position))
        throw Error('Unexpected segment position after commit or rollback');
      position+=step.committed;
    }
  }
  if(remaining || (!steps && report.decodeCalls!==(generatedTokens-1)*callsPerPass) ||
    workers.some(w=>w.calls!==(segments?1:w.blocks.length)*report.groupRows.length))
    throw Error('Worker coverage does not match generated and prompt tokens: '+JSON.stringify({
      promptTokens,generatedTokens,groupRows:report.groupRows,calls:report.calls}));
  return report;
}
