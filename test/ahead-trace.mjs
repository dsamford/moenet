import {createHash} from 'node:crypto';
import {maxGpuDraft} from '../runtime/wan/context.mjs';

export const eog=2;
// The decoder's rules without a model. right(i) says whether output i is guessed right.
export function trace({first,next},length,right,{prompt=40,tile=16,cap=length,stop='cap'}={}) {
  const tokens=Array.from({length},(_,i)=>i===length-1&&stop==='eog'?eog:100+i);
  const batches=[];
  for(let p=0;p<prompt;p+=tile) batches.push([p,Math.min(tile,prompt-p)]);
  const steps=[],submitted=[],prefill=batches.length;
  let emitted=1,discarded=0,abandoned=0,synced=prompt,chain=0,flight=[],guessed=0,sent=0,start=0;
  while(emitted<length) {
    while(flight.length<4) {
      const head=!flight.length,left=cap-1-emitted-guessed,size=Math.min(head?first:next,left);
      if(head) {start=sent=prompt+emitted-1;guessed=0;}
      if(!head&&(size<1||guessed+next>maxGpuDraft||sent-start+size>16||tokens[emitted+guessed-1]===eog)) break;
      let n=Math.max(size,0);
      for(let i=0;i<n;i++) if(tokens[emitted+guessed+i]===eog) n=i+1;
      flight.push({batch:batches.length+1,rows:n+head,head});
      batches.push([sent,n+head]);
      sent+=n+head; guessed+=n;
    }
    // Number of decode submissions before each reply. A rejection or
    // terminal token drains the queue before anything else can be sent.
    const inPipe=batches.length-prefill;
    submitted.push(inPipe);
    const f=flight.shift(),draft=f.rows-1+(flight.length>0);
    const proposals=Array.from({length:draft},(_,j)=>right(emitted+j)?tokens[emitted+j]??7:7);
    let accepted=0,committed=0,over=false;
    while(committed<f.rows&&!over&&emitted+committed<length) {
      if(accepted<draft&&proposals[accepted]===tokens[emitted+committed]) accepted++;
      else over=true;
      committed++;
    }
    steps.push({batch:f.batch,ahead:f.head?discarded?'discarded':'none':'used',discarded,rows:f.rows,proposals,draft,accepted,committed,replay:0,ms:1});
    discarded=0; emitted+=committed; guessed-=accepted; chain+=committed;
    if(over||emitted>=length) submitted.push(...Array(flight.length).fill(inPipe));
    if(emitted>=length) abandoned=flight.length;
    else if(over) {discarded=flight.length;flight=[];guessed=0;synced+=chain;chain=0;}
  }
  const row={promptTokens:prompt,generatedTokens:length,tokens,steps,method:'ahead',pattern:[first,next],abandoned,eog:[eog],stop,
    logitHashes:tokens.map(t=>createHash('sha256').update(String(t)).digest('hex')),checkpointBytes:0,draftMs:Number(steps.some(s=>s.draft)),syncMs:1,syncRows:synced,firstTokenMs:1,wallMs:100};
  const report={profile:{},workers:[{device:'Vulkan0',blocks:[3],calls:batches.length,rows:0}],calls:batches.length,prefillCalls:0,decodeCalls:0,
    groupPositions:batches.map(b=>b[0]),groupRows:batches.map(b=>b[1])};
  return {row,report,cap,submitted};
}
