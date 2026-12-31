// The coordinator's side of a session with two or more other machines. Each one
// keeps the connection it opened, with its own identity, link and format. This
// takes over the connections when a run starts and ends with all of them.
import {gpuWarmReserve,maxGpuDraft} from '../runtime/wan/context.mjs';
import {mtp} from '../runtime/wan/decoder.mjs';
import {chooseChain,reviewChain} from './gpu-chain-plan.mjs';
import {nanoAssignment,publicNanoPlacement} from '../runtime/wan/nano-split.mjs';
import {ResidentMemory} from '../runtime/wan/resident-memory.mjs';
import {BalanceCooldown} from './gpu-benchmark.mjs';

const everyPart=Array.from({length:28},(_,i)=>i);

// Which layers each machine holds under a plan, in chain order.
export function chainParts({layerCounts,boxes,devices}) {
  let card=devices.filter(d=>d.box===0).length,at=layerCounts.slice(0,card).reduce((a,b)=>a+b,0);
  return boxes.map(b=>{
    const count=layerCounts.slice(card,card+b.length).reduce((a,n)=>a+n,0),parts=everyPart.slice(at,at+count);
    card+=b.length;
    at+=count;
    return parts;
  });
}

// What the planner needs to know of one connected machine.
export const machineOf=(id,current,devices,format)=>({id,cards:devices.map((d,i)=>({...d,worker:current.workers[i]})),
  held:current.held,download:!current.cacheOnly&&!current.fixedLayers,rttMs:current.link?.rttMs,...current.speed,link:current.link?.class,format,tail:current.tail});

export async function runChain({members,first,settings,options,privatePlacement,relayed,coordinator,measure,deliver,run,beating,base,io:{put},log,idleMs,finished}) {
  // `members` are {id, current} in chain order. Everything that one machine
  // decides in a two-machine session is decided once for all of them here.
  const ids=members.map(m=>m.id),boxes=members.map(m=>m.current.devices.map(d=>d.id));
  const {capacity,context,warmup,rows,pipeline,draftMode,prefill}=settings;
  const resident=members.every(m=>m.current.resident);
  const state=status=>{for(const {current} of members) current.status=status;};
  const memory=new ResidentMemory(),cooldown=new BalanceCooldown();
  let task=first,requestedAt=performance.now(),placement,activeReturn,completed=0,review,wake=()=>{};
  const lost=()=>members.some(({current})=>current.disconnected||current.socket.destroyed);
  for(const {current} of members) current.start=next=>wake(next);
  const warmPrefix=warmup&&task.tokens>2048?Math.min(task.tokens,context-gpuWarmReserve(draftMode==='fixed'?mtp.width:maxGpuDraft)):0;
  state('running');
  const all=job=>Promise.all(members.map((m,i)=>job(m.current,i,m.id)));
  // With a direct link in the chain, every machine learns its neighbours and the
  // format of what it sends on. The ways stay as they are for the whole session.
  const direct=options.hops?.includes('direct'),{hops}=options,way=i=>direct&&hops[i]==='direct';
  const onward=(request,i)=>direct?{onward:way(i)?request.hopFormats[i]:request.linkFormat[i]}:{};
  await all((c,i)=>put(c.socket,{tokens:task.tokens,capacity,warmPrefix,draftMode,rows,pipeline,...(prefill&&{prefill}),
    ...(c.expertFrames&&{expertWarmup:!!warmup}),
    ...(c.shareReports&&{reportSlots:base.report?.slots}),
    chain:{box:i+1,boxes,...(direct&&{hops}),...(way(i-1)&&{before:ids[i-1]}),...(way(i)&&{after:ids[i+1]}),...(relayed?.[i]&&{relayed:relayed[i]})}}));

  const plan=async()=>{
    const [local,...devices]=await Promise.all([coordinator(rows),...members.map(({current})=>measure(current))]);
    return {...options,returnMode:settings.returnMode,coordinator:local,order:ids,
      machines:members.map(({id,current,format},i)=>machineOf(id,current,devices[i],format))};
  };
  async function place(reload) {
    const snapshot={...await plan(),spare:resident};
    placement=privatePlacement?await privatePlacement.chain(snapshot):chooseChain({...snapshot,previous:placement});
    if(reload) review={...review,to:placement.layerCounts};
    activeReturn=placement.returnMode;
    log('Placement '+ids.join(', ')+' '+JSON.stringify(publicNanoPlacement(placement)));
    const parts=chainParts(placement);
    // Each machine fetches only what it needs and does not have.
    await all((c,i)=>{
      c.layerCounts=placement.layerCounts;
      return deliver(c,{layerCounts:placement.layerCounts,returnMode:activeReturn,
        ...nanoAssignment(placement,ids[i],options.profile),...onward(task,i)},parts[i]);
    });
  }
  async function nextRequest(out) {
    completed++;
    for(const {current} of members) current.requests=completed;
    finished(ids,out);
    if(!resident||lost()) return null;
    const {promise,resolve}=Promise.withResolvers();
    wake=resolve;
    const timer=setTimeout(()=>{state('releasing');resolve(null);},idleMs);
    for(const {current} of members) current.idleUntil=Date.now()+idleMs;
    state('resident');
    let next;
    try {next=await promise;}
    finally {clearTimeout(timer);for(const {current} of members) delete current.idleUntil;}
    if(!next||lost()) return null;
    state('running');
    task=next;
    return {...next,requestedAt:performance.now()};
  }
  const cache=members.find(m=>m.current.cache)?.current.cache;
  await place(false);
  for(;;) {
    const channel={...base,cache,placement,layerFiles:true,chain:{boxes,...(direct&&{hops})},returnMode:activeReturn,layerCounts:placement.layerCounts,
      ...nanoAssignment(placement,'coordinator',options.profile),
      socket:{destroy() {for(const {current} of members) current.socket.destroy();}},
      peers:members.map(({current},i)=>({socket:current.socket,linkFormat:task.linkFormat[i],read:current.read,link:current.link,report:current.shareReports,expertFrames:current.expertFrames,beat:true,beating})),
      peerWorkers:members.flatMap(({current})=>current.workers),
      transfer:completed?null:members.map(({id,current})=>({machine:id,...current.transfer})),requestedAt,placementMs:performance.now()-requestedAt,
      capacity,warmPrefix,rows,pipeline,prefill,draftMode,resident,completed,review,nextRequest:resident?nextRequest:undefined};
    if(resident) channel.rebalance=async()=>{
      const start=performance.now();
      await cache.recheck?.();
      const snapshot=await plan();
      review=privatePlacement?{from:placement.layerCounts,to:placement.layerCounts,reload:false,reason:'keep'}:reviewChain(snapshot,placement,memory);
      if(activeReturn!==settings.returnMode&&settings.returnMode) Object.assign(review,{reload:true,reason:'return-mode'});
      review=cooldown.review(review);
      await all((c,i)=>put(c.socket,{reload:review.reload,...onward(task,i)}));
      review.probeMs=performance.now()-start;
      channel.review=review;
      for(const {current} of members) current.review=review;
      log('Rebalance '+ids.join(', ')+' '+JSON.stringify(review));
      return review.reload;
    };
    members[0].current.channel=channel;
    const result=await run(task,channel);
    if(!resident) finished(ids,task.out);
    if(!result?.reload) return;
    if(!review?.reload||!result.next) throw Error('Unexpected placement restart');
    task=result.next;
    requestedAt=task.requestedAt;
    state('rebalancing');
    await place(true);
    state('running');
  }
}
