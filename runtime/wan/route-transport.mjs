// The application links below are distinct persistent mTLS sockets. Only
// timing and link control are shared by this single-host WAN emulator.
import {finishLedger,header,routed,profiles,shape,extraRttMs} from './network.mjs';
import {routeEdges} from './route.mjs';
import {compressionPolicy,packResidual,readResidual} from './adaptive-wire.mjs';
import {launch,reader,startCluster,validateReply} from './transport.mjs';
import {openEdge} from './edge.mjs';
import {labTls} from './lab-tls.mjs';
import {send,limit} from './peer.mjs';

function validateOwners(owners) {
  const chain=owners[0]?.chain===true, adaptive=owners[0]?.codec==='adaptive';
  if(owners.length!==4 || (!chain&&!adaptive) || owners.some((o,i)=>
      !o.segment||!o.compact||o.chain!==owners[0].chain||o.codec!==(adaptive?'adaptive':undefined)||
      o.blocks.length!==7||o.blocks.some((b,j)=>b!==routed[i*7+j])))
    throw Error('Expected four ordered, compatible compact segment workers');
  return {chain,adaptive};
}

// The recorder sees metadata only. A single target pass is active at a
// time. Calls count coordinator RPCs. Worker invocations and directed
// transfers are accounted for separately, including intermediate bytes.
export function trace(owners,profile,chain,rates=null) {
  const edges=routeEdges(profile,chain),callsPerPass=chain?1:4;
  const workers=owners.map(({device,blocks,codec})=>({device,blocks,segment:true,codec,calls:0,rows:0,serviceMs:0}));
  const report={profile,edges,workers,calls:0,expertCalls:0,siteRows:0,upBytes:0,downBytes:0,peerBytes:0,
    propagationMs:0,serializationMs:0,shapedMs:0,serviceMs:0,codecMs:0,prefillCalls:0,decodeCalls:0,
    groupRows:[],groupPositions:[],groupTimings:[],hops:[]};
  const policies=edges.map(()=>compressionPolicy());
  if(rates) report.telemetryBytes=0;
  let next=0,active=false,expectWorker=0;
  return {
    admit({block,rows,segment,position}) {
      const index=report.calls%callsPerPass;
      if(!segment||active||block!==owners[index].blocks[0]) throw Error('Unexpected segment call');
      if(!index) {
        report.groupRows.push(rows);
        report.groupPositions.push(position);
        report.groupTimings.push({shapedMs:0,serviceMs:0});
      } else if(rows!==report.groupRows.at(-1)||position!==report.groupPositions.at(-1))
        throw Error('Inconsistent route window');
      active=true;
      report.calls++;
      report.siteRows+=rows;
      return index;
    },
    sending(edge,rawBytes) {
      if(!active||next!==edge) throw Error('Out of order transmission');
      return policies[edge].choose(rates?.[edge]??edges[edge].mbps,rawBytes);
    },
    async pace(edge,rawBytes,bytes,encodeNs) {
      const {from,to,mbps,delayMs}=edges[edge];
      policies[edge].observe(rawBytes,bytes,encodeNs);
      const delay=delayMs+extraRttMs(profile,report.groupRows.length)/2;
      const serial=mbps===null?0:8*bytes/(mbps*1000);
      const elapsed=await shape(delay+serial);
      report[from===-1?'upBytes':to===-1?'downBytes':'peerBytes']+=bytes;
      report.propagationMs+=delay;
      report.serializationMs+=serial;
      report.shapedMs+=elapsed;
      report.groupTimings.at(-1).shapedMs+=elapsed;
      report.hops.push([bytes,encodeNs]);
      if(rates) report.telemetryBytes+=edge*16;
    },
    received(edge,{frame,bytes,decodeNs,compressed}) {
      const hop=report.hops.at(-1);
      const {rows,position}=header(frame.subarray(0,16),frame.readUInt32LE(4));
      if(!active||next!==edge||hop?.length!==2||hop[0]!==bytes||compressed!==(bytes<frame.length)||
         rows!==report.groupRows.at(-1)||position!==report.groupPositions.at(-1))
        throw Error('Invalid route delivery');
      report.codecMs+=(hop[1]+decodeNs)/1e6;
      hop.push(decodeNs);
      next=(next+1)%edges.length;
      if(edges[edge].to===-1) active=false;
    },
    served(i,ms) {
      if(!active||expectWorker!==i) throw Error('Unexpected worker execution');
      const worker=workers[i];
      worker.serviceMs+=ms;
      worker.calls++;
      worker.rows+=report.groupRows.at(-1);
      report.expertCalls+=worker.blocks.length;
      report.serviceMs+=ms;
      report.groupTimings.at(-1).serviceMs+=ms;
      expectWorker=(expectWorker+1)%4;
    },
    finish(row) {
      if(active||next||expectWorker||report.hops.length!==report.groupRows.length*edges.length)
        throw Error('Incomplete worker route');
      return finishLedger(report,row,callsPerPass,true);
    }
  };
}

// One receiver per segment. No worker invokes a subsequent worker or
// returns to its caller for forwarding. Its only output is the next socket.
export async function relay(worker,index,block,nextBlock,chain,input,output,served) {
  let sequence=chain?1:index+1;
  for(;;) {
    const frame=await input();
    if(!frame) return;
    const info=header(frame.subarray(0,16),sequence);
    if(!info.segment||info.block!==block) throw Error('Wrong recipient for segment');
    sequence+=chain?1:4;
    validateReply(frame.subarray(0,16),frame,info.upBytes);
    const start=performance.now();
    const response=await worker.compute(frame,info.downBytes);
    served(index,performance.now()-start);
    response.writeUInt32LE(nextBlock,8);
    await output(response);
  }
}

// Keep the JS endpoints independently reading their inbound TLS streams.
// The coordinator can only send the first frame and read the final reply
// in direct mode. Timeout or any broken hop invalidates the whole session.
export async function openRoute(owners,workers,lab) {
  const {chain,adaptive}=validateOwners(owners);
  const edges=routeEdges(profiles.loopback,chain);
  const identity=i=>i===-1?{...lab.client,name:lab.clientName}:lab.workers[i];
  const channels=[],tasks=[];
  let recorder,closed=false,error;
  function stop(e) {
    if(!closed) error??=e;
    for(const {tx,rx} of channels) {tx.destroy();rx.destroy();}
  }
  async function close() {
    closed=true;
    stop();
    await Promise.all(tasks);
    await Promise.all(channels.map(channel=>channel.close()));
  }
  try {
    for(const [i,{from,to}] of edges.entries()) {
      const pair=await openEdge(identity(from),identity(to));
      const read=reader(pair.rx,true);
      channels.push({...pair,
        async transmit(frame) {
          const attempt=recorder.sending(i,frame.length)&&adaptive;
          const {wire,encodeNs}=packResidual(frame,attempt);
          await recorder.pace(i,frame.length,wire.length,encodeNs);
          await send(pair.tx,wire);
        },
        async receive() {
          const result=await readResidual(read,adaptive);
          recorder.received(i,result);
          return result.frame;
        }
      });
    }
    for(const [i,worker] of workers.entries()) {
      const input=channels[chain?i:2*i],output=channels[chain?i+1:2*i+1];
      const nextBlock=owners[chain?(i+1)%4:i].blocks[0];
      tasks.push(relay(worker,i,owners[i].blocks[0],nextBlock,chain,input.receive,output.transmit,
        (index,ms)=>recorder.served(index,ms)).catch(stop));
    }
    return {
      begin(profile) {
        if(error) throw error;
        recorder=trace(owners,profile,chain);
        return recorder;
      },
      async compute(frame,info) {
        if(error) throw error;
        const index=recorder.admit(info);
        const request=async()=>{
          await channels[2*index].transmit(frame);
          return channels[chain?4:2*index+1].receive();
        };
        try {
          return await limit(request(),180000);
        } catch(e) {stop(e);throw error??e;}
      },
      close
    };
  } catch(e) {await close();throw e;}
}

export async function startRoute(owners,paths,threads) {
  validateOwners(owners);
  const workers=[],lab=await labTls(4,true);
  let route,hub;
  async function close() {
    try {
      await hub?.close();
      await route?.close();
    } finally {
      try {await Promise.all(workers.map(w=>w.close()));}
      finally {await lab.close();}
    }
  }
  try {
    for(const [i,owner] of owners.entries()) {
      const worker=launch(owner,paths[i],threads);
      workers.push(worker);
      await worker.ready();
    }
    route=await openRoute(owners,workers,lab);
    hub=await startCluster(owners,null,threads,null,null,route);
    return {
      bridge:hub.bridge,begin:hub.begin,end:hub.end,pids:workers.map(w=>w.pid),
      get error(){return hub.error;},
      get startupCalls(){return hub.startupCalls;},
      close
    };
  } catch(e) {await close();throw e;}
}
