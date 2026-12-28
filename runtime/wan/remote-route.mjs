import {dialChain} from './chain-tls.mjs';
import {chainHello,readStats} from './chain-protocol.mjs';
import {limit,send} from './peer.mjs';
import {reader,startCluster,validateReply} from './transport.mjs';
import {packResidual,readResidual} from './adaptive-wire.mjs';
import {routeEdges} from './route.mjs';
import {trace} from './route-transport.mjs';

// Two client-initiated streams. Intermediate links are established from
// worker-local configuration. Estimates drive the codec but never pacing.
export async function connectRoute(manifest,owners,peers,estimate) {
  const rates=routeEdges(estimate,true).map(e=>e.mbps);
  const hello=chainHello(manifest,owners,rates);
  const timeout=Math.max(peers[0].timeoutMs??180000,peers[3].timeoutMs??180000);
  const adaptive=owners[0].codec==='adaptive';
  let tx,rx,recorder,read;
  function close() {tx?.destroy();rx?.destroy();}
  try {
    rx=await dialChain({...peers[3],port:peers[3].returnPort});
    read=reader(rx,true);
    await send(rx,hello);
    tx=await dialChain(peers[0]);
    await send(tx,hello);
    if(!(await limit(read(hello.length),timeout)).equals(hello)) throw Error('Wrong chain deployment or session');
  } catch(e) {close();throw e;}

  async function exchange(frame,info) {
    recorder.admit(info);
    const {wire,encodeNs}=packResidual(frame,adaptive&&recorder.sending(0,frame.length));
    await send(tx,wire);
    const result=await readResidual(read,adaptive);
    validateReply(frame.subarray(0,16),result.frame,info.downBytes);
    const stats=readStats(await read(64));
    if(stats[3].bytes!==result.bytes) throw Error('Wrong chain response length');
    // Each worker appends a receipt for its incoming decode, own compute
    // and outgoing encode. This is diagnostic data from trusted operators.
    const transmissions=[{bytes:wire.length,encodeNs},...stats];
    for(const [i,{bytes,encodeNs:ns}] of transmissions.entries()) {
      const decodeNs=i===4?result.decodeNs:stats[i].decodeNs;
      const compressed=bytes<frame.length;
      if(i&&((adaptive&&recorder.sending(i,frame.length))!==(ns>0))||
         bytes>frame.length||bytes<=24+(frame.length-16)*3/4||
         compressed!==(decodeNs>0)||(compressed&&!ns)) throw Error('Invalid chain telemetry');
      await recorder.pace(i,frame.length,bytes,ns);
      recorder.received(i,{frame,bytes,decodeNs,compressed});
      if(i<4) recorder.served(i,stats[i].serviceUs/1000);
    }
    return result.frame;
  }
  return {
    begin(profile) {
      if(profile.rttMs!==0||profile.upMbps!==null||profile.downMbps!==null||profile.paths||profile.surge)
        throw Error('External chains cannot be artificially paced');
      recorder=trace(owners,profile,true,rates);
      return recorder;
    },
    async compute(frame,info) {
      try {return await limit(exchange(frame,info),timeout);}
      catch(e) {close();throw e;}
    },
    close
  };
}

export async function remoteCluster(manifest,owners,peers,estimate) {
  const route=await connectRoute(manifest,owners,peers,estimate);
  try {
    const hub=await startCluster(owners,null,null,null,null,route);
    const close=hub.close;
    hub.close=async()=>{route.close();await close();};
    return hub;
  } catch(e) {route.close();throw e;}
}
