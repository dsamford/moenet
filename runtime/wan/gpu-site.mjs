// One bidirectional TLS session between two site supervisors. The native
// workers own no listeners, addresses or credentials. They receive frames
// only over the anonymous stdin/stdout pipes inherited from their parent.
import {stat} from 'node:fs/promises';
import {join} from 'node:path';
import {isDeepStrictEqual} from 'node:util';
import {gpuHello,verifyGpuHello,helloBytes,validateGroups} from './chain-protocol.mjs';
import {listenChain,dialChain} from './chain-tls.mjs';
import {digest,validateLayout} from './layout.mjs';
import {header,finishLedger} from './network.mjs';
import {limit,send} from './peer.mjs';
import {pinned} from './suite.mjs';
import {launch,reader,validateReply} from './transport.mjs';
import {gpuTimingEnabled} from './gpu-env.mjs';

async function localWorkers(manifest,site,dir,windows,open) {
  validateGroups(site.owners);
  const local=windows?site.owners.slice(0,1):site.owners.slice(1);
  if(!isDeepStrictEqual(local,site.workers)) throw Error('Wrong GPU workers for this site');
  validateLayout(manifest,Number.MAX_SAFE_INTEGER,pinned);
  if(!manifest.chain||manifest.banks.some(b=>b.codec!==undefined))
    throw Error('Expected an undeployed V4 manifest');
  const paths=[];
  for(const owner of local) {
    const files=[];
    for(const part of owner.segments) {
      const bank=manifest.banks[part],path=join(dir,bank.file);
      if((await stat(path)).size!==bank.bytes||await digest(path)!==bank.sha256)
        throw Error('Wrong GPU shard '+part);
      files.push(path);
    }
    paths.push(files);
  }

  const workers=[];
  let closing;
  return {
    async start() {
      for(const [i,owner] of local.entries()) {
        if(closing) throw Error('GPU site stopped');
        const worker=open(owner,paths[i][0],2,{secondModel:paths[i][1]});
        workers.push(worker);
        await worker.ready();
      }
    },
    async compute(frame) {
      for(const [i,worker] of workers.entries()) {
        frame.writeUInt32LE(local[i].blocks[0],8);
        frame=await worker.compute(frame,frame.length);
      }
      return frame;
    },
    close() {
      return closing??=Promise.allSettled(workers.map(w=>w.close()));
    }
  };
}

function inspect(raw,sequence,owner) {
  const info=header(raw,sequence);
  if(!info.segment||info.block!==owner.blocks[0]||info.rows>8||
     info.position+info.rows>owner.context||(sequence===1&&info.position!==0))
    throw Error('Unexpected GPU segment, position or batch');
  return info;
}

// A registered worker reuses the authenticated site stream. A reply is sent
// only after all local workers complete the same position and sequence.
export async function startGpuListener(manifest,site,dir,open=launch,channel) {
  const pool=await localWorkers(manifest,site,dir,false,open);
  const {endpoint,owners}=site;
  const timeout=endpoint.timeoutMs;
  const listener=channel?null:await listenChain(endpoint);
  let socket;
  async function close() {
    socket?.destroy();
    await Promise.all([listener?.close(),pool.close()]);
  }
  async function session() {
    try {
      socket=channel?.socket??await listener.accept();
      const read=channel?.read??reader(socket,true);
      const hello=await limit(read(helloBytes),timeout);
      verifyGpuHello(hello,manifest,owners);
      await limit(pool.start(),timeout);
      await limit(send(socket,hello),timeout);
      for(let seq=1;;seq++) {
        const raw=await limit(read(16,true),timeout);
        if(!raw) return;
        const info=inspect(raw,seq,owners[1]);
        const frame=Buffer.concat([raw,await limit(read(info.upBytes-16),timeout)]);
        const result=await limit(pool.compute(frame),timeout);
        result.writeUInt32LE(owners[0].blocks[0],8);
        await limit(send(socket,result),timeout);
      }
    } finally {await close();}
  }
  const done=session();
  done.catch(()=>{});
  return {port:listener?.port,done,close};
}

// Delivery counts are diagnostics from trusted hosts. No per-GPU
// timing or extra telemetry is sent across the WAN.
function record(owners,profile) {
  if(profile.rttMs!==0||profile.upMbps!==null||profile.downMbps!==null||profile.paths||profile.surge)
    throw Error('GPU sites require an unshaped connection');
  const workers=owners.map(({device,blocks})=>({device,blocks,calls:0,rows:0}));
  const report={profile,workers,groupPositions:[],groupRows:[],calls:0,expertCalls:0,
    upBytes:0,downBytes:0,prefillCalls:0,decodeCalls:0};
  return {
    reply({rows,position,upBytes,downBytes}) {
      report.groupRows.push(rows);
      report.groupPositions.push(position);
      report.calls++;
      report.upBytes+=upBytes;
      report.downBytes+=downBytes;
      for(const w of workers) {
        w.calls++;
        w.rows+=rows;
        report.expertCalls+=w.blocks.length;
      }
    },
    finish(row) {return finishLedger(report,row,1,true);}
  };
}

export async function connectGpuSite(manifest,site,dir,open=launch,channel) {
  const pool=await localWorkers(manifest,site,dir,true,open);
  const {endpoint,owners}=site;
  const timeout=endpoint.timeoutMs;
  const hello=gpuHello(manifest,owners);
  let socket,read,recorder,busy=false,seq=0;
  async function close() {
    socket?.destroy();
    await pool.close();
  }
  try {
    socket=channel?.socket??await dialChain(endpoint);
    read=channel?.read??reader(socket,true);
    await limit(send(socket,hello),timeout);
    const [ack]=await limit(Promise.all([read(helloBytes),pool.start()]),timeout);
    if(!ack.equals(hello)) throw Error('Wrong GPU deployment or session');
  } catch(e) {await close();throw e;}

  // Local application timestamps. A TLS write callback does not mean the
  // peer received a packet, and a chunk can contain multiple TLS records.
  const timing=gpuTimingEnabled();
  let previous;
  async function exchange(frame) {
    const started=timing?performance.now():0;
    const raw=frame.subarray(0,16);
    const info=inspect(raw,++seq,owners[0]);
    if(frame.length!==info.upBytes) throw Error('Wrong GPU frame length');
    // Keep the decoder's original header for response verification.
    const request=await pool.compute(Buffer.from(frame));
    request.writeUInt32LE(owners[1].blocks[0],8);
    const dispatched=timing?performance.now():0;
    await send(socket,request);
    const flushed=timing?performance.now():0;
    let first,last,maxGap=0;
    const reply=await read(info.downBytes,false,timing?()=>{
      const now=performance.now();
      first??=now;
      if(last!==undefined) maxGap=Math.max(maxGap,now-last);
      last=now;
    }:undefined);
    const received=timing?performance.now():0;
    validateReply(raw,reply,info.downBytes);
    recorder.reply(info);
    if(timing) {
      const end=performance.now();
      const ms=n=>Number(n.toFixed(3));
      console.error('MOENET_GPU_EXCHANGE',JSON.stringify({
        seq,pos:info.position,rows:info.rows,bytes:request.length,replyBytes:reply.length,
        gapMs:previous===undefined?null:ms(started-previous),workerMs:ms(dispatched-started),
        writeMs:ms(flushed-dispatched),replyMs:ms(received-flushed),
        tailMs:first===undefined?null:ms(received-first),maxGapMs:ms(maxGap),checkMs:ms(end-received)
      }));
      previous=end;
    }
    return reply;
  }
  return {
    localPipe:true,
    begin(profile) {
      if(busy) throw Error('GPU request still active');
      previous=undefined;
      recorder=record(owners,profile);
      return recorder;
    },
    async compute(frame) {
      if(!recorder||busy) throw Error('Unexpected concurrent GPU frame');
      busy=true;
      try {return await limit(exchange(frame),timeout);}
      catch(e) {await close();throw e;}
      finally {busy=false;}
    },
    close
  };
}
