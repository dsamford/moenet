// Active Flash peer socket only. Both workers have finished their direct
// handshake (or acknowledged FLE1) and no activation reader owns the socket.
// The sender times the round trips on one clock, then shares the sample.
import {limit,send} from './peer.mjs';
import {frames,measureLink,readReportHeader} from './run-report.mjs';
import {flashCodec} from './flash-codec.mjs';

const deadline=15000;
const fields=['min','p50','p95','max'];

async function exchange(peer,{outgoing,rows,end}) {
  const small=end?3:5,bytes=flashCodec.wireSize(rows,false,peer.format);
  let sequence=0,beats=0;
  // Every size comes from the local schedule. A 16-row float32 Flash probe
  // can exceed the Nano echo cap. Write the whole frame at once so a heartbeat
  // cannot interrupt a body. Never allocate from a peer-supplied length.
  function frame(tag,length=0) {
    const b=Buffer.alloc(16+length);
    b.write(tag);
    b.writeUInt32LE(end?1:0,4);
    b.writeUInt32LE(sequence,8);
    b.writeUInt32LE(length,12);
    return b;
  }
  async function receive(tag,length=0) {
    for(;;) {
      const h=await peer.read(16);
      if(h?.length!==16) throw Error('Lost Flash edge during measurement');
      if(h.toString('latin1',0,4)===tag) {
        if(h.readUInt32LE(4)!==Number(end)||h.readUInt32LE(8)!==sequence||h.readUInt32LE(12)!==length)
          throw Error('Unexpected Flash edge probe');
        if(!length) return;
        const body=await peer.read(length);
        if(body?.length!==length) throw Error('Incomplete Flash edge probe');
        return body;
      }
      if(readReportHeader(h).kind!==frames.beat||++beats>2048) throw Error('Unexpected Flash edge control frame');
    }
  }
  // Driving both sides with the same schedule also validates the order of
  // short, upstream and downstream probes. Only the sender's clock is used.
  const sample=await measureLink(async(up,down)=>{
    sequence++;
    if(outgoing) {
      await send(peer.socket,frame('FEP1',up));
      await receive('FEA1',down);
    } else {
      await receive('FEP1',up);
      await send(peer.socket,frame('FEA1',down));
    }
  },{small,large:2,bytes});
  const length=48;
  if(outgoing) {
    const result=frame('FER1',length);
    const values=fields.map(k=>sample.rttMs[k]);
    values.push(sample.upMbps,sample.downMbps);
    values.forEach((x,i)=>result.writeDoubleLE(x,16+i*8));
    await send(peer.socket,result);
  } else {
    const b=await receive('FER1',length);
    const values=Array.from({length:length/8},(_,i)=>b.readDoubleLE(i*8));
    if(values.some((n,i)=>!Number.isFinite(n)||n<0||n>1e15||(i>0&&i<4&&n<values[i-1])))
      throw Error('Invalid Flash edge measurements');
    sample.rttMs={n:small,...Object.fromEntries(fields.map((k,i)=>[k,values[i]]))};
    [sample.downMbps,sample.upMbps]=values.slice(4);
  }
  const {rttMs,...rates}=sample;
  return {rttMs:end?{end:rttMs}:{start:rttMs},...rates};
}

export async function measureFlashEdge(peer,{outgoing,rows,end=false,timeout=deadline}) {
  if(!peer) return;
  try {
    return await limit(exchange(peer,{outgoing,rows,end}),timeout);
  } catch(error) {
    // An unfinished exchange cannot share a reader with activations.
    peer.socket.destroy();
    throw error;
  }
}
