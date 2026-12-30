// Stand-ins shared by the tests of sessions with several machines.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {once} from 'node:events';
import {createConnection} from 'node:net';
import {headRowBytes,profiles,replySize,routed,segmentRowBytes} from '../runtime/wan/network.mjs';
import {reader} from '../runtime/wan/transport.mjs';

const values=segmentRowBytes/4;
// One layer adds a number that depends on itself, the position and all rows
// before. State is kept per position, so a rollback has to truncate it.
export function calculator(owner,{tail,onFrame}={}) {
  const past=[];
  return {pid:undefined,ready(){},close(){},async compute(frame) {
    const field=frame.readUInt32LE(12),rows=field&0xffff,pos=field>>>16;
    await onFrame?.({seq:frame.readUInt32LE(4),pos,rows,owner});
    assert.equal(frame.toString('latin1',0,4),'MSG1');
    assert.equal(frame.readUInt32LE(8),owner.blocks[0]);
    assert.ok(past.length>=pos,'gap');
    past.length=pos;
    const out=new Float32Array(new Uint8Array(frame.subarray(16)).buffer);
    // The state belongs to a layer, so that every cut gives the same numbers.
    for(let row=0;row<rows;row++) {
      const state=[],before=past.at(-1);
      for(const [k,b] of owner.blocks.entries()) {
        const carry=(before?.[k]??0)*.5+out[row*values];
        state.push(carry);
        for(let i=row*values;i<(row+1)*values;i+=97) out[i]=Math.fround(out[i]*.75+b*.01+carry*.001);
      }
      past.push(state);
    }
    if(!tail) return Buffer.concat([frame.subarray(0,16),Buffer.from(out.buffer)]);
    const short=new Float32Array(rows*headRowBytes/4);
    for(let row=0;row<rows;row++) for(let i=0;i<headRowBytes/4;i++) short[row*headRowBytes/4+i]=out[row*values+i*3];
    return Buffer.concat([frame.subarray(0,16),Buffer.from(short.buffer)]);
  }};
}
export function frame(seq,pos,rows,seed=1) {
  const f=Buffer.alloc(16+rows*segmentRowBytes);
  f.write('MSG1');f.writeUInt32LE(seq,4);f.writeUInt32LE(routed[0],8);f.writeUInt32LE(pos*65536+rows,12);
  // Every 31st value is enough to notice a wrong byte or row.
  for(let i=16,n=0;i<f.length;i+=124,n++) f.writeFloatLE(Math.sin(n*.37+pos+seed),i);
  return f;
}
const sha=x=>createHash('sha256').update(x).digest('hex');
// Speaks the decoder's side of the local pipe. Its tokens and hashes come from
// the replies, so another number anywhere in the chain changes them.
export const standInDecoder=({onRound}={})=>async(_spine,_threads,hub,_head,_inputs,_context,{warmPrefix,pipeline=5,rows=16,returnHead=false,prefixCheck:tokens})=>{
  const {pipe,key}=hub.bridge,socket=createConnection(pipe);
  socket.on('error',()=>{});
  await once(socket,'connect');
  const read=reader(socket,true);
  socket.write(key);
  let seq=0;
  const submit=(pos,width,seed)=>socket.write(frame(++seq,pos,width,seed));
  const collect=width=>read(replySize(width,returnHead)).catch(()=>{throw hub.error??Error('Decoder exited');}).then(b=>b.subarray(16));
  submit(0,16);await collect(16);submit(16,4);await collect(4);
  return {pid:process.pid,sha256:sha('decoder'),warmupMs:12,warmupBatches:hub.startupCalls,warmup:true,warmupPrefix:warmPrefix,pipeline,
    async close(){socket.end();},
    async run(_name,cap,k) {
      hub.begin(profiles.loopback);
      const start=performance.now(),prefixes=[],width=typeof k==='number'?k:7;
      const pick=(body,row)=>{
        const size=body.length/width_(body);
        const h=createHash('sha256').update(body.subarray(row*size,(row+1)*size)).digest();
        return [h.readUInt16LE(),h.toString('hex')];
      };
      const width_=body=>body.length/(replySize(1,returnHead)-16);
      let last;
      const count=Math.ceil(tokens/rows);
      for(let i=0,sent=0;i<count;i++) {
        while(sent<count&&sent-i<pipeline) {submit(rows*sent,Math.min(rows,tokens-rows*sent),1);sent++;}
        const body=await collect(Math.min(rows,tokens-rows*i)),end=Math.min(tokens,rows*(i+1));
        last=pick(body,width_(body)-1);
        if(end%64===0||end===tokens) prefixes.push([end,...last]);
      }
      const firstTokenMs=performance.now()-start,steps=[],out=[last];
      let pos=tokens;
      for(let i=0;out.length<cap;i++) {
        const left=cap-out.length,draft=Math.min(width,left-1),accepted=Math.min([width,2,0,1][i%4],draft),t=performance.now();
        await onRound?.(i);
        submit(pos,draft+1,out.at(-1)[0]);
        const body=await collect(draft+1),targetMs=performance.now()-t+1;
        for(let row=0;row<=accepted;row++) out.push(pick(body,row));
        steps.push({draft,accepted,committed:accepted+1,replay:0,trimmed:left===accepted+1?0:draft-accepted,proposals:Array(draft).fill(1),
          draftMs:3,targetMs,commitMs:4,headMs:.1,submitMs:.1,waitMs:targetMs-.7,tailMs:.4,syncMs:3.5,hashMs:.75,ms:targetMs+8});
        pos+=accepted+1;
      }
      const wallMs=firstTokenMs+steps.reduce((s,x)=>s+x.ms,0);
      const row={promptTokens:tokens,tokens:out.map(o=>o[0]),logitHashes:out.map(o=>o[1]),stop:'cap',k,steps,firstTokenMs,wallMs,hashMs:20,hostMs:wallMs,
        generatedTokens:cap,drafted:0,accepted:0,trimmed:0,draftMs:1,syncMs:1,checkpointBytes:0,text:'x',eog:[1],prefixes};
      row.network=hub.end(row);
      return row;
    }};
};
