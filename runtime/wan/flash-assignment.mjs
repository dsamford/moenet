// All control traffic uses the original 32-bit length and JSON body. Only
// an authenticated Flash offer can negotiate a larger assignment, once
// on that socket. Nothing changes for enrollment, pricing or data frames.
import {limit,send} from './peer.mjs';

const controlBytes=65536,timeoutMs=15000;
export const assignmentBytes=1024*1024;
const prefix=Buffer.from('{"op":"assign",');
const assignment=msg=>msg?.op==='assign'&&msg.route?.snapshot&&msg.route?.options;

async function write(socket,msg,wide=false) {
  const body=Buffer.from(JSON.stringify(msg));
  if(body.length>controlBytes&&(!wide||body.length>assignmentBytes||!assignment(msg)||
    !body.subarray(0,prefix.length).equals(prefix)))
    throw Error('Registration message too large');
  const len=Buffer.alloc(4);
  len.writeUInt32BE(body.length);
  await limit(send(socket,Buffer.concat([len,body])),timeoutMs);
}

// reader() bounds individual reads. Read large assignments in chunks
// under a single deadline. Refuse other operations after the prefix.
async function readAssignment(read,length) {
  if(!(await read(prefix.length)).equals(prefix)) throw Error('Invalid large Flash assignment');
  const chunks=[prefix];
  for(let remaining=length-prefix.length;remaining>0;remaining-=controlBytes)
    chunks.push(await read(Math.min(remaining,controlBytes)));
  const msg=JSON.parse(Buffer.concat(chunks,length));
  if(!assignment(msg)) throw Error('Invalid large Flash assignment');
  return msg;
}

export function registrationFrames(beat) {
  async function receive(read,timeout=timeoutMs,wide=false) {
    let start=await limit(read(4),timeout);
    // A sign of life that crossed the end of a request.
    while(start.equals(beat.subarray(0,4))) {
      if(!(await limit(read(12),timeoutMs)).equals(beat.subarray(4))) throw Error('Invalid registration frame');
      start=await limit(read(4),timeout);
    }
    const length=start.readUInt32BE();
    if(length<2||length>(wide?assignmentBytes:controlBytes)) throw Error('Invalid registration frame');
    if(length>controlBytes) return limit(readAssignment(read,length),timeoutMs);
    return JSON.parse(await limit(read(length),timeoutMs));
  }
  const put=(socket,msg)=>write(socket,msg);
  const get=(read,timeout)=>receive(read,timeout);
  function flashWorker({socket,read}) {
    let pending=false,wide=false;
    return {
      put(target,msg) {
        if(target!==socket||msg.offer!==1) return put(target,msg);
        pending=true;
        return put(target,{...msg,assignmentBytes});
      },
      async get(source,timeout) {
        if(source!==read) return get(source,timeout);
        const msg=await receive(read,timeout,wide);
        if(pending) {
          pending=false;
          wide=msg.offered===true&&msg.assignmentBytes===assignmentBytes;
        }
        if(msg.op==='assign') wide=false;
        return msg;
      }
    };
  }
  function flashServer() {
    const offered=new WeakSet(),agreed=new WeakSet();
    return {
      // flashDesk calls this only after checking the enrolled certificate.
      offer:accept=>async(socket,read,msg)=>{
        if(msg.offer===1&&msg.assignmentBytes===assignmentBytes) offered.add(socket);
        try {return await accept(socket,read,msg);}
        finally {offered.delete(socket);agreed.delete(socket);}
      },
      put(socket,msg) {
        if(msg.offered===true&&offered.delete(socket)) {
          agreed.add(socket);
          return put(socket,{...msg,assignmentBytes});
        }
        if(msg.op==='assign'&&agreed.delete(socket)) return write(socket,msg,true);
        return put(socket,msg);
      }
    };
  }
  return {put,get,flashWorker,flashServer};
}
