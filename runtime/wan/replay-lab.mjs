// A new decoder starts its pipe at one. The resident GPU route counts every
// frame continuously, including warm-up. Only translate the sequence field.
function rebase(frame,from,to) {
  if(!Buffer.isBuffer(frame)||frame.length<16||frame.readUInt32LE(4)!==from)
    throw Error('Unexpected replay frame sequence');
  if(from===to) return frame;
  const copy=Buffer.from(frame);
  copy.writeUInt32LE(to,4);
  return copy;
}

export function replayRoute(route) {
  let sequence=0,active=0,current,failed=false;
  return function newDecoder() {
    if(active||failed) throw Error('Replay route busy or unavailable');
    let local=0;
    function check() {
      if(current!==pipe||failed) throw Error('Replay pipe unavailable');
    }
    const pipe={
      depth:route.depth,localPipe:route.localPipe,returnHead:route.returnHead,
      begin(profile) {
        check();
        return route.begin(profile);
      },
      async compute(frame,info) {
        check();
        // Reserve both numbers in submission order before awaiting any reply.
        const request=++local,wire=++sequence;
        active++;
        try {
          const reply=await route.compute(rebase(frame,request,wire),info);
          return rebase(reply,wire,request);
        } catch(error) {
          failed=true;
          throw error;
        } finally {active--;}
      }
    };
    current=pipe;
    return pipe;
  };
}
