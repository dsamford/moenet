// Signs of life on one connection. Each side sends a small frame when it has
// written nothing for a while, and gives up when nothing at all has arrived for
// longer. Only sites that both announced it use this: an older one would take
// the frame for an error.
export const beatMs=5000,lostMs=15000;

export function heartbeat(socket,frame,{everyMs=beatMs,silentMs=lostMs,idle=()=>true}={}) {
  const tick=Math.max(10,everyMs/5);
  let last=performance.now(),heard=last,wrote=last;
  let read=socket.bytesRead,written=socket.bytesWritten;
  const timer=setInterval(()=>{
    const now=performance.now();
    // This process was asleep or busy, so it could not have heard anything. Bytes
    // that nobody here has taken yet also hold up what follows them.
    if(now-last>3*tick||socket.bytesRead!==read||socket.readableLength>=socket.readableHighWaterMark) heard=now;
    last=now;
    read=socket.bytesRead;
    if(socket.bytesWritten!==written) wrote=now;
    else if(now-wrote>=everyMs&&idle()&&!socket.destroyed&&socket.writable) {
      socket.write(frame);
      wrote=now;
    }
    written=socket.bytesWritten;
    if(now-heard>silentMs) {
      stop();
      socket.destroy(Error('GPU site connection lost. Nothing heard for '+Math.round(silentMs/1000)+' seconds'));
    }
  },tick);
  timer.unref();
  function stop() {clearInterval(timer);}
  socket.once('close',stop);
  return {stop};
}
