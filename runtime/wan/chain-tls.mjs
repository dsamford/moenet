// A single directed chain link. Each host supplies its own keys and the
// expected DNS SAN of the adjacent host. TLS terminates at each hop.
import {once} from 'node:events';
import {isIP} from 'node:net';
import {connect,createServer} from 'node:tls';
import {authorize,endpoint,limit} from './peer.mjs';

function chainEndpoint(options,server) {
  if(options.plaintextLoopback) throw Error('Chain links require mutual TLS');
  const ep=endpoint(options,server,'moenet-chain/1');
  if(options.peerSha256!==undefined) {
    if(typeof options.peerSha256!=='string'||!/^[0-9a-f]{64}$/.test(options.peerSha256))
      throw Error('Invalid peer certificate SHA-256');
    ep.peerSha256=options.peerSha256;
  }
  ep.credentials.maxVersion='TLSv1.3';
  return ep;
}

function authorizeChain(socket,ep) {
  const certificate=authorize(socket,ep);
  if(ep.peerSha256&&certificate.fingerprint256.replaceAll(':','').toLowerCase()!==ep.peerSha256)
    throw Error('Wrong chain peer certificate');
}

export async function dialChain(options) {
  const ep=chainEndpoint(options,false);
  const {localAddress,localPort}=options;
  const socket=connect({...ep.credentials,host:ep.host,port:ep.port,servername:ep.name,
    localAddress,localPort,family:localAddress?isIP(localAddress):undefined});
  // Keep errors handled between secureConnect and the caller's first read.
  socket.on('error',()=>{});
  try {
    socket.setNoDelay(true);
    await limit(once(socket,'secureConnect'),ep.timeoutMs);
    authorizeChain(socket,ep);
    return socket;
  } catch(error) {
    socket.destroy();
    throw error;
  }
}

// By default the first connection decides: if it isn't the expected peer, the
// listener ends. With `onRefused`, a connection that fails before its identity is
// proven is only reported there, and the port stays open for the expected peer.
// The caller sets the deadline for accept(). A port scan can't end the wait then.
const openHandshakes=16,handshakeMs=10000;
export async function listenChain(options,{onRefused}={}) {
  const ep=chainEndpoint(options,true);
  const handshakeTimeout=onRefused?Math.min(ep.timeoutMs,handshakeMs):ep.timeoutMs;
  const server=createServer({...ep.credentials,requestCert:true,handshakeTimeout});
  server.maxConnections=onRefused?openHandshakes:1;
  const pending=new Map();
  function clearPending(accepted) {
    for(const [s,timer] of pending) {
      clearTimeout(timer);
      // A wildcard bind can receive the same remote pair on two local IPs.
      if(!accepted||s.remoteAddress!==accepted.remoteAddress||s.remotePort!==accepted.remotePort||
         s.localAddress!==accepted.localAddress||s.localPort!==accepted.localPort) s.destroy();
    }
    pending.clear();
  }
  // Record failures separately. Nothing rejects while an operator is still
  // starting the next host and has yet to call accept().
  const ready=Promise.withResolvers();
  let raw,incoming,failure,stopped,taken=false;
  function stop() {
    // Stop accepting immediately. The callback waits for the active socket.
    return stopped??=new Promise(resolve=>server.close(()=>resolve()));
  }
  function fail(error) {
    if(!failure) {
      failure=error;
      ready.resolve();
      incoming?.destroy();
      raw?.destroy();
      clearPending();
    }
    return stop();
  }
  function close() {return fail(Error('Chain listener closed'));}
  async function accept() {
    if(taken) throw Error('Chain connection already claimed');
    taken=true;
    await ready.promise;
    if(failure) throw failure;
    return incoming;
  }
  server.on('error',fail);
  server.on('tlsClientError',(error,socket)=>{
    if(!onRefused) return fail(error);
    socket.destroy();
    if(!incoming&&!failure) onRefused(error);
  });
  server.on('connection',socket=>{
    if(onRefused) {
      if(incoming||failure) return socket.destroy();
      // Node's handshakeTimeout is an inactivity timeout. Also bound elapsed
      // time from accept, independently of progress on the handshake.
      const timer=setTimeout(()=>socket.destroy(),handshakeTimeout);
      pending.set(socket,timer);
      socket.on('error',()=>{});
      socket.once('close',()=>{
        clearTimeout(timer);
        pending.delete(socket);
      });
      return;
    }
    if(raw || failure) return socket.destroy();
    raw=socket;
    raw.on('error',fail);
    raw.once('close',()=>fail(Error('Chain connection closed')));
    // Bound elapsed time even when a peer trickles handshake bytes.
    void limit(ready.promise,ep.timeoutMs).catch(fail);
    void stop();
  });
  server.on('secureConnection',socket=>{
    if(incoming || failure) return socket.destroy();
    try {authorizeChain(socket,ep);}
    catch(error) {
      socket.on('error',()=>{});
      socket.destroy();
      if(onRefused) onRefused(error);
      else void fail(error);
      return;
    }
    incoming=socket;
    socket.on('error',fail);
    if(onRefused) {
      // From now on the authenticated connection decides.
      socket.once('close',()=>fail(Error('Chain connection closed')));
      clearPending(socket);
      void stop();
    }
    try {
      socket.setNoDelay(true);
      ready.resolve();
    } catch(error) {void fail(error);}
  });
  try {
    server.listen({host:ep.host,port:ep.port,exclusive:true});
    await once(server,'listening');
    return {port:server.address().port,accept,close};
  } catch(error) {
    await close();
    throw error;
  }
}
