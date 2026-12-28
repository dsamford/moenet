// A single directed chain link. Each host supplies its own keys and the
// expected DNS SAN of the adjacent host. TLS terminates at each hop.
import {once} from 'node:events';
import {isIP} from 'node:net';
import {connect,createServer} from 'node:tls';
import {authorize,endpoint,limit} from './peer.mjs';

function chainEndpoint(options,server) {
  if(options.plaintextLoopback) throw Error('Chain links require mutual TLS');
  const ep=endpoint(options,server,'moenet-chain/1');
  ep.credentials.maxVersion='TLSv1.3';
  return ep;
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
    authorize(socket,ep);
    return socket;
  } catch(error) {
    socket.destroy();
    throw error;
  }
}

export async function listenChain(options) {
  const ep=chainEndpoint(options,true);
  const server=createServer({...ep.credentials,requestCert:true,handshakeTimeout:ep.timeoutMs});
  server.maxConnections=1;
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
  server.on('tlsClientError',fail);
  server.on('connection',socket=>{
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
    incoming=socket;
    socket.on('error',fail);
    try {
      authorize(socket,ep);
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
