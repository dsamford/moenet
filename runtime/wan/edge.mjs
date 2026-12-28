// One directed link in the loopback lab. Both TLS endpoints live in this
// process, so we can check the exact certificates as well as their DNS SANs.
import {X509Certificate} from 'node:crypto';
import {once} from 'node:events';
import {connect,createServer} from 'node:tls';
import {authorize,endpoint,limit} from './peer.mjs';

const host='127.0.0.1',alpn='moenet-edge/1',startupMs=10000;

export async function openEdge(sender,receiver) {
  if(sender.plaintextLoopback || receiver.plaintextLoopback) throw Error('Edge requires mutual TLS');
  const incoming=endpoint({...receiver,host,port:0,clientName:sender.name},true,alpn);
  const server=createServer({...incoming.credentials,maxVersion:'TLSv1.3',
    requestCert:true,handshakeTimeout:startupMs});
  server.maxConnections=1;
  const failed=Promise.withResolvers();
  let tx,rx,raw,stopped,closing=false;

  // Stop accepting as soon as the single TCP connection arrives. The close
  // callback waits for that connection, so await it only during teardown.
  function stop() {return stopped??=new Promise(resolve=>server.close(()=>resolve()));}
  function close() {
    closing=true;
    tx?.destroy();
    rx?.destroy();
    raw?.destroy();
    return stop();
  }
  function abort(error) {
    if(closing) return;
    failed.reject(error??Error('Edge closed during setup'));
    void close();
  }
  function watch(socket) {
    socket.on('error',abort);
    socket.once('close',()=>abort());
    socket.setNoDelay(true);
    if(closing) socket.destroy();
    return socket;
  }
  function verify(socket,ep,peer) {
    const certificate=authorize(socket,ep);
    if(!certificate.raw.equals(new X509Certificate(peer.credentials.cert).raw))
      throw Error('Unexpected edge certificate');
  }
  server.on('error',abort);
  server.on('tlsClientError',abort);
  server.on('connection',socket=>{raw=watch(socket);void stop();});
  server.on('secureConnection',socket=>{rx=watch(socket);});

  async function start() {
    server.listen({host,port:0,exclusive:true});
    await once(server,'listening');
    if(closing) throw Error('Edge closed during setup');
    const port=server.address().port;
    const outgoing=endpoint({...sender,host,port,servername:receiver.name},false,alpn);
    if(incoming.name.toLowerCase()===outgoing.name.toLowerCase()) throw Error('Distinct edge peers required');
    tx=watch(connect({...outgoing.credentials,maxVersion:'TLSv1.3',host,port,servername:outgoing.name}));
    await Promise.all([once(tx,'secureConnect'),once(server,'secureConnection')]);
    verify(tx,outgoing,incoming);
    verify(rx,incoming,outgoing);
  }
  try {
    await limit(Promise.race([start(),failed.promise]),startupMs);
    if(closing) throw Error('Edge closed during setup');
    return {tx,rx,close};
  } catch(error) {
    await close();
    throw error;
  }
}
