// A private, statically assigned worker endpoint. TLS protects the link only.
// The worker can see every latent, route and routing weight it receives.
import {once} from 'node:events';
import {contextCode,contextSize,nextHeaderDeadline} from './context.mjs';
import {segmentVersion} from './native-profile.mjs';
import {createReadStream,readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import * as net from 'node:net';
import * as tls from 'node:tls';
import {pathToFileURL} from 'node:url';
import {parseArgs} from 'node:util';
import {assign,header,routed} from './network.mjs';
import {checkCodec,encodeResidual,decodeResidual,wireLength} from './residual.mjs';

const protocol='moenet-bank/1';
const isLoopback=host=>host==='127.0.0.1' || host==='::1';

export function endpoint(options,server,alpn=protocol) {
  const {host,port,plaintextLoopback=false,timeoutMs=180000}=options;
  if(typeof host!=='string' || !host.length || (server && !net.isIP(host)))
    throw Error('Expected host (explicit IP for a listener)');
  if(!Number.isInteger(port)||port<(server?0:1)||port>65535) throw Error('Invalid peer port');
  if(!Number.isInteger(timeoutMs)||timeoutMs<=0||timeoutMs>600000) throw Error('Invalid peer timeout');
  if(plaintextLoopback!==false) {
    if(plaintextLoopback!==true || !isLoopback(host))
      throw Error('Plaintext test mode requires literal loopback IP');
    return {host,port,timeoutMs};
  }
  const name=server?options.clientName:options.servername;
  if(typeof name!=='string'||!name.length||net.isIP(name)||!/^[A-Za-z0-9.-]+$/.test(name))
    throw Error('Explicit peer DNS certificate name required');
  const pem=k=>{
    if(typeof options[k]!=='string'||!options[k]) throw Error('Missing peer TLS file: '+k);
    return readFileSync(options[k]);
  };
  const credentials={ca:pem('ca'),cert:pem('cert'),key:pem('key'),
    minVersion:'TLSv1.3',rejectUnauthorized:true,ALPNProtocols:[alpn]};
  return {host,port,timeoutMs,name,credentials,alpn};
}

// Bind this stream to one deployment, device and complete block set before
// sending model inputs. A digest identifies the configured model, not a proof
// of correct execution. No file path or command line is accepted off the wire.
function profile(owner,hash) {
  if(typeof hash!=='string'||!/^[a-f0-9]{64}$/i.test(hash)) throw Error('Expected GGUF SHA-256');
  const {device,blocks}=owner;
  if(typeof device!=='string'||!Array.isArray(blocks)) throw Error('Invalid peer owner');
  assign([device],blocks);
  const hello=Buffer.alloc(48);
  if(owner.segment) {
    const index=routed.indexOf(blocks[0]);
    if(index<0||index%7||blocks.length!==7||blocks.some((b,j)=>b!==routed[index+j]))
      throw Error('Expected one complete Nano segment');
  }
  hello.write(owner.segment?'MNS1':'MNP1');
  if((owner.compact||owner.codec!==undefined)&&!owner.segment) throw Error('Segment role required');
  if(owner.codec!==undefined) checkCodec(owner.codec);
  // Bytes 8..12 carry the layer mask. Bind layout and wire format before
  // either side accepts a variable-length frame.
  hello[13]=Number(Boolean(owner.compact))|(Number(Boolean(owner.codec))<<1);
  const id=device==='CPU'?0:1+Number(device.slice('Vulkan'.length));
  hello[14]=contextCode(owner.context);
  if(owner.segment) hello[15]=segmentVersion;
  hello.writeUInt32LE(id,4);
  for(const b of blocks) hello[8+(b>>3)]|=1<<(b&7);
  Buffer.from(hash,'hex').copy(hello,16);
  return hello;
}

export function authorize(socket,ep) {
  if(!ep.credentials) {
    if(!isLoopback(socket.remoteAddress)) throw Error('Nonlocal plaintext peer');
    return;
  }
  const certificate=socket.getPeerX509Certificate();
  if(!socket.authorized || socket.alpnProtocol!==ep.alpn ||
     !certificate?.checkHost(ep.name,{subject:'never',wildcards:false}))
    throw Error('Peer certificate or protocol mismatch');
  return certificate;
}

export async function limit(job,ms) {
  let timer;
  try {
    return await Promise.race([job,new Promise((_,reject)=>{
      timer=setTimeout(()=>reject(Error('Peer deadline exceeded')),ms);
    })]);
  } finally {clearTimeout(timer);}
}

export function send(socket,data) {
  return new Promise((resolve,reject)=>socket.write(data,e=>e?reject(e):resolve()));
}

// A coordinator's sequence is global. Each bank sees strictly increasing
// numbers with gaps when other banks serve interleaved blocks.
function inspect(raw,blocks,last,owner) {
  if(raw.length!==16) throw Error('Expected peer frame header');
  const seq=raw.readUInt32LE(4),info=header(raw,seq);
  if(Boolean(info.segment)!==Boolean(owner.segment) || (info.segment&&info.block!==owner.blocks[0]))
    throw Error('Mismatched peer role or segment');
  if(info.segment&&info.position+info.rows>contextSize(owner.context)) throw Error('Peer context exceeded');
  if(seq<=last) throw Error('Stale peer sequence');
  if(!blocks.has(info.block)) throw Error('Unassigned peer block');
  return {...info,seq};
}

function validateBody(frame,{rows,segment}) {
  if(segment) {
    for(let i=16;i<frame.length;i+=4)
      if(!Number.isFinite(frame.readFloatLE(i))) throw Error('Nonfinite segment state');
    return;
  }
  const ids=16+rows*3072,weight=ids+rows*40;
  for(let i=16;i<ids;i+=4)
    if(!Number.isFinite(frame.readFloatLE(i))) throw Error('Nonfinite peer latent');
  for(let row=0;row<rows;row++) {
    const seen=new Set();
    for(let j=0;j<10;j++) {
      const off=row*40+j*4;
      const id=frame.readUInt32LE(ids+off),w=frame.readFloatLE(weight+off);
      if(id>=512||seen.has(id)||!(w>=0&&w<=4)) throw Error('Invalid peer route');
      seen.add(id);
    }
  }
}

async function readWire(raw,read) {
  const prefix=Buffer.concat([raw,await read(8)]);
  return Buffer.concat([prefix,await read(wireLength(prefix))]);
}

export function connectPeer(owner,options) {
  const ep=endpoint(options,false),hello=profile(owner,options.modelSha256);
  const blocks=new Set(owner.blocks);
  let state='new',socket,read,validateReply,last=0;
  async function close() {state='closed'; socket?.destroy();}
  async function exchange(expected,fn) {
    if(state!==expected) throw Error('Peer is '+state);
    state='busy';
    try {
      const result=await limit(fn(),ep.timeoutMs);
      if(state==='closed') throw Error('Peer closed');
      state='ready';
      return result;
    } catch(e) {await close(); throw e;}
  }
  return {
    ready:()=>exchange('new',async()=>{
      const api=await import('./transport.mjs');
      if(state==='closed') throw Error('Peer closed');
      const {host,port,credentials}=ep;
      socket=credentials?tls.connect({...credentials,host,port,servername:ep.name}):net.connect({host,port});
      socket.on('error',()=>{});
      socket.setNoDelay(true);
      await once(socket,credentials?'secureConnect':'connect');
      authorize(socket,ep);
      read=api.reader(socket,owner.segment);
      validateReply=api.validateReply;
      await send(socket,hello);
      if(!(await read(hello.length)).equals(hello)) throw Error('Peer deployment mismatch');
    }),
    compute:(frame,n)=>exchange('ready',async()=>{
      if(!Buffer.isBuffer(frame)) throw Error('Expected peer input buffer');
      const raw=frame.subarray(0,16),info=inspect(raw,blocks,last,owner);
      const expected=owner.codec?24+wireLength(frame.subarray(0,24)):info.upBytes;
      if(frame.length!==expected || n!==info.downBytes) throw Error('Peer size mismatch');
      if(!owner.codec) validateBody(frame,info);
      await send(socket,frame);
      if(owner.codec) {
        const received=await read(16);
        if(!received.equals(raw)) throw Error('Wrong residual response or sequence');
        const wire=await readWire(received,read);
        last=info.seq;
        return wire;
      }
      const reply=await read(n);
      validateReply(raw,reply,n);
      last=info.seq;
      return reply;
    }),
    close
  };
}

async function digest(file) {
  const hash=createHash('sha256');
  for await(const chunk of createReadStream(file,{highWaterMark:8*1024*1024})) hash.update(chunk);
  return hash.digest('hex');
}

// A dedicated process per accepted session keeps the native sequence counter
// isolated. Each endpoint serves a maximum of one coordinator at a time.
export async function startPeer(options,workerFactory) {
  const ep=endpoint(options,true),{model,threads}=options;
  if(typeof model!=='string'||!model.length||!Number.isInteger(threads)||threads<1||threads>512)
    throw Error('Expected model path and thread count 1..512');
  const owner={device:options.owner.device,blocks:[...options.owner.blocks],...(options.owner.segment?{segment:true}:{}),
    ...(options.owner.context!==undefined?{context:options.owner.context}:{}),
    ...(options.owner.compact?{compact:true}:{}),...(options.owner.codec!==undefined?{codec:options.owner.codec}:{})};
  const blocks=new Set(owner.blocks);
  const modelSha256=!ep.credentials && options.modelSha256 ? options.modelSha256 : await digest(model);
  if(options.modelSha256 && modelSha256!==options.modelSha256.toLowerCase())
    throw Error('Local model hash mismatch');
  const hello=profile(owner,modelSha256);
  const {reader,validateReply,launch}=await import('./transport.mjs');
  const open=workerFactory??launch;
  if(typeof open!=='function') throw Error('Native launch unavailable');
  const sockets=new Set();
  let task=null,closing=false;
  async function run(socket) {
    let worker;
    try {
      authorize(socket,ep);
      socket.setNoDelay(true);
      const read=reader(socket,owner.segment);
      if(!(await limit(read(hello.length),Math.min(ep.timeoutMs,10000))).equals(hello))
        throw Error('Peer deployment mismatch');
      worker=open(owner,model,threads);
      await limit(worker.ready(),ep.timeoutMs);
      await limit(send(socket,hello),ep.timeoutMs);
      let last=0;
      for (;;) {
        const raw=await limit(read(16,true),nextHeaderDeadline(ep.timeoutMs,owner.context,options.paired));
        if(!raw) return;
        const info=inspect(raw,blocks,last,owner);
        const wire=owner.codec?await limit(readWire(raw,read),ep.timeoutMs):
          Buffer.concat([raw,await limit(read(info.upBytes-16),ep.timeoutMs)]);
        const decodeStart=owner.codec?performance.now():0;
        const frame=owner.codec?decodeResidual(wire):wire;
        if(owner.codec) options.onCodec?.(performance.now()-decodeStart);
        validateBody(frame,info);
        const reply=await limit(worker.compute(frame,info.downBytes),ep.timeoutMs);
        validateReply(raw,reply,info.downBytes);
        const encodeStart=owner.codec?performance.now():0;
        const response=owner.codec?encodeResidual(reply):reply;
        if(owner.codec) options.onCodec?.(performance.now()-encodeStart);
        await limit(send(socket,response),ep.timeoutMs);
        last=info.seq;
      }
    } finally {
      socket.destroy();
      await worker?.close();
    }
  }
  function accept(socket) {
    socket.on('error',()=>{});
    if(closing || task) {socket.destroy();return;}
    task=run(socket).catch(e=>{options.onError?.(e);}).finally(()=>{task=null;});
  }
  const server=ep.credentials?tls.createServer({...ep.credentials,requestCert:true,
    handshakeTimeout:Math.min(ep.timeoutMs,10000)},accept):net.createServer(accept);
  server.maxConnections=8;
  server.on('connection',s=>{
    sockets.add(s);
    s.once('close',()=>sockets.delete(s));
  });
  server.listen({host:ep.host,port:ep.port,exclusive:true});
  await once(server,'listening');
  return {
    port:server.address().port,modelSha256,
    async close() {
      closing=true;
      const stopped=new Promise(resolve=>server.close(resolve));
      for(const socket of sockets) socket.destroy();
      await Promise.all([stopped,task]);
    }
  };
}

async function main() {
  const strings=['host','port','model','threads','device','blocks','ca','cert','key','client-name','timeout-ms'];
  const options=Object.fromEntries(strings.map(k=>[k,{type:'string'}]));
  options['plaintext-loopback']={type:'boolean'};
  options.segment={type:'boolean'};
  options.compact={type:'boolean'};
  options.codec={type:'string'};
  options.context={type:'string'};
  const {values:v}=parseArgs({options});
  if(!v.blocks||!v.model||!v.device||!v.port||!v.threads) throw Error(
    'Usage: node runtime/wan/peer.mjs --model FILE --device CPU --blocks 3,4 --threads 4 --port N '+
    '[--segment [--compact] [--codec exp-zstd]] [--host IP] --ca FILE --cert FILE --key FILE --client-name coordinator.example');
  const owner={device:v.device,blocks:v.blocks.split(',').map(Number),...(v.segment?{segment:true}:{}),
    context:Number(v.context??4096),
    ...(v.compact?{compact:true}:{}),...(v.codec&&v.codec!=='raw'?{codec:v.codec}:{})};
  const server=await startPeer({owner,model:v.model,host:v.host??'127.0.0.1',port:Number(v.port),
    threads:Number(v.threads),ca:v.ca,cert:v.cert,key:v.key,clientName:v['client-name'],
    timeoutMs:v['timeout-ms']===undefined?undefined:Number(v['timeout-ms']),
    plaintextLoopback:v['plaintext-loopback']});
  console.log(JSON.stringify({port:server.port,modelSha256:server.modelSha256,owner,
    mode:v['plaintext-loopback']?'loopback-only':'mutual-tls'}));
  for(const sig of ['SIGINT','SIGTERM']) process.once(sig,()=>server.close());
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href)
  main().catch(e=>{console.error(e.message);process.exitCode=1;});
