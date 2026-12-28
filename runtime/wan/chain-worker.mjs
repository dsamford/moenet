// One opt-in v4 segment per process. Paths, next-hop endpoints and
// devices all come from the operator's local configuration.
import {readFile,stat} from 'node:fs/promises';
import {join} from 'node:path';
import {pathToFileURL} from 'node:url';
import {parseArgs} from 'node:util';
import {assign,header} from './network.mjs';
import {contextSize,nextHeaderDeadline} from './context.mjs';
import {launch,reader} from './transport.mjs';
import {limit,send} from './peer.mjs';
import {checkCodec} from './residual.mjs';
import {compressionPolicy,packResidual,readResidual} from './adaptive-wire.mjs';
import {validateLayout,digest} from './layout.mjs';
import {pinned} from './suite.mjs';
import {relay} from './route-transport.mjs';
import {listenChain,dialChain} from './chain-tls.mjs';
import {verifyHello,helloBytes,appendStats} from './chain-protocol.mjs';

const json=async path=>JSON.parse(await readFile(path,'utf8'));

// A single-use endpoint. Workers 0..2 initiate the next hop. At worker 3
// the coordinator dials a second listener for the final response, so the
// coordinator needs no public listener or inbound firewall exception.
export async function startChainWorker(options,open=launch) {
  const {dir,index,device,threads,codec='raw',next,returnPort,returnClientName,
    ca,key,cert,timeoutMs=180000}=options;
  if(!Number.isInteger(index)||index<0||index>3||!Number.isInteger(threads)||threads<1||threads>512||
     !['adaptive','raw'].includes(codec)||!Number.isInteger(timeoutMs)||timeoutMs<1||timeoutMs>600000)
    throw Error('Invalid chain role, device, codec or timeout');
  // A predecessor may accept the downstream connection in NAT deployments.
  // TLS establishment direction is independent of residual flow.
  if(options.strictGpu!==undefined&&typeof options.strictGpu!=='boolean') throw Error('Invalid strict GPU mode');
  if(options.strictGpu&&!/^Vulkan(0|[1-9]\d*)$/.test(device)) throw Error('Strict chain requires Vulkan');
  const {previous}=options,backwards=returnPort!==undefined;
  if((previous&&(index===0||!previous.host||!previous.port||!previous.servername))||
     (backwards?next||!returnClientName||returnClientName===options.clientName:
      index===3||!next?.host||!next.port||!next.servername))
    throw Error('Invalid successor or return listener');
  if(codec==='adaptive') checkCodec('exp-zstd');
  const manifest=await json(join(dir,'manifest.json'));
  validateLayout(manifest,Number.MAX_SAFE_INTEGER,pinned);
  if(!manifest.chain||manifest.banks.some(b=>b.codec!==undefined))
    throw Error('Expected an undeployed v4 manifest');
  const bank=manifest.banks[index],path=join(dir,bank.file);
  if((await stat(path)).size!==bank.bytes||await digest(path)!==bank.sha256)
    throw Error('Wrong chain shard');
  const owner={...assign([device],bank.blocks)[0],compact:true,segment:true,chain:true,context:contextSize(options.context),
    ...(options.strictGpu?{strictGpu:true}:{}),
    ...(codec==='adaptive'?{codec}:{})};
  const incoming=previous?null:await listenChain(options);
  let reverse,input,output,worker,stopped=false;
  async function stop() {
    stopped=true;
    input?.destroy();
    output?.destroy();
    await Promise.all([incoming?.close(),reverse?.close()]);
  }
  try {
    if(backwards) reverse=await listenChain({...options,host:options.returnHost??options.host,port:returnPort,clientName:returnClientName});
  } catch(e) {await stop();throw e;}

  async function session() {
    try {
      input=incoming?await incoming.accept():await dialChain({...previous,ca,key,cert,timeoutMs});
      const read=reader(input,true);
      const hello=await limit(read(helloBytes),timeoutMs);
      const {mbps}=verifyHello(hello,manifest,index,owner);
      output=reverse?await limit(reverse.accept(),timeoutMs):
        await dialChain({...next,ca,key,cert,timeoutMs});
      if(stopped) return;
      if(index===3) {
        const back=await limit(reader(output,true)(helloBytes),timeoutMs);
        if(!hello.equals(back)) throw Error('Chain return session mismatch');
      }
      worker=open(owner,path,threads);
      await limit(worker.ready(),timeoutMs);
      await limit(send(output,hello),timeoutMs);
      let policy,trail,decodeNs,serviceUs;
      const idleMs=nextHeaderDeadline(timeoutMs,owner.context,options.paired);
      const readFrame=(n,allowEnd)=>limit(read(n,allowEnd),allowEnd?idleMs:timeoutMs);
      async function receive() {
        const result=await readResidual(readFrame,codec==='adaptive',true);
        if(!result) return null;
        trail=index?await readFrame(index*16):Buffer.alloc(0);
        decodeNs=result.decodeNs;
        const frame=result.frame;
        const info=header(frame.subarray(0,16),frame.readUInt32LE(4));
        if(!info.segment||info.position+info.rows>owner.context) throw Error('Invalid segment or chain context exceeded');
        if(info.position===0) policy=compressionPolicy();
        if(!policy) throw Error('Session must start at position zero');
        return result.frame;
      }
      async function transmit(frame) {
        const attempt=codec==='adaptive'&&policy.choose(mbps[index+1],frame.length);
        const {wire,encodeNs}=packResidual(frame,attempt);
        policy.observe(frame.length,wire.length,encodeNs);
        const stats=appendStats(trail,{bytes:wire.length,encodeNs,decodeNs,serviceUs});
        await send(output,Buffer.concat([wire,stats]));
      }
      await relay(worker,index,bank.blocks[0],manifest.banks[(index+1)%4].blocks[0],true,
        receive,b=>limit(transmit(b),timeoutMs),
        (_,ms)=>{serviceUs=Math.floor(ms*1000);});
    } finally {
      await stop();
      await worker?.close();
    }
  }
  const done=session();
  done.catch(()=>{}); // Callers can await completion after other listeners start.
  return {port:incoming?.port,returnPort:reverse?.port,done,close:stop};
}

if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href) {
  const {values}=parseArgs({options:{config:{type:'string'}}});
  if(!values.config) throw Error('Usage: node runtime/wan/chain-worker.mjs --config FILE.json');
  const worker=await startChainWorker(await json(values.config));
  for(const sig of ['SIGINT','SIGTERM']) process.once(sig,()=>void worker.close());
  console.log(JSON.stringify({port:worker.port,returnPort:worker.returnPort}));
  await worker.done;
}
