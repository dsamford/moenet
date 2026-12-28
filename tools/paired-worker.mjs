// One local or WSL-hosted segment endpoint controlled by the paired runner.
// Control pipe carries startup settings and shutdown only. Model frames use TLS.
import {createInterface} from 'node:readline';
import {networkInterfaces} from 'node:os';
import {readFile} from 'node:fs/promises';
import {join} from 'node:path';
import {startChainWorker} from '../runtime/wan/chain-worker.mjs';
import {startPeer} from '../runtime/wan/peer.mjs';
import {launch} from '../runtime/wan/transport.mjs';
import {limit} from '../runtime/wan/peer.mjs';

const commands=createInterface({input:process.stdin})[Symbol.asyncIterator]();
const {options:o,chain,engine,windowsModel}=JSON.parse((await commands.next()).value);
const linux=process.platform==='linux';
const host=linux?networkInterfaces().eth0?.find(n=>n.family==='IPv4'&&!n.internal)?.address:'127.0.0.1';
if(!host||linux!==(engine!=='windows')) throw Error('Unexpected WSL worker placement');
Object.assign(o,{host,port:0,timeoutMs:600000,paired:true});
const {banks}=JSON.parse(await readFile(join(o.dir,'manifest.json')));
const bank=banks[o.index];
const interop=engine==='interop';
const start=(owner,model,threads)=>launch(owner,interop?windowsModel:model,threads,{interop});
const server=chain?await startChainWorker(o,start):await startPeer({
  ...o,owner:{device:o.device,blocks:bank.blocks,segment:true,compact:true,context:o.context},
  model:join(o.dir,bank.file),modelSha256:bank.sha256,
  onError:e=>console.error('Compact worker '+o.index,e.message)
},start);
console.log(JSON.stringify({host,port:server.port,returnPort:server.returnPort,
  platform:process.platform,engine,index:o.index,node:process.version}));
try {
  if(chain) {
    await Promise.race([commands.next(),server.done]);
  } else await commands.next();
} finally {
  await limit(server.close(),60000);
  process.stdin.destroy();
}
