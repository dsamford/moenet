// Lab only. The real hub, route, listener and TLS with stand-in GPU workers
// and a stand-in decoder that sleeps instead of computing. Run it in a network
// namespace whose loopback is shaped (see net.sh). --coordinator and
// --listener choose the code of each end, so an alpha.3 checkout can play either role.
// Usage: sim.mjs --depths 1,2,4,8 --decoder MS --local MS --remote MS [--shared-gpu]
//        [--remote2 MS]  Second remote GPU in series, 7 + 7 layers.
//        [--rows 8|16] [--batches 60] [--coordinator DIR] [--listener DIR]
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {once} from 'node:events';
import {mkdtemp,readFile,rm,writeFile} from 'node:fs/promises';
import {createConnection} from 'node:net';
import {tmpdir} from 'node:os';
import {join,resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {parseArgs} from 'node:util';
import {setTimeout as delay} from 'node:timers/promises';
import {batchRows,defaultRows} from '../../runtime/wan/context.mjs';
import {labSite} from './batches.mjs';

const {values:v}=parseArgs({options:{...Object.fromEntries(['depths','decoder','local','remote','rows','batches',
  'coordinator','listener','port','remote2'].map(k=>[k,{type:'string'}])),'shared-gpu':{type:'boolean'}}});
process.env.MOENET_GPU_TIMING??='0'; // Set it to 1 for one line per batch.
const root=resolve(import.meta.dirname,'../..');
const from=(dir,file)=>import(pathToFileURL(join(resolve(dir??root),file)).href);
const {connectGpuSite}=await from(v.coordinator,'runtime/wan/gpu-site.mjs');
const {startCluster,reader}=await from(v.coordinator,'runtime/wan/transport.mjs');
const {startGpuListener}=await from(v.listener,'runtime/wan/gpu-site.mjs');
const {labTls}=await from(null,'runtime/wan/lab-tls.mjs');
const {profiles,routed,segmentRowBytes}=await from(null,'runtime/wan/network.mjs');
const {pinned}=await from(null,'runtime/wan/suite.mjs');
const rows=batchRows(Number(v.rows??defaultRows)),count=Number(v.batches??60),port=Number(v.port??process.env.MOENET_LAB_PORT??0);
if(!Number.isInteger(port)||port<0||port>65535) throw Error('Invalid lab port');
const cost={decoder:Number(v.decoder),local:Number(v.local),remote:Number(v.remote)};
const sha=b=>createHash('sha256').update(b).digest('hex');

const dir=await mkdtemp(join(tmpdir(),'moenet-sim-'));
const manifest={modelSha256:pinned,modelBytes:26760020512,version:4,chain:true,compact:true,segments:true,
  spine:'spine.gguf',spineBytes:1,spineTensors:103,spineSha256:sha('x'),banks:[]};
for(let i=0;i<4;i++) {
  await writeFile(join(dir,'segment-'+i+'.gguf'),String(i));
  manifest.banks.push({file:'segment-'+i+'.gguf',blocks:routed.slice(i*7,i*7+7),bytes:1,sha256:sha(String(i)),tensors:i===1?225:240});
}
async function site(name,depth) {
  const config=JSON.parse(await readFile(join(root,'examples/gpu-'+name+(v.remote2?'-2gpu':'')+'.json'),'utf8'));
  delete config.network.windows;
  config.network.linux.bind.host=config.network.linux.advertise.host='127.0.0.1';
  // Simulated MSG1 positions wrap every 32768 tokens.
  return labSite({...config,dir,tls:dir},{rows,depth,tokens:32768});
}
const tls=await labTls(1,true);

// One queue stands for one physical GPU.
function gpu() {
  let last=Promise.resolve();
  return ms=>{
    const run=last.then(()=>delay(ms));
    last=run;
    return run;
  };
}

async function trial(depth) {
  const windows=await site('windows',depth),linux=await site('linux',depth);
  Object.assign(linux.endpoint,tls.workers[0],{clientName:tls.clientName,port});
  Object.assign(windows.endpoint,tls.client,{servername:tls.workers[0].name,port});
  const card=gpu(),decoderCard=v['shared-gpu']?card:gpu(),remote=[gpu(),gpu()];
  const stand=(on,ms)=>({index,blocks})=>({async ready(){},async close(){},async compute(b){
    await (index===2?remote[1](Number(v.remote2)):on(ms));
    b.writeFloatLE(b.readFloatLE(16)+blocks.length,16);
    return b;
  }});
  const listener=await startGpuListener(manifest,linux,dir,stand(remote[0],cost.remote));
  windows.endpoint.port=listener.port;
  const route=await connectGpuSite(manifest,windows,dir,stand(card,cost.local),undefined,depth);
  const hub=await startCluster(windows.owners,null,null,null,null,route);
  hub.begin(profiles.loopback);
  const pipe=createConnection(hub.bridge.pipe);
  await once(pipe,'connect');
  pipe.write(hub.bridge.key);
  const read=reader(pipe,true),bytes=16+rows*segmentRowBytes;
  // Same loop as decode.cpp: one thread, submit up to depth, then finish the
  // oldest. The head and tail share the decoder's per-batch cost equally.
  // Time a steady window. It starts and ends with a full pipeline, so neither
  // the initial fill nor the final drain counts.
  const warm=12,stop=count-depth;
  assert.ok(stop-warm>=20,'too few batches');
  let submitted=0,start,ms;
  for(let done=0;done<count;done++) {
    if(done===warm) start=performance.now();
    if(done===stop) ms=(performance.now()-start)/(stop-warm);
    while(submitted<count&&submitted-done<depth) {
      await decoderCard(cost.decoder/2);
      const b=Buffer.alloc(bytes,1+submitted%100);
      b.write('MSG1');
      b.writeUInt32LE(submitted+1,4);
      b.writeUInt32LE(routed[0],8);
      b.writeUInt32LE(submitted*rows%32768*65536+rows,12);
      b.writeFloatLE(submitted,16);
      submitted++;
      await new Promise((r,j)=>pipe.write(b,e=>e?j(e):r()));
    }
    const reply=await read(bytes);
    assert.equal(reply.readUInt32LE(4),done+1);
    assert.equal(reply.readUInt16LE(12),rows);
    assert.equal(reply.readFloatLE(16),done+28);
    await decoderCard(cost.decoder/2);
  }
  pipe.end();
  await hub.close();
  await route.close();
  await listener.done.catch(()=>{});
  await listener.close();
  return ms;
}
let base;
for(const depth of v.depths.split(',').map(Number)) {
  const ms=await trial(depth);
  base??=ms;
  console.log(JSON.stringify({depth,rows,msPerBatch:+ms.toFixed(1),tokPerSec:+(1000*rows/ms).toFixed(1),gain:+(base/ms).toFixed(2)}));
}
await tls.close();
await rm(dir,{recursive:true});
