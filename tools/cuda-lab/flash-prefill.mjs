// Local Windows check of the actual Flash coordinator, MTP and framing.
// No routed layers. Fold the three outgoing streams into a deterministic
// unit-RMS return row to exercise the real head-return path. This cannot
// measure a model's quality, expert correctness or network throughput.
import assert from 'node:assert/strict';
import {execFile} from 'node:child_process';
import {createHash,randomBytes} from 'node:crypto';
import {once} from 'node:events';
import {createServer} from 'node:net';
import {join,resolve} from 'node:path';
import {promisify} from 'node:util';
import {coordinatorFor} from '../../runtime/wan/cuda-coordinator.mjs';
import {openDecoder,validatePrefixes} from '../../runtime/wan/decoder.mjs';
import {flashCursor,flashPipeReader} from '../../runtime/wan/flash-chain.mjs';
import {flashFetchMetadata} from '../../runtime/wan/flash-fetch-pins.mjs';
import {flashGeometry} from '../../runtime/wan/flash-model.mjs';
import {gpuBin} from '../../runtime/wan/gpu-bin.mjs';
import {resolveWorkers} from '../../runtime/wan/gpu-native.mjs';
import {cacheReceipt} from '../../runtime/wan/gpu-transfer.mjs';
import {compareDecisions,wideWidths,wireRows,widePipeline} from './wide-prefill.mjs';

if(process.platform!=='win32'||process.argv.length!==4)
  throw Error('Expected a Windows Flash CUDA decoder directory and a local Flash split directory');
const [bin,dir]=process.argv.slice(2).map(p=>resolve(p));
const {manifest:{mtp,spine}}=flashFetchMetadata();
const cache=await cacheReceipt([spine,mtp].map(p=>[join(dir,p.file),p.bytes,p.sha256]));
const {stdout}=await promisify(execFile)(join(gpuBin(),'moenet-vulkan-info.exe'),[],{windowsHide:true});
const {devices}=JSON.parse(stdout);
const strictDevice='Vulkan0',workers=await resolveWorkers({site:'windows',windowsDevice:strictDevice,
  profile:'mxfp4',backend:'native'},async()=>devices);
const binding=coordinatorFor(strictDevice,workers,devices,{MOENET_COORDINATOR:'cuda',MOENET_CUDA_DRAFT:'native-q8'});
const context=4096,cap=21,prompt=context-cap,rows=wireRows,width=flashGeometry.width;
const pipeline=widePipeline,rollback=7;

async function run(prefillRows) {
  await cache.recheck();
  const key=randomBytes(16).toString('hex'),pipe='\\\\.\\pipe\\moenet-'+randomBytes(16).toString('hex');
  const bridge={key,pipe,segments:true,compact:true,chain:true};
  const cluster={bridge,depth:pipeline,begin(){},end(){}};
  const frames=[],cursor=flashCursor({rows,context,rollback});
  const promptDigest=createHash('sha256');
  let decoder,client;
  const server=createServer({allowHalfOpen:true});
  const served=new Promise((done,fail)=>{
    server.once('error',fail);
    server.once('connection',socket=>{
      client=socket;
      server.close();
      socket.on('error',fail);
      (async()=>{
        const read=flashPipeReader(socket);
        if(!(await read(32)).equals(Buffer.from(key))) throw Error('Wrong local Flash decoder');
        while(true) {
          const h=await read(16);
          if(!h) throw Error('Flash decoder closed before end marker');
          if(h.toString('ascii',0,4)==='FLE1') return;
          const f=cursor(h),count=f.rows*width,body=await read(count*3*4);
          if(f.pos<prompt) promptDigest.update(body);
          frames.push([f.pos,f.rows]);
          const reply=Buffer.allocUnsafe(16+count*4);
          h.copy(reply);
          for(let row=0;row<f.rows;row++) {
            const start=row*width,end=start+width;
            let sum=0;
            for(let i=start;i<end;i++) {
              const value=body.readFloatLE(i*12)+body.readFloatLE(i*12+4)+body.readFloatLE(i*12+8);
              reply.writeFloatLE(value,16+i*4);
              sum+=value*value;
            }
            assert.ok(Number.isFinite(sum)&&sum>0,'Bad first-block output');
            const scale=Math.sqrt(width/sum);
            for(let i=start;i<end;i++) reply.writeFloatLE(reply.readFloatLE(16+i*4)*scale,16+i*4);
          }
          // The decoder sends up to one pipeline window before reading.
          socket.write(reply);
        }
      })().then(done,e=>{socket.destroy();fail(e);});
    });
  });
  served.catch(()=>{});
  try {
    server.listen(pipe);
    await once(server,'listening');
    decoder=await openDecoder(join(dir,spine.file),2,cluster,join(dir,mtp.file),
      {check:'x'+' apple'.repeat(context)},context,{
        pipeline,rows,strictDevice,maxDraft:rollback,returnHead:true,prefixCheck:prompt,
        flashBin:bin,flashResident:true,warmup:true,warmPrefix:2064,headLimit:mtp.bytes,
        cuda:{...binding,prefillRows}});
    const [report]=await Promise.all([decoder.run('check',cap,3,{}),served]);
    validatePrefixes(report,prompt);
    assert.equal(report.tokens.length,cap);
    assert.equal(report.logitHashes.length,cap);
    let pos=0,index=0;
    while(pos<prompt) {
      const length=Math.min(rows,prompt-pos);
      assert.deepEqual(frames[index++],[pos,length]);
      pos+=length;
    }
    for(const step of report.steps) {
      assert.deepEqual(frames[index++],[pos,step.draft+1]);
      pos+=step.committed;
    }
    assert.equal(index,frames.length);
    assert.equal(pos,context-1);
    return {report,hash:promptDigest.digest('hex'),binary:decoder.sha256,computeBytes:decoder.computeBytes,
      mtpRows:decoder.mtpRows,frames:frames.length};
  } finally {
    client?.destroy();
    if(server.listening) server.close();
    await decoder?.close();
  }
}

let control,passed=true;
for(const tile of wideWidths) {
  const {report,hash,binary,computeBytes,mtpRows,frames}=await run(tile);
  control??={report,hash,binary};
  assert.equal(binary,control.binary);
  const comparison=compareDecisions(control.report,report);
  console.log('FLASH_CUDA_PREFILL',JSON.stringify({scope:'local-synthetic-head-return',binary,
    coordinatorRows:tile,wireRows:rows,mtpRows,frames,prompt,cap,computeBytes,
    cudaDraftStats:report.cudaDraftStats,firstBlocksEqual:control.hash===hash,comparison}));
  passed&&=comparison.decisionsEqual && comparison.hashesEqual && control.hash===hash;
}
assert.ok(passed,'Flash prompt activations, checkpoints or generated scores changed across coordinator widths');
