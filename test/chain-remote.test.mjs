import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdtemp,unlink,rmdir,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {pinned} from '../runtime/wan/suite.mjs';
import {profiles,routed,residential,header,segmentRowBytes} from '../runtime/wan/network.mjs';
import {connectRoute} from '../runtime/wan/remote-route.mjs';
import {startChainWorker} from '../runtime/wan/chain-worker.mjs';
import {withChain} from '../tools/chain-loopback.mjs';
import {checkRoute} from '../tools/route-check.mjs';

const sha=b=>createHash('sha256').update(b).digest('hex');
test('independent worker endpoints forward only to the next named peer and return telemetry',async t=>{
  const dir=await mkdtemp(join(tmpdir(),'moenet-fake-chain-'));
  const files=[];
  t.after(async()=>{for(const f of files) await unlink(f);await rmdir(dir);});
  const devices=['CPU','Vulkan0','Vulkan1','CPU'];
  const m={modelSha256:pinned,modelBytes:26760020512,version:4,chain:true,compact:true,segments:true,
    spine:'spine.gguf',spineBytes:1,spineTensors:103,spineSha256:sha('x'),banks:[]};
  for(const [i,device] of devices.entries()) {
    const file='segment-'+i+'.gguf',path=join(dir,file);
    await writeFile(path,String(i));files.push(path);
    m.banks.push({file,blocks:routed.slice(7*i,7*i+7),device,bytes:1,sha256:sha(String(i)),tensors:i===1?225:240});
  }
  const file=join(dir,'manifest.json');
  await writeFile(file,JSON.stringify(m));files.push(file);
  const estimate=residential({client:profiles.fiber,workers:[profiles.cable,profiles.gig8,profiles.fiber,profiles.cable]});
  for(const [codec,reverseMiddle,strictGpu] of [['adaptive',false],['raw',false],['raw',true],['raw',false,true]]) {
    if(strictGpu) devices.splice(0,4,'Vulkan0','Vulkan0','Vulkan1','Vulkan1');
    const context=reverseMiddle||strictGpu?1048576:4096;
    const owners=m.banks.map((b,i)=>({...b,device:devices[i],strictGpu,context,chain:true,compact:true,segment:true,...(codec==='adaptive'?{codec}:{})}));
    const seen=[];
    const start=options=>startChainWorker({...options,strictGpu},owner=>({
      async ready(){assert.equal(owner.device,devices[options.index]);assert.equal(owner.context,context);assert.equal(owner.strictGpu,strictGpu);},
      async compute(b) {
        seen.push(options.index);
        assert.equal(b.readFloatLE(16),options.index);
        b.writeFloatLE(options.index+1,16);
        return b;
      },
      async close(){}
    }));
    await withChain({dir,devices,threads:1,codec,context,reverseMiddle},start,async peers=>{
      const route=await connectRoute(m,owners,peers,estimate);
      try {
        for(const seq of [1,2]) {
          const trace=route.begin(profiles.loopback);
          const frame=Buffer.alloc(16+segmentRowBytes);
          frame.write('MSG1');frame.writeUInt32LE(seq,4);frame.writeUInt32LE(3,8);frame.writeUInt32LE(1,12);
          const reply=await route.compute(frame,header(frame.subarray(0,16),seq));
          assert.equal(reply.readFloatLE(16),4);
          const row={k:'responsive',promptTokens:1,steps:[],passes:0,generatedTokens:1,link:'internet',
            firstTokenMs:5000,wallMs:5000};
          row.network=trace.finish(row);
          assert.equal(row.network.telemetryBytes,160);
          assert.equal(row.network.hops.some(([,ns])=>ns>0),codec==='adaptive');
          checkRoute({placement:'internet',policy:{estimate},layout:{...m,devices,banks:owners},count:28,
            links:{internet:profiles.loopback}},row);
        }
        assert.deepEqual(seen,[0,1,2,3,0,1,2,3]);
      } finally {route.close();}
    });
  }
});
