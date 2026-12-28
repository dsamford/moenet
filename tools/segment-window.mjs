// Bounded capacity check for a single native Linux worker. Does not
// simulate a filled KV cache or a long prompt. Run after timed trials.
import {readFile,writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {performance} from 'node:perf_hooks';
import {createHash} from 'node:crypto';
import {launch} from '../runtime/wan/transport.mjs';
import {digest,validateLayout} from '../runtime/wan/layout.mjs';
import {pinned} from '../runtime/wan/suite.mjs';
import {maxContext,segmentRowBytes} from '../runtime/wan/network.mjs';

const [dir,out]=process.argv.slice(2);
if(process.platform!=='linux'||!dir||!out) throw Error('Run on WSL with the staged chain4 directory and an output path');
const manifest=JSON.parse(await readFile(join(dir,'manifest.json')));
validateLayout(manifest,Number.MAX_SAFE_INTEGER,pinned);
if(!manifest.chain) throw Error('Expected v4');
const bank=manifest.banks[1],path=join(dir,bank.file);
if(await digest(path)!==bank.sha256) throw Error('Wrong worker weights');
const available=Number((await readFile('/proc/meminfo','utf8')).match(/MemAvailable:\s+(\d+)/)[1])*1024;
if(available<24*2**30) throw Error('Insufficient free WSL headroom for isolated check');
const started=performance.now();
const worker=launch({blocks:bank.blocks,device:'CPU',compact:true,chain:true,segment:true,context:maxContext},path,8);
const usage=async()=>{
  const status=await readFile('/proc/'+worker.pid+'/status','utf8');
  return Object.fromEntries([...status.matchAll(/^(VmRSS|VmHWM|VmSize|RssAnon|RssFile|RssShmem):\s+(\d+) kB/gm)]
    .map(m=>[m[1],Number(m[2])*1024]));
};
try {
  await worker.ready();
  const initMs=performance.now()-started,readyBytes=await usage();
  // Compare the same next row with and without three discarded proposals.
  // Both branches start at zero, so the second branch clears the first.
  const steps=[];
  for(const [position,rows] of [[0,64],[64,4],[65,1],[0,64],[64,1],[65,1]]) {
    const frame=Buffer.alloc(16+rows*segmentRowBytes);
    frame.write('MSG1');
    frame.writeUInt32LE(1+steps.length,4);
    frame.writeUInt32LE(bank.blocks[0],8);
    frame.writeUInt32LE(position*65536+rows,12);
    for(let i=16;i<frame.length;i+=4) frame.writeFloatLE(Math.sin(position*segmentRowBytes+i)*0.02,i);
    const start=performance.now(),reply=await worker.compute(frame,frame.length);
    steps.push({position,rows,serviceMs:performance.now()-start,
      residualSha256:createHash('sha256').update(reply.subarray(16)).digest('hex')});
  }
  const data={kind:'moenet-context-segment-v1',context:maxContext,platform:process.platform,device:'CPU',
    sha256:bank.sha256,blocks:bank.blocks,generatedTokens:0,initMs,readyBytes,afterBytes:await usage(),steps,
    resetMatches:steps[0].residualSha256===steps[3].residualSha256,
    rollbackMatches:steps[2].residualSha256===steps[5].residualSha256};
  console.log(data);
  await writeFile(out,JSON.stringify(data,null,2)+'\n',{flag:'wx'});
  if(!data.resetMatches||!data.rollbackMatches) process.exitCode=2;
} finally {await worker.close();}
