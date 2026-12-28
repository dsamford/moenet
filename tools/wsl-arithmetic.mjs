// Same unencrypted three-row residual and GGUF on two native CPU builds.
// This isolates a segment from the route, coordinator and draft policy.
import {execFile,spawn} from 'node:child_process';
import {promisify} from 'node:util';
import {createHash} from 'node:crypto';
import {readFile,writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {reader,launch,validateReply} from '../runtime/wan/transport.mjs';
import {digest,validateLayout} from '../runtime/wan/layout.mjs';
import {limit} from '../runtime/wan/peer.mjs';
import {pinned} from '../runtime/wan/suite.mjs';
import {segmentReady} from '../runtime/wan/native-profile.mjs';
import {segmentRowBytes} from '../runtime/wan/network.mjs';

const [dir,stage,out]=process.argv.slice(2);
if(process.platform!=='win32'||!dir||!stage) throw Error('Expected Windows chain4 directory, WSL stage and optional JSON output');
const m=JSON.parse(await readFile(join(dir,'manifest.json')));
validateLayout(m,Number.MAX_SAFE_INTEGER,pinned);
if(!m.chain) throw Error('Expected the direct layout');
const {blocks,file,sha256}=m.banks[1],model=join(dir,file),remote=stage+'/chain4/'+file;
const wsl=['-d','Ubuntu-D','--cd','~','--'];
const {stdout}=await promisify(execFile)('wsl.exe',[...wsl,'sha256sum','--',remote],{windowsHide:true});
if(stdout.split(/\s+/)[0]!==sha256||await digest(model)!==sha256) throw Error('Different worker weights');
const owner={device:'CPU',blocks,segment:true,compact:true,chain:true,context:4096};
const probe=Buffer.alloc(16+3*segmentRowBytes);
probe.write('MSG1');
probe.writeUInt32LE(1,4);
probe.writeUInt32LE(blocks[0],8);
probe.writeUInt32LE(3,12);
for(let i=16;i<probe.length;i+=4) probe.writeFloatLE(Math.sin(i)*0.02,i);

const win=launch(owner,model,8);
let ref;
try {await win.ready();ref=await win.compute(probe,probe.length);}
finally {await win.close();}

const w=spawn('wsl.exe',[...wsl,'env','OMP_WAIT_POLICY=PASSIVE','KMP_BLOCKTIME=0','MOENET_CONTEXT=4096',
  'MOENET_COMPACT=1','MOENET_CHAIN=1','.cache/moenet-phase0/build/bin/moenet-segment',remote,'CPU','8',blocks.join(',')],
  {windowsHide:true,stdio:'pipe'});
const closed=new Promise(resolve=>w.once('close',resolve));
let diag='';
w.stderr.on('data',d=>diag=(diag+d).slice(-900));
w.stdin.on('error',e=>{diag=e.message;});
w.on('error',e=>{diag=e.message;});
const read=reader(w.stdout,true);
try {
  const metadata=segmentReady(await limit(read(24),180000),owner);
  if(metadata.cpuProfile!==win.cpuProfile||metadata.cacheBytes!==win.cacheBytes) throw Error('Worker profiles differ');
  w.stdin.end(probe);
  const result=await limit(read(probe.length),60000);
  validateReply(probe.subarray(0,16),result,probe.length);
  if(await limit(closed,10000)!==0) throw Error('Worker did not exit normally');
  const hash=x=>createHash('sha256').update(x.subarray(16)).digest('hex');
  const words=(probe.length-16)/4;
  let mismatch=0,maxAbs=0,err=0,norm=0;
  for(let i=16;i<probe.length;i+=4) {
    if(result.readUInt32LE(i)!==ref.readUInt32LE(i)) mismatch++;
    const expected=ref.readFloatLE(i),delta=result.readFloatLE(i)-expected;
    maxAbs=Math.max(maxAbs,Math.abs(delta));
    err+=delta*delta;
    norm+=expected*expected;
  }
  const data={kind:'moenet-native-arithmetic-v1',device:'CPU',threads:8,context:4096,blocks,sha256,
    rows:3,words,mismatch,maxAbs,rmse:Math.sqrt(err/words),relativeL2:Math.sqrt(err/norm),
    input:hash(probe),windows:hash(ref),linux:hash(result)};
  console.log(data);
  if(out) await writeFile(out,JSON.stringify(data,null,2)+'\n',{flag:'wx'});
} catch(e) {console.error(diag);throw e;}
finally {
  w.stdin.end();
  if(w.exitCode===null) w.kill();
}
