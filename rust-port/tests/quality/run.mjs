// Sequential host-only inference using the Rust streamed target.
import {spawn} from 'node:child_process';
import {cpus,freemem} from 'node:os';
import {createHash} from 'node:crypto';
import {createReadStream,createWriteStream,existsSync,readFileSync,writeFileSync,statSync} from 'node:fs';
import {join,resolve} from 'node:path';
import {createInterface} from 'node:readline';
import {once} from 'node:events';
import {setTimeout as sleep} from 'node:timers/promises';
import assert from 'node:assert/strict';
import {cases,instruct,longer} from './cases.mjs';
const [runner,model,folder,threads='8',mode,pause]=process.argv.slice(2);
assert(!mode||mode==='--long');
const normalChat=mode==='--long';
const tasks=normalChat?longer:cases;
const digest='ddd9c24d20d8d7b0d7c0a0f20a57f547eb09296ad45817645e0c3a2baa1d6347';
function sha(b){return createHash('sha256').update(b).digest('hex')}
const startFile=statSync(model);
assert.equal(startFile.size,53382640032);
{
 const h=createHash('sha256');
 for await(const b of createReadStream(model,{highWaterMark:4<<20}))h.update(b);
 assert.equal(h.digest('hex'),digest);
}
assert(/^[1-9]\d?$/.test(threads));
const sample=()=>cpus().map(c=>c.times).reduce(([idle,total],t)=>[idle+t.idle,total+t.user+t.nice+t.sys+t.irq+t.idle],[0,0]);
function busy(a,b){return Math.round((1-(b[0]-a[0])/(b[1]-a[1]))*1000)/10}
const a=sample();
await sleep(1000);
const setup={normalChat,modelSha256:digest,runnerSha256:sha(readFileSync(runner)),fixtureSha256:sha(JSON.stringify(tasks)),threads:Number(threads),cpu:cpus()[0].model,preflightPct:busy(a,sample()),initialFreeMiB:Math.round(freemem()/2**20)};
writeFileSync(join(folder,'quality-run.json'),JSON.stringify(setup,null,2)+'\n',{flag:'wx'});
const child=spawn(resolve(runner),[resolve(model),threads],{windowsHide:true});
const done=once(child,'close');
child.stderr.pipe(createWriteStream(join(folder,'answer-stderr.log'),{flags:'wx'}));
const input=createInterface({input:child.stdout,crlfDelay:Infinity})[Symbol.asyncIterator]();
try{
 for(const {id,body,cap} of tasks){
   if(pause&&existsSync(pause)){
     console.log('Paused before',id);
     while(existsSync(pause)) await sleep(3000);
   }
   const prompt=instruct(body,normalChat);
   const a=sample(),start=Date.now();
   console.log('Starting',id,new Date(start).toISOString());
   child.stdin.write(JSON.stringify({id,prompt,cap,normalChat})+'\n');
   const line=await input.next();
   assert(!line.done,'Worker stopped early on '+id);
   const result=JSON.parse(line.value);
   assert.equal(id,result.id);
   const generated=result.generated??result.ids.length;
   assert(generated<=cap&&generated>0&&result.ids.length<=generated);
   if(!normalChat)assert.equal(result.ids.length,generated);
   if(result.ids.length)assert.equal(result.done,result.ids.at(-1)===2);
   assert(result.done||generated===cap);
   const detail={...result,prompt,cap,wallMs:Date.now()-start,cpuPct:busy(a,sample()),freeMiB:Math.round(freemem()/2**20)};
   writeFileSync(join(folder,id+'.json'),JSON.stringify(detail)+'\n',{flag:'wx'});
   console.log(id,result.input.length,generated,result.ids.length,result.done,result.ms,detail.cpuPct);
 }
}finally{
 child.stdin.end();
}
assert.deepEqual(await done,[0,null]);
assert.equal(statSync(model).mtimeMs,startFile.mtimeMs);
