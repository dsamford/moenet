import test from 'node:test';
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {existsSync} from 'node:fs';
import {mkdtemp,readFile,rm,utimes,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';
import {lockWorker} from '../runtime/wan/worker-lock.mjs';

const quick={touchMs:50,watchMs:800,log(){}};
const module=new URL('../runtime/wan/worker-lock.mjs',import.meta.url).href;
async function folder(t) {
  const dir=await mkdtemp(join(tmpdir(),'moenet-lock-'));
  t.after(()=>rm(dir,{recursive:true,force:true,maxRetries:5,retryDelay:100}));
  return {dir,file:join(dir,'worker.lock')};
}
async function other(t,dir) {
  const code='import {lockWorker} from '+JSON.stringify(module)+';await lockWorker('+JSON.stringify(dir)+",'Nano',{touchMs:50,watchMs:800});console.log('held');setInterval(()=>{},1000);";
  const child=spawn(process.execPath,['--input-type=module','-e',code],{stdio:['ignore','pipe','inherit']});
  const ended=new Promise(resolve=>child.once('close',resolve));
  t.after(async()=>{child.kill('SIGKILL');await ended;});
  await new Promise(resolve=>child.stdout.once('data',resolve));
  return async()=>{child.kill('SIGKILL');await ended;};
}

test('only one worker holds a state folder, and leaves it free',async t=>{
  const {dir,file}=await folder(t);
  const all=await Promise.allSettled(Array.from({length:6},(_,i)=>lockWorker(dir,i%2?'Nano':'Flash',quick)));
  const won=all.filter(r=>r.status==='fulfilled');
  assert.equal(won.length,1);
  for(const r of all) if(r.reason) assert.match(r.reason.message,/already runs a/);
  await won[0].value();
  assert.equal(existsSync(file),false);
  await (await lockWorker(dir,'Flash',quick))();
});

test('a running worker in another process keeps the folder, a killed one does not',async t=>{
  const {dir,file}=await folder(t);
  const kill=await other(t,dir);
  await assert.rejects(lockWorker(dir,'Flash',quick),/already runs a Nano worker.*Release the Nano session first/);
  // From another container its process isn't visible. The file still moves.
  const owner=JSON.parse(await readFile(file,'utf8'));
  await kill();
  await (await lockWorker(dir,'Flash',quick))();
  // A dead owner on another host shows only by a file that nobody touches.
  await writeFile(file,JSON.stringify({...owner,host:'elsewhere'}));
  const start=performance.now(),free=await lockWorker(dir,'Flash',quick);
  assert.ok(performance.now()-start>700);
  await free();
  await writeFile(file,JSON.stringify({...owner,host:'elsewhere'}));
  // Match the worker heartbeat. Rewriting the file can expose a transient empty
  // owner record and make the test assert the wrong diagnostic under load.
  const touch=setInterval(()=>utimes(file,new Date(),new Date()).catch(()=>{}),60);
  try {await assert.rejects(lockWorker(dir,'Flash',quick),/already runs a Nano worker/);}
  finally {clearInterval(touch);await delay(50);}
  // A worker killed while it wrote its file leaves it empty.
  await writeFile(file,'');
  await (await lockWorker(dir,'Flash',quick))();
});

test('a live local owner keeps its lock even if it missed a heartbeat',async t=>{
  const {dir,file}=await folder(t);
  const held=await lockWorker(dir,'Nano',quick);
  const owner=await readFile(file,'utf8');
  await held();
  await writeFile(file,owner);
  await assert.rejects(lockWorker(dir,'Flash',{...quick,watchMs:100}),/already runs a Nano worker/);
  assert.equal(await readFile(file,'utf8'),owner);
});

test('a number that another process has now does not keep the folder locked',async t=>{
  const {dir,file}=await folder(t);
  const held=await lockWorker(dir,'Nano',quick);
  const owner=JSON.parse(await readFile(file,'utf8'));
  await held();
  // A restarted container or computer gave the owner's number to this process.
  await writeFile(file,JSON.stringify({...owner,...(owner.start&&{start:'1'})}));
  await utimes(file,new Date(1e12),new Date(1e12));
  const free=await lockWorker(dir,'Flash',quick);
  assert.equal(JSON.parse(await readFile(file,'utf8')).use,'Flash');
  await free();
});

test('a shared host name does not hide a worker in another container',{skip:process.platform!=='linux'&&'Linux containers'},async t=>{
  const {dir,file}=await folder(t);
  const held=await lockWorker(dir,'Nano',quick);
  const owner=JSON.parse(await readFile(file,'utf8'));
  await held();
  assert.match(owner.host,/pid:\[\d+\]$/);
  // Its number means nothing here, but it still touches the file.
  const text=JSON.stringify({...owner,host:owner.host.replace(/\d+\]$/,'1]'),pid:2**22-1});
  await writeFile(file,text);
  const touch=setInterval(()=>utimes(file,new Date(),new Date()).catch(()=>{}),60);
  try {await assert.rejects(lockWorker(dir,'Flash',quick),/already runs a Nano worker/);}
  finally {clearInterval(touch);await delay(50);}
});
