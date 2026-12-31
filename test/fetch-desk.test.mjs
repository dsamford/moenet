import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {EventEmitter} from 'node:events';
import {mkdtemp,readFile,rm,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {setTimeout as pause} from 'node:timers/promises';
import {fetchDesk} from '../tools/gpu-share.mjs';

const sha=data=>createHash('sha256').update(data).digest('hex');
const data=Buffer.from('tiny file');
const file=name=>({file:name,bytes:data.length,sha256:sha(data)});
const layout=JSON.stringify({kind:'moenet-flash-layout-v1',license:file('license.md'),spine:file('spine.gguf'),
  mtp:file('mtp.gguf'),layers:[{...file('layer.gguf'),layer:1}],tail:file('tail.gguf')});
const model='flash',pin=sha(layout),hello={share:1,models:[{model,sha256:pin,files:5}]};
const first='a'.repeat(16),second='b'.repeat(16);

async function fixture(t) {
  const state=await mkdtemp(join(tmpdir(),'moenet-desk-')),dir=join(state,'models');
  const reading=Promise.withResolvers(),drain=Promise.withResolvers(),saved=[],opened=[];
  const go=Promise.withResolvers(),polled=Promise.withResolvers();
  const desk=await fetchDesk({state,log:()=>{},
    async sleep() {
      if(desk.describe()?.id===second) polled.resolve();
      await go.promise;
      await pause(1);
    },
    async save(path,value) {
      if(path.endsWith('fetch.local.json')) saved.push(value.id);
      await writeFile(path,JSON.stringify(value));
    },
    async put(socket,msg) {
      if(msg.open) {
        opened.push(socket.id);
        if(socket.id===second) polled.resolve();
      }
    },
    async get() {return {layout,have:[0,1,2,3,4]};}});
  const sessions=[first,second].map(id=>{
    const socket=Object.assign(new EventEmitter(),{id});
    return desk.session(id,socket,async bytes=>{
      assert.equal(bytes,data.length);
      if(id===first) {reading.resolve();await drain.promise;}
      return data;
    },hello);
  });
  t.after(async()=>{
    go.resolve();
    drain.resolve();
    desk.close();
    try {await Promise.all(sessions);}
    finally {await rm(state,{recursive:true,force:true,maxRetries:3});}
  });
  const start=id=>desk.command({id,model,pin,dir,parts:'spine'});
  return {desk,dir,start,go,reading,drain,polled,saved,opened};
}

test('concurrent fetch commands reserve and persist only the first job',async t=>{
  const {desk,start,saved}=await fixture(t);
  const [a,b]=await Promise.allSettled([start(first),start(second)]);
  assert.equal(a.status,'fulfilled');
  assert.equal(b.status,'rejected');
  assert.match(b.reason.message,/not finished/);
  assert.deepEqual(saved,[first]);
  assert.equal(desk.describe().id,first);
});

test('a replacement fetch waits for the cancelled writer to drain before reusing its partial file',{timeout:10000},async t=>{
  const {desk,dir,start,go,reading,drain,polled,opened}=await fixture(t);
  await start(first);
  go.resolve();
  await reading.promise; // The first worker has an outstanding chunk and an open partial file.
  await desk.command({id:first,cancel:true});
  await start(second);
  await polled.promise; // Only the second session can poll while the first is stuck in read().
  assert.deepEqual(opened,[first]);
  drain.resolve();
  while(!desk.describe().finished&&!desk.describe().error) await pause(2,undefined,{signal:t.signal});
  assert.equal(desk.describe().error,undefined);
  assert.deepEqual(opened,[first,second]);
  assert.deepEqual(await readFile(join(dir,'spine.gguf')),data);
});
