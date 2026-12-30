// The stand-alone connection check, run as its users run it.
import test from 'node:test';
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {once} from 'node:events';
import {connect,createServer} from 'node:net';
import {fileURLToPath} from 'node:url';

const file=fileURLToPath(new URL('../tools/link-check.mjs',import.meta.url)),host='localhost';
function start(t,args) {
  const child=spawn(process.execPath,[file,...args.map(String)],{env:{...process.env,LINK_CHECK_LOOPBACK:'1',LINK_CHECK_IDLE_S:'0',LINK_CHECK_WAIT_MS:'300'}});
  t.after(()=>child.kill());
  const run={text:'',child,ended:once(child,'close').then(([code])=>code)};
  for(const s of [child.stdout,child.stderr]) s.on('data',d=>{run.text+=d;});
  return run;
}
async function freePort() {
  const s=createServer().listen(0,'127.0.0.1');
  await once(s,'listening');
  const {port}=s.address();
  await new Promise(r=>s.close(r));
  return port;
}
const block=text=>text.split('\n----\n')[1];
function clean(text,port) {
  assert.ok(text,'no block');
  assert.doesNotMatch(text,/\d+\.\d+\.\d+\.\d+|::|localhost|No answer/);
  assert.ok(!text.includes(String(port)));
}

// `forward` decides about each connection to the meeting point: true passes it on.
async function meeting(t,forward) {
  const port=await freePort(),meet=start(t,['meet',port]);
  while(!/ [0-9a-f]{20}\n/.test(meet.text)) await once(meet.child.stdout,'data');
  const phrase=/ ([0-9a-f]{20})\n/.exec(meet.text)[1],sockets=new Set();
  const proxy=createServer(a=>{
    sockets.add(a);
    a.on('error',()=>{});
    if(!forward(sockets)) return;
    const b=connect(port,'127.0.0.1');
    b.on('error',()=>a.destroy());
    a.on('close',()=>b.destroy());
    b.on('close',()=>a.destroy());
    a.pipe(b).pipe(a);
  }).listen(0,'127.0.0.1');
  await once(proxy,'listening');
  t.after(()=>{for(const s of sockets) s.destroy();proxy.close();});
  return {port:proxy.address().port,phrase,sockets};
}

test('a closed port ends with a message and no results',async t=>{
  const run=start(t,['go',host,await freePort(),'x']);
  assert.equal(await run.ended,1);
  assert.equal(block(run.text),undefined);
});

test('a meeting point that stops answering leaves no address in the results',async t=>{
  // The two long connections pass. All later ones stay without an answer.
  const {port,phrase}=await meeting(t,all=>all.size<=2),runs=[1,2].map(()=>start(t,['go',host,port,phrase]));
  for(const run of runs) {
    assert.equal(await run.ended,0,run.text);
    clean(block(run.text),port);
    assert.match(block(run.text),/could not be opened \{"look timeout":3\}/);
  }
});

test('failed dials and a lost meeting point leave no address in the results',async t=>{
  const {port,phrase,sockets}=await meeting(t,()=>true),runs=[1,2].map(()=>start(t,['go',host,port,phrase]));
  while(!runs.every(r=>r.text.includes('IPv4 try 1:'))) await Promise.race(runs.map(r=>once(r.child.stdout,'data')));
  for(const s of sockets) s.destroy();
  for(const run of runs) {
    assert.equal(await run.ended,1,run.text);
    clean(block(run.text),port);
    assert.match(block(run.text),/IPv4 try 1: .*\nEnded early: closed by the other side/s);
  }
});
