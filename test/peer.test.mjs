import test from 'node:test';
import assert from 'node:assert/strict';
import {spawnSync,execFileSync} from 'node:child_process';
import {createConnection} from 'node:net';
import {once} from 'node:events';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {mkdtempSync,writeFileSync,unlinkSync,rmdirSync,readdirSync} from 'node:fs';
import {connectPeer,startPeer} from '../runtime/wan/peer.mjs';
import {reader} from '../runtime/wan/transport.mjs';
import {labTls} from '../runtime/wan/lab-tls.mjs';
import {prepare,digest} from '../runtime/wan/layout.mjs';
import {profiles} from '../runtime/wan/network.mjs';
import {pinned} from '../runtime/wan/suite.mjs';

const owner={device:'CPU',blocks:[3,5]};
const local={host:'127.0.0.1',port:0,modelSha256:'9d'.repeat(32),plaintextLoopback:true,
  owner,model:'unused.gguf',threads:2,timeoutMs:2000};
function request(seq=1,block=3,rows=1) {
  const frame=Buffer.alloc(16+3152*rows);
  frame.write('MOE1');
  [seq,block,rows].forEach((n,i)=>frame.writeUInt32LE(n,4+4*i));
  for (let row=0;row<rows;row++) {
    frame.writeFloatLE(row+1,16+row*3072);
    for(let j=0;j<10;j++) {
      frame.writeUInt32LE(j,16+3072*rows+40*row+4*j);
      frame.writeFloatLE(0.316,16+3112*rows+40*row+4*j);
    }
  }
  return frame;
}
// No models or worker subprocesses. Echoing the latent lets us test the
// transport, including exact preservation of binary32 sent across TCP.
function fake(compute=async(frame,n)=>Buffer.from(frame.subarray(0,n))) {
  const calls=[];
  return {calls,launch:(...args)=>{
    calls.push(args);
    return {ready:async()=>{},compute,close:async()=>{}};
  }};
}
async function session(t,stub=fake(),options=local) {
  const server=await startPeer(options,stub.launch);
  const target={...local,port:server.port};
  const peer=connectPeer(owner,target);
  t.after(async()=>{await peer.close();await server.close();});
  return {target,peer,stub};
}

test('plain test transport refuses all nonloopback hosts and TLS needs explicit credentials',async()=>{
  for(const host of ['localhost','0.0.0.0','::','127.0.0.1.example']) {
    assert.throws(()=>connectPeer(owner,{...local,port:1,host}),/loopback/);
    await assert.rejects(startPeer({...local,host},fake().launch),/loopback|explicit IP/);
  }
  assert.throws(()=>connectPeer(owner,{...local,port:1,plaintextLoopback:false,servername:'worker.example'}),/TLS file/);
  assert.throws(()=>connectPeer({...owner,blocks:[3,3]},{...local,port:1}),/assignment/);
  assert.throws(()=>connectPeer(owner,{...local,port:1,modelSha256:'missing'}),/SHA-256/);
});

test('persistent loopback client preserves gapped sequence numbers and a 64-row microbatch',async t=>{
  const {peer,stub}=await session(t);
  await peer.ready();
  assert.deepEqual(stub.calls,[[owner,local.model,local.threads]]);
  for(const [seq,block,rows] of [[1,3,1],[3,5,1],[6,3,64]]) {
    const input=request(seq,block,rows),n=16+rows*3072;
    assert.deepEqual(await peer.compute(input,n),input.subarray(0,n));
  }
  await assert.rejects(peer.compute(request(6,5),3088),/Stale/);
  await assert.rejects(peer.compute(request(9,5),3088),/closed/);
});

test('static TLS endpoints can cohost banks absent from the coordinator directory',async t=>{
  let lab;
  try {lab=await labTls(2);}
  catch(e) {if(e.message==='Loopback TLS fixtures require OpenSSL 3') return t.skip(e.message); throw e;}
  const dir=mkdtempSync(join(tmpdir(),'moenet-layout-'));
  const hosts=[];
  let layout,socket;
  try {
    const file=join(dir,'spine.gguf');
    writeFileSync(file,'spine');
    const manifest={version:1,modelSha256:pinned,modelBytes:26760020512,
      spine:'spine.gguf',spineBytes:5,spineSha256:await digest(file),spineTensors:1044,banks:[]};
    const endpoints=[];
    for(const [i,block] of [3,5].entries()) {
      const {name,...credentials}=lab.workers[i];
      const host='127.0.0.1',model=join(dir,'dummy-'+i);
      writeFileSync(model,'stub'+i);
      const slot={device:'Vulkan0',blocks:[block]};
      const server=await startPeer({host,port:0,owner:slot,model,threads:1,
        clientName:lab.clientName,...credentials},fake().launch);
      hosts.push(server);
      endpoints.push({host,port:server.port,servername:name,...lab.client});
      manifest.banks.push({...slot,file:'bank-'+i+'.gguf',bytes:5,sha256:server.modelSha256,tensors:2});
    }
    const peers=join(dir,'peers.json');
    writeFileSync(peers,JSON.stringify(endpoints));
    writeFileSync(join(dir,'manifest.json'),JSON.stringify(manifest));
    layout=await prepare({dir,peers,threads:1,budget:16,links:{internet:profiles.loopback}},pinned);
    assert.deepEqual(layout.summary.allocation.weightBytes,[5,10]);
    const {cluster}=layout;
    cluster.begin(profiles.loopback);
    socket=createConnection(cluster.bridge.port,'127.0.0.1');
    await once(socket,'connect');
    socket.write(cluster.bridge.key);
    const read=reader(socket);
    for(const [i,block] of [3,5].entries()){
      const frame=request(i+1,block);
      socket.write(frame);
      assert.deepEqual(await read(3088),frame.subarray(0,3088));
    }
    const result=cluster.end({promptTokens:1,generatedTokens:1,steps:[]});
    assert.deepEqual(result.workers.map(w=>w.calls),[1,1]);
  } finally {
    socket?.destroy();
    await layout?.close();
    await Promise.all(hosts.map(server=>server.close()));
    await lab.close();
    for(const file of readdirSync(dir)) unlinkSync(join(dir,file));
    rmdirSync(dir);
  }
});

test('model, exact ownership and device must agree before a worker is opened',async t=>{
  const {target,stub}=await session(t);
  for(const [o,p] of [[owner,{...target,modelSha256:'ab'.repeat(32)}],
    [{...owner,blocks:[3]},target],[{...owner,device:'Vulkan0'},target]]) {
    const mismatch=connectPeer(o,p);
    await assert.rejects(mismatch.ready());
    await mismatch.close();
  }
  assert.equal(stub.calls.length,0);
});

test('worker endpoint independently enforces block ownership on raw TCP frames',async t=>{
  let computed=0;
  const {target}=await session(t,fake(async()=>{computed++;throw Error('Unexpected call');}));
  const socket=createConnection({host:target.host,port:target.port});
  t.after(()=>socket.destroy());
  await once(socket,'connect');
  const read=reader(socket),banner=Buffer.alloc(48);
  banner.write('MNP1');
  banner[8]=(1<<3)|(1<<5);
  Buffer.from(target.modelSha256,'hex').copy(banner,16);
  socket.write(banner);
  assert.deepEqual(await read(48),banner);
  socket.write(request(1,4).subarray(0,16));
  assert.equal(await read(16,true),null);
  assert.equal(computed,0);
});

test('client rejects duplicate routed IDs, bad shapes and nonfinite values',async t=>{
  for (const [bad,pattern] of [
    [b=>b.writeFloatLE(NaN,16),/latent/],
    [b=>b.writeUInt32LE(0,16+3072+4),/route/],
    [b=>b.writeFloatLE(Infinity,16+3112),/route/],
    [b=>b.writeUInt32LE(65,12),/microbatch/]
  ]) {
    const {peer}=await session(t);
    await peer.ready();
    const frame=request();
    bad(frame);
    await assert.rejects(peer.compute(frame,3088),pattern);
    await peer.close();
  }
});

test('stale local reply and missed deadline invalidate a peer',async t=>{
  const wrong=await session(t,fake(async()=>request(2).subarray(0,3088)));
  await wrong.peer.ready();
  await assert.rejects(wrong.peer.compute(request(),3088));
  const stalled=await session(t,fake(()=>new Promise(()=>{})),{...local,timeoutMs:100});
  await stalled.peer.ready();
  await assert.rejects(stalled.peer.compute(request(),3088));
  await assert.rejects(stalled.peer.compute(request(),3088),/closed/);
});

test('mutual TLS requires a matching worker SAN and an enrolled coordinator SAN',async t=>{
  const ssl=['openssl','C:/Program Files/Git/usr/bin/openssl.exe'].find(path=>{
    const x=spawnSync(path,['version'],{encoding:'utf8',windowsHide:true});
    return x.status===0 && /^OpenSSL 3\./.test(x.stdout);
  });
  if(!ssl) return t.skip('OpenSSL 3 is required to create temporary test certificates');
  const dir=mkdtempSync(join(tmpdir(),'moenet-peer-'));
  t.after(()=>{
    for(const file of readdirSync(dir)) unlinkSync(join(dir,file));
    rmdirSync(dir);
  });
  function issue(name,extensions) {
    const key=join(dir,name+'.key'),cert=join(dir,name+'.crt');
    execFileSync(ssl,['req','-newkey','ec','-pkeyopt','ec_paramgen_curve:prime256v1',
      '-noenc','-x509','-days','1','-subj','/CN='+name,'-keyout',name+'.key',
      '-out',name+'.crt','-addext','subjectAltName=DNS:'+name,...extensions],
      {cwd:dir,windowsHide:true,stdio:'pipe'});
    return {key,cert};
  }
  const ca=issue('test-ca',['-addext','basicConstraints=critical,CA:TRUE']).cert;
  const sign=['-CA','test-ca.crt','-CAkey','test-ca.key'];
  const worker=issue('worker.example',sign),client=issue('coordinator.example',sign);
  const model=join(dir,'fingerprint-fixture');
  writeFileSync(model,'dummy model');
  const stub=fake();
  const server=await startPeer({owner,host:local.host,port:0,threads:1,model,
    clientName:'coordinator.example',ca,...worker},stub.launch);
  const target={host:local.host,port:server.port,modelSha256:server.modelSha256,
    servername:'worker.example',ca,...client};
  try {
    await assert.rejects(connectPeer(owner,{...target,servername:'wrong.example'}).ready());
    await assert.rejects(connectPeer(owner,{...target,...worker}).ready());
    assert.equal(stub.calls.length,0);
    const peer=connectPeer(owner,target);
    await peer.ready();
    try {
      assert.deepEqual(await peer.compute(request(),3088),request().subarray(0,3088));
      assert.equal(stub.calls.length,1);
    } finally {await peer.close();}
  } finally {await server.close();}
});
