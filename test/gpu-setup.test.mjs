import test from 'node:test';
import assert from 'node:assert/strict';
import {execFile} from 'node:child_process';
import {createHash,X509Certificate} from 'node:crypto';
import {mkdtemp,readFile,readdir,unlink,rmdir,stat,writeFile,lstat} from 'node:fs/promises';
import {join,dirname,resolve} from 'node:path';
import {tmpdir} from 'node:os';
import {fileURLToPath} from 'node:url';
import {promisify} from 'node:util';
import {siteConfig} from '../tools/gpu-plan.mjs';
import {dialChain,listenChain} from '../runtime/wan/chain-tls.mjs';
import {limit} from '../runtime/wan/peer.mjs';
import {setupMain,createAuthority,createWorkerRequest,verifyWorkerRequest,approveWorker,installWorker} from '../tools/gpu-setup.mjs';

const run=promisify(execFile);
const script=fileURLToPath(new URL('../tools/gpu-setup.mjs',import.meta.url));
const body=file=>readFile(file,'utf8');
const json=async file=>JSON.parse(await body(file));
const digest=async file=>createHash('sha256').update(await readFile(file)).digest('hex');

async function scratch(t) {
  const temp=resolve(tmpdir()),root=await mkdtemp(join(temp,'moenet gpu trial '));
  async function clean(dir) {
    for(const name of await readdir(dir)) {
      const file=join(dir,name);
      if((await lstat(file)).isDirectory()) await clean(file);
      else await unlink(file);
    }
    await rmdir(dir);
  }
  t.after(async()=>{
    assert.equal(dirname(root),temp);
    assert.ok(root.startsWith(join(temp,'moenet gpu trial ')));
    assert.ok((await lstat(root)).isDirectory());
    await clean(root);
  });
  const linux=join(root,'remote'),windows=join(root,'coordinator');
  const request=join(linux,'request.json'),response=join(windows,'response.json');
  const init=['linux','--out',linux,'--model-dir',join(root,'linux files'),'--bind','127.0.0.1',
    '--host','localhost','--port','21111','--advertise-port','31111'];
  const enroll=['windows','--out',windows,'--request',request,'--head',join(root,'model head.gguf'),
    '--model-dir',join(root,'windows files')];
  const finish=['finish','--out',linux,'--response',response];
  return {root,linux,windows,request,response,init,enroll,finish};
}

async function checkTls(serverOpts,clientOpts) {
  const server=await listenChain({...serverOpts,port:0});
  let client,peer;
  try {
    client=await dialChain({...clientOpts,port:server.port});
    peer=await limit(server.accept(),5000);
    for(const socket of [peer,client]) {
      assert.equal(socket.authorized,true);
      assert.equal(socket.getProtocol(),'TLSv1.3');
    }
    assert.equal(new X509Certificate(await body(clientOpts.cert)).subjectAltName,'DNS:'+serverOpts.clientName);
    assert.equal(new X509Certificate(await body(serverOpts.cert)).subjectAltName,'DNS:'+clientOpts.servername);
    const delivered=Promise.withResolvers();
    peer.once('data',chunk=>delivered.resolve(chunk.toString('utf8')));
    client.write('ready');
    assert.equal(await limit(delivered.promise,5000),'ready');
  } finally {
    client?.destroy();
    peer?.destroy();
    await server.close();
  }
}

test('enrollment CLI produces a working two-site mTLS pair without exchanging private keys or model paths',async t=>{
  const {root,linux,windows,request,response,init,enroll,finish}=await scratch(t);
  const cli=async args=>(await run(process.execPath,[script,...args],{cwd:root,windowsHide:true})).stdout;
  const start=await cli([...init,'--linux-devices','Vulkan1,Vulkan0','--windows-device','Vulkan3']);
  const a=await digest(request);
  assert.ok(start.includes(a));
  const accept=await cli([...enroll,'--source-ip','127.0.0.1','--source-port','0','--sha256',a]);
  const b=await digest(response);
  assert.ok(accept.includes(b));
  await cli([...finish,'--sha256',b.toUpperCase()]);
  for(const file of [request,response]) assert.doesNotMatch(await body(file),/PRIVATE KEY|\.key|files|gguf|\.local\.json/);
  assert.deepEqual((await readdir(windows)).sort(),['response.json','site.local.json','tls']);
  assert.deepEqual((await readdir(join(windows,'tls'))).sort(),['ca.crt','coordinator.crt','coordinator.key']);
  assert.deepEqual((await readdir(join(linux,'tls'))).sort(),['ca.crt','linux.crt','linux.key']);
  const lin=siteConfig(await json(join(linux,'site.local.json')));
  const win=siteConfig(await json(join(windows,'site.local.json')));
  assert.deepEqual(lin.owners,win.owners);
  assert.deepEqual(lin.devices,['Vulkan3','Vulkan1','Vulkan0']);
  assert.equal(lin.endpoint.port,21111);
  assert.equal(win.endpoint.port,31111);
  assert.equal(win.endpoint.localAddress,'127.0.0.1');
  assert.equal(await body(lin.endpoint.ca),await body(win.endpoint.ca));
  if(process.platform!=='win32') for(const ep of [lin.endpoint,win.endpoint]) {
    assert.equal((await stat(ep.key)).mode&0o777,0o600);
    assert.equal((await stat(dirname(ep.key))).mode&0o777,0o700);
  }
  await checkTls(lin.endpoint,win.endpoint);
});

test('setup rejects modified requests, wrong responses, stale digests and existing credentials',async t=>{
  const {root,linux,windows,request,response,init,enroll,finish}=await scratch(t);
  await assert.rejects(setupMain([...init,'--linux-devices','Vulkan0,Vulkan0']),/distinct/);
  await setupMain(init);
  await assert.rejects(setupMain(init),/EEXIST/);
  const bad=join(root,'bad.json');
  const modified=await json(request);
  modified.linux.advertise.host='changed.example';
  await writeFile(bad,JSON.stringify(modified));
  await assert.rejects(setupMain(enroll.map(x=>x===request?bad:x)),/signature/);
  await assert.rejects(setupMain([...enroll,'--sha256','0'.repeat(64)]),/mismatch/);
  await setupMain(enroll);
  await assert.rejects(setupMain(enroll),/EEXIST/);
  const wrong=await json(response);
  wrong.linux=await body(join(windows,'tls','coordinator.crt'));
  await writeFile(bad,JSON.stringify(wrong));
  await assert.rejects(setupMain(finish.map(x=>x===response?bad:x)),/certificate/);
  wrong.requestSha256='0'.repeat(64);
  await writeFile(bad,JSON.stringify(wrong));
  await assert.rejects(setupMain(finish.map(x=>x===response?bad:x)),/different/);
  assert.deepEqual(await readdir(join(linux,'tls')),['linux.key']);
  await setupMain(finish);
  await assert.rejects(setupMain(finish),/overwrite/);
});

test('online approval issues individual worker certificates under one server authority',async t=>{
  const {root,linux,windows}=await scratch(t);
  const opts={hostname:'gpu-1.example.net',linuxDevices:['Vulkan1','Vulkan0'],
    linux:{bind:{host:'127.0.0.1',port:21234},advertise:{host:'localhost',port:31234}}};
  await createAuthority(windows);
  const authority=await body(join(windows,'ca.crt'));
  await assert.rejects(createAuthority(windows),/overwrite/);
  const request=await createWorkerRequest(linux,opts);
  assert.equal(verifyWorkerRequest(request).asymmetricKeyType,'ec');
  assert.throws(()=>verifyWorkerRequest({...request,hostname:'different.example.net'}),/signature/);
  assert.throws(()=>verifyWorkerRequest({...request,hostname:'foo\nbar'}),/hostname/);
  assert.throws(()=>verifyWorkerRequest({...request,windowsDevice:'Vulkan4'}),/fields/);
  await assert.rejects(createWorkerRequest(linux,opts),/EEXIST/);
  const response=await approveWorker(windows,request);
  assert.equal(response.ca,authority);
  assert.doesNotMatch(JSON.stringify({request,response}),/PRIVATE KEY/);
  const next=join(root,'next');
  const second=await createWorkerRequest(next,{...opts,hostname:'gpu-2.example.net'});
  const approved=await approveWorker(windows,second);
  assert.equal(approved.ca,authority);
  assert.notEqual(approved.linux,response.linux);
  await assert.rejects(installWorker(next,second,response),/different/);
  await assert.rejects(installWorker(next,second,{...approved,linux:response.linux}),/certificate/);
  await assert.rejects(installWorker(next,request,response),/private key/);
  await installWorker(linux,request,response);
  await installWorker(next,second,approved);
  await assert.rejects(installWorker(linux,request,response),/overwrite/);
  const options=(dir,role)=>({host:'127.0.0.1',ca:join(dir,'ca.crt'),key:join(dir,role+'.key'),cert:join(dir,role+'.crt')});
  for(const dir of [linux,next]) {
    await checkTls({...options(windows,'coordinator'),clientName:'linux.moenet.test'},
      {...options(dir,'linux'),servername:'coordinator.moenet.test'});
  }
});
