// Run from source or set MOENET_FLASH_CLI_ROOT to an extracted Flash package.
// Only the test harness uses the system Node in the latter case.
import test from 'node:test';
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {createPrivateKey,X509Certificate} from 'node:crypto';
import {once} from 'node:events';
import {lstat,mkdir,mkdtemp,readFile,readdir,rm,writeFile} from 'node:fs/promises';
import {createServer} from 'node:net';
import {tmpdir} from 'node:os';
import {dirname,join,resolve} from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';
import {fileURLToPath} from 'node:url';

const packaged=process.env.MOENET_FLASH_CLI_ROOT;
const root=packaged?resolve(packaged):fileURLToPath(new URL('../',import.meta.url));
const node=packaged?join(root,'bin',process.platform==='win32'?'node.exe':'node'):process.execPath;
const host='127.0.0.1';

test('the Flash CLI enrolls on the Nano port and reuses the signed identity without model transfer',
  {timeout:150000},async t=>{
  const tmp=resolve(tmpdir()),dir=await mkdtemp(join(tmp,'moenet-cli-'));
  const state=join(dir,'server'),worker=join(dir,'worker'),source=join(dir,'source'),target=join(dir,'empty cache');
  const env={...process.env},children=new Set();
  for(const key of Object.keys(env)) if(/^(MOENET_|NODE_OPTIONS$|NODE_PATH$)/i.test(key)) delete env[key];
  function launch(args,timeout=30000) {
    const child=spawn(node,[join(root,'tools/gpu-cli.mjs'),...args],
      {cwd:dir,env,stdio:['ignore','pipe','pipe'],timeout,killSignal:'SIGKILL',windowsHide:true});
    const p={child,out:'',err:''};
    children.add(p);
    child.stdout.on('data',b=>{p.out+=b;});
    child.stderr.on('data',b=>{p.err+=b;});
    child.on('error',e=>{p.err+=e.message;});
    p.done=new Promise(resolve=>child.once('close',code=>{children.delete(p);p.code=code;resolve(p);}));
    return p;
  }
  async function success(p) {
    await p.done;
    assert.equal(p.code,0,p.err);
    return p.out;
  }
  async function waitFor(p,re) {
    const until=Date.now()+40000;
    while(children.has(p)&&Date.now()<until&&!re.test(p.out)) await delay(25);
    assert.ok(re.test(p.out),p.err||'Missing CLI startup message');
  }
  const control=(...args)=>success(launch([...args,'--state',state]));
  let server;
  t.after(async()=>{
    if(children.has(server)) await control('stop').catch(()=>{});
    await Promise.all([...children].map(p=>{p.child.kill('SIGKILL');return p.done;}));
    assert.equal(dirname(dir),tmp);
    assert.ok(dir.startsWith(join(tmp,'moenet-cli-'))&&(await lstat(dir)).isDirectory());
    await rm(dir,{recursive:true,maxRetries:3});
  });
  await Promise.all([mkdir(source),mkdir(target)]);
  const listener=createServer().listen(0,host);
  await once(listener,'listening');
  const port=String(listener.address().port);
  await new Promise(resolve=>listener.close(resolve));
  server=launch(['--server','--bind',host,'--port',port,'--state',state,'--model-dir',source],120000);
  await waitFor(server,/Server certificate SHA-256 pin/);
  const list=async()=>JSON.parse(await control('list'));
  const {pin,bind}=await list();
  assert.deepEqual(bind,{host,port:Number(port)});
  const hostname='flash-cli-test';
  const joiner=launch(['--join',host,'--port',port,'--pin',pin,'--enroll-only','--hostname',hostname,
    '--state',worker,'--model-dir',target],80000);
  await waitFor(server,/PENDING /);
  const {pending}=await list();
  assert.equal(pending.length,1);
  const [{id}]=pending;
  assert.equal(pending[0].hostname,hostname);
  await waitFor(joiner,/Registration code /);
  assert.ok(joiner.out.includes('Registration code '+id+' for '+hostname+'.'));
  assert.ok((await control('approve',id)).startsWith('Approved '));
  assert.match(await success(joiner),/No worker started and no model files transferred/);
  const tls=name=>readFile(join(worker,'worker-tls',name));
  const ca=new X509Certificate(await readFile(join(state,'authority','ca.crt')));
  const cert=new X509Certificate(await tls('linux.crt'));
  assert.ok(cert.verify(ca.publicKey)&&cert.checkPrivateKey(createPrivateKey(await tls('linux.key'))));

  // Exercise the second, authenticated connection. A missing manifest must
  // stop this request after link classification and before the first GPU probe.
  const snapshot=JSON.parse(await readFile(join(root,'examples/flash-lab.json')));
  // Keep the synthetic lab clear of real cards in the coordinator's PCI domain.
  for(const [s,site] of snapshot.sites.entries()) for(const [i,d] of site.devices.entries()) d.pci='fffe:'+s+i+':00.0';
  const route=join(dir,'route.json'),config=join(dir,'local.json'),report=join(dir,'result.json');
  await writeFile(route,JSON.stringify({snapshot,options:{epoch:1,manifestSha256:'f'.repeat(64)}}));
  const plan=JSON.parse(await success(launch(['flash','plan',route])));
  await writeFile(config,JSON.stringify({site:'lab',coordinator:false,modelDir:target,approvedFingerprint:plan.fingerprint}));
  const run=await launch(['flash','run',route,config,'--state',worker,'--out',report]).done;
  assert.equal(run.code,1);
  assert.match(run.err,/Link to the coordinator:/);
  assert.match(run.err,/ENOENT.*flash-layout\.json/);
  assert.equal((await lstat(report)).size,0);
  const after=await list();
  assert.ok(server.out.includes('Flash worker '+id+' is loading route '+plan.fingerprint));
  assert.equal(after.pending.length,0);
  assert.equal(after.workers.length,1);
  const [w]=after.workers;
  assert.deepEqual([w.id,w.status,w.allowInference,w.transfer],[id,'offline',false,undefined]);
  assert.equal(after.flash,undefined);
  assert.deepEqual(await readdir(target),[]);
  assert.deepEqual(await readdir(source),[]);
  await control('stop');
  await success(server);
});
