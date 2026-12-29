import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {once} from 'node:events';
import {createServer,createConnection} from 'node:net';
import {link,mkdir,mkdtemp,readFile,readdir,rm,symlink,unlink,writeFile} from 'node:fs/promises';
import {join,dirname} from 'node:path';
import {tmpdir} from 'node:os';
import {reader} from '../runtime/wan/transport.mjs';
import {checkLayout,sendLayers,receiveLayers} from '../runtime/wan/gpu-transfer.mjs';

const notice='MISTRAL-LICENSE.md',manifest='manifest.json';
const chunk=1024*1024,names=['segment-2.gguf','segment-3.gguf'];
const sha=b=>createHash('sha256').update(b).digest('hex');
const files=[Buffer.alloc(chunk+129,8),Buffer.alloc(251,12)];
const license=Buffer.from('Synthetic license fixture');
const fixture={version:4,license:notice,banks:[{}, {},...files.map((data,i)=>({
  file:names[i],sha256:sha(data),bytes:data.length
}))]};
const verify=(m,l)=>{assert.deepEqual(m,fixture);assert.deepEqual(l,license);};

async function dirs(t) {
  const root=await mkdtemp(join(tmpdir(),'moenet-transfer-'));
  t.after(async()=>{
    assert.equal(dirname(root),tmpdir());
    await rm(root,{recursive:true});
  });
  const from=join(root,'source'),to=join(root,'linux','shards');
  await mkdir(from);
  await writeFile(join(from,manifest),JSON.stringify(fixture));
  await writeFile(join(from,notice),license);
  await writeFile(join(from,'spine.gguf'),'local only');
  for(const [i,name] of names.entries()) await writeFile(join(from,name),files[i]);
  return {from,to,root};
}

// The transfer owns no listener. Exercise the same byte-stream API used
// after authentication, and check that the next protocol can follow it.
async function run({from,to},receive=read=>read,check=verify,options) {
  const server=createServer();
  server.listen(0,'127.0.0.1');
  await once(server,'listening');
  const client=createConnection({host:'127.0.0.1',port:server.address().port});
  const [worker]=await once(server,'connection');
  for(const s of [client,worker]) s.on('error',()=>{});
  const close=()=>{client.destroy();worker.destroy();};
  const abort=e=>{close();throw e;};
  const tx=reader(client,true),rx=reader(worker,true);
  const sent=[],got=[];
  try {
    const [a,b]=await Promise.allSettled([
      sendLayers(client,tx,from,check,p=>sent.push(p),options).catch(abort),
      receiveLayers(worker,receive(rx),to,check,p=>got.push(p),options).catch(abort)
    ]);
    if(a.status==='rejected'||b.status==='rejected')
      throw Error([a.reason?.message,b.reason?.message].filter(Boolean).join(' / '));
    assert.deepEqual(a.value,b.value);
    assert.deepEqual(sent,got);
    client.write('next');
    worker.write('back');
    assert.equal((await rx(4)).toString(),'next');
    assert.equal((await tx(4)).toString(),'back');
    return {...b.value,progress:got};
  } finally {
    close();
    await new Promise(resolve=>server.close(resolve));
  }
}

test('V4 transfer streams just Linux shards and notice, then reuses the entire verified cache',async t=>{
  const d=await dirs(t);
  const total=files[0].length+files[1].length;
  const result=await run(d);
  assert.equal(result.transferredBytes,total);
  assert.equal(result.reusedBytes,0);
  assert.deepEqual(result.manifest,fixture);
  assert.deepEqual((await readdir(d.to)).sort(),[manifest,notice,...names].sort());
  for(const [i,file] of names.entries()) {
    assert.deepEqual(await readFile(join(d.to,file)),files[i]);
    await unlink(join(d.from,file));
  }
  const repeated=await run(d);
  assert.equal(repeated.transferredBytes,0);
  assert.equal(repeated.reusedBytes,total);
});

for(const mode of ['disconnect','corrupt chunk']) {
  test('only verified bytes survive '+mode+' and the next transfer resumes at the saved offset',async t=>{
    const d=await dirs(t);
    let chunks=0;
    await assert.rejects(run(d,read=>async n=>{
      const data=await read(n);
      if((n===chunk+32||n===files[0].length-chunk+32)&&++chunks===2) {
        if(mode==='disconnect') throw Error('synthetic disconnect');
        data[32]^=1;
      }
      return data;
    }),mode==='disconnect'?/synthetic disconnect/:/Corrupt chunk/);
    const partial=join(d.to,names[0]+'.partial');
    assert.deepEqual(await readFile(partial),files[0].subarray(0,chunk));
    assert.deepEqual((await readdir(d.to)).sort(),[notice,names[0]+'.partial'].sort());
    const resumed=await run(d);
    assert.equal(resumed.reusedBytes,chunk);
    assert.equal(resumed.transferredBytes,files[0].length+files[1].length-chunk);
    assert.deepEqual(resumed.progress[0],{file:names[0],received:chunk,total:files[0].length});
    assert.deepEqual(await readFile(join(d.to,names[0])),files[0]);
  });
}

test('invalid source SHA-256 never publishes the shard; a mismatched partial restarts from zero',async t=>{
  const d=await dirs(t);
  const corrupt=Buffer.from(files[0]);
  corrupt[100]^=1;
  await writeFile(join(d.from,names[0]),corrupt);
  await assert.rejects(run(d),/checksum/);
  assert.equal((await readdir(d.to)).includes(names[0]),false);
  await writeFile(join(d.from,names[0]),files[0]);
  assert.equal((await run(d)).reusedBytes,0);
  assert.deepEqual(await readFile(join(d.to,names[0])),files[0]);
});

test('an existing wrong shard, notice or manifest is never overwritten',async t=>{
  for(const [name,bad] of [[names[0],Buffer.alloc(files[0].length)],[notice,Buffer.from('bad')],[manifest,Buffer.from('{}')]]) {
    const d=await dirs(t);
    await mkdir(d.to,{recursive:true});
    await writeFile(join(d.to,name),bad);
    await assert.rejects(run(d),/existing/i);
    assert.deepEqual(await readFile(join(d.to,name)),bad);
  }
});

test('directory junctions, linked partials and network-supplied filenames cannot redirect writes',async t=>{
  const d=await dirs(t);
  await symlink(d.from,join(d.root,'linux'),'junction');
  await assert.rejects(run(d),/real model directory/);
  assert.equal((await readdir(d.from)).includes('shards'),false);
  const other=await dirs(t);
  await mkdir(other.to,{recursive:true});
  const protectedFile=join(other.from,'spine.gguf');
  await link(protectedFile,join(other.to,names[0]+'.partial'));
  await assert.rejects(run(other),/Unsafe transfer file/);
  assert.equal(await readFile(protectedFile,'utf8'),'local only');

  const unsafe=structuredClone(fixture);
  unsafe.banks[2].file='../outside.gguf';
  await writeFile(join(d.from,manifest),JSON.stringify(unsafe));
  await assert.rejects(sendLayers(null,null,d.from,()=>{}),/Invalid layer transfer manifest/);
});

test('bounded metadata, pinned shard identities and mandatory notice fail closed',async t=>{
  const d=await dirs(t);
  await assert.rejects(sendLayers(null,null,d.from),/layout/i);
  await unlink(join(d.from,notice));
  await assert.rejects(sendLayers(null,null,d.from,verify),/mandatory/);
  const header=Buffer.alloc(12);
  header.write('MGL1');
  header.writeUInt32LE(0xffffffff,4);
  header.writeUInt32LE(license.length,8);
  await assert.rejects(receiveLayers(null,async n=>{assert.equal(n,12);return header;},d.to),/header/);
  const {layout}=JSON.parse(await readFile(new URL('../results/paired-direct.json',import.meta.url)));
  delete layout.devices;
  for(const b of layout.banks){delete b.codec;delete b.chain;}
  checkLayout(layout);
  assert.throws(()=>checkLayout(layout,license),/Mistral license checksum/);
  layout.banks[3].bytes--;
  assert.throws(()=>checkLayout(layout),/shard identities/);
});

async function dualCache(t) {
  const d=await dirs(t);
  const m=structuredClone(fixture);
  const firstShard=Buffer.alloc(chunk+37,19);
  const extra=Buffer.from('remote MXFP4 shard');
  m.banks[0]={file:'segment-0.gguf',bytes:firstShard.length,sha256:sha(firstShard)};
  m.banks[1]={file:'segment-1.gguf',bytes:extra.length,sha256:sha(extra)};
  await writeFile(join(d.from,m.banks[0].file),firstShard);
  await writeFile(join(d.from,m.banks[1].file),extra);
  await writeFile(join(d.from,manifest),JSON.stringify(m));
  const check=(input,l,profile)=>{
    assert.equal(profile,'mxfp4');
    assert.deepEqual(input,m);
    assert.deepEqual(l,license);
  };
  const options={profile:'mxfp4',linuxCount:2};
  return {d,check,options,firstShard,extra};
}

test('two MXFP4 Radeon workers receive segments 1-3 only and can resume',async t=>{
  const {d,check,options,extra}=await dualCache(t);
  const first=await run(d,undefined,check,options);
  assert.equal(first.transferredBytes,extra.length+files[0].length+files[1].length);
  assert.deepEqual((await readdir(d.to)).sort(),[manifest,notice,'segment-1.gguf',...names].sort());
  assert.deepEqual(await readFile(join(d.to,'segment-1.gguf')),extra);
  const second=await run(d,undefined,check,options);
  assert.equal(second.transferredBytes,0);
  assert.equal(second.reusedBytes,first.transferredBytes);
});

test('one-time full MXFP4 sync adds only shard 0 and subsequent syncs reuse every byte',async t=>{
  const {d,check,options,firstShard}=await dualCache(t);
  const full={...options,fullCache:true};
  const original=await run(d,undefined,check,options);
  const upgrade=await run(d,undefined,check,full);
  assert.equal(upgrade.transferredBytes,firstShard.length);
  assert.equal(upgrade.reusedBytes,original.transferredBytes);
  assert.deepEqual(await readFile(join(d.to,'segment-0.gguf')),firstShard);
  assert.deepEqual((await readdir(d.to)).sort(),[manifest,notice,'segment-0.gguf','segment-1.gguf',...names].sort());
  const repeat=await run(d,undefined,check,full);
  assert.equal(repeat.transferredBytes,0);
  assert.equal(repeat.reusedBytes,firstShard.length+original.transferredBytes);
  const normal=await run(d,undefined,check,{...options,fullCache:false});
  assert.equal(normal.transferredBytes,0);
  assert.equal(normal.reusedBytes,original.transferredBytes);
});

test('a missing, truncated or corrupt prior shard stops cache expansion before shard 0',async t=>{
  const {d,check,options}=await dualCache(t);
  await run(d,undefined,check,options);
  const full={...options,fullCache:true},last=join(d.to,'segment-3.gguf');
  await unlink(last);
  await assert.rejects(run(d,undefined,check,full),/needs existing segment-3.gguf/);
  assert.deepEqual((await readdir(d.to)).sort(),[manifest,notice,'segment-1.gguf',names[0]].sort());
  for(const [data,error] of [[Buffer.alloc(1),/Expected 251 bytes, found 1/],
      [Buffer.alloc(files[1].length),/Wrong existing checksum/]]) {
    await writeFile(last,data);
    await assert.rejects(run(d,undefined,check,full),error);
    assert.deepEqual(await readFile(last),data);
    assert.deepEqual((await readdir(d.to)).sort(),[manifest,notice,'segment-1.gguf',...names].sort());
  }
});

test('full cache sender refuses a request to download any prior segment',async t=>{
  const {d,check,options}=await dualCache(t);
  const sent=[],socket={write(data,done){sent.push(data);done();}};
  const read=async n=>{assert.equal(n,40);return Buffer.alloc(n);};
  await assert.rejects(sendLayers(socket,read,d.from,check,undefined,{...options,fullCache:true}),
    /requires a verified Linux copy of segment-1.gguf/);
  assert.equal(sent.length,1);
  assert.equal(sent[0].toString('latin1',0,4),'MGL2');
});

test('interrupted cache expansion resumes shard 0 without re-sending the other three shards',async t=>{
  const {d,check,options,firstShard}=await dualCache(t);
  const original=await run(d,undefined,check,options);
  const full={...options,fullCache:true};
  await assert.rejects(run(d,read=>async n=>{
    if(n===firstShard.length-chunk+32) throw Error('synthetic disconnect');
    return read(n);
  },check,full),/synthetic disconnect/);
  assert.deepEqual(await readFile(join(d.to,'segment-0.gguf.partial')),firstShard.subarray(0,chunk));
  const resumed=await run(d,undefined,check,full);
  assert.equal(resumed.reusedBytes,original.transferredBytes+chunk);
  assert.equal(resumed.transferredBytes,firstShard.length-chunk);
  assert.deepEqual(await readFile(join(d.to,'segment-0.gguf')),firstShard);
});

test('full cache sync requires dual MXFP4 and mismatched modes reject the header',async t=>{
  const {d,check,options}=await dualCache(t);
  for(const patch of [{profile:'iq2'},{linuxCount:1},{linuxCount:3},{fullCache:'true'}]) {
    const bad={...options,fullCache:true,...patch};
    await assert.rejects(sendLayers(null,null,d.from,check,undefined,bad),/Full cache sync/);
    await assert.rejects(receiveLayers(null,null,d.to,check,undefined,bad),/Full cache sync/);
  }
  for(const fullCache of [true,false]) {
    const header=Buffer.alloc(12);
    header.write(fullCache?'MGL1':'MGL2');
    header.writeUInt32LE(1,4);
    header.writeUInt32LE(1,8);
    const read=async n=>{assert.equal(n,12);return header;};
    await assert.rejects(receiveLayers(null,read,d.to,check,undefined,{...options,fullCache}),/header/);
  }
  assert.deepEqual(await readdir(d.root),['source']);
});

test('local receipts reject missing, corrupt or replaced files and unverified paths',async t=>{
  const {cacheReceipt}=await import('../runtime/wan/gpu-transfer.mjs');
  const fs=await import('node:fs/promises');
  const {join}=await import('node:path');
  const {tmpdir}=await import('node:os');
  const {createHash}=await import('node:crypto');
  const dir=await fs.mkdtemp(join(tmpdir(),'moenet-receipt-')),path=join(dir,'bank');
  t.after(()=>fs.rm(dir,{recursive:true,force:true}));
  const file=[path,2,createHash('sha256').update('ok').digest('hex')];
  await assert.rejects(cacheReceipt([file]),/ENOENT/);
  await fs.writeFile(path,'no');
  await assert.rejects(cacheReceipt([file]),/checksum/);
  await fs.writeFile(path,'ok');
  const receipt=await cacheReceipt([file,file]);
  assert.equal(await receipt.verify(...file),true);
  await fs.writeFile(path+'.other','ok');
  await assert.rejects(receipt.verify(path+'.other',2,file[2]),/changed/);
  await fs.rename(path+'.other',path);
  await assert.rejects(receipt.recheck(),/changed/);
});
