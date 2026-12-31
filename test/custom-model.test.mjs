// Fine-tunes that an operator approves: the manifest, the strict GGUF reader,
// approvals, transfer, registration and reports.
import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {once} from 'node:events';
import {mkdir,mkdtemp,open,readFile,readdir,rm,stat,truncate,writeFile} from 'node:fs/promises';
import {createServer} from 'node:net';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {setTimeout as pause} from 'node:timers/promises';
import {placeholder} from './gpu-placeholder.mjs';
import {approve,describeModel,loadApproved,makeModel,modelMain,splitCustom} from '../tools/gpu-custom.mjs';
import {control,joinServer,shareFolder,startServer} from '../tools/gpu-registration.mjs';
import {workloadDifferences} from '../tools/gpu-report.mjs';
import {addCustomModel,customModels,forgetCustomModels,gpuModel,gpuProfiles,headByModel,nativeExperts,targetByHash} from '../runtime/wan/gpu-model.mjs';
import {approveModel,checkCustomFile,customEntries,manifestName,manifestText,parseManifest,profileId} from '../runtime/wan/custom-model.mjs';
import {checkGguf,checkValues,readGguf} from '../runtime/wan/gguf-check.mjs';
import {ggufPrints} from '../runtime/wan/gguf-prints.mjs';
import {indexDigest,indexFile,indexText,layerFile,layerIndex} from '../runtime/wan/layer-files.mjs';
import {askedLayout,openLayout,sharedLayouts} from '../runtime/wan/model-share.mjs';
import {heldLayers,prepareLayerCache} from '../runtime/wan/gpu-transfer.mjs';
import {gpuPlan} from '../tools/gpu-plan.mjs';
import {checkPart,partKind} from '../runtime/wan/run-report.mjs';
import {routed} from '../runtime/wan/network.mjs';
import {limit} from '../runtime/wan/peer.mjs';

const host='127.0.0.1',deadline=30000,sha=b=>createHash('sha256').update(b).digest('hex');
async function temp(t) {
  const root=await mkdtemp(join(tmpdir(),'moenet-custom-'));
  t.after(()=>rm(root,{recursive:true,force:true,maxRetries:3}));
  return root;
}
const prints=ggufPrints.mxfp4,fake=(name,{payload})=>({bytes:payload+18000000,sha256:sha(name)});
const plain=(seed='a',x={})=>({kind:'moenet-model-v1',name:'Tuned '+seed,base:'mxfp4',baseSha256:gpuModel('mxfp4').sha256,
  made:'Trained on recipes for three epochs.',calibrated:'GPTQ against 500 held-out recipes.\nExperts repacked exactly.',
  spine:fake(seed+'spine',prints.spine),tail:fake(seed+'tail',prints.tail),layers:prints.layers.map((p,i)=>fake(seed+i,p)),...x});

test('a manifest has one exact form, and its digest is the model',()=>{
  const text=manifestText(plain()),model=parseManifest(text);
  assert.equal(model.id,sha(text));
  assert.equal(model.sha256,model.id);
  assert.equal(model.head,gpuModel('mxfp4').head);
  assert.equal(parseManifest(manifestText(plain('a',{mtp:fake('m',prints.mtp)}))).head.file,'mtp.gguf');
  for(const x of [{kind:'x'},{name:''},{name:'a\nb'},{name:'mxfp4'},{name:'MXFP4-Q8'},{name:'a'.repeat(64)},{name:'../x'},{base:'iq2'},{base:'__proto__'},
    {baseSha256:'0'.repeat(64)},{made:undefined},{made:''},{calibrated:'short'},{made:'a'.repeat(9000)},{made:'Trained on recipes \u001b[2K for a week'},
    {made:'Trained on \u202Erecipes for three weeks'},{layers:[]},{layers:plain().layers.slice(1)},{tail:undefined},{extra:1},{path:'/etc/passwd'},
    {spine:{...plain().spine,file:'../../x'}},{spine:{bytes:2**60,sha256:'0'.repeat(64)}},{spine:{bytes:prints.spine.payload,sha256:'0'.repeat(64)}},
    {spine:{bytes:-1,sha256:'0'.repeat(64)}},{tail:{...plain().tail,sha256:'A'.repeat(64)}},{tail:{...plain().tail,sha256:[]}}])
    assert.throws(()=>manifestText(plain('a',x)),/Invalid model manifest/,JSON.stringify(x).slice(0,80));
  // Hidden contents: a repeated key, other spacing, a byte order mark, bad UTF-8.
  for(const bad of [text.replace('"name"','"name": "Shown",\n "name"'),text+' ','\ufeff'+text,Buffer.concat([Buffer.from(text),Buffer.from([0xff])]),'[]','null','{','x'.repeat(49000)])
    assert.throws(()=>parseManifest(bad),/Invalid model manifest/);
});

test('only approved models exist, and pinned ones never change',async t=>{
  t.after(forgetCustomModels);
  const state=await temp(t),dir=join(state,'files'),lines=[],text=manifestText(plain()),id=sha(text);
  await mkdir(dir);
  await writeFile(join(dir,manifestName),text);
  assert.throws(()=>gpuModel(id),/Expected model profile/);
  await assert.rejects(approve({path:dir,state,ask:async()=>'wrong123'},()=>{}),/Not approved/);
  await assert.rejects(approve({path:dir,state,digest:id.slice(0,8)},()=>{}),/whole SHA-256/);
  await assert.rejects(modelMain(['approve',dir,'--state',state,'--digest','0'.repeat(64)],()=>{}),/whole SHA-256/);
  assert.deepEqual(await loadApproved(state),[]);
  await approve({path:dir,state,ask:async q=>{assert.match(q,/first 8/);return id.slice(0,8).toUpperCase()+' ';}},l=>lines.push(l));
  for(const part of ['Tuned a','mxfp4','recipes for three epochs','500 held-out',id]) assert.ok(lines.join('\n').includes(part),part);
  // The folder's copy can change now. The approval keeps the text that was read.
  await writeFile(join(dir,manifestName),manifestText(plain('b')));
  const [model]=await loadApproved(state);
  assert.equal(model.id,id);
  await loadApproved(state); // Again is fine.
  assert.equal(customModels().length,1);
  assert.equal(gpuModel(id),model);
  assert.equal(targetByHash(id),model);
  assert.equal(headByModel(id),gpuModel('mxfp4').head);
  assert.ok(nativeExperts(id));
  assert.deepEqual([profileId(undefined),profileId('mxfp4'),profileId(id.slice(0,8)),profileId(id.toUpperCase())],[undefined,'mxfp4',id,id]);
  for(const bad of [id.slice(0,7),'other']) assert.throws(()=>gpuModel(profileId(bad)),/Expected model profile/);
  assert.throws(()=>profileId('0'.repeat(64)),/No approved custom model/);
  assert.deepEqual(gpuProfiles,['iq2','mxfp4','mxfp4-q8']);
  assert.throws(()=>addCustomModel(model),/Invalid custom model/);
  assert.throws(()=>addCustomModel({...model,id:gpuModel('mxfp4').sha256,sha256:gpuModel('mxfp4').sha256}),/Invalid custom model/);
  // Two digests with the same first eight characters are two models.
  const twin=id.slice(0,8)+(id[8]==='0'?'1':'0')+id.slice(9);
  addCustomModel({...model,id:twin,sha256:twin});
  assert.throws(()=>profileId(id.slice(0,8)),/Several approved models/);
  assert.equal(profileId(id.slice(0,9)),id);
  assert.equal(profileId(twin),twin);
  // A changed approval record is refused, not used.
  const record=join(state,'models',id+'.json');
  await writeFile(record,manifestText(plain('b')));
  await assert.rejects(loadApproved(state),/was changed/);
  await writeFile(record,text);
  forgetCustomModels();
  await modelMain(['remove',id.slice(0,8),'--state',state],()=>{});
  assert.deepEqual(await readdir(join(state,'models')),[]);
  assert.throws(()=>gpuModel(id),/Expected model profile/);
});

test('an approved model has the layer index, plan and memory of its base',t=>{
  t.after(forgetCustomModels);
  const model=approveModel(manifestText(plain())),index=layerIndex(model.id),base=layerIndex('mxfp4');
  assert.equal(index.modelSha256,model.id);
  assert.deepEqual(index.layers.map(l=>[l.layer,l.file,l.blocks]),base.layers.map(l=>[l.layer,l.file,l.blocks]));
  assert.equal(index.tail.file,'tail.gguf');
  assert.equal(indexDigest(model.id).toString('hex'),model.id);
  assert.deepEqual([indexFile(model.id),indexText(model.id)],[manifestName,manifestText(plain())]);
  assert.equal(indexFile('mxfp4'),'layers.json');
  const layers={localCards:1,boxes:[2]},plan=p=>gpuPlan(16384,2,p,undefined,4096,16,'fixed',true,[],undefined,layers);
  assert.deepEqual(plan(model.id).layerCounts,plan('mxfp4').layerCounts);
  // None of the four older files can match.
  assert.ok(model.files.slice(1).every(([,hash])=>hash===undefined));
});

// A tiny GGUF, with every part open to abuse.
const u32=n=>{const b=Buffer.alloc(4);b.writeUInt32LE(n);return b;},u64=n=>{const b=Buffer.alloc(8);b.writeBigUInt64LE(BigInt(n));return b;};
const text=s=>Buffer.concat([u64(Buffer.byteLength(s)),Buffer.from(s)]);
const kv={string:(k,v)=>Buffer.concat([text(k),u32(8),text(v)]),u32:(k,v)=>Buffer.concat([text(k),u32(4),u32(v)]),
  strings:(k,v)=>Buffer.concat([text(k),u32(9),u32(8),u64(v.length),...v.map(text)])};
const usual=[kv.string('general.architecture','nemochonk'),kv.string('general.name','x'),kv.strings('tokenizer.ggml.tokens',['a','b']),kv.u32('nemochonk.block_count',40)];
function gguf({keys=usual,tensors=[['a.weight',[32,2],8],['b.weight',[4],0]],count=tensors.length,keyCount=keys.length,offsets,fill,extra=0,magic='GGUF',version=3}={}) {
  const size={0:[1,4],8:[32,34],30:[1,2],39:[32,17]},align=n=>Math.ceil(n/32)*32,infos=[],data=[];
  let at=0;
  for(const [i,[name,dims,type]] of tensors.entries()) {
    const [n,b]=size[type]??[1,4],bytes=dims.reduce((x,y)=>x*Number(y),1)/n*b;
    infos.push(text(name),u32(dims.length),...dims.map(u64),u32(type),u64(offsets?.[i]??at));
    if(bytes<1e6) data.push(Buffer.alloc(align(bytes),fill?.(name)??0x3c));
    at+=align(bytes);
  }
  const head=Buffer.concat([Buffer.from(magic),u32(version),u64(count),u64(keyCount),...keys,...infos]);
  return Buffer.concat([head,Buffer.alloc(align(head.length)-head.length),...data,Buffer.alloc(extra)]);
}
async function reading(root,data,job) {
  const path=join(root,'x.gguf');
  await writeFile(path,data);
  const handle=await open(path,'r');
  try {return await job(handle,data.length);}
  finally {await handle.close();}
}

test('the strict GGUF reader refuses hostile headers without allocating for them',async t=>{
  const root=await temp(t),read=x=>reading(root,Buffer.isBuffer(x)?x:gguf(x),readGguf),good=await read({});
  assert.deepEqual(good.tensors.map(({name,type,dims,offset,bytes})=>[name,type,dims,offset,bytes]),[['a.weight',8,[32,2],0,68],['b.weight',0,[4],96,16]]);
  assert.equal(good.payload,128);
  // Free descriptions and the order of keys don't matter, everything else does.
  assert.equal((await read({keys:[usual[3],kv.string('general.name','another'),kv.strings('general.tags',['y']),usual[2],usual[0]]})).metadata,good.metadata);
  for(const keys of [[...usual.slice(0,3),kv.u32('nemochonk.block_count',41)],[usual[0],usual[1],kv.strings('tokenizer.ggml.tokens',['a','c']),usual[3]],
    [...usual,kv.string('tokenizer.chat_template','x')],[...usual,kv.u32('general.alignment',32)],usual.slice(0,3)]) assert.notEqual((await read({keys})).metadata,good.metadata);
  assert.notEqual((await read({tensors:[['a.weight',[64],8],['b.weight',[4],0]]})).directory,good.directory);
  assert.notEqual((await read({tensors:[['a.weight',[32,2],8],['c.weight',[4],0]]})).directory,good.directory);
  const huge=2n**63n,header=[Buffer.from('GGUF'),u32(3)],before=process.memoryUsage().rss;
  for(const [name,x] of Object.entries({
    magic:{magic:'GGML'},version:{version:2},tensors:{count:huge},keys:{keyCount:huge},'too few tensors':{count:0},'too many tensors':{count:5000},'one missing tensor':{count:3},
    'key length':Buffer.concat([...header,u64(1),u64(1),u64(huge),Buffer.alloc(64)]),
    'text length':{keys:[Buffer.concat([text('a.b'),u32(8),u64(huge)])]},'text length, plausible':{keys:[Buffer.concat([text('a.b'),u32(8),u64(60e6)])]},
    'array length':{keys:[Buffer.concat([text('a.b'),u32(9),u32(8),u64(huge)])]},'array of wide numbers':{keys:[Buffer.concat([text('a.b'),u32(9),u32(10),u64(2**25)])]},
    'array of arrays':{keys:[Buffer.concat([text('a.b'),u32(9),u32(9),u64(1),u32(0),u64(0)])]},'value type':{keys:[Buffer.concat([text('a.b'),u32(77),u32(0)])]},
    'repeated key':{keys:[usual[0],usual[0]]},'strange key':{keys:[kv.string('a b','x')]},'several parts':{keys:[kv.u32('split.count',2)]},
    'number as description':{keys:[kv.u32('general.sampling.top_k',5)]},'long description':{keys:[kv.string('general.description','x'.repeat(70000))]},
    alignment:{keys:[kv.u32('general.alignment',3)]},'alignment zero':{keys:[kv.u32('general.alignment',0)]},'alignment type':{keys:[kv.string('general.alignment','32')]},
    'repeated tensor':{tensors:[['a',[4],0],['a',[4],0]]},'tensor path':{tensors:[['../a',[4],0]]},'long tensor name':{tensors:[['a'.repeat(200),[4],0]]},
    'zero shape':{tensors:[['a',[0],0]]},'huge shape':{tensors:[['a',[huge],0]]},'overflowing shape':{tensors:[['a',[2**32,2**32],0]]},'too many dimensions':{tensors:[['a',[1,1,1,1,1],0]]},
    'unknown type':{tensors:[['a',[4],99]]},'partial block':{tensors:[['a',[33],8]]},'larger than the file':{tensors:[['a',[2**30],0]]},
    overlap:{offsets:[0,64]},gap:{offsets:[0,128]},'same offset':{offsets:[0,0]},'huge offset':{offsets:[0,huge]},'first offset':{offsets:[32,128]},
    'bytes at the end':{extra:32},'one byte more':{extra:1},truncated:gguf().subarray(0,-1),'only the start':gguf().subarray(0,40),empty:Buffer.alloc(0)
  })) await assert.rejects(read(x),/Invalid GGUF header/,name);
  assert.ok(process.memoryUsage().rss-before<300e6);
  const print={metadata:good.metadata,directory:good.directory,payload:good.payload},check=x=>reading(root,gguf(x),(h,n)=>checkGguf(h,n,print,'x.gguf'));
  await check({});
  await assert.rejects(check({keys:usual.slice(1)}),/architecture, tokenizer/);
  await assert.rejects(check({tensors:[['a.weight',[2,32],0],['b.weight',[4],0]]}),/other tensors, shapes or types/);
});

test('numbers that no model has are found',async t=>{
  const root=await temp(t),check=(type,change)=>{
    const dims=type===8?[3200]:[320],data=gguf({tensors:[['x',dims,type]]});
    const base=data.length-Math.ceil({0:1280,8:3400,30:640,39:170}[type]/32)*32;
    change?.(data.subarray(base));
    return reading(root,data,async(h,n)=>checkValues(h,await readGguf(h,n),'x.gguf'));
  };
  for(const type of [0,8,30,39]) await check(type);
  await assert.rejects(check(0,b=>b.writeFloatLE(NaN,1276)),/not a number in x/);
  await assert.rejects(check(0,b=>b.writeFloatLE(-Infinity,8)),/not a number/);
  await assert.rejects(check(30,b=>b.writeUInt16LE(0x7fc0,638)),/not a number/);
  await assert.rejects(check(39,b=>{b[153]=0xff;}),/not a number/);
  await check(39,b=>{b[1]=0xff;}); // Two codes, not a scale.
  await assert.rejects(check(8,b=>b.writeUInt16LE(0x7e00,34)),/not a number/);
  await check(8,b=>b.writeUInt16LE(0,34)); // As in unused rows of the published files.
  await assert.rejects(check(8,b=>{for(let i=0;i<60;i++) b.writeUInt16LE(i&1?0:0x8000,34*i);}),/zero scales/);
});

test('a complete GGUF becomes the session files without changing a tensor',async t=>{
  const root=await temp(t),out=join(root,'out'),tensors=[['token_embd.weight',[4],0],['output_norm.weight',[4],0],['hc_head_read.weight',[4],0]];
  for(let b=0;b<40;b++) {
    tensors.push(['blk.'+b+'.attn_norm.weight',[8],0]);
    if(routed.includes(b)) tensors.push(['blk.'+b+'.ffn_up_exps.weight',[32,2,2],39],['blk.'+b+'.ffn_down_exps.weight',[32,2,2],39]);
  }
  let seed=0;
  const source=gguf({tensors,fill:()=>++seed&127});
  await writeFile(join(root,'model.gguf'),source);
  // A running session refuses a file whose ctime changed, as a new link does.
  const stamp=async path=>{const s=await stat(path,{bigint:true});return [s.ino,s.nlink,s.size,s.mtimeNs,s.ctimeNs];},before=await stamp(join(root,'model.gguf'));
  await splitCustom(join(root,'model.gguf'),out);
  assert.deepEqual(await stamp(join(root,'model.gguf')),before);
  const names=(await readdir(out)).sort();
  assert.deepEqual(names,[...Array.from({length:28},(_,i)=>layerFile(i)),'spine.gguf','tail.gguf']);
  const whole=await reading(root,source,readGguf),seen=new Map();
  for(const name of names) {
    const data=await readFile(join(out,name)),info=await reading(root,data,readGguf);
    assert.equal(info.metadata,whole.metadata);
    for(const x of info.tensors) {
      const y=whole.tensors.find(z=>z.name===x.name);
      assert.deepEqual([x.type,x.dims],[y.type,y.dims]);
      assert.ok(data.subarray(info.base+x.offset).subarray(0,x.bytes).equals(source.subarray(whole.base+y.offset).subarray(0,y.bytes)));
      if(name!=='tail.gguf') seen.set(x.name,(seen.get(x.name)??0)+1);
    }
  }
  assert.ok(whole.tensors.every(x=>seen.get(x.name)===1));
  await assert.rejects(splitCustom(join(root,'model.gguf'),out),/already in/);
  // Right names, but not Nano: refused before anything is written.
  const parts=()=>Promise.all(names.map(n=>stamp(join(out,n)))),untouched=await parts();
  await assert.rejects(makeModel({dir:out,name:'x',made:'y',calibrated:'z'}),/license/);
  assert.deepEqual(await parts(),untouched);
  assert.ok(!(await readdir(out)).includes(manifestName));
});

test('a file with the approved checksum still needs the header of its base',async t=>{
  t.after(forgetCustomModels);
  const root=await temp(t),model=approveModel(manifestText(plain())),entry=customEntries(model)[1];
  assert.equal(entry.file,'layer-01.gguf');
  await writeFile(join(root,entry.file),Buffer.alloc(64));
  await assert.rejects(checkCustomFile(model.id,join(root,entry.file),entry.sha256),/Wrong size/);
  await assert.rejects(checkCustomFile(model.id,join(root,entry.file),sha('other')),/Not a file of Tuned a/);
  await checkCustomFile(model.id,join(root,'absent'),model.head.sha256); // Pinned.
  await checkCustomFile('mxfp4',join(root,'absent'),sha('x'));
  // What a hostile maker could do: a manifest with the true checksum of a file
  // that is no GGUF. The session's cache is what stops it.
  const {bytes}=plain().tail,zeros=createHash('sha256'),chunk=Buffer.alloc(1e6),path=join(root,'tail.gguf');
  await writeFile(path,'');
  await truncate(path,bytes);
  for(let i=0;i<bytes;i+=chunk.length) zeros.update(chunk.subarray(0,Math.min(chunk.length,bytes-i)));
  const tail={bytes,sha256:zeros.digest('hex')},evil=approveModel(manifestText(plain('evil',{tail})));
  await assert.rejects(prepareLayerCache({site:'linux',dir:root,profile:evil.id},true),/Invalid GGUF header/);
  await assert.rejects(prepareLayerCache({site:'linux',dir:root,profile:model.id},true),/Wrong cached checksum/);
});

test('a folder with a custom model shares that model only',async t=>{
  t.after(forgetCustomModels);
  const root=await temp(t),text=manifestText(plain()),id=sha(text);
  await writeFile(join(root,manifestName),text);
  await writeFile(join(root,'tail.gguf'),'');
  await truncate(join(root,'tail.gguf'),plain().tail.bytes);
  await assert.rejects(sharedLayouts(root),/not approved here/);
  assert.throws(()=>askedLayout(id),/not approved here/);
  approveModel(text);
  const {shared}=await sharedLayouts(root);
  assert.deepEqual(shared.map(s=>[s.layout.id,s.layout.sha256,s.layout.name,s.have.length]),[[id,id,manifestName,1]]);
  assert.deepEqual(openLayout(askedLayout(id),undefined),shared[0].layout);
  assert.throws(()=>askedLayout('gpt'),/Expected --model/);
});

async function freePort() {
  const s=createServer();
  s.listen(0,host);
  await once(s,'listening');
  const {port}=s.address();
  await new Promise(done=>s.close(done));
  return port;
}
test('server and worker use the same approved model, and others are told what to do',async t=>{
  t.after(forgetCustomModels);
  const root=await temp(t),runs=[],text=manifestText(plain()),id=sha(text),dir=join(root,'model'),source=join(root,'pinned');
  for(const [d,p] of [[dir,id],[source,'mxfp4']]) {
    await mkdir(d);
    if(p===id) {await writeFile(join(d,manifestName),text);approveModel(text);}
    for(const l of layerIndex(p).layers) await placeholder(join(d,l.file),l.bytes);
  }
  for(const name of ['server','box']) {await mkdir(join(root,name),{mode:0o700});await approve({path:dir,state:join(root,name),digest:id},()=>{});}
  const cache=async cfg=>({held:await heldLayers(cfg.dir,cfg.profile),verifyMs:1,reusedBytes:0,fullCache:false,async recheck(){}});
  const probe=async cfg=>(cfg.site==='windows'?[cfg.windowsDevice]:cfg.linuxDevices).map(id=>({id,freeBytes:32*2**30}));
  const hooks={probe,prepareLayers:cache,sendLayer:async()=>({transferredBytes:0,reusedBytes:0}),receiveLayer:async()=>({parts:[],transferredBytes:0,reusedBytes:0}),
    async run(args,channel) {
      const c=JSON.parse(await readFile(args.config,'utf8'));
      runs.push([c.site,c.profile,c.dir,channel.layerFiles]);
    }};
  const logs=[],serve=(state,extra)=>startServer({state:join(root,state),bind:host,...extra},{...hooks,log:l=>logs.push(l)});
  const port=await freePort(),server=await serve('server',{port,profile:id.slice(0,10),'model-dir':dir});
  t.after(()=>server.close());
  assert.ok(logs.some(l=>l.includes(id)&&l.includes('Tuned a')));
  const list=()=>control(join(root,'server'),{command:'list'});
  assert.deepEqual([(await list()).profile,(await list()).customModel],[id,{name:'Tuned a',base:'mxfp4'}]);
  const join1=(extra)=>joinServer({state:join(root,'box'),profile:id,'model-dir':dir,...extra},{...hooks,log(){}});
  const job=join1({join:host,port,pin:server.pin,'linux-devices':'Vulkan0','sync-only':true});
  job.catch(()=>{});
  let code;
  for(let i=0;!code;i++) {assert.ok(i<500);code=(await list()).pending[0]?.id;await pause(20);}
  await control(join(root,'server'),{command:'approve',id:code});
  await limit(job,deadline);
  const session=limit(join1({'cache-only':true,'allow-inference':true}),deadline);
  for(let i=0;(await list()).workers[0].status!=='ready';i++) {assert.ok(i<500);await pause(20);}
  await control(join(root,'server'),{command:'run',id:code,tokens:16384,out:join(root,'r.json')});
  await session;
  for(let i=0;runs.length<2;i++) {assert.ok(i<500);await pause(20);}
  assert.deepEqual(runs.sort(),[['linux',id,dir,true],['windows',id,dir,true]]);
  // Any worker without it, older releases included, says one of the pinned names.
  await assert.rejects(limit(joinServer({state:join(root,'box'),profile:'mxfp4','model-dir':source,'cache-only':true,'allow-inference':true},{...hooks,log(){}}),deadline),
    e=>e.message.includes('model approve')&&e.message.includes(id));
  assert.match((await list()).workers[0].last,/approve Tuned a/);
  await server.close();
  // The other way round: a coordinator with a pinned model.
  const pinned=await startServer({state:join(root,'server'),bind:host,port,profile:'mxfp4','model-dir':source},{...hooks,log(){}});
  t.after(()=>pinned.close());
  await assert.rejects(limit(join1({'cache-only':true,'allow-inference':true}),deadline),/does not use custom model Tuned a.*now it has mxfp4/);
});

test('a pinned model runs as before, whatever lies in the approvals',async t=>{
  t.after(forgetCustomModels);
  const root=await temp(t),state=join(root,'state'),logs=[],port=await freePort();
  await mkdir(join(state,'models'),{recursive:true,mode:0o700});
  await writeFile(join(state,'models','0'.repeat(64)+'.json'),'{}');
  const server=await startServer({state,bind:host,port,profile:'mxfp4','model-dir':root},{log:l=>logs.push(l)});
  await server.close();
  assert.ok(logs.some(l=>/was changed/.test(l)));
  await assert.rejects(startServer({state,bind:host,port,profile:'0'.repeat(64)},{log(){}}),/was changed/);
  await assert.rejects(startServer({state:join(root,'new'),profile:'nope'},{log(){}}),/Expected model profile/);
  assert.ok(!(await readdir(root)).includes('new'));
  // Its reports have no new fields, also when the part comes from an older site.
  const part=software=>checkPart({kind:partKind,id:'a'.repeat(16),site:0,role:'coordinator',status:'ok',software,gpus:[],links:[]}).software;
  assert.deepEqual(Object.keys(part({version:'1'})),['version','node','modelSha256','headSha256','decoderSha256']);
  assert.equal(part({customModel:'Tuned a',baseModel:'mxfp4'}).customModel,'Tuned a');
});

test('sharing a custom model loads this machine\'s approvals',async t=>{
  t.after(forgetCustomModels);
  const root=await temp(t),state=join(root,'state'),text=manifestText(plain()),id=sha(text);
  await mkdir(state,{mode:0o700});
  await writeFile(join(root,manifestName),text);
  await approve({path:root,state,digest:id},()=>{});
  await assert.rejects(shareFolder({state,'share-model':root},{log(){}}),/approved enrollment/);
  assert.equal(gpuModel(id).name,'Tuned a');
});

test('reports name a custom model and never mix it with its base',()=>{
  const report=software=>({sites:[{role:'coordinator',site:0,software,options:{profile:software.customModel?software.modelSha256:'mxfp4'},gpus:[]}],links:[]});
  const id=sha('m'),found=workloadDifferences(report({modelSha256:gpuModel('mxfp4').sha256}),report({modelSha256:id,customModel:'Tuned a',baseModel:'mxfp4'}));
  assert.equal(found[0],'profile: mxfp4 against Tuned a');
  assert.match(found[1],/^model: /);
  assert.match(describeModel(parseManifest(manifestText(plain()))),/Fine-tune of mxfp4/);
});
