// Fixed expert sets that only their own machine knows. Made-up machines, no card.
import test from 'node:test';
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {chmod,mkdtemp,rm} from 'node:fs/promises';
import {writeListFile} from '../runtime/wan/private-list-file.mjs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {duplexPair} from 'node:stream';
import {flashRouted} from '../runtime/wan/flash-model.mjs';
import {expertMatrixBytes,flashPins} from '../runtime/wan/flash-expert-pins.mjs';
import {flashRoute,flashStageSpec} from '../runtime/wan/flash-runtime.mjs';
import {planFlash} from '../runtime/wan/flash-placement.mjs';
import {planPrivateFlash} from '../runtime/wan/flash-private-plan.mjs';
import {fillPrivate,localMoves,newPrivateKey,parsePrivateList,privateListKind,privateSet,publicMoves,readPrivateList,sharesCounts,validatePrivateRoute} from '../runtime/wan/private-experts.mjs';
import {assembleFlash,sanitizeFlashProbe,validateFlashAssignment} from '../tools/flash-auto.mjs';
import {privateEntries} from '../tools/private-experts.mjs';
import {flashDiscovery,receiveFlashAssignment} from '../tools/flash-discovery.mjs';

const GiB=2**30,sha='a'.repeat(64),key='5c'.repeat(32),one=2*expertMatrixBytes;
const card=(i,backend,arch,free,bus)=>({id:'Vulkan'+i,pci:'0000:0'+bus+':00.0',freeBytes:Math.floor(free*GiB),totalBytes:Math.floor(free*GiB),
  worker:{backend,arch,expertIpc:true,experts:'int8',path:'matrix',expertPoolV1:true}});
// Card 0 has no room for five whole layers.
const probes=(arc=31,first=31.45)=>[{id:'windows',devices:[{...card(0,'cuda','sm_120',31,1),worker:{backend:'cuda',arch:'sm_120',expertIpc:false}}]},
  {id:'lab',devices:[0,1,2,3,4,5].map(i=>card(i,'hip','gfx1201',i?40:first,i+1)).concat(card(6,'sycl','intel_gpu_bmg_g31',arc,7),card(7,'cuda','sm_89',23,8))}];
const layers=[['windows/Vulkan0',2],['lab/Vulkan0',5],['lab/Vulkan1',4],['lab/Vulkan2',5],['lab/Vulkan3',5],['lab/Vulkan4',5],['lab/Vulkan5',4],['lab/Vulkan6',3],['lab/Vulkan7',3]];
const pick=(n,from,step=1)=>Array.from({length:n},(_,i)=>from+i*step);
const entry=(from,to,layer,ids)=>({ids,m:{site:'lab',from:'Vulkan'+from,to:'Vulkan'+to,layer,experts:ids.length,set:privateSet(key,sha,layer,ids)}});
// Two layers of one owner, one of them on two helpers. The Arc card serves two owners.
const all=[entry(0,6,3,pick(20,0,3)),entry(0,6,7,pick(30,1,2)),entry(0,2,7,pick(8,100)),entry(1,6,11,pick(16,200))];
const record=(entries=all,more={})=>({version:1,modelSha256:sha,inexact:true,layers,moves:entries.map(e=>e.m),...more});
const list=(entries=all,more={})=>({kind:privateListKind,modelSha256:sha,key,sets:entries.map(e=>({layer:e.m.layer,ids:e.ids})),...more});
const trial=(privateExperts=record(),more={})=>({context:32768,epoch:1,manifestSha256:sha,relay:true,privateExperts,...more});
const route=(p,...free)=>{const {snapshot,options}=assembleFlash(trial(p),probes(...free));return {snapshot,options,...flashRoute(snapshot,options)};};
const workers=()=>probes()[1].devices.map((d,i)=>({id:d.id,index:i,slots:String(i),path:'matrix',pci:d.pci,...d.worker,expertAdmissionV2:true}));
const config={coordinator:false,site:'lab'};

async function listFile(t,value=list()) {
  const dir=await mkdtemp(join(tmpdir(),'moenet-private-')),file=join(dir,'list.json');
  t.after(()=>rm(dir,{recursive:true,force:true}));
  writeListFile(file,typeof value==='string'?value:JSON.stringify(value));
  return file;
}
function environment(t,values) {
  const before=Object.keys(values).map(k=>[k,process.env[k]]);
  const set=(k,v)=>{if(v===undefined) delete process.env[k];else process.env[k]=v;};
  for(const [k,v] of Object.entries(values)) set(k,v);
  t.after(()=>before.forEach(([k,v])=>set(k,v)));
}

test('a set is a keyed digest of its model, layer and numbers',()=>{
  const {m,ids}=all[0];
  assert.match(m.set,/^[a-f0-9]{64}$/);
  assert.equal(privateSet(key,sha,3,ids),m.set);
  for(const other of [privateSet(newPrivateKey(),sha,3,ids),privateSet(key,'b'.repeat(64),3,ids),privateSet(key,sha,4,ids),privateSet(key,sha,3,ids.slice(1))])
    assert.notEqual(other,m.set);
  for(const wrong of [[],[2,1],[1,1],[512],[-1],[0.5]]) assert.throws(()=>privateSet(key,sha,3,wrong),/ascending/);
  assert.throws(()=>privateSet('short',sha,3,ids),/key/);
});

test('an incomplete or impossible private route is refused, and so are open numbers',()=>{
  const e=all[0].m,bad=(m,why)=>assert.throws(()=>validatePrivateRoute(record([{m:{...e,...m}}]),'flash',sha),why);
  assert.equal(validatePrivateRoute(record(),'flash',sha).moves.length,4);
  bad({ids:all[0].ids},/invalid set/);
  bad({firstExpert:492},/invalid set/);
  bad({usage:3},/invalid set/);
  bad({to:e.from},/invalid set/);
  bad({site:'windows'},/outside the route/);
  bad({to:'Vulkan9'},/outside the route/);
  bad({layer:8},/does not own/);
  bad({experts:0},/invalid set/);
  bad({experts:481},/invalid set/);
  bad({set:'suffix'},/invalid set/);
  assert.throws(()=>validatePrivateRoute(record([all[0],all[0]]),'flash',sha),/helper twice/);
  assert.throws(()=>validatePrivateRoute(record([all[0],{m:{...all[3].m,set:e.set}}]),'flash',sha),/named twice/);
  assert.throws(()=>validatePrivateRoute(record([{m:{...all[1].m,experts:300}},{m:{...all[2].m,experts:212}}]),'flash',sha),/keeps too few/);
  assert.throws(()=>validatePrivateRoute(record(),'flash','b'.repeat(64)),/another model/);
  assert.throws(()=>validatePrivateRoute(record(all,{layers:layers.slice(1)}),'flash',sha),/add up to 34/);
  assert.throws(()=>validatePrivateRoute(record(all,{version:2}),'flash',sha),/version 2 needs a layer between two machines/);
  assert.throws(()=>validatePrivateRoute(record(all,{version:3}),'flash',sha),/unknown route/);
  assert.throws(()=>validatePrivateRoute(record(all,{path:'/x'}),'flash',sha),/unknown route/);
  assert.throws(()=>assembleFlash(trial(record(),{expertPlan:{}}),probes()),/Remove the resident/);
});

test('the list file must be private, complete and for this model',async t=>{
  const file=await listFile(t),sets=readPrivateList(file,'flash',sha);
  assert.deepEqual(sets.get(all[1].m.set),{layer:7,ids:all[1].ids});
  if(process.platform!=='win32') {
    await chmod(file,0o640);
    assert.throws(()=>readPrivateList(file,'flash',sha),/chmod 600/);
  }
  assert.throws(()=>readPrivateList(undefined,'flash',sha),/MOENET_EXPERT_PRIVATE/);
  assert.throws(()=>readPrivateList(file+'x','flash',sha),/missing/);
  // The parser of the language would quote the text around the mistake.
  const broken=await listFile(t,'{"key":"'+key+'",457');
  assert.throws(()=>readPrivateList(broken,'flash',sha),e=>/not valid JSON/.test(e.message)&&!e.message.includes('457')&&!e.message.includes(key)&&!e.cause);
  assert.throws(()=>parsePrivateList(list(),'flash','b'.repeat(64)),/another model/);
  assert.throws(()=>parsePrivateList(list(all,{key:'x'}),'flash',sha),/unknown format/);
  assert.throws(()=>parsePrivateList({...list(),sets:[{layer:37,ids:[1]}]},'flash',sha),/invalid set/);
  assert.equal(parsePrivateList({...list(),sets:[{layer:28,ids:[1]}]},'nano',sha).size,1);
  assert.throws(()=>parsePrivateList({...list(),sets:[{layer:29,ids:[1]}]},'nano',sha),/invalid set/);
});

test('the tool turns a list of one owner into a private list and entries without numbers',()=>{
  const text=lines=>['model '+sha,'route '+'e'.repeat(64),'# block backend/pci experts',...lines].join('\n')+'\n',cards=new Map([['sycl/0000:07:00.0','Vulkan6'],['hip/0000:03:00.0','Vulkan2']]);
  const lines=[['sycl/0000:07:00.0',all[1]],['hip/0000:03:00.0',all[2]]].map(([where,e])=>flashRouted[6]+' '+where+' '+e.ids.join(','));
  const options={model:'flash',site:'lab',owner:'Vulkan0',cards},first=privateEntries(text(lines.slice(0,1)),options),both=privateEntries(text(lines),{...options,old:first.file});
  assert.deepEqual(both.moves.map(({set,...m})=>m),[all[1],all[2]].map(({m:{set,...m}})=>m));
  assert.equal(both.file.key,first.file.key);
  assert.equal(both.file.sets.length,2);
  assert.notEqual(privateEntries(text(lines),options).file.key,first.file.key);
  const sets=parsePrivateList(both.file,'flash',sha);
  assert.deepEqual(both.moves.map(m=>sets.get(m.set).ids),[all[1].ids,all[2].ids]);
  assert.equal(JSON.stringify(both.moves).includes('ids'),false);
  assert.throws(()=>privateEntries(text(lines),{...options,cards:new Map()}),/--card sycl/);
  assert.throws(()=>privateEntries(text(['0 '+lines[0].split(' ').slice(1).join(' ')]),options),/without experts/);
  assert.throws(()=>privateEntries(text(lines),{...options,old:{...first.file,modelSha256:'b'.repeat(64)}}),/another model/);
});

test('numbers are filled in only on the machine that owns the set',()=>{
  const {plan}=route(),sets=parsePrivateList(list(),'flash',sha),before=JSON.stringify(plan),filled=fillPrivate(plan,'lab',sets);
  assert.deepEqual(filled.expertMoves.map(m=>m.ids),all.map(e=>e.ids));
  assert.equal(JSON.stringify(plan),before);
  assert.equal(fillPrivate(plan,'other',new Map()).expertMoves.every(m=>!m.ids),true);
  const change=(i,m)=>({...plan,expertMoves:plan.expertMoves.map((x,j)=>i===j?{...x,...m}:x)});
  assert.throws(()=>fillPrivate(plan,'lab',parsePrivateList(list(all.slice(1)),'flash',sha)),/no set that matches layer 3/);
  assert.throws(()=>fillPrivate(plan,'lab',parsePrivateList(list(all,{key:newPrivateKey()}),'flash',sha)),/no set/);
  assert.throws(()=>fillPrivate(change(0,{experts:21}),'lab',sets),/another size/);
  assert.throws(()=>fillPrivate(change(0,{layer:4}),'lab',sets),/no set/);
  assert.throws(()=>fillPrivate(change(0,{ids:[1]}),'lab',sets),/cannot mix/);
  const twice=[all[1],entry(0,2,7,[3,5])],shared=route(record(twice),31,40).plan;
  assert.throws(()=>fillPrivate(shared,'lab',parsePrivateList(list(twice),'flash',sha)),/share an expert/);
});

test('a finished layout counts all memory and keeps the limits of every machine',()=>{
  const {plan,session}=route(),d=(p,i)=>p.devices.find(d=>d.id==='lab/Vulkan'+i),few=record([entry(3,2,20,[1])]),plain=route(few,31,40).plan,ipc=16*2**20;
  assert.deepEqual(plan.layerCounts,layers.map(l=>l[1]));
  assert.deepEqual(plan.expertMoves.map(m=>[m.from,m.to,m.bytes,m.set]),all.map(({m})=>['lab/'+m.from,'lab/'+m.to,m.experts*one,m.set]));
  assert.equal(d(plan,0).weightBytes,d(plain,0).weightBytes-58*one);
  assert.equal(d(plan,0).estimatedVramBytes,d(plain,0).estimatedVramBytes-58*one+2*ipc);
  assert.equal(d(plan,6).weightBytes,d(plain,6).weightBytes+66*one);
  // Two owners, so two sets of buffers.
  assert.equal(d(plan,6).ipcBytes,2*ipc);
  assert.throws(()=>route(few),/Vulkan0 lacks/);
  assert.throws(()=>route(record(),(d(plain,6).estimatedVramBytes+600*2**20)/GiB),/Vulkan6 lacks/);
  assert.throws(()=>route(record(all,{inexact:false})),/require inexact/);
  assert.notEqual(route(record(all.map((e,i)=>i?e:{m:{...e.m,set:'b'.repeat(64)}}))).session.fingerprint,session.fingerprint);
  const swapped=[layers[0],layers[2],layers[1],...layers.slice(3)];
  assert.throws(()=>route(record([entry(3,2,20,[1])],{layers:swapped})),/route order/);
});

test('a site refuses a finished layout beyond what its operator allows or offered',async t=>{
  const {snapshot,options,session}=route(),sent=JSON.parse(JSON.stringify({snapshot,options,fingerprint:session.fingerprint}));
  const file=await listFile(t),source={MOENET_EXPERT_PRIVATE:file},probe=change=>{
    const p=structuredClone(probes()[1]);
    change?.(p.devices);
    return sanitizeFlashProbe({...p,manifestSha256:sha});
  };
  const check=(local,r=sent,s=source)=>validateFlashAssignment(config,local,r,{source:s});
  assert.equal(check(probe()).session.fingerprint,session.fingerprint);
  // Less memory allowed than the layout needs.
  assert.throws(()=>check(probe(ds=>{ds[6].vramLimitBytes=20*GiB;})),/differs from advertised/);
  assert.throws(()=>check(probe(ds=>{ds[6].freeBytes=20*GiB;})),/differs from advertised/);
  // A card that this machine does not offer (any more).
  assert.throws(()=>check(probe(ds=>{ds.splice(6,1);})),/differs from advertised/);
  // The coordinator claims the larger budget in its copy.
  const claimed=structuredClone(sent);
  claimed.snapshot.sites.find(s=>s.id==='lab').devices[6].freeBytes=60*GiB;
  assert.throws(()=>check(probe(),claimed),/differs from advertised/);
  // The coordinator knows the limits of this machine and sends the layout all the same.
  const honest=(change,p=record())=>{
    const local=probe(change),built=assembleFlash(trial(p),[probes()[0],local]);
    return ()=>check(local,{...built,fingerprint:session.fingerprint});
  };
  assert.throws(honest(ds=>{ds[6].vramLimitBytes=20*GiB;}),/lab\/Vulkan6 lacks/);
  assert.throws(honest(ds=>{ds.splice(6,1);}),/names offered cards/);
  assert.throws(honest(ds=>{ds[6].worker={backend:'sycl',arch:'intel_gpu_bmg_g31',expertIpc:false};}),/needs a native INT8 pool/);
  const fewer=structuredClone(sent);
  fewer.snapshot.privateExperts.moves[0].experts--;
  assert.throws(()=>check(probe(),fewer),/fingerprint/);
  const open=structuredClone(sent);
  open.snapshot.privateExperts.moves[0].ids=all[0].ids;
  assert.throws(()=>check(probe(),open),/invalid set/);
  // Without its list, or with the shared kind of list, nothing may load.
  assert.throws(()=>check(probe(),sent,{}),/MOENET_EXPERT_PRIVATE/);
  assert.throws(()=>check(probe(),sent,{...source,MOENET_EXPERT_PLACEMENT:'x'}),/cannot be combined/);
});

test('without its sets the finished layout costs what the ordinary planner says',()=>{
  const fields=['id','firstLayer','lastLayer','blocks','tail','coordinator','weightBytes','stateBytes','attentionLayers','recurrentLayers','scratchBytes','runtimeBytes','budgetBytes','estimatedVramBytes'];
  const only=d=>Object.fromEntries(fields.map(k=>[k,d[k]]));
  for(const settings of [{},{context:4096,rollback:3,mtp:false},{returnHead:false,scratchBytes:2*GiB}]) {
    const sites=probes(40,40),whole=planFlash({sites,...settings}),used=whole.devices.filter(d=>d.site==='lab'),[a,b]=used;
    const move={site:'lab',from:a.deviceId,to:b.deviceId,layer:a.firstLayer,experts:1,set:'d'.repeat(64)};
    const mine=planPrivateFlash({sites,...settings,privateExperts:{version:1,modelSha256:sha,inexact:true,layers:whole.devices.map(d=>[d.id,d.lastLayer-d.firstLayer+1]),moves:[move]}},{manifestSha256:sha});
    const back=mine.devices.map(d=>{
      const own=d.id===a.id?one:d.id===b.id?-one:0;
      return {...d,weightBytes:d.weightBytes+own,estimatedVramBytes:d.estimatedVramBytes+own-(d.ipcBytes??0)};
    });
    assert.deepEqual(back.map(only),whole.devices.map(only));
    for(const k of ['model','weightBytes','availableBytes','context','rollback','mtp','returnHead','scratchBytes']) assert.equal(mine[k],whole[k]);
  }
});

test('a required site cannot be left out of a finished layout',()=>{
  const third={id:'extra',devices:[card(0,'hip','gfx1201',31,1)]};
  assert.throws(()=>{
    const {snapshot,options}=assembleFlash(trial(record(),{include:['extra']}),[...probes(),third]);
    flashRoute(snapshot,options);
  },/leaves out extra/);
  const {snapshot,options}=assembleFlash(trial(),[...probes(),third]);
  assert.equal(flashRoute(snapshot,options).plan.omitted[0].id,'extra/Vulkan0');
});

test('the same experts give the native worker the same admission, private or not',async t=>{
  const {plan,session}=route(),cards=plan.devices.filter(d=>d.site==='lab'),mine=workers(),file=await listFile(t);
  environment(t,{MOENET_EXPERT_PRIVATE:file,MOENET_EXPERT_PLACEMENT:undefined,MOENET_EXPERT_OVERLAP:'1'});
  const spec=(p,i)=>flashStageSpec(p,session,cards[i],mine,flashPins,'local').env;
  // Shared lists come with prices, which don't reach the worker.
  const open={...localMoves(plan,'lab','flash',sha),expertCostMs:plan.devices.map(()=>1)};
  for(const i of [0,1,2,6]) assert.deepEqual(spec(plan,i),spec(open,i));
  assert.match(spec(plan,0).MOENET_EXPERT_ADMISSION,/^moenet-expert-admission-v2 /);
  delete process.env.MOENET_EXPERT_PRIVATE;
  assert.throws(()=>spec(plan,0),/MOENET_EXPERT_PRIVATE/);
});

test('counts stay local with a private list, and reports never carry numbers',()=>{
  assert.equal(sharesCounts({MOENET_EXPERT_SHARE:'1'}),true);
  assert.equal(sharesCounts({}),false);
  assert.equal(sharesCounts({MOENET_EXPERT_SHARE:'1',MOENET_EXPERT_PRIVATE:'x'}),false);
  assert.equal(sharesCounts({MOENET_EXPERT_SHARE:'1',MOENET_EXPERT_PRIVATE:'x',MOENET_EXPERT_SHARE_PRIVATE:'1'}),true);
  const base={site:'lab',from:'a',to:'b',layer:3,experts:2,bytes:9};
  assert.deepEqual(publicMoves([{...base,ids:[4,457]},{...base,firstExpert:510,inexact:true},{...base,set:key}]),
    [{...base,kind:'list',sameKernel:true},{...base,kind:'suffix',sameKernel:false},{...base,kind:'private',sameKernel:true}]);
});

test('flash plan preserves the route fingerprint without printing private set digests',async t=>{
  const {snapshot,options,session,plan}=route();
  const file=await listFile(t,{snapshot,options});
  const cli=fileURLToPath(new URL('../tools/flash-trial.mjs',import.meta.url));
  const output=execFileSync(process.execPath,[cli,'plan',file],{encoding:'utf8'});
  const printed=JSON.parse(output);
  assert.equal(printed.fingerprint,session.fingerprint);
  assert.deepEqual(printed.expertMoves,publicMoves(plan.expertMoves));
  assert.equal(printed.expertMoves.length,all.length);
  for(const {m} of all) assert.ok(!output.includes(m.set));
});

// Real discovery and worker validation. Only transport, probes and files are stand-ins.
for(const old of [false,true]) test('discovery '+(old?'refuses a site that does not know private sets':'sends digests only'),{timeout:15000},async t=>{
  const file=await listFile(t);
  environment(t,{MOENET_EXPERT_PRIVATE:file,MOENET_EXPERT_PLACEMENT:undefined});
  const [a,b]=duplexPair(),queues=new Map([[a,[]],[b,[]]]),waiting=new Map(),sent=[],said=[];
  t.after(()=>{a.destroy();b.destroy();});
  const get=socket=>{
    const m=queues.get(socket).shift();
    return m?Promise.resolve(m):new Promise(resolve=>waiting.set(socket,resolve));
  };
  const put=async(socket,m)=>{
    const to=socket===a?b:a,data=JSON.parse(JSON.stringify(m)),ready=waiting.get(to);
    if(old) delete data.privateExperts;
    sent.push(data);
    if(ready) {waiting.delete(to);ready(data);} else queues.get(to).push(data);
  };
  const io={put,get,beat:Buffer.alloc(16),log:x=>said.push(x)},[windows,lab]=probes().map(p=>({...p,manifestSha256:sha}));
  const server=flashDiscovery({...io,busy:()=>false}),site={...config,manifestSha256:sha,modelDir:'unused'};
  const worker=receiveFlashAssignment({...io,config:site,id:'worker',socket:b,read:b,inventory:sanitizeFlashProbe(lab),probe:async()=>({snapshot:lab,workers:workers()}),state:tmpdir()});
  worker.catch(()=>{});
  const offered=server.offer(a,a,await get(a));
  offered.catch(()=>{});
  await assert.rejects(server.assign(trial(record(),{include:['extra']}),{},windows,{}),/does not include extra/);
  const asked=server.assign({context:32768,epoch:1,privateExperts:record()},{},windows,{});
  if(old) {
    await assert.rejects(asked,/too old for private expert sets/);
    assert.equal(sent.some(m=>m.op==='assign'),false);
    return;
  }
  const {session}=await asked,got=await worker;
  await offered;
  assert.equal(validateFlashAssignment(site,sanitizeFlashProbe(lab),got).session.fingerprint,session.fingerprint);
  const everything=JSON.stringify([sent,said,session,got]);
  for(const secret of [key,...all.map(e=>e.ids.join(','))]) assert.equal(everything.includes(secret),false);
  assert.equal(everything.includes('"ids"'),false);
  assert.equal(everything.includes(all[0].m.set),true);
});
