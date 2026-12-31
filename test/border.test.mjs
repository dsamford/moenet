// A border layer between two machines: the route that names it, its memory, the message behind the
// frame, the order on the link, and what must not change for a session without one. The stages
// here are synthetic. The arithmetic is tested by the native self-test.
import test from 'node:test';
import assert from 'node:assert/strict';
import {duplexPair} from 'node:stream';
import {mkdtempSync,rmSync,writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {writeListFile} from '../runtime/wan/private-list-file.mjs';
import {limit} from '../runtime/wan/peer.mjs';
import {reader} from '../runtime/wan/transport.mjs';
import {frames,reportFrame} from '../runtime/wan/run-report.mjs';
import {flashCodec} from '../runtime/wan/flash-codec.mjs';
import {serveFlashHop} from '../runtime/wan/flash-chain.mjs';
import {flashRouted} from '../runtime/wan/flash-model.mjs';
import {nativeWorker} from '../runtime/wan/gpu-native.mjs';
import {flashFilesForSite,flashRoute,flashStageSpec,openStage} from '../runtime/wan/flash-runtime.mjs';
import {borderExtraBytes,expertBytes} from '../runtime/wan/flash-private-plan.mjs';
import {borderWireBytes} from '../runtime/wan/border-cost.mjs';
import {localBorders,localMoves,newPrivateKey,privateListKind,privateSet,validatePrivateRoute} from '../runtime/wan/private-experts.mjs';
import {borderFlags,borderLine,borderMemory,borderMeter,cardBorders,checkBorderLinks,receive,rounded,seal,siteBorders,takeFromWorker,toWorker} from '../runtime/wan/border.mjs';
import {assembleFlash,exactPlanner} from '../tools/flash-auto.mjs';
import {flashDiscovery,receiveFlashAssignment} from '../tools/flash-discovery.mjs';

const model='a'.repeat(64),key=newPrivateKey(),deadline=5000,GiB=2**30,beat=reportFrame(frames.beat);
const gpu=(i,worker={})=>({id:'Vulkan'+i,pci:'0000:0'+(i+1)+':00.0',freeBytes:200*GiB,
  worker:{backend:'hip',arch:'gfx1201',expertIpc:true,expertPoolV1:true,path:'matrix',experts:'int8',...worker}});
const home={id:'home',manifestSha256:model,devices:[{...gpu(0),worker:{backend:'cuda',arch:'sm_120',expertIpc:false}}]};
const site=(id,cards=1,worker)=>({id,manifestSha256:model,devices:Array.from({length:cards},(_,i)=>gpu(i,worker))});
const layers=[['home/Vulkan0',1],['a/Vulkan0',5],['a/Vulkan1',5],['b/Vulkan0',12],['c/Vulkan0',13]];
const ids=[3,7,100,511],set=(layer,list=ids)=>privateSet(key,model,layer,list);
const border={site:'b',from:'Vulkan0',to:'Vulkan1',toSite:'a',layer:12,experts:4,padding:'none',set:set(12)};
const route=(moves=[border],version=2)=>({version,modelSha256:model,layers,moves});
const assembled=(moves,version,more={},sites=[home,site('a',2),site('b'),site('c')])=>assembleFlash({manifestSha256:model,epoch:1,context:32768,relay:true,
  format:'float32',privateExperts:route(moves,version),...more},sites);
const planned=(...args)=>{const r=assembled(...args);return flashRoute(r.snapshot,r.options);};
function list(t,sets,own=key) {
  const dir=mkdtempSync(join(tmpdir(),'moenet-border-')),file=join(dir,'list.json');
  t.after(()=>rmSync(dir,{recursive:true,force:true}));
  writeListFile(file,JSON.stringify({kind:privateListKind,modelSha256:model,key:own,sets}));
  return {MOENET_EXPERT_PRIVATE:file};
}

test('version 2 of a private route names layers between two neighbouring machines, and only those',()=>{
  const ok=(moves,version)=>validatePrivateRoute(route(moves,version),'flash',model);
  const refused=(change,why,version)=>assert.throws(()=>ok([{...border,...change}],version),why);
  ok();
  // Several machines in a row, and helpers on the owner's side of the same layer.
  ok([border,{...border,site:'c',to:'Vulkan0',toSite:'b',layer:24,set:set(24)}]);
  refused({},/invalid set/,1);
  refused({toSite:'b'},/invalid set/);
  refused({toSite:'c',to:'Vulkan0'},/does not lie between/);
  refused({to:'Vulkan0'},/does not lie between/);
  refused({layer:13},/does not lie between/);
  refused({toSite:'nobody'},/outside the route/);
  refused({ids},/invalid set/);
  refused({copies:1},/invalid set/);
  for(const padding of ['full','steps','',null,16]) refused({padding},/invalid set/);
  ok([{...border,padding:'bucket16'}]);
  assert.throws(()=>validatePrivateRoute(route([{site:'a',from:'Vulkan0',to:'Vulkan1',layer:3,experts:1,set:set(3),padding:'none'}],1),'flash',model),/invalid set/);
  refused({experts:481},/invalid set/);
  refused({site:'a',from:'Vulkan0',toSite:'home',to:'Vulkan0',layer:2},/coordinator/);
  assert.throws(()=>ok([border,{...border,set:set(12,[1])}]),/helper twice/);
  assert.throws(()=>ok([],2),/version 2 needs a layer between two machines/);
  assert.throws(()=>ok([],3),/unknown route format/);
  assert.throws(()=>validatePrivateRoute(route(),'nano',model),/unknown route format/);
});

test('the plan charges a border layer to both cards and leaves every other part alone',()=>{
  const plain=planned([],1),both=planned();
  const change=id=>['weightBytes','estimatedVramBytes','spareBytes'].map(k=>
    both.plan.devices.find(d=>d.id===id)[k]-plain.plan.devices.find(d=>d.id===id)[k]);
  const each=both.plan.borders[0].bytes,pair=16*2**20;
  assert.equal(each,4*expertBytes);
  assert.deepEqual(change('b/Vulkan0'),[-each,pair-each,each-pair]);
  assert.deepEqual(change('a/Vulkan1'),[each,pair+each+borderExtraBytes,-each-pair-borderExtraBytes]);
  assert.deepEqual(change('a/Vulkan0'),[0,0,0]);
  assert.deepEqual(both.plan.expertMoves,[]);
  assert.equal('borders' in plain.plan||'borders' in plain.session,false);
  assert.deepEqual(both.session.borders,[{first:1,second:2,layer:12,experts:4,set:border.set,version:1,parts:'whole',products:'float32',
    input:'exact',path:'direct',padding:'none',sameKernel:true}]);
  assert.notEqual(both.session.fingerprint,plain.session.fingerprint);
  // A card without room for the experts of its neighbour ends the plan.
  const small=[home,site('a',2),site('b'),site('c')],d=plain.plan.devices.find(d=>d.id==='a/Vulkan1');
  small[1].devices[1].freeBytes=d.estimatedVramBytes+540*2**20;
  assert.throws(()=>planned(undefined,2,{},small),/Insufficient GPU memory.*a\/Vulkan1/);
  assert.throws(()=>planned(undefined,2,{format:'int8'}),/float32 frames/);
  assert.throws(()=>planned(undefined,2,{format:undefined,formats:{wan:'int8',lan:'float32'}}),/float32 frames/);
  assert.throws(()=>planned(undefined,2,{},[home,site('a',2,{backend:'cuda',arch:'sm_89'}),site('b'),site('c')]),/inexact/);
});

test('both machines need the set, each launch gets exactly its part, and the first one also the file of the layer',t=>{
  const {plan,session}=planned(),env=list(t,[{layer:12,ids}]);
  const local=(id,source=env)=>localBorders(plan,id,'flash',model,{source});
  assert.deepEqual([...local('a')],[[12,ids]]);
  assert.deepEqual([...local('b')],[[12,ids]]);
  assert.equal(local('c',{}).size,0);
  assert.throws(()=>local('a',{}),/no list/);
  assert.throws(()=>local('b',list(t,[{layer:12,ids}],newPrivateKey())),/no set that matches/);
  assert.throws(()=>local('b',{...env,MOENET_EXPERT_PLACEMENT:'x'}),/cannot be combined/);
  assert.equal(localMoves(plan,'a','flash',model,{source:{}}),plan);
  // An expert can't be on a helper of the second machine and on the first machine.
  const near={site:'b',from:'Vulkan0',to:'Vulkan1',layer:12,experts:2,set:set(12,[7,8])};
  const more=[...layers];more.splice(3,1,['b/Vulkan0',6],['b/Vulkan1',6]);
  const r=assembleFlash({manifestSha256:model,epoch:1,context:32768,relay:true,format:'float32',
    privateExperts:{version:2,modelSha256:model,layers:more,moves:[border,near]}},[home,site('a',2),site('b',2),site('c')]);
  assert.throws(()=>localBorders(flashRoute(r.snapshot,r.options).plan,'b','flash',model,{source:list(t,[{layer:12,ids},{layer:12,ids:[7,8]}])}),/share an expert/);

  assert.deepEqual(cardBorders(session,'a/Vulkan0'),{});
  assert.equal(borderFlags(cardBorders(session,'a/Vulkan1')),32);
  assert.equal(borderFlags(cardBorders(session,'b/Vulkan0')),64);
  assert.equal(borderLine(session,session.borders[0],17,ids),'moenet-border-v1 '+model+' '+session.fingerprint+' 12 17 none 3,7,100,511');
  const manifest={license:'l',spine:'s',mtp:'m',tail:'t',layers:Array.from({length:36},(_,i)=>i+1)};
  assert.deepEqual(flashFilesForSite(manifest,session,1),['l',2,3,4,5,6,7,8,9,10,11,12]);
  assert.deepEqual(flashFilesForSite(manifest,session,2),['l',12,13,14,15,16,17,18,19,20,21,22,23]);
});

test('a negotiated window joins only cards with no border traffic',t=>{
  const {session,plan}=planned([border],2,{rows:16,pipeline:128,prefill:1});
  assert.equal(session.prefill,1);
  assert.equal(session.borders.length,1);
  assert.equal(session.pipeline,128);
  const manifest={layers:flashRouted.map((routed,i)=>({routed,file:i+'.gguf'}))};
  const settings=list(t,[{layer:12,ids}]),saved=process.env.MOENET_EXPERT_PRIVATE;
  process.env.MOENET_EXPERT_PRIVATE=settings.MOENET_EXPERT_PRIVATE;
  try {
    for(const [siteName,cards] of [['a',2],['b',1]]) {
      const workers=site(siteName,cards).devices.map(({id,pci,worker},index)=>({id,pci,index,...worker,borderV1:true}));
      for(const d of plan.devices.filter(d=>d.site===siteName)) {
        const {env}=flashStageSpec(plan,session,{...d,ipcBytes:0},workers,manifest,'.',2,d.budgetBytes);
        const participating=d.id!=='a/Vulkan0';
        assert.equal(Boolean(env.MNB_BORDER_FIRST||env.MNB_BORDER_SECOND),participating);
        assert.equal(env.MOENET_GPU_JOIN_ROWS,participating?undefined:'1024');
      }
    }
  } finally {
    if(saved===undefined) delete process.env.MOENET_EXPERT_PRIVATE;
    else process.env.MOENET_EXPERT_PRIVATE=saved;
  }
});

test('a session without a border keeps its fingerprint and its bytes',()=>{
  // From the version before border layers.
  assert.equal(planned([],1).session.fingerprint,'9c22076250d940a07d4c4285b5250834155abee64a2f9f96005eec4300e9f2b9');
  assert.equal(planned([{site:'a',from:'Vulkan0',to:'Vulkan1',layer:3,experts:64,set:'b'.repeat(64)}],1).session.fingerprint,'375a25d03f45a0ecafb987d733c53fd6ac89742aab99b95db0e03e1dd9fa6b1d');
});

test('the worker has to confirm exactly the approved parts',()=>{
  const {session}=planned(),first={first:session.borders[0]},second={second:session.borders[0]},block=()=>17;
  const line=(o={})=>{const v={layer:12,block:17,experts:4,payload:400,weights:480,scratch:20,host:30,...o};
    return 'MOENET_BORDER FIRST LAYER '+v.layer+' BLOCK '+v.block+' EXPERTS '+v.experts+' PAYLOAD '+v.payload+' WEIGHTS '+v.weights+' SCRATCH '+v.scratch+' HOST '+v.host;};
  assert.deepEqual(borderMemory([line()],first,100,block),{weights:480,scratch:20,host:30});
  assert.equal(borderMemory(['MOENET_BORDER SECOND LAYER 12 BLOCK 17 EXPERTS 4'],second,100,block),undefined);
  assert.equal(borderMemory([],{},100,block),undefined);
  for(const o of [{layer:11},{block:16},{experts:5}]) assert.throws(()=>borderMemory([line(o)],first,100,block),/another part/);
  for(const o of [{payload:300},{weights:399},{scratch:2**25}]) assert.throws(()=>borderMemory([line(o)],first,100,block),/other memory/);
  assert.throws(()=>borderMemory([],first,100,block),/other parts/);
  assert.throws(()=>borderMemory([line()],{},100,block),/other parts/);
  assert.throws(()=>borderMemory([line()],second,100,block),/another part/);
});

test('a border session never starts without its direct link',()=>{
  const {session}=planned(),hops=[{from:'a',to:'b',mode:'direct',format:'float32'},{from:'b',to:'c',mode:'relay',reason:'x'}];
  checkBorderLinks(session,hops);
  checkBorderLinks(planned([],1).session,[]);
  for(const bad of [{mode:'relay',reason:'probe-failed'},{format:'int8'},{to:'c'}])
    assert.throws(()=>checkBorderLinks(session,[{...hops[0],...bad},hops[1]]),/no direct link, so this session stops before the first batch/);
  assert.throws(()=>checkBorderLinks(session,[]),/no direct link/);
});

// What a native worker writes behind a frame
function native(number,pos,rows,products,fill=.5,layer=12,padding='none') {
  const m=Buffer.alloc(borderWireBytes({model:'flash',rows,path:'direct',padding},products));
  m.write('MBL1');m.writeUInt32LE(m.length-48,4);m.writeUInt32LE(number,8);m.writeUInt32LE(pos,12);
  m[16]=rows;m[17]=10;m.writeUInt16LE(layer,18);m.writeUInt16LE(products,20);
  for(let at=48;at<m.length;at+=4) m.writeFloatLE(fill,at);
  return m;
}
const from=bytes=>{const [a,b]=duplexPair();a.end(bytes);return reader(b,true);};

test('messages carry request, batch and route on the link and none of them to a worker',async()=>{
  const {session}=planned(),b=session.borders[0],info={seq:9,pos:40,rows:4};
  for(const n of [0,1,39,40]) {
    const {message,products}=await takeFromWorker(from(native(1234,40,4,n)),b,'flash',1234,info);
    assert.equal(products,n);
    const wire=Buffer.from(seal(Buffer.from(message),session,1,info));
    const got=await receive(from(Buffer.concat([beat,wire,Buffer.from('next')])),b,'flash',session,1,info);
    assert.deepEqual(got.message,wire);
    assert.deepEqual(toWorker(got.message,77),native(77,40,4,n));
  }
  const wire=seal(native(1234,40,4,10),session,1,info),broken=change=>{const m=Buffer.from(wire);change(m);return receive(from(m),b,'flash',session,1,info);};
  await assert.rejects(broken(m=>m.write('MSG1')),/no message/);
  await assert.rejects(broken(m=>m.writeUInt32LE(2**30,4)),/wrong length/);
  await assert.rejects(broken(m=>m.writeUInt32LE(10,8)),/another request, batch or route/);
  await assert.rejects(broken(m=>m.writeUInt32LE(41,12)),/another batch/);
  await assert.rejects(broken(m=>{m[16]=3;}),/another batch/);
  await assert.rejects(broken(m=>m.writeUInt16LE(13,18)),/another batch/);
  await assert.rejects(broken(m=>m.writeUInt16LE(11,20)),/wrong length/);
  await assert.rejects(broken(m=>{m[23]=1;}),/another batch/);
  await assert.rejects(broken(m=>m.writeUInt32LE(2,24)),/another request, batch or route/);
  await assert.rejects(broken(m=>{m[47]^=1;}),/another request, batch or route/);
  await assert.rejects(receive(from(wire.subarray(0,500)),b,'flash',session,1,info),/EOF/);
  await assert.rejects(takeFromWorker(from(wire),b,'flash',9,info),/another batch/);
  assert.deepEqual([0,7,1234567,98.76].map(rounded),[0,7,1200000,99]);
});

// Every site of a complete chain, with real links and frames
const batches=[[0,8],[8,8],[16,3],[19,4],[20,4],[22,4]],products=[80,13,0,40,1,7];
function frame(seq,pos,rows,tail=false,value=seq) {
  const b=Buffer.alloc(flashCodec.wireSize(rows,tail,'float32'));
  b.write('MSG1');b.writeUInt32LE(seq,4);b.writeUInt32LE(3,8);b.writeUInt32LE(pos*65536+rows,12);
  new Float32Array(b.buffer,16).fill(value);
  return b;
}
function pair(t) {
  const sockets=duplexPair({allowHalfOpen:true});
  for(const [i,s] of sockets.entries()) {s.on('error',()=>{});s.once('close',()=>sockets[1-i].destroy());t.after(()=>s.destroy());}
  return sockets;
}
function chain(t,session,edges,{late=0,change=m=>m}={}) {
  const [decoder,pipe]=pair(t),links=[{relays:[]}],seen=[],owners=[],order=[];
  for(let i=1;i<session.sites.length;i++) {
    const [socket,up]=pair(t);
    links.push({up,readUp:reader(up,true),promptTokens:19});
    links[0].relays.push({socket,read:reader(socket,true),format:'float32'});
  }
  for(const i of edges) {
    const [tx,rx]=pair(t);
    Object.assign(links[0].relays[i-1],{direct:true,directFormat:'float32'});
    links[i].after={socket:tx,read:reader(tx,true),format:'float32'};
    links[i+1].before={socket:rx,read:reader(rx,true),format:'float32'};
  }
  const stages=session.sites.map((s,index)=>s.cards.map(({id,first,last},i)=>({id,async forward(data,info) {
    const {seq,pos,rows}=info,sides=siteBorders(session,index);
    if(sides.second&&!i) {
      order.push('frame '+seq);
      const {message}=await info.border;
      order.push('message '+seq);
      seen.push(toWorker(Buffer.from(message),seq));owners.push(index);
    }
    if(sides.first&&i===s.cards.length-1) info.borderOut=(async()=>{
      if(late) await new Promise(r=>setTimeout(r,late));
      const {layer,padding}=sides.first;
      return {message:change(native(seq,pos,rows,products[seq-1],.5,layer,padding),seq,index),products:products[seq-1]};
    })();
    return frame(seq,pos,rows,last===36,seq+last);
  }})));
  return {decoder,links,seen,owners,order,run:()=>links.map((l,i)=>serveFlashHop({...session,format:'float32'},i,l,stages[i],{pipe:i?undefined:pipe,timeout:deadline}))};
}
async function whole(t,session,edges,options) {
  const c=chain(t,session,edges,options),workers=c.run(),read=reader(c.decoder,true),got=[];
  const replies=(async()=>{
    c.decoder.end(Buffer.concat(batches.map(([pos,n],i)=>frame(i+1,pos,n))));
    for(const [i,[pos,n]] of batches.entries()) got.push(await read(frame(i+1,pos,n,true).length));
  })();
  const results=await limit(Promise.all([...workers,replies]),deadline);
  return {...c,got,results};
}

test('the message follows its frame in order, reaches the owner whole and stays out of the shared totals',async t=>{
  const {session}=planned(),plain=await whole(t,planned([],1).session,[1,2]);
  for(const late of [0,20]) {
    const {seen,order,got,results}=await whole(t,session,[1,2],{late});
    assert.deepEqual(seen,batches.map(([pos,n],i)=>native(i+1,pos,n,products[i])));
    assert.deepEqual(order.filter(l=>l.startsWith('message')),batches.map((_,i)=>'message '+(i+1)));
    // The owner starts with the frame, before the message is here.
    for(const i of batches.keys()) assert.ok(order.indexOf('frame '+(i+1))<order.indexOf('message '+(i+1)));
    assert.deepEqual(got,plain.got);
    assert.deepEqual(results.slice(0,4).map(r=>r.wire),plain.results.slice(0,4).map(r=>r.wire));
    const size=([,rows],i)=>borderWireBytes({model:'flash',rows,path:'direct'},products[i]),sum=a=>a.reduce((x,y)=>x+y,0);
    const exact={prefill:{batches:3,empty:1,bytes:sum(batches.slice(0,3).map(size))},decode:{batches:3,empty:0,bytes:sum(batches.slice(3).map((b,i)=>size(b,i+3)))}};
    for(const [i,side] of [[1,'first'],[2,'second']]) {
      const meter=borderMeter(session.borders[0],side,3-i);
      for(const [j,b] of batches.entries()) meter.add(j<3?'prefill':'decode',{message:Buffer.alloc(size(b,j)),products:products[j]});
      assert.deepEqual(meter.phases,exact);
      // Only rounded totals leave the function.
      assert.deepEqual(results[i].borders,meter.shared());
      assert.deepEqual(results[i].borders[0],{layer:12,side,peer:3-i,phase:'prefill',batches:3,emptyPercent:33,bytes:rounded(exact.prefill.bytes)});
    }
    assert.equal('borders' in results[0]||'borders' in results[3],false);
  }
});

test('two borders in a row, the middle machine has both parts',()=>{
  const {session}=planned([border,{...border,site:'c',to:'Vulkan0',toSite:'b',layer:24,set:set(24)}]);
  assert.deepEqual(session.borders.map(b=>[b.first,b.second,b.layer]),[[1,2,12],[2,3,24]]);
  assert.deepEqual(cardBorders(session,'b/Vulkan0'),{first:session.borders[1],second:session.borders[0]});
  assert.equal(borderFlags(cardBorders(session,'b/Vulkan0')),96);
});

// Machine b owns layer 12 together with a, and holds experts of c's layer 24.
const row=(more={})=>[{...border,...more},{...border,...more,site:'c',to:'Vulkan0',toSite:'b',layer:24,set:set(24)}];

test('without another choice the messages are padded, and that is part of the route',()=>{
  const {padding,...open}=border,sessions=[[open],[{...open,padding:'bucket16'}],[border]].map(m=>planned(m).session);
  assert.equal(padding,'none');
  assert.deepEqual(sessions.map(s=>s.borders[0].padding),['bucket16','bucket16','none']);
  assert.equal(sessions[0].fingerprint,sessions[1].fingerprint);
  assert.notEqual(sessions[0].fingerprint,sessions[2].fingerprint);
  assert.match(borderLine(sessions[0],sessions[0].borders[0],15,ids),/ 12 15 bucket16 3,7,100,511$/);
});

test('the middle machine of two borders takes one message and sends the other in every batch',async t=>{
  const plain=await whole(t,planned([],1).session,[1,2]);
  for(const padding of ['none','bucket16']) for(const late of [0,20]) {
    const {session}=planned(row({padding})),{seen,owners,order,got,results}=await whole(t,session,[1,2],{late});
    for(const [site,layer] of [[2,12],[3,24]])
      assert.deepEqual(seen.filter((_,i)=>owners[i]===site),batches.map(([pos,n],i)=>native(i+1,pos,n,products[i],.5,layer,padding)));
    assert.equal(order.filter(l=>l.startsWith('message')).length,2*batches.length);
    assert.deepEqual(got,plain.got);
    assert.deepEqual(results.slice(0,4).map(r=>r.wire),plain.results.slice(0,4).map(r=>r.wire));
    assert.deepEqual(results.slice(0,4).map(r=>(r.borders??[]).map(b=>[b.layer,b.side,b.peer,b.phase].join(' '))),[[],
      ['12 first 2 prefill','12 first 2 decode'],['12 second 1 prefill','12 second 1 decode','24 first 3 prefill','24 first 3 decode'],
      ['24 second 2 prefill','24 second 2 decode']]);
  }
});

test('with two borders a fault at either one ends the whole session',async t=>{
  const {session}=planned(row({padding:'bucket16'}));
  for(const edges of [[1],[2]]) {
    const c=chain(t,session,edges),all=Promise.allSettled(c.run());
    c.decoder.end(frame(1,0,1));
    const results=await limit(all,deadline),blind=edges[0]===1?[2,3]:[1,2];
    for(const i of blind) assert.match(results[i].reason.message,/no direct link. Nothing was sent/);
    assert.deepEqual(c.seen,[]);
  }
  // The second batch is damaged. A message for the other border, of the batch before, or of another length.
  for(const site of [1,2]) for(const [what,damage] of [
    ['the other border',m=>{m.writeUInt16LE(site===1?24:12,18);return m;}],
    ['another position',m=>{m.writeUInt32LE(0,12);return m;}],
    ['one bucket less',m=>{const b=Buffer.from(m.subarray(0,m.length-6144));b.writeUInt32LE(b.length-48,4);return b;}],
  ]) {
    const c=chain(t,session,[1,2],{change:(m,seq,index)=>seq===2&&index===site?damage(m):m}),all=Promise.allSettled(c.run());
    c.decoder.end(Buffer.concat(batches.map(([pos,n],i)=>frame(i+1,pos,n))));
    const results=await limit(all,deadline);
    assert.ok(results.every(r=>r.status==='rejected'),what+' from '+site);
    assert.ok(c.seen.filter((_,i)=>c.owners[i]===site+1).length<=1,what+' reached the owner');
  }
});

test('a missing link stops both machines before a frame, a damaged message the whole session',async t=>{
  const {session}=planned();
  const none=chain(t,session,[2]),results=Promise.allSettled(none.run());
  none.decoder.end(frame(1,0,1));
  for(const i of [1,2]) assert.match((await limit(results,deadline))[i].reason.message,/no direct link. Nothing was sent/);
  assert.deepEqual(none.seen,[]);
  for(const change of [m=>{m.writeUInt32LE(99,12);return m;},m=>m.subarray(0,300)]) {
    const c=chain(t,session,[1,2],{change}),all=Promise.allSettled(c.run());
    c.decoder.write(frame(1,0,8));
    setTimeout(()=>c.links[1].after.socket.end(),100);
    assert.ok((await limit(all,deadline)).every(r=>r.status==='rejected'));
    assert.deepEqual(c.seen,[]);
  }
});

test('only a route with a border asks sites for it, and a card without it is refused before the assignment',async t=>{
  const run=async(moves,version,borders,limit=2048)=>{
    const asked=[],last=new Map(),io={beat:Buffer.alloc(16),log:()=>{},busy:()=>false};
    const server=flashDiscovery({...io,pipelineLimit:async()=>128,offerWindow:()=>({v:1,rows:2048}),put:async(s,m)=>last.set(s,m),get:async s=>{
      const m=last.get(s);asked.push(m);
      return m.op==='refresh'?{inventory:s.inventory,prices:1,pools:1,exact:m.exact,prefill:{v:1,rows:limit},...(borders&&{borders:borders[s.inventory.id]})}:{accepted:m.fingerprint};
    }});
    const pending=[site('a',2),site('b'),site('c')].map(inventory=>{
      const [a,b]=duplexPair();t.after(()=>{a.destroy();b.destroy();});
      a.inventory=inventory;
      return server.offer(a,a,{id:inventory.id,inventory,pools:1,exact:exactPlanner,privateExperts:1});
    });
    pending.forEach(p=>p.catch(()=>{}));
    try {
      const chosen=await server.assign({context:32768,epoch:1,rows:16,format:'float32',privateExperts:route(moves,version)},{decoderBin:'stand-in'},home,{});
      assert.equal(chosen.session.prefill,1);
      assert.equal(chosen.session.pipeline,128);
      assert.equal(typeof chosen.onPhaseSample,version===2?'function':'undefined');
    }
    finally {asked.sort((x,y)=>x.op<y.op?1:-1);}
    return asked;
  };
  const all={a:['Vulkan0','Vulkan1'],b:['Vulkan0'],c:[]};
  assert.ok((await run([border],2,all)).filter(m=>m.op==='refresh').every(m=>m.borders===1&&m.prefill===1));
  assert.ok((await run([],1)).every(m=>!('borders' in m)));
  await assert.rejects(run([border],2),/cannot share a layer with another machine/);
  await assert.rejects(run([border],2,all,16),/Insufficient prefill queue memory at required Flash site/);
  await assert.rejects(run([border],2,{...all,a:['Vulkan0']}),/a\/Vulkan1 cannot share/);
});

test('a site names its border cards only when asked',async t=>{
  const lab=site('a',2),workers=lab.devices.map((d,i)=>({id:d.id,pci:d.pci,...d.worker,expertAdmissionV2:true,...(i&&{borderV1:true})}));
  const answers=async more=>{
    const [socket,b]=duplexPair(),sent=[],queue=[{offered:true},{op:'refresh',prices:1,pools:1,exact:exactPlanner,...more},{op:'stop'}];
    t.after(()=>{socket.destroy();b.destroy();});
    await assert.rejects(receiveFlashAssignment({beat:Buffer.alloc(16),log:()=>{},config:{site:'a',coordinator:false,manifestSha256:model,peerLinks:true},id:'w',
      inventory:lab,probe:async()=>({snapshot:lab,workers}),state:import.meta.filename+'.unused',socket,read:socket,pricer:()=>undefined,
      put:async(_,m)=>{sent.push(m);},get:async()=>queue.shift()}),/Expected Flash placement/);
    return sent;
  };
  const [plain,asked]=[await answers({}),await answers({borders:1})];
  assert.equal('borders' in plain[1]||JSON.stringify(plain).includes('order'),false);
  assert.deepEqual(asked[1],{...plain[1],borders:['Vulkan1']});
  assert.deepEqual(asked[0],plain[0]);
  const both=await answers({borders:1,prefill:1});
  assert.deepEqual(both[1].borders,['Vulkan1']);
  assert.equal(both[1].prefill.v,1);
});

// A worker with both parts, as the middle machine has it. It keeps the native worker's own rules: its own
// rising number in frame and message, and zeros for what only the launcher knows.
const middle=`#!${process.execPath}
const {readSync,writeSync}=require('node:fs'),E=JSON.parse(process.env.STANDIN);
console.error('MOENET_GPU_DEVICE Vulkan0 card (native hip 0, path matrix)');
for(const l of E.lines) console.error(l);
console.error('MOENET_GPU_MEMORY WEIGHTS 1 STATE 8 SCRATCH 1 HOST 1');
const ready=Buffer.alloc(24);
ready.write('RDG4');[12,32768,7<<16|96,8].forEach((v,i)=>ready.writeUInt32LE(v,4+4*i));
function write(b) {for(let n=0;n<b.length;) n+=writeSync(1,b,n);}
write(ready);
function read(n,inside=true) {
  const b=Buffer.alloc(n);
  for(let at=0;at<n;) {const k=readSync(0,b,at,n-at);if(!k) process.exit(at||inside?1:0);at+=k;}
  return b;
}
for(let last=0;;) {
  const h=read(16,false),rows=h.readUInt32LE(12)&65535,body=read(E.width*rows),m=read(48),rest=read(m.readUInt32LE(4));
  const seq=h.readUInt32LE(4);
  if(seq<=last||m.readUInt32LE(8)!==seq||m.subarray(24,48).some(v=>v)||m.readUInt16LE(18)!==12) {console.error('wrong message');process.exit(1);}
  last=seq;
  write(Buffer.concat([h,body]));
  const out=Buffer.concat([m,rest]);out.writeUInt16LE(24,18);
  write(out);
}`;
test('a stage hands the message to its worker behind the frame, and takes the one for the next machine',
  {skip:process.platform==='win32',timeout:20000},async t=>{
  const bin=mkdtempSync(join(tmpdir(),'moenet-border-stage-'));
  t.after(()=>rmSync(bin,{recursive:true,force:true}));
  writeFileSync(join(bin,nativeWorker()),middle,{mode:0o755});
  const {session,plan}=planned([border,{...border,site:'c',to:'Vulkan0',toSite:'b',layer:24,experts:2,set:set(24,[1,2])}]);
  const d=plan.devices.find(d=>d.id==='b/Vulkan0'),[near,next]=session.borders,width=flashCodec.wireSize(8,false,'float32')/8-2;
  const lines=(experts=2)=>['MOENET_BORDER FIRST LAYER 24 BLOCK '+flashRouted[23]+' EXPERTS '+experts+' PAYLOAD '+experts*expertBytes+' WEIGHTS '+experts*expertBytes+' SCRATCH 9 HOST 9',
    'MOENET_BORDER SECOND LAYER 12 BLOCK '+flashRouted[11]+' EXPERTS 4'];
  const open=lines=>openStage(bin,{args:[],blocks:[flashRouted[11]],env:{...process.env,STANDIN:JSON.stringify({lines,width})},
    w:{id:'Vulkan0',backend:'hip',index:0,path:'matrix'}},session,{...d,budgetBytes:1e12});
  await assert.rejects(open(lines(3)),/another part than approved/);
  await assert.rejects(open(lines().slice(1)),/other parts than approved/);
  const stage=await open(lines());
  t.after(()=>stage.close());
  assert.deepEqual(stage.memory.border,{weights:2*expertBytes,scratch:9,host:9});
  // The native number goes on in the second session. The one on the link starts again.
  for(const count of [3,2]) {
    stage.begin();
    for(let seq=1;seq<=count;seq++) {
      const pos=(seq-1)*8,info={seq,pos,rows:8},sent=frame(seq,pos,8),wire=seal(native(5,pos,8,seq),session,1,info);
      info.border=Promise.resolve({message:Buffer.from(wire)});
      const out=await stage.forward(Buffer.from(sent),info);
      assert.deepEqual(out,sent);
      const {message,products}=await info.borderOut;
      assert.equal(products,seq);
      const expected=Buffer.from(wire);expected.writeUInt16LE(24,18);
      assert.deepEqual(seal(message,session,1,info),expected);
    }
  }
  // A message that never comes ends the batch, and the worker with it.
  const info={seq:3,pos:16,rows:1,border:Promise.reject(Error('the link ended'))};
  await assert.rejects(stage.forward(frame(3,16,1),info),/the link ended/);
  assert.equal(await stage.close(),1);
});
