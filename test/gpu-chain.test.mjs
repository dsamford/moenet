// Sessions with several other machines, relayed through the coordinator. The
// workers here do cheap arithmetic whose result depends on order, position,
// earlier rows and rollback. No model or GPU is needed.
import test from 'node:test';
import {placeholder} from './gpu-placeholder.mjs';
import assert from 'node:assert/strict';
import {mkdtemp,readFile,rm} from 'node:fs/promises';
import {connect,createServer} from 'node:net';
import {once} from 'node:events';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {dialPeer,listenPeers,newPeerSession,readPeerCertificate,temporaryIdentity} from '../runtime/wan/peer-link.mjs';
import {setTimeout as pause} from 'node:timers/promises';
import {gpuHello,helloBytes,verifyGpuHello} from '../runtime/wan/chain-protocol.mjs';
import {connectGpuSite,startGpuListener} from '../runtime/wan/gpu-site.mjs';
import {heldRuns,layerFile,layerIndex} from '../runtime/wan/layer-files.mjs';
import {profiles,routed,segmentRowBytes} from '../runtime/wan/network.mjs';
import {reader} from '../runtime/wan/transport.mjs';
import {siteConfig} from '../tools/gpu-plan.mjs';
import {RunReporter,render,reportFiles} from '../tools/gpu-report.mjs';
import {calculator,frame} from './chain-fakes.mjs';

process.env.MOENET_GPU_TIMING='0';
const index=layerIndex('mxfp4-q8');
const example=async site=>JSON.parse(await readFile(new URL('../examples/gpu-'+site+'.json',import.meta.url),'utf8'));
const [windows,linux]=[await example('windows'),await example('linux')];
const ids=n=>Array.from({length:n},(_,i)=>'Vulkan'+i);

function sites(boxes,layerCounts,{hops,...options}={}) {
  const all=boxes.map(ids),chain=all.length>1?{boxes:all,...(hops&&{hops})}:undefined;
  const make=(site,box)=>siteConfig({...(site==='windows'?windows:linux),profile:'mxfp4-q8',layerFiles:true,layerCounts,linuxDevices:all[(box??1)-1],
    ...(chain&&{chain:{...chain,...(box&&{box})}})},16384,16,{rows:8,draftMode:'adaptive',...options});
  return [make('windows'),...all.map((_,i)=>make('linux',i+1))];
}

async function socketPair(t) {
  const server=createServer().listen(0,'127.0.0.1');
  await once(server,'listening');
  const other=once(server,'connection'),a=connect(server.address().port,'127.0.0.1');
  const [[b]]=await Promise.all([other,once(a,'connect')]);
  server.close();
  for(const s of [a,b]) {s.setNoDelay(true);s.on('error',()=>{});t.after(()=>s.destroy());}
  return [a,b];
}
async function directLink(t,beating) {
  const session=newPeerSession(),[x,y]=['a','b'].map(c=>c.repeat(16)),[A,B]=[x,y].map(id=>temporaryIdentity(session,id));
  const probe=createServer().listen(0,'127.0.0.1');
  await once(probe,'listening');
  const {port}=probe.address();
  await new Promise(r=>probe.close(r));
  const waiting=listenPeers({host:'127.0.0.1',port,identity:B,expected:new Map([[x,readPeerCertificate(A.cert,session,x)]]),beating});
  await pause(30);
  const a=await dialPeer({address:{host:'127.0.0.1',port},identity:A,expected:readPeerCertificate(B.cert,session,y),beating}),b=(await waiting).get(x);
  t.after(()=>{a.close();b.close();});
  return [a,b];
}
async function chain(t,boxes,counts,{returnHead=false,formats=[],beat=boxes.length>1,beating,report=false,whole=false,onFrame,depth=4,promptTokens,hops,onward,relayed,rebalance}={}) {
  const dir=await mkdtemp(join(tmpdir(),'moenet-chain-'));
  t.after(()=>rm(dir,{recursive:true,force:true,maxRetries:5,retryDelay:100}));
  for(const {file,bytes} of [...index.layers,index.tail]) await placeholder(join(dir,file),bytes);
  const [main,...others]=sites(boxes,counts,{returnHead,hops}),links=[],listeners=[],recorders=[];
  if(promptTokens) for(const s of [main,...others]) for(const o of s.owners) o.promptTokens=promptTokens;
  const used=others.map(()=>[]);
  const open=box=>(owner,file,threads,options)=>calculator(owner,{tail:Boolean(options.tailPath),onFrame});
  const recorderFor=async site=>{
    const at=join(dir,'reports'+site);
    const r=new RunReporter({dir:at,version:'0.0.0',peer:true,sites:boxes.length+1,site,role:site?'worker':'coordinator',log(){}});
    r.begin('setup');
    recorders.push({at,r});
    return r;
  };
  // Direct links, made as in a real session.
  const neighbours=others.map(()=>({})),peerLinks=[];
  for(const [i,way] of (hops??[]).entries()) if(way==='direct') {
    const [a,b]=await directLink(t,beating);
    neighbours[i].after=a;neighbours[i+1].before=b;peerLinks[i]=[a,b];
  }
  const workerChannels=[];
  for(const [i,site] of others.entries()) {
    site.verifyShard=async(part)=>{used[i].push(part);return true;};
    const [a,b]=await socketPair(t);
    links.push([a,b]);
    const channel={socket:b,read:reader(b,true),beat,beating,...(report&&{recorder:await recorderFor(i+1),report:{peer:true}}),
      ...(hops&&{neighbours:neighbours[i],onward:onward?.[i]??'float32',graceMs:300,relayed:relayed?.[i]}),...(rebalance&&{rebalance:()=>rebalance(i+1)})};
    workerChannels.push(channel);
    const l=await startGpuListener(index,site,dir,open(i+1),channel);
    l.done.catch(()=>{});
    t.after(()=>l.close());
    listeners.push(l);
  }
  main.verifyShard=async()=>true;
  const recorder=report?await recorderFor(0):undefined;
  const peers=links.map(([a],i)=>({socket:a,read:reader(a,true),beat,beating,linkFormat:formats[i],report}));
  const route=await connectGpuSite(index,main,dir,open(0),{...(peers.length>1?{peers}:peers[0]),recorder,report:{peer:report},wholeFrames:whole,...(rebalance&&{rebalance:()=>rebalance(0)})},depth);
  t.after(()=>route.close());
  route.useFormat(peers.map(p=>p.linkFormat));
  const reports=async(lost)=>Promise.all(recorders.sort((x,y)=>x.r.site-y.r.site).map(async({at,r})=>{
    if(r.site===lost) return;
    // The worker replaces its provisional report after the coordinator's
    // socket write completes. Wait for publication, not a timing assumption.
    for(let i=0;;i++) {
      const files=await reportFiles(at);
      const raw=files.length&&await readFile(files.at(-1),'utf8').catch(e=>{if(e.code!=='ENOENT') throw e;});
      const report=raw&&JSON.parse(raw);
      if(report&&(!report.missing.some(m=>m.reason==='pending')||i>=150)) return report;
      if(i>=150) assert.fail('No report file for site '+r.site);
      await pause(20);
    }
  }));
  return {route,links,listeners,used,recorder,reports,peerLinks,workerChannels};
}
// A prompt in flight at once, then single rounds with two rollbacks.
async function request(route,first=1) {
  const ledger=route.begin(profiles.loopback);
  const out=[];
  out.push(...await Promise.all([0,1,2,3].map(i=>route.compute(frame(first+i,i*8,8)))));
  for(const [i,[pos,rows]] of [[32,4],[34,5],[39,1],[37,3]].entries()) out.push(await route.compute(frame(first+4+i,pos,rows,i+2)));
  // The step back is a rollback of what the round before kept.
  ledger.finish({promptTokens:32,generatedTokens:9,steps:[[3,2],[4,5],[0,-2],[2,3]].map(([draft,committed])=>({draft,committed,replay:0}))});
  return out;
}

for(const returnHead of [false,true])
  test('three and four machines return the same bytes as two'+(returnHead?', with the short reply':''),async t=>{
  const cuts=[5,9,6,8];
  const two=await request((await chain(t,[3],cuts,{returnHead})).route);
  for(const [name,boxes,options] of [['three',[1,2]],['three, second first',[2,1]],['four',[1,1,1]],['whole frames',[1,1,1],{whole:true}]]) {
    const c=await chain(t,boxes,cuts,{returnHead,...options});
    const got=await request(c.route);
    assert.deepEqual(got.map(b=>b.length),two.map(b=>b.length));
    for(const [i,b] of got.entries()) assert.ok(b.equals(two[i]),name+' frame '+i);
    // The second request restarts every machine.
    const again=await request(c.route,9);
    for(const [i,b] of again.entries()) assert.ok(b.subarray(16).equals(two[i].subarray(16)),name+' repeat '+i);
    // Every machine opens its own layers only.
    let at=cuts[0],card=1;
    for(const [i,n] of boxes.entries()) {
      const count=cuts.slice(card,card+n).reduce((a,b)=>a+b,0);
      assert.deepEqual(c.used[i].filter(p=>p!=='tail'),Array.from({length:count},(_,k)=>at+k));
      assert.equal(c.used[i].includes('tail'),returnHead&&i===boxes.length-1);
      at+=count;card+=n;
    }
  }
});

test('packed formats per link: equal ones are handed on, different ones repacked',async t=>{
  // Two machines that round on both links see the values rounded in the same places
  // as whole frames through the coordinator.
  for(const formats of [['int8','int8'],['bf16','bf16']]) {
    const direct=await request((await chain(t,[1,1],[10,8,10],{formats})).route);
    const whole=await request((await chain(t,[1,1],[10,8,10],{formats,whole:true})).route);
    const plain=await request((await chain(t,[1,1],[10,8,10])).route);
    for(const [i,x] of direct.entries()) assert.equal(x.length,whole[i].length);
    // bf16 of a bf16 value is the value itself, so nothing may differ at all.
    if(formats[0]==='bf16') for(const [i,x] of direct.entries()) assert.ok(x.equals(whole[i]));
    assert.ok(direct.some((x,i)=>!x.equals(plain[i])));
  }
  // Prompt and output can differ, and then a link may be handed on in one phase only.
  for(const formats of [['int8:bf16','int8:bf16'],['int8:float32','int8:bf16']]) {
    const promptTokens=32,c=await chain(t,[1,1],[10,8,10],{formats,report:true,promptTokens});
    const mixed=await request(c.route),whole=await request((await chain(t,[1,1],[10,8,10],{formats,whole:true,promptTokens})).route);
    assert.deepEqual(mixed.map(x=>x.length),whole.map(x=>x.length));
    await c.recorder.conclude('ok');
    assert.equal(await c.route.report(c.recorder),null);
    const [r]=await c.reports();
    assert.deepEqual(r.links.filter(l=>l.from===0).map(l=>l.format),formats.map(f=>f.replace(':','+')));
  }
  for(const formats of [['float32','int8'],['int8','float32'],['bf16','int8']])
    assert.equal((await request((await chain(t,[1,1],[10,8,10],{formats})).route)).length,8);
});

test('the hello names every hop and the box in a longer chain only',()=>{
  const [two]=sites([2],[10,8,10]),[three]=sites([1,1],[10,8,10]);
  const b=gpuHello(index,three.owners,2);
  verifyGpuHello(b,index,three.owners,2);
  assert.throws(()=>verifyGpuHello(b,index,three.owners,1),/mismatch/);
  assert.throws(()=>gpuHello(index,three.owners,3),/box/);
  const c=gpuHello(index,two.owners);
  assert.throws(()=>verifyGpuHello(c,index,three.owners,1),/mismatch/);
  assert.equal(c.toString('latin1',0,4),'MNG2');
  assert.deepEqual(heldRuns([0,1,2,7,8,27]),[[0,3],[7,9],[27,28]]);
});

test('every site gets the report of all sites',async t=>{
  const c=await chain(t,[1,2],[7,7,7,7],{report:true,returnHead:true,formats:['int8','bf16']});
  await request(c.route);
  await c.recorder.conclude('ok');
  assert.equal(await c.route.report(c.recorder),null);
  const all=await c.reports();
  assert.equal(all.length,3);
  for(const r of all) {
    assert.equal(r.complete,true);
    assert.deepEqual(r.sites.map(p=>p.site),[0,1,2]);
    assert.deepEqual(r.links.map(l=>l.from+'>'+l.to).sort(),['0>1','0>2','1>0','2>0']);
    assert.deepEqual(r.links.filter(l=>l.from===0).map(l=>l.format),['int8','bf16']);
  }
  // The route stays usable for the next request.
  await request(c.route,9);
});

for(const [name,lost] of [['first',0],['last',1]]) for(const [when,at] of [['in the prompt',2],['in the output',6]])
  test('losing the '+name+' machine '+when+' ends the session everywhere, and the other one gets the report',async t=>{
  let c;
  c=await chain(t,[1,1],[10,8,10],{report:true,async onFrame({seq,owner}) {
    if(seq===at&&owner.box===lost+1) {c.links[lost][1].destroy();await pause(50);}
  }});
  await assert.rejects(request(c.route));
  await c.recorder.conclude('failed',{error:Error('GPU site connection lost')});
  assert.equal(await c.route.report(c.recorder,5000),null);
  await Promise.all(c.listeners.map(l=>limitDone(l.done)));
  await pause(100);
  const all=await c.reports(lost+1),kept=[all[0],all[2-lost]];
  for(const r of kept) {
    assert.equal(r.status,'failed');
    assert.deepEqual(r.missing,[{site:lost+1,reason:'connection-lost'}]);
    assert.deepEqual(r.sites.map(p=>p.site),[0,2-lost]);
  }
  assert.equal(all[0].sites[1].status,'stopped');
});
const limitDone=p=>Promise.race([p.catch(()=>{}),pause(8000).then(()=>assert.fail('still running'))]);

test('a failed downstream write under relay backpressure leaves the upstream report readable',async t=>{
  const c=await chain(t,[1,1],[10,8,10],{report:true});
  const [down]=c.links[1];
  // Force the relay to await a failed write before it has drained the frame.
  Object.defineProperty(down,'writableLength',{get:()=>512*1024});
  down.write=(_bytes,done)=>{down.destroy();done(Error('test downstream write failure'));return false;};
  await assert.rejects(request(c.route));
  await c.recorder.conclude('failed',{error:Error('GPU site connection lost')});
  assert.equal(await c.route.report(c.recorder,5000),null);
  await limitDone(c.listeners[0].done);
  const [report,kept]=await c.reports(2);
  assert.deepEqual(report.missing,[{site:2,reason:'connection-lost'}]);
  assert.deepEqual(kept,report);
});

test('a failing machine names itself, and the others learn of it',async t=>{
  // In the last case the final machine still sends short replies that nobody waits for.
  for(const [bad,at,returnHead] of [[1,5],[2,5],[1,4,true]]) {
    const c=await chain(t,[1,1],[10,8,10],{report:true,returnHead,async onFrame({seq,owner}) {
      if(returnHead&&owner.box===2) await pause(150);
      if(seq===at&&owner.box===bad) throw Error('out of memory');
    }});
    await assert.rejects(request(c.route));
    await c.recorder.conclude('failed',{error:Error('The other GPU site failed')});
    assert.equal(await c.route.report(c.recorder,5000),null);
    await Promise.all(c.listeners.map(l=>limitDone(l.done)));
    await pause(100);
    for(const r of await c.reports()) {
      assert.equal(r.complete,true);
      assert.equal(r.sites[bad].status,'failed');
      assert.equal(r.sites[bad].error.reason,'out-of-memory');
      assert.equal(r.sites[3-bad].status,'stopped');
    }
  }
});

test('a silent machine is noticed, a slow or idle one is not',async t=>{
  const beating={everyMs:50,silentMs:400};
  const c=await chain(t,[1,1],[10,8,10],{beating,async onFrame({seq,owner}) {if(seq===3&&owner.box===2) await pause(900);}});
  await request(c.route);
  await pause(900);
  await request(c.route,9);
  // Nothing more arrives from the second machine, but its connection stays open.
  const [,mute]=c.links[1];
  mute.write=(data,done)=>{mute.once('close',()=>done?.(Error('closed')));return true;};
  const before=performance.now();
  await assert.rejects(request(c.route,17));
  assert.ok(performance.now()-before<3000);
});

test('a machine that answers with another block, sequence or format is refused at the header',async t=>{
  for(const [change,reason] of [
    [h=>h.writeUInt32LE(routed[0],8),/Wrong expert reply/],[h=>h.writeUInt32LE(9,4),/Wrong expert reply/],[h=>{h[1]=0x46;h[2]=h[3];h[3]=1;},/Wrong link format/]
  ]) {
    const [main,...others]=sites([1,1],[10,9,9]),peers=[];
    const dir=await mkdtemp(join(tmpdir(),'moenet-chain-'));
    t.after(()=>rm(dir,{recursive:true,force:true,maxRetries:5,retryDelay:100}));
    for(const {file,bytes} of index.layers) await placeholder(join(dir,file),bytes);
    main.verifyShard=async()=>true;
    for(const _ of others) {
      const [a,b]=await socketPair(t),read=reader(b,true);
      peers.push({socket:a,read:reader(a,true),beat:true});
      // Accepts any hello, then answers the first batch with a wrong header only.
      void (async()=>{
        b.write(await read(helloBytes));
        const f=await read(16+8*segmentRowBytes),h=Buffer.from(f.subarray(0,16));
        h.writeUInt32LE(main.owners[2].blocks[0],8);
        change(h);
        b.write(h);
      })().catch(()=>{});
    }
    const route=await connectGpuSite(index,main,dir,owner=>calculator(owner),{peers},4);
    t.after(()=>route.close());
    route.begin(profiles.loopback);
    await assert.rejects(Promise.race([route.compute(frame(1,0,8)),pause(5000).then(()=>'waits')]),reason);
  }
});

test('batches sent ahead and thrown away leave the same state on every machine',async t=>{
  const cuts=[5,9,6,8],run=async boxes=>{
    const {route}=await chain(t,boxes,cuts,{returnHead:true,depth:6});
    route.begin(profiles.loopback);
    // The second and third batch follow guesses that the first one refutes.
    const list=[[0,8],[8,8],[16,8],[24,2],[26,2],[28,2],[25,2],[27,2],[28,3]];
    // Six batches in flight. Each later one starts when an earlier one is back.
    const out=[];
    for(const [i,[pos,rows]] of list.entries()) {
      if(i>=6) await out[i-6];
      out.push(route.compute(frame(i+1,pos,rows,i)));
    }
    return Promise.all(out);
  };
  const two=await run([3]),four=await run([1,1,1]);
  for(const [i,b] of four.entries()) assert.ok(b.equals(two[i]),'frame '+i);
});

const ways=[['direct','direct'],['direct','relay'],['relay','direct']];
for(const returnHead of [false,true]) test('direct links give the same bytes as the relay, also mixed'+(returnHead?', with the short reply':''),async t=>{
  const cuts=[7,7,7,7],plain=await request((await chain(t,[1,1,1],cuts,{returnHead})).route);
  for(const hops of ways) {
    const c=await chain(t,[1,1,1],cuts,{returnHead,hops}),got=await request(c.route),again=await request(c.route,9);
    for(const [i,b] of got.entries()) assert.ok(b.equals(plain[i]),hops+' frame '+i);
    assert.equal(again.length,plain.length);
  }
});

test('every link packs in its own format, direct or not',async t=>{
  const formats=['int8:bf16','float32','bf16'],direct='float32:int8',promptTokens=32;
  for(const hops of ways) {
    // A machine packs for the direct link to the next one, or for the coordinator.
    const onward=[0,1,2].map(i=>hops[i]==='direct'?direct:formats[i]);
    const c=await chain(t,[1,1,1],[7,7,7,7],{hops,onward,formats,promptTokens,report:true,relayed:hops.map(h=>h==='relay'?'no-address':undefined)});
    assert.equal((await request(c.route)).length,8);
    await c.recorder.conclude('ok');
    assert.equal(await c.route.report(c.recorder),null);
    const [r]=await c.reports();
    for(const [i,way] of hops.entries()) {
      const l=r.links.find(l=>l.from===i+1&&l.to===i+2);
      assert.equal(l.path,way);
      if(way==='relay') assert.equal(l.fallback,'no-address');
      else {
        assert.equal(l.format,'float32+int8');
        const back=r.links.find(l=>l.from===i+2&&l.to===i+1);
        assert.ok(l.sentBytes>0&&l.rttMs.start.p50>=0);
        assert.equal(back.receivedBytes,l.sentBytes);
      }
    }
    assert.match(render(r),way(hops));
  }
});
const way=hops=>hops.includes('relay')?/through the coordinator, because neither machine has a --peer-address/:/1 to 2: direct connection/;

test('a request never overtakes the end of the one before it on a direct link',async t=>{
  // The decision between two requests takes longer to reach the later machines.
  const c=await chain(t,[1,1,1],[7,7,7,7],{hops:['direct','direct'],report:true,async rebalance(site) {await pause(site*120);return false;}});
  for(let n=0;n<3;n++) {
    if(n) assert.equal(await c.route.rebalance(),false);
    await request(c.route,1+8*n);
    await c.recorder.conclude('ok');
    assert.equal(await c.route.report(c.recorder),null);
  }
});

for(const when of ['the prompt','the output','the pause']) test('losing a direct link in '+when+' ends the session everywhere',async t=>{
  let c;
  const at={'the prompt':2,'the output':6}[when];
  c=await chain(t,[1,1,1],[7,7,7,7],{hops:['direct','direct'],report:true,async onFrame({seq,owner}) {if(seq===at&&owner.box===2) {c.peerLinks[0][0].socket.destroy();await pause(20);}}});
  if(at) await assert.rejects(request(c.route));
  else {
    await request(c.route);
    c.peerLinks[1][1].socket.destroy();
    await Promise.race(c.listeners.map(l=>l.done.catch(()=>{})));
    await pause(100);
    await assert.rejects(request(c.route,9));
  }
  await c.recorder.conclude('failed',{error:Error('GPU site connection lost')});
  await c.route.report(c.recorder,5000);
  await c.route.close();
  await Promise.all(c.listeners.map(l=>limitDone(l.done)));
  for(const l of c.peerLinks.flat()) assert.ok(l.socket.destroyed);
});

test('a machine on a direct link that fails sends its report at once',async t=>{
  const c=await chain(t,[1,1,1],[7,7,7,7],{hops:['direct','direct'],report:true,onFrame({seq,owner}) {if(seq===3&&owner.box===1) throw Error('GPU worker exited');}});
  await assert.rejects(request(c.route),/other GPU site failed|connection lost/);
  await c.recorder.conclude('failed',{error:Error('The other GPU site failed')});
  await c.route.report(c.recorder,5000);
  const [r]=await c.reports();
  assert.equal(r.sites.find(p=>p.site===1)?.status,'failed');
});

test('a new request reaches the last machine directly before the coordinator does',async t=>{
  const c=await chain(t,[1,1,1],[7,7,7,7],{hops:['direct','direct'],async rebalance() {return false;}}),first=await request(c.route);
  // From now on everything from the coordinator to the last machine is late.
  const socket=c.links[2][0],write=socket.write;
  socket.write=(data,...rest)=>{
    const late=Buffer.from(data);
    setTimeout(()=>write.call(socket,late,...rest),200);
    return true;
  };
  assert.equal(await c.route.rebalance(),false);
  const second=await request(c.route,9);
  for(const [i,b] of second.entries()) assert.ok(b.subarray(16).equals(first[i].subarray(16)),'frame '+i);
});
