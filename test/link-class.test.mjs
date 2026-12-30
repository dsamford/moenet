// Which connections count as a local network, from the rules alone and in real
// registered sessions. Loopback addresses stand in for two network cards.
import test from 'node:test';
import assert from 'node:assert/strict';
import {createServer} from 'node:net';
import {once} from 'node:events';
import {mkdtemp,readFile,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';
import {agree,describeLink,isPrivate,ownView,peerLists,plainAddress,readView,siteBindings} from '../runtime/wan/link-class.mjs';
import {limit} from '../runtime/wan/peer.mjs';
import {checkPart,partKind} from '../runtime/wan/run-report.mjs';
import {control,joinServer,startServer} from '../tools/gpu-registration.mjs';
import {combineParts,render} from '../tools/gpu-report.mjs';

const code='0123456789abcdef',other='fedcba9876543210';
const near={localAddress:'192.168.1.2',remoteAddress:'::ffff:192.168.1.7',rttMs:.4};

test('without settings a link is local only with private addresses at both ends and a short round trip',()=>{
  assert.deepEqual(ownView(near),{class:'local',reason:'private-near'});
  assert.deepEqual(ownView({...near,rttMs:5}).class,'local');
  assert.deepEqual(ownView({...near,rttMs:5.1}),{class:'internet',reason:'private-far'});
  assert.deepEqual(ownView({...near,rttMs:undefined}),{class:'internet',reason:'private-far'});
  assert.deepEqual(ownView({...near,remoteAddress:'203.0.113.4'}),{class:'internet',reason:'public-address'});
  assert.deepEqual(ownView({...near,localAddress:undefined}),{class:'internet',reason:'public-address'});
  for(const a of ['10.1.2.3','172.31.0.1','169.254.1.1','127.0.0.2','fd00::1','fe80::1%eth0','::1']) assert.ok(isPrivate(plainAddress(a)),a);
  for(const a of ['172.32.0.1','100.64.0.1','8.8.8.8','2001:db8::1','host',undefined]) assert.ok(!isPrivate(plainAddress(a)),a);
});

test('a peer override comes first, then the bound address, then the automatic rule',()=>{
  const bindings={internal:'192.168.1.2',external:'198.51.100.9'},far={...near,rttMs:42};
  assert.deepEqual(ownView({...far,bindings}),{class:'local',reason:'bound-address'});
  assert.deepEqual(ownView({...far,bindings,localAddress:'198.51.100.9'}),{class:'internet',reason:'bound-address'});
  assert.deepEqual(ownView({...far,bindings,localAddress:'192.168.1.3'}),{class:'internet',reason:'private-far'});
  const peers=peerLists({},{internet:[code],local:'192.168.1.0/24'});
  assert.deepEqual(ownView({...far,bindings,peers,codes:[code]}),{class:'internet',reason:'peer-override'});
  assert.deepEqual(ownView({...far,peers,codes:[other]}),{class:'local',reason:'peer-override'});
  // An exact address beats a subnet, a smaller subnet beats a larger one.
  const nested=peerLists({},{local:['10.0.0.0/8','10.1.1.1'],internet:['10.1.0.0/16']});
  const at=remoteAddress=>ownView({...far,peers:nested,remoteAddress}).class;
  assert.deepEqual(['10.2.0.1','10.1.0.1','10.1.1.1'].map(at),['local','internet','local']);
  assert.deepEqual(ownView({peers:peerLists({},{local:'2001:DB8:0::/48'}),localAddress:'2001:db8::2',remoteAddress:'2001:db8::9',rttMs:42}).class,'local');
});

test('peer lists survive, move a peer that is named again and refuse nonsense',()=>{
  const saved=peerLists({},{local:[code+','+'192.168.1.0/24'],internet:['203.0.113.4']});
  assert.deepEqual(saved,{local:[code,'192.168.1.0/24'],internet:['203.0.113.4']});
  assert.deepEqual(peerLists(saved),saved);
  assert.deepEqual(peerLists(saved,{internet:code}),{local:['192.168.1.0/24'],internet:[code]});
  assert.deepEqual(peerLists(saved,{local:'auto'}),{local:[],internet:['203.0.113.4']});
  for(const bad of ['host.example','10.0.0.0/33','10.0.0.0/','abc','10.0.0.1/8/8',code+'0','fe80::1%eth0',''])
    assert.throws(()=>peerLists({},{local:bad}),/Expected a worker code/,bad);
  assert.throws(()=>peerLists({},{local:['auto',code]}),/alone/);
  assert.throws(()=>peerLists({},{local:code,internet:code}),/both/);
});

test('mapped IPv4 addresses and equally specific peer overrides are consistent',()=>{
  const ip='10.23.4.5',pin=code.repeat(4);
  for(const mapped of ['::ffff:10.23.4.5','::ffff:a17:405','0:0:0:0:0:ffff:0a17:0405']) {
    assert.equal(plainAddress(mapped),ip);
    assert.equal(ownView({...near,remoteAddress:mapped,peers:peerLists({},{internet:ip})}).class,'internet');
  }
  const view=(local,internet)=>ownView({...near,remoteAddress:ip,codes:[code,pin],peers:peerLists({},{local,internet})});
  for(const [a,b] of [[pin,code],['10.23.4.0/24','10.23.4.5/24']]) {
    assert.equal(view(a,b).class,'internet');
    assert.equal(view(b,a).class,'internet');
  }
  assert.equal(view(ip,'10.23.4.0/24').class,'local');
});

test('only compatible reasons for one site are accepted from a peer',()=>{
  for(const kind of ['local','internet']) {
    for(const reason of ['peer-override','bound-address','private-near','private-far','public-address','sites-differ','older-peer']) {
      const view={class:kind,reason};
      const valid=['peer-override','bound-address',...(kind==='local'?['private-near']:['private-far','public-address'])];
      if(valid.includes(reason)) assert.deepEqual(readView(view),view);
      else assert.throws(()=>readView(view),/Invalid link class/);
    }
  }
});

test('a bound address must belong to this machine',()=>{
  const cards={eth0:[{address:'192.168.1.2'}],eth1:[{address:'198.51.100.9'}]};
  assert.deepEqual(siteBindings({'bind-internal':'192.168.1.2','bind-external':'198.51.100.9'},cards),{internal:'192.168.1.2',external:'198.51.100.9'});
  assert.deepEqual(siteBindings({},cards),{});
  for(const bad of ['192.168.1.3','0.0.0.0','eth0','']) assert.throws(()=>siteBindings({'bind-internal':bad},cards),/not an address of this machine/,bad);
  assert.throws(()=>siteBindings({'bind-internal':'192.168.1.2','bind-external':'192.168.1.2'},cards),/--local-peer/);
});

test('a setting beats the automatic result of the other site, and two settings must agree',()=>{
  const set=c=>({class:c,reason:'peer-override'}),bound=c=>({class:c,reason:'bound-address'});
  const auto=c=>({class:c,reason:c==='local'?'private-near':'private-far'});
  for(const [own,other,wanted,reason,by] of [
    [auto('local'),auto('local'),'local','private-near','both'],
    [auto('local'),auto('internet'),'internet','private-far','other'],
    [auto('internet'),auto('internet'),'internet','private-far','both'],
    [set('local'),auto('internet'),'local','peer-override','this'],
    [bound('internet'),auto('local'),'internet','bound-address','this'],
    [bound('local'),auto('local'),'local','bound-address','this'],
    [set('local'),bound('local'),'local','peer-override','both'],
    [set('internet'),set('internet'),'internet','peer-override','both'],
    [set('local'),bound('internet'),'internet','sites-differ','both']
  ]) {
    const here=agree(own,other),there=agree(other,own);
    assert.deepEqual([here.class,here.reason,here.by],[wanted,reason,by]);
    // The other end reaches the same class and names the same site.
    assert.equal(there.class,wanted);
    assert.equal(there.by,{this:'other',other:'this',both:'both'}[by]);
  }
  assert.equal(describeLink({...agree(set('local'),auto('internet')),rttMs:6}),
    "local network. Decided by this site's setting: set for this peer, over the automatic result internet (private addresses, but a round trip over 5 ms) there. Round trip 6.0 ms");
  assert.match(describeLink(agree(auto('local'),bound('internet'))),/^internet\. Decided by the other site's setting: address it is bound to, over the automatic result local network .* here$/);
  assert.match(describeLink(agree(auto('internet'),auto('local'))),/^internet\. Decided by this site's automatic check/);
  // An older peer has no say, but a choice made here still counts.
  assert.deepEqual([agree(auto('local')).class,agree(auto('local')).reason],['internet','older-peer']);
  assert.deepEqual([agree(set('local')).class,agree(set('local')).by],['local','this']);
});

test('the report names class, reason and deciding site but no address',()=>{
  const local={class:'local',reason:'peer-override'},differ=agree(local,{class:'internet',reason:'bound-address'});
  assert.deepEqual([differ.class,differ.reason],['internet','sites-differ']);
  assert.match(describeLink({...differ,rttMs:42}),/disagree\. This site: local network \(set for this peer\)\. Other site: internet \(address it is bound to\)\. Round trip 42\.0 ms\. Change one/);
  for(const bad of [null,{class:'lan',reason:'private-near'},{class:'local',reason:'10.0.0.1'}]) assert.throws(()=>readView(bad));
  const part=checkPart({kind:partKind,site:0,role:'coordinator',status:'ok',started:'2026-01-01T00:00:00.000Z',gpus:[],
    links:[{from:0,to:1,network:{class:'internet',reason:'sites-differ',by:'both',own:'local',ownReason:'peer-override',address:'10.0.0.1'}}],
    batches:{columns:{seq:[1],pos:[0],rows:[8]}}});
  assert.match(render(combineParts([part])),/0 to 1: internet, the settings of the two sites disagree\. Site 0 says local network \(set for this peer\)/);
  assert.ok(!JSON.stringify(part).includes('10.0.0.1'));
  const one=checkPart({...part,links:[{from:0,to:1,network:{class:'local',reason:'bound-address',by:'other',own:'internet',ownReason:'private-far'}}]});
  assert.match(render(combineParts([one])),/0 to 1: local network, address it is bound to \(decided by site 1\)/);
});

async function free() {
  const s=createServer().listen(0,'127.0.0.1');
  await once(s,'listening');
  const {port}=s.address();
  await new Promise(done=>s.close(done));
  return port;
}
// Real mutual TLS and enrollment. Only model files and the run are stand-ins.
async function site(t,options) {
  const root=await mkdtemp(join(tmpdir(),'moenet-links-')),state=join(root,'server'),port=await free();
  const profile='mxfp4';
  const hooks={log:()=>{},prepare:async()=>({reusedBytes:38292870976,verifyMs:1}),probe:async()=>[],
    receiveFiles:async()=>({transferredBytes:0,reusedBytes:0}),sendFiles:async()=>({transferredBytes:0,reusedBytes:0})};
  let server;
  const start=async extra=>{
    await server?.close();
    const said=[];
    server=await startServer({state,port,profile,'model-dir':root,...extra},{...hooks,log:x=>said.push(x)});
    server.said=said;
    return server;
  };
  await start(options);
  t.after(async()=>{await server.close();await rm(root,{recursive:true,force:true,maxRetries:5,retryDelay:100});});
  return {start,state,get server(){return server;},
    async enroll(name,host,extra={}) {
      const client=join(root,name),joining=joinServer({state:client,profile,'model-dir':root,join:host,port,pin:server.pin,hostname:name,
        'linux-devices':'Vulkan0,Vulkan1','sync-only':true,...extra},hooks);
      joining.catch(()=>{});
      while(!server.status().pending.length) await delay(10);
      const {id}=server.status().pending[0];
      await control(state,{command:'approve',id});
      await joining;
      return {id,client};
    },
    // Connects one worker and returns what both sites printed and agreed on.
    async connect({id,client},extra={}) {
      const said=[],job=joinServer({state:client,profile,'model-dir':root,'allow-inference':true,'cache-only':true,...extra},{...hooks,log:x=>said.push(x)});
      let failed;
      job.catch(e=>{failed=e;});
      const mine=()=>server.status().workers.find(w=>w.id===id);
      while(mine().status!=='ready') {
        if(failed) throw failed;
        await delay(10);
      }
      const {link}=mine();
      const lines=[said.find(x=>x.startsWith('Link to')),server.said.findLast(x=>x.startsWith('Link to '+id))];
      return {link,lines,async end(){
        await server.close();
        await limit(job.catch(()=>{}),5000);
      }};
    }};
}

test('two bound addresses make two kinds of link, and a restart keeps the peer lists',async t=>{
  const both={'bind-internal':'127.0.0.1','bind-external':'127.0.0.2'};
  const lab=await site(t,both);
  const inside=await lab.enroll('inside','127.0.0.1'),outside=await lab.enroll('outside','127.0.0.2');
  // Loopback is private, so only the binding makes the second one internet.
  const a=await lab.connect(inside,{'local-peer':'127.0.0.1'}),b=await lab.connect(outside,{'local-peer':'127.0.0.2'});
  assert.deepEqual([a.link.class,a.link.own.reason],['local','bound-address']);
  assert.match(a.lines[1],/local network\. Both sites agree: here address it is bound to, there set for this peer/);
  assert.deepEqual([b.link.class,b.link.reason],['internet','sites-differ']);
  assert.match(b.lines[0],/internet, because the settings of the two sites disagree\. This site: local network .* Other site: internet \(address it is bound to\)/);
  await a.end();
  await lab.start({...both,'internet-peer':[inside.id],'local-peer':[outside.id]});
  await lab.start(both);
  const c=await lab.connect(inside,{'local-peer':'auto'}),d=await lab.connect(outside);
  // This worker has no setting of its own now. The coordinator's one decides for both.
  assert.deepEqual([c.link.class,c.link.reason,c.link.by],['internet','peer-override','this']);
  assert.match(c.lines[0],/^Link to the coordinator: internet\. Decided by the other site's setting: set for this peer/);
  assert.match(c.lines[1],/: internet\. Decided by this site's setting: set for this peer/);
  assert.deepEqual([d.link.class,d.link.reason],['local','peer-override']);
  assert.deepEqual(JSON.parse(await readFile(join(lab.state,'links.local.json'))),{local:[outside.id],internet:[inside.id]});
  await c.end();
});

test('one address: a worker names its coordinator, binds its own side and learns about a disagreement',async t=>{
  const lab=await site(t,{bind:'127.0.0.1','local-peer':'127.0.0.0/8'}),worker=await lab.enroll('single','127.0.0.1',{'bind-internal':'127.0.0.2'});
  const pin=lab.server.pin;
  const a=await lab.connect(worker,{'bind-external':'127.0.0.2'});
  assert.deepEqual([a.link.class,a.link.reason,a.link.own.reason,a.link.other.reason],['internet','sites-differ','peer-override','bound-address']);
  await a.end();
  // The peer override beats the bound address. The coordinator sees the source address.
  await lab.start({bind:'127.0.0.1','local-peer':'127.0.0.2'});
  const b=await lab.connect(worker,{'bind-external':'127.0.0.2','local-peer':pin.slice(0,16)});
  assert.deepEqual([b.link.class,b.link.own.reason,b.link.other.reason],['local','peer-override','peer-override']);
  await b.end();
  // Saved on the worker too.
  await lab.start({bind:'127.0.0.1','internet-peer':'127.0.0.2'});
  const c=await lab.connect(worker,{'bind-external':'127.0.0.2'});
  assert.deepEqual([c.link.class,c.link.own.class,c.link.other.class],['internet','internet','local']);
  await c.end();
});

test('one site is enough to designate a peer, on a machine with one address',async t=>{
  const lab=await site(t,{bind:'127.0.0.1'}),worker=await lab.enroll('single','127.0.0.1');
  const a=await lab.connect(worker,{'internet-peer':lab.server.pin});
  assert.deepEqual([a.link.class,a.link.by,a.link.other.reason],['internet','other','peer-override']);
  assert.match(a.lines[1],/Decided by the other site's setting/);
  await a.end();
  await lab.start({bind:'127.0.0.1','local-peer':worker.id});
  const b=await lab.connect(worker,{'internet-peer':'auto'});
  assert.deepEqual([b.link.class,b.link.by,b.link.reason],['local','this','peer-override']);
  assert.match(b.lines[0],/^Link to the coordinator: local network\. Decided by the other site's setting/);
  await b.end();
});

test('a foreign address and a mix of old and new options stop the start',async t=>{
  const root=await mkdtemp(join(tmpdir(),'moenet-links-'));
  t.after(()=>rm(root,{recursive:true,force:true}));
  const state=join(root,'s');
  await assert.rejects(startServer({state,'bind-internal':'203.0.113.4'}),/not an address of this machine/);
  await assert.rejects(startServer({state,bind:'127.0.0.1','bind-external':'127.0.0.2'}),/Use --bind, or/);
  await assert.rejects(joinServer({state,'bind-external':'203.0.113.4'}),/not an address of this machine/);
});
