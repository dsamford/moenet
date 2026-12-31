import test from 'node:test';
import assert from 'node:assert/strict';
import {once} from 'node:events';
import {createServer} from 'node:net';
import {PeerSite,introduceMachines} from '../tools/gpu-peer-links.mjs';
import {newPeerSession} from '../runtime/wan/peer-link.mjs';
import {maxBoxes} from '../runtime/wan/layer-files.mjs';

const roster=Array.from({length:maxBoxes+1},(_,i)=>(i+1).toString(16).padStart(16,'0'));
const [a,b,c,d,e]=roster;
const formatOf=kind=>kind==='local'?'float32':'int8';
const pairs=broker=>broker.links.map(l=>l.ids);

// Exercise the actual identity, certificate, IPv4 preparation and retention
// protocol. Only the sockets to these simulated residential addresses are fake.
async function homes(t,{n=4,off=[],old=[],legacy=[],mesh=true,miss=()=>undefined}={}) {
  const ids=roster.slice(0,n),sites=new Map(),warmed=[],calls=[];
  const machines=ids.map((id,i)=>{
    const host='203.0.113.'+(i+1);
    const site=new PeerSite({id,mesh:!old.includes(id),address6:()=>undefined,
      site:{peers:{local:id===a?[c]:[],internet:[]}},
      observe:async port=>({seen:{host,port},own:'192.168.1.2'}),
      meet:async({address})=>miss(id,address)??({
        socket:{localAddress:host,remoteAddress:address.host},rttMs:20,
        async warm(){warmed.push(id);},close(){this.lost=true;}
      })});
    t.after(()=>site.close());
    sites.set(id,site);
    return {id,host,enabled:!off.includes(id),mesh:!legacy.includes(id),
      async talk(msg) {
        calls.push({id,msg});
        return site.handle(msg);
      }};
  });
  const broker=await introduceMachines(machines,{formatOf,mesh});
  return {broker,sites,calls,warmed,ids};
}

test('mesh keeps all confirmed links without bulk warm-up and activates only the chosen neighbours',async t=>{
  const {broker,sites,calls,warmed,ids}=await homes(t);
  assert.deepEqual(pairs(broker),[[a,b],[a,c],[a,d],[b,c],[b,d],[c,d]]);
  for(const id of ids) {
    const asks=calls.filter(r=>r.id===id&&r.msg.prepare);
    assert.equal(asks.length,1);
    assert.deepEqual(asks[0].msg.prepare,ids.filter(x=>x!==id).map(id=>({id,family:4})));
  }
  const ac=broker.links[1];
  assert.deepEqual([ac.format,ac.network[a].by,ac.network[c].by],['float32','this','other']);
  assert.equal(broker.links[0].format,'int8');
  const hops=['direct','relay','direct'];
  assert.ok(await broker.keep({ids,hops,standby:true}));
  assert.deepEqual(warmed,[]);
  assert.deepEqual(broker.standby(b),[c,d]);
  assert.deepEqual(broker.standby(d),[a,b]);
  assert.equal(sites.get(b).links.size,3);
  const {before,after}=sites.get(b).neighbours({hops,box:2,before:a});
  assert.equal(before,sites.get(b).links.get(a));
  assert.equal(after,undefined);
  // Releasing the session closes both active and standby links.
  await broker.keep();
  for(const [id,site] of sites) {
    assert.deepEqual(broker.standby(id),[]);
    assert.equal(site.links.size,0);
  }
});

test('a pair that misses each other once meets on the second try, one that never does stays on the relay',async t=>{
  const pair=(id,address)=>id===a&&address.host.endsWith('.2')||id===b&&address.host.endsWith('.1');
  const run=async(fails,error)=>{
    let left=fails*2;
    const home=await homes(t,{n:3,miss:(id,address)=>{if(pair(id,address)&&left-->0) throw error();}});
    const asked=id=>home.calls.filter(r=>r.id===id&&r.msg.prepare).map(r=>r.msg.prepare.map(p=>p.id));
    return {...home,asked,hops:home.broker.relayed({ids:home.ids,hops:['relay','relay']})};
  };
  const late=()=>Error('No direct connection');
  const once=await run(1,late);
  assert.deepEqual(pairs(once.broker).sort(),[[a,b],[a,c],[b,c]]);
  // Only the pair that failed prepares again.
  assert.deepEqual([a,b,c].map(once.asked),[[[b,c],[b]],[[a,c],[a]],[[a,b]]]);
  assert.deepEqual(once.hops,['shorter','shorter']);
  const never=await run(9,late);
  assert.deepEqual(pairs(never.broker),[[a,c],[b,c]]);
  assert.equal(never.asked(a).length,2);
  assert.equal(never.hops[0],'routers');
  // In a large mesh the second try waits until every other pair has had its first.
  let left=2;
  const large=await homes(t,{n:12,miss:(id,address)=>{if(pair(id,address)&&left-->0) throw late();}});
  const asks=large.calls.filter(r=>r.msg.prepare);
  assert.equal(large.broker.links.length,66);
  assert.deepEqual(asks.slice(-2).map(r=>[r.id,r.msg.prepare.map(p=>p.id)]),[[a,[b]],[b,[a]]]);
  assert.equal(asks.flatMap(r=>r.msg.prepare).length,2*67);
  // A wrong certificate is no reason to try again.
  const wrong=await run(9,()=>Object.assign(Error('Another certificate than introduced'),{refused:true}));
  assert.equal(wrong.asked(a).length,1);
  assert.equal(wrong.hops[0],'refused');
});

test('a dead standby is omitted on both ends without losing the chain, a dead active link forces relay',async t=>{
  const {broker,sites,ids}=await homes(t);
  const plan={ids,hops:['direct','direct','direct'],standby:true};
  sites.get(a).links.get(d).close();
  assert.ok(await broker.keep(plan));
  assert.deepEqual(broker.standby(a),[c]);
  assert.deepEqual(broker.standby(d),[b]);
  sites.get(a).links.get(b).close();
  assert.equal(await broker.keep(plan),false);
  assert.deepEqual(broker.links,[]);
  assert.deepEqual(broker.standby(a),[]);
  for(const site of sites.values()) assert.equal(site.links.size,0);
});

test('mesh requires both capabilities, excludes opt-outs and preserves legacy warm-up on both ends',async t=>{
  const {broker,calls,ids,warmed}=await homes(t,{n:5,off:[b],legacy:[c],old:[d]});
  assert.deepEqual(pairs(broker),[[a,e],[c,d],[d,e]]);
  assert.ok(!calls.some(({id,msg})=>id===b||msg.prepare?.some(p=>p.id===b)||msg.meet?.some(p=>p.id===b)));
  assert.ok(await broker.keep({ids,hops:['relay','relay','direct','direct'],standby:true}));
  assert.deepEqual(broker.standby(a),[e]);
  assert.deepEqual(warmed.sort(),[c,d,d,e]);
  assert.ok(!Object.hasOwn(broker.links[1],'network'));
});

test('without mesh the broker still introduces only consecutive peers and closes unused links',async t=>{
  const {broker,sites,ids,warmed}=await homes(t,{mesh:false});
  assert.deepEqual(pairs(broker),[[a,b],[b,c],[c,d]]);
  assert.ok(broker.links.every(l=>!Object.hasOwn(l,'network')));
  assert.ok(await broker.keep({ids,hops:['direct','relay','direct']}));
  assert.deepEqual(warmed.sort(),[a,b,c,d]);
  assert.deepEqual([...sites.get(b).links.keys()],[a]);
});

test('mesh bounds apply to the whole roster and across rounds of a peer session',async t=>{
  await assert.rejects(homes(t,{n:maxBoxes+1}),/Invalid mesh roster/);
  const {broker,sites,ids,calls}=await homes(t,{n:maxBoxes});
  assert.equal(broker.links.length,maxBoxes*(maxBoxes-1)/2);
  assert.equal(new Set(pairs(broker).map(x=>x.join('/'))).size,broker.links.length);
  for(const {msg} of calls) {
    const entries=msg.prepare??msg.meet??msg.introduce;
    if(entries) assert.ok(entries.length<=7);
    assert.ok(Buffer.byteLength(JSON.stringify({peer:msg}))<65536);
  }
  assert.equal(calls.filter(c=>c.id===a&&c.msg.meet).flatMap(c=>c.msg.meet).length,maxBoxes-1);
  assert.ok(await broker.keep({ids,hops:Array(maxBoxes-1).fill('direct'),standby:true}));
  assert.equal(broker.standby(a).length,maxBoxes-2);
  assert.ok(await broker.keep({ids:ids.slice(0,4),hops:['direct','direct','direct'],standby:true}));
  assert.deepEqual(broker.standby(a),[c,d]);
  assert.equal(sites.get(e).links.size,0);
  const site=sites.get(a),session=site.session;
  await assert.rejects(site.handle({session,prepare:[{id:roster.at(-1),family:4}]}),/Too many mesh peers/);
  await assert.rejects(site.handle({session,keep:[b],skipWarm:[c]}),/Invalid peer retention/);
  const legacy=new PeerSite({id:a});
  await legacy.handle({session:newPeerSession()});
  await assert.rejects(legacy.handle({session:legacy.session,keep:[b,c,d]}),/Invalid introduction/);
  await assert.rejects(legacy.handle({session:legacy.session,keep:[b],skipWarm:[b]}),/Invalid peer retention/);
  legacy.close();
});

test('four named local workers preconnect six authenticated sockets and retain three idle pairs',async t=>{
  const ids=[a,b,c,d],sites=[],reservations=[],host='127.0.0.1';
  t.after(()=>{
    sites.forEach(site=>site.close());
    reservations.forEach(s=>{if(s.listening) s.close();});
  });
  for(const id of ids) {
    const s=createServer().listen(0,host);
    await once(s,'listening');
    reservations.push(s);
    sites.push(new PeerSite({id,mesh:true,address:host+':'+s.address().port,listen:host+':'+s.address().port}));
  }
  await Promise.all(reservations.map(s=>new Promise(resolve=>s.close(resolve))));
  const broker=await introduceMachines(sites.map(site=>({id:site.id,enabled:true,mesh:true,host,talk:m=>site.handle(m)})),{formatOf,mesh:true});
  assert.equal(broker.links.length,6);
  assert.ok(await broker.keep({ids,hops:['direct','direct','direct'],standby:true}));
  assert.equal(ids.reduce((n,id)=>n+broker.standby(id).length,0),6);
  for(const site of sites) {
    assert.equal(site.links.size,3);
    for(const link of site.links.values()) {
      assert.equal(link.lost,false);
      assert.ok(link.socket.bytesWritten<65536,'no 1 MiB warm-up on mesh links');
    }
  }
});
