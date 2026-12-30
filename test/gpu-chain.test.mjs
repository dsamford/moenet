// Sessions with several other machines, relayed through the coordinator. The
// workers here do cheap arithmetic whose result depends on order, position,
// earlier rows and rollback. No model or GPU is needed.
import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,readdir,readFile,rm,truncate,writeFile} from 'node:fs/promises';
import {connect,createServer} from 'node:net';
import {once} from 'node:events';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {setTimeout as pause} from 'node:timers/promises';
import {gpuHello,verifyGpuHello} from '../runtime/wan/chain-protocol.mjs';
import {connectGpuSite,startGpuListener} from '../runtime/wan/gpu-site.mjs';
import {heldRuns,layerFile,layerIndex} from '../runtime/wan/layer-files.mjs';
import {headRowBytes,profiles,routed,segmentRowBytes} from '../runtime/wan/network.mjs';
import {reader} from '../runtime/wan/transport.mjs';
import {siteConfig} from '../tools/gpu-plan.mjs';
import {RunReporter} from '../tools/gpu-report.mjs';

process.env.MOENET_GPU_TIMING='0';
const index=layerIndex('mxfp4-q8'),values=segmentRowBytes/4;
const example=async site=>JSON.parse(await readFile(new URL('../examples/gpu-'+site+'.json',import.meta.url),'utf8'));
const [windows,linux]=[await example('windows'),await example('linux')];
const ids=n=>Array.from({length:n},(_,i)=>'Vulkan'+i);

function sites(boxes,layerCounts,options) {
  const all=boxes.map(ids),chain=all.length>1?{boxes:all}:undefined;
  const make=(site,box)=>siteConfig({...(site==='windows'?windows:linux),profile:'mxfp4-q8',layerFiles:true,layerCounts,linuxDevices:all[(box??1)-1],
    ...(chain&&{chain:{...chain,...(box&&{box})}})},16384,16,{rows:8,draftMode:'adaptive',...options});
  return [make('windows'),...all.map((_,i)=>make('linux',i+1))];
}

// One layer adds a number that depends on itself, the position and all rows
// before. State is kept per position, so a rollback has to truncate it.
function calculator(owner,{tail,onFrame}={}) {
  const past=[];
  return {pid:undefined,ready(){},close(){},async compute(frame) {
    const field=frame.readUInt32LE(12),rows=frame.toString('latin1',0,4)==='MSG1'?field&0xffff:0,pos=field>>>16;
    await onFrame?.({seq:frame.readUInt32LE(4),pos,rows,owner});
    assert.equal(frame.readUInt32LE(8),owner.blocks[0]);
    assert.ok(past.length>=pos,'gap');
    past.length=pos;
    const x=new Float32Array(new Uint8Array(frame.subarray(16)).buffer),out=Float32Array.from(x);
    for(let row=0;row<rows;row++) {
      const carry=(past.at(-1)??0)*.5+out[row*values];
      past.push(carry);
      for(const b of owner.blocks) for(let i=row*values;i<(row+1)*values;i+=97) out[i]=Math.fround(out[i]*.75+b*.01+carry*.001);
    }
    if(!tail) return Buffer.concat([frame.subarray(0,16),Buffer.from(out.buffer)]);
    const short=new Float32Array(rows*headRowBytes/4);
    for(let row=0;row<rows;row++) for(let i=0;i<headRowBytes/4;i++) short[row*headRowBytes/4+i]=out[row*values+i*3];
    return Buffer.concat([frame.subarray(0,16),Buffer.from(short.buffer)]);
  }};
}
async function socketPair(t,delayMs=0) {
  const server=createServer().listen(0,'127.0.0.1');
  await once(server,'listening');
  const other=once(server,'connection'),a=connect(server.address().port,'127.0.0.1');
  const [[b]]=await Promise.all([other,once(a,'connect')]);
  server.close();
  for(const s of [a,b]) {s.setNoDelay(true);s.on('error',()=>{});t.after(()=>s.destroy());}
  return [a,b];
}
function frame(seq,pos,rows,seed=1) {
  const f=Buffer.alloc(16+rows*segmentRowBytes);
  f.write('MSG1');f.writeUInt32LE(seq,4);f.writeUInt32LE(3,8);f.writeUInt32LE(pos*65536+rows,12);
  for(let i=16,n=0;i<f.length;i+=4,n++) f.writeFloatLE(Math.sin(n*.37+pos+seed),i);
  return f;
}
async function chain(t,boxes,counts,{returnHead=false,formats=[],beat=boxes.length>1,beating,report=false,whole=false,onFrame,depth=4}={}) {
  const dir=await mkdtemp(join(tmpdir(),'moenet-chain-'));
  t.after(()=>rm(dir,{recursive:true,force:true}));
  for(const {file,bytes} of [...index.layers,index.tail]) {await writeFile(join(dir,file),'');await truncate(join(dir,file),bytes);}
  const [main,...others]=sites(boxes,counts,{returnHead}),links=[],listeners=[],recorders=[];
  const used=others.map(()=>[]);
  const open=box=>(owner,file,threads,options)=>calculator(owner,{tail:Boolean(options.tailPath),onFrame});
  const recorderFor=async site=>{
    const at=join(dir,'reports'+site);
    const r=new RunReporter({dir:at,version:'0.0.0',peer:true,sites:boxes.length+1,site,role:site?'worker':'coordinator',log(){}});
    r.begin('setup');
    recorders.push({at,r});
    return r;
  };
  for(const [i,site] of others.entries()) {
    site.verifyShard=async(part)=>{used[i].push(part);return true;};
    const [a,b]=await socketPair(t);
    links.push([a,b]);
    const channel={socket:b,read:reader(b,true),beat,beating,...(report&&{recorder:await recorderFor(i+1),report:{peer:true}})};
    const l=await startGpuListener(index,site,dir,open(i+1),channel);
    l.done.catch(()=>{});
    t.after(()=>l.close());
    listeners.push(l);
  }
  main.verifyShard=async()=>true;
  const recorder=report?await recorderFor(0):undefined;
  const peers=links.map(([a],i)=>({socket:a,read:reader(a,true),beat,beating,linkFormat:formats[i],report}));
  const route=await connectGpuSite(index,main,dir,open(0),{...(peers.length>1?{peers}:peers[0]),recorder,report:{peer:report},wholeFrames:whole},depth);
  t.after(()=>route.close());
  route.useFormat(peers.map(p=>p.linkFormat));
  const reports=async()=>Promise.all(recorders.sort((x,y)=>x.r.site-y.r.site).map(async({at})=>{
    const names=await readdir(at);
    return JSON.parse(await readFile(join(at,names.at(-1)),'utf8'));
  }));
  return {route,links,listeners,used,recorder,reports};
}
// A prompt in flight at once, then single rounds with two rollbacks.
async function request(route,first=1) {
  route.begin(profiles.loopback);
  const out=[];
  out.push(...await Promise.all([0,1,2,3].map(i=>route.compute(frame(first+i,i*8,8)))));
  for(const [i,[pos,rows]] of [[32,4],[34,5],[39,1],[37,3]].entries()) out.push(await route.compute(frame(first+4+i,pos,rows,i+2)));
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
  for(const formats of [['float32','int8'],['int8','float32'],['bf16','int8']])
    assert.equal((await request((await chain(t,[1,1],[10,8,10],{formats})).route)).length,8);
});

test('the hello names route and box in a longer chain only',()=>{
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
  await pause(200);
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
  await limitDone(c.listeners[1-lost].done);
  await pause(100);
  const all=await c.reports(),kept=[all[0],all[2-lost]];
  for(const r of kept) {
    assert.equal(r.status,'failed');
    assert.deepEqual(r.missing,[{site:lost+1,reason:'connection-lost'}]);
    assert.deepEqual(r.sites.map(p=>p.site),[0,2-lost]);
  }
  assert.equal(all[0].sites[1].status,'stopped');
});
const limitDone=p=>Promise.race([p.catch(()=>{}),pause(8000).then(()=>assert.fail('still running'))]);

test('a failing machine names itself, and the others learn of it',async t=>{
  for(const bad of [1,2]) {
    const c=await chain(t,[1,1],[10,8,10],{report:true,async onFrame({seq,owner}) {if(seq===5&&owner.box===bad) throw Error('out of memory');}});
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
