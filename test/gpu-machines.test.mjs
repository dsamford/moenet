// Enrolment, planning and whole sessions with several machines over mutual TLS,
// with the real server, worker and site runner. The GPUs and the decoder are
// stand-ins, the model files are empty and have only their size.
import test from 'node:test';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {fileURLToPath} from 'node:url';
import {placeholder} from './gpu-placeholder.mjs';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {once} from 'node:events';
import {cp,mkdir,mkdtemp,readFile,rm,writeFile} from 'node:fs/promises';
import {createConnection,createServer,Server,Socket} from 'node:net';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {connect as connectTls} from 'node:tls';
import {setTimeout as delay} from 'node:timers/promises';
import {layerFile,layerIndex} from '../runtime/wan/layer-files.mjs';
import {heldLayers} from '../runtime/wan/gpu-transfer.mjs';
import {workerSummary} from '../runtime/wan/gpu-native.mjs';
import {limit,send} from '../runtime/wan/peer.mjs';
import {gpuPlan,remoteCards,siteConfig,siteLayers} from '../tools/gpu-plan.mjs';
import {chooseChain,describeChain,reviewChain} from '../tools/gpu-chain-plan.mjs';
import {connectFlash,control,joinFlash,joinServer,startServer} from '../tools/gpu-registration.mjs';
import {compare,loadReport,readReport,render,reportFiles} from '../tools/gpu-report.mjs';
import {runSite} from '../tools/gpu-sites.mjs';
import {PeerSite} from '../tools/gpu-peer-links.mjs';
import {calculator,standInDecoder} from './chain-fakes.mjs';
import {shareFolder} from '../tools/gpu-registration.mjs';
import {duplexPair} from 'node:stream';
import {flashCodec} from '../runtime/wan/flash-codec.mjs';
import {isBeat} from '../runtime/wan/run-report.mjs';
import {serveFlashHop} from '../runtime/wan/flash-chain.mjs';
import {flashPins} from '../runtime/wan/flash-expert-pins.mjs';
import {flashRoute,runFlashSite} from '../runtime/wan/flash-runtime.mjs';
import {reader} from '../runtime/wan/transport.mjs';

const flashSnapshot=JSON.parse(await readFile(new URL('../examples/flash-lab.json',import.meta.url)));
flashSnapshot.context=32768;
for(const [s,{devices}] of flashSnapshot.sites.entries()) for(const [i,d] of devices.entries()) d.pci='0000:'+s+i+':00.0';

process.env.MOENET_GPU_TIMING='0';
const host='127.0.0.1',profile='mxfp4-q8',GiB=2**30,tokens=4096;
const all=Array.from({length:28},(_,i)=>i),range=(a,b)=>all.slice(a-1,b);
const sum=a=>a.reduce((x,y)=>x+y,0);
const sha=x=>createHash('sha256').update(x).digest('hex');

// ---- Planning ----
const card=(id,gib,x={})=>({id,freeBytes:Math.round(gib*GiB),...x});
const main=(gib=30)=>({id:'coordinator',cards:[card('Vulkan0',gib)],held:all});
const machine=(id,sizes,x={})=>({id,cards:sizes.map((g,i)=>card('Vulkan'+i,g)),held:[],download:true,rttMs:42,upMbps:265,downMbps:265,link:'internet',tail:true,...x});
const choose=o=>chooseChain({tokens:16384,outputCap:4096,rows:16,profile,depth:12,...o});

test('a machine that only slows the output stays unused, with a reason, and can be forced in or out',()=>{
  const machines=[machine('aaaa',[31,31]),machine('bbbb',[15])];
  const auto=choose({coordinator:main(),machines});
  assert.deepEqual(auto.ids,['aaaa']);
  assert.equal(auto.unused.length,1);
  assert.match(describeChain(auto)[1],/^Machine bbbb unused: with it about \d+ instead of \d+ tokens per second, because/);
  const forced=choose({coordinator:main(),machines,include:['bbbb']});
  assert.deepEqual([...forced.ids].sort(),['aaaa','bbbb']);
  assert.ok(forced.roundMs>auto.roundMs+42);
  assert.deepEqual(choose({coordinator:main(),machines:[...machines,machine('cccc',[31,31])],exclude:['aaaa']}).ids,['cccc']);
  assert.throws(()=>choose({coordinator:main(),machines,include:['bbbb'],exclude:['bbbb']}),/both/);
  assert.throws(()=>choose({coordinator:main(),machines,include:['dddd']}),/not ready/);
  assert.equal(choose({coordinator:main(),machines,depth:1}).returnMode,'full');
  const larger=choose({coordinator:main(),machines:Array.from({length:9},(_,i)=>machine(String(i),[31]))});
  assert.equal(larger.ids.length+larger.unused.length,9);
  // Not even a forced machine may exceed its memory.
  assert.throws(()=>choose({coordinator:main(),machines:[machine('aaaa',[31,31]),machine('bbbb',[1])],include:['bbbb']}),/Insufficient.*requested machines.*machine bbbb Vulkan0 short by \d+ bytes/);
});

test('a machine joins when the model does not fit without it, and a shortage names every byte',()=>{
  const machines=[machine('aaaa',[31]),machine('bbbb',[15])];
  const plan=choose({coordinator:main(18),machines});
  assert.deepEqual([...plan.ids].sort(),['aaaa','bbbb']);
  assert.equal(sum(plan.layerCounts),28);
  for(const d of plan.devices) assert.ok(d.spareBytes>=0);
  const small=[machine('aaaa',[20]),machine('bbbb',[12])];
  let missing;
  assert.throws(()=>choose({coordinator:main(12),machines:small}),e=>{
    missing=sum([...e.message.matchAll(/short by (\d+) bytes/g)].map(m=>Number(m[1])));
    return /^Insufficient GPU memory/.test(e.message);
  });
  // With that much more on each card that is short, it fits.
  const more=f=>[machine('aaaa',[20+f]),machine('bbbb',[12+f])];
  assert.ok(missing>0);
  choose({coordinator:main(12+missing/GiB),machines:more(missing/GiB)});
});

test('the chosen chain is as good as every order and cut, tried one by one',()=>{
  const machines=[machine('aaaa',[13],{rttMs:15}),machine('bbbb',[17],{rttMs:60,tail:false}),machine('cccc',[12],{rttMs:1,upMbps:940,downMbps:940,link:'local'})];
  const plan=choose({coordinator:main(20),machines});
  let best=Infinity;
  for(const a of machines) for(const b of machines) for(const c of machines) {
    const list=[...new Set([a,b,c])];
    try {best=Math.min(best,choose({coordinator:main(20),machines,order:list.map(m=>m.id)}).roundMs);} catch(e) {assert.match(e.message,/Insufficient/);}
  }
  assert.ok(plan.roundMs<=best*1.1+1e-9);
  // The middle machine needs no tail file, and without one last the reply is long.
  assert.equal(plan.returnMode,machines.find(m=>m.id===plan.ids.at(-1)).tail?'head':'full');
});

test('held files, link formats, measured order and a loaded chain are respected',()=>{
  const a=machine('aaaa',[31],{held:range(1,14),download:false}),b=machine('bbbb',[31],{held:range(8,28),download:false});
  const plan=choose({coordinator:main(12),machines:[b,a]});
  assert.deepEqual(plan.ids,['aaaa','bbbb']);
  assert.throws(()=>choose({coordinator:{...main(12),held:range(1,3)},machines:[machine('aaaa',[31],{held:range(3,9),download:false}),machine('bbbb',[31],{held:range(12,28),download:false})]}),/layer files/);
  const two=format=>choose({coordinator:main(),machines:[machine('aaaa',[31,31],{format}),machine('bbbb',[15],{format})],include:['bbbb']});
  // Each batch goes up twice. int8 takes 28% of the bytes.
  const ratio=two('int8').promptTokensPerSecond/two('float32').promptTokensPerSecond;
  assert.ok(ratio>2.5&&ratio<3.7,String(ratio));
  // Of two equally good orders, the one that needs no download.
  const ends=[machine('aaaa',[31],{held:range(19,28)}),machine('bbbb',[31])],apart=choose({coordinator:main(20),machines:ends,include:['aaaa','bbbb']});
  assert.equal(apart.ids[1],'aaaa');
  const near=[machine('aaaa',[31,31]),machine('bbbb',[31,31],{rttMs:41})];
  assert.deepEqual(choose({coordinator:main(),machines:near}).ids,['bbbb']);
  assert.deepEqual(choose({coordinator:main(),machines:near,current:['aaaa']}).ids,['aaaa']);
  near[1].rttMs=5;
  assert.deepEqual(choose({coordinator:main(),machines:near,current:['aaaa']}).ids,['bbbb']);
});

test('a loaded chain moves its cuts only for a reason',()=>{
  const total={totalBytes:32*GiB},machines=[machine('aaaa',[31]),machine('bbbb',[31])].map(m=>({...m,cards:m.cards.map(c=>({...c,...total}))}));
  const options={tokens:16384,outputCap:4096,rows:16,profile,depth:12,coordinator:{...main(31),cards:[card('Vulkan0',31,total)]},machines};
  const placement=chooseChain({...options,include:['aaaa','bbbb'],spare:true});
  const used=(free)=>({...options,coordinator:{...options.coordinator,cards:[{...options.coordinator.cards[0],freeBytes:31*GiB-placement.devices[0].estimatedVramBytes}]},
    machines:placement.ids.map((id,i)=>({...machines.find(m=>m.id===id),cards:[card('Vulkan0',0,{...total,freeBytes:free??31*GiB-placement.devices[i+1].estimatedVramBytes})]}))});
  assert.equal(reviewChain(used(),placement).reload,false);
  const slow=used();
  slow.machines[1].cards[0].freeBytes=0;
  slow.machines[1].cards[0].vramLimitBytes=10*GiB;
  const review=reviewChain(slow,placement);
  assert.deepEqual([review.reload,review.reason],[true,'limits']);
  assert.ok(review.to[2]<review.from[2]);
});

test('eight forced machines fit across heterogeneous cards and keep a fixed order',()=>{
  const machines=Array.from({length:8},(_,i)=>machine('m'+i,i%2?[12,9]:[17],{tail:i===4}));
  for(const [i,m] of machines.entries()) for(const c of m.cards) {
    c.layerMs=.8+i/10;
    c.worker=i%2?{backend:'hip',arch:'gfx1201'}:{backend:'cuda',arch:'sm_120'};
  }
  const include=machines.map(m=>m.id),opts={coordinator:main(16),machines,include,spare:true,returnMode:'head'};
  const plan=choose(opts);
  assert.deepEqual([...plan.ids].sort(),include);
  assert.equal(plan.ids.at(-1),'m4');
  assert.equal(plan.layerCounts.length,13);
  assert.equal(sum(plan.layerCounts),28);
  assert.ok(plan.devices.every(d=>d.spareBytes>=0));
  const fixed=choose({...opts,order:plan.ids});
  assert.deepEqual(fixed.layerCounts,plan.layerCounts);
  assert.deepEqual(fixed.devices,plan.devices);
});

test('a large cache-only pool finds the only legal order, down to the final byte',()=>{
  const coordinator={...main(31),held:range(1,4)};
  const machines=[6,2,7,4,1,0,5,3].map(i=>machine('m'+i,i===4?[12,12]:[16],{
    held:range(5+3*i,7+3*i),download:false,tail:i===7}));
  const opts={coordinator,machines,returnMode:'head',spare:true};
  const plan=choose(opts);
  assert.deepEqual(plan.ids,Array.from({length:8},(_,i)=>'m'+i));
  assert.equal(plan.fetch,0);
  assert.equal(plan.layerCounts[0],4);
  const last=machines.find(m=>m.id==='m7'),first=machines.find(m=>m.id==='m0');
  last.cards[0].vramLimitBytes=plan.devices.at(-1).estimatedVramBytes;
  coordinator.cards[0].vramLimitBytes=plan.devices[0].estimatedVramBytes;
  const exact=choose(opts);
  assert.equal(exact.devices[0].spareBytes,0);
  assert.equal(exact.devices.at(-1).spareBytes,0);
  last.cards[0].vramLimitBytes--;
  assert.throws(()=>choose(opts),/machine m7 Vulkan0 short by 1 bytes/);
  first.held.pop();
  assert.throws(()=>choose(opts),/No layer split fits the layer files/);
});

test('large automatic pools honor exclusions, resident preference and the machine limit',()=>{
  const machines=Array.from({length:8},(_,i)=>machine('m'+i,[31,31],{rttMs:i===0?41:i===1?42:120}));
  const opts={machines,coordinator:main(),spare:true};
  const plan=choose(opts);
  assert.deepEqual(plan.ids,['m0']);
  assert.equal(plan.unused.length,7);
  assert.deepEqual(choose({...opts,current:['m1']}).ids,['m1']);
  assert.deepEqual(choose({...opts,exclude:['m0']}).ids,['m1']);
  assert.deepEqual(choose({...opts,include:['m3'],most:1}).ids,['m3']);
  const tooSmall=machines.map(m=>machine(m.id,[1]));
  assert.throws(()=>choose({...opts,machines:tooSmall,include:tooSmall.map(m=>m.id)}),/Insufficient GPU memory.*short by/);
});

// ---- Sessions ----
const resident={'allow-inference':true,'cache-only':true,resident:true,tail:true};
async function files(dir,parts,tail=true) {
  await mkdir(dir,{recursive:true});
  const index=layerIndex(profile);
  for(const {file,bytes} of [...parts.map(i=>index.layers[i]),...(tail?[index.tail]:[])]) await placeholder(join(dir,file),bytes);
}
async function lab(t,{free={},fault={},server:serverOptions={},segments=false,peerOptions}={}) {
  t.mock.method(console,'error',()=>{});
  t.mock.method(console,'log',()=>{});
  const root=await mkdtemp(join(tmpdir(),'moenet-machines-')),state=join(root,'server'),dir=join(root,'model');
  await files(dir,all);
  if(segments) await writeFile(join(dir,'manifest.json'),'{}');
  const logs=[],sent=[],seen=[];
  const names=cfg=>cfg.site==='windows'?[cfg.windowsDevice,...cfg.windowsWorkers??[]]:cfg.linuxDevices;
  const cardsOf=(cfg,name)=>names(cfg).map((id,i)=>({id,name:'AMD Radeon AI PRO R9700',freeBytes:Math.round((free[name]??31)*GiB),totalBytes:32*GiB}));
  const fakes=name=>({
    async check(config,n,_check,cache,cap,limits) {
      await fault.check?.(name);
      const site=siteConfig(config,n,cap,limits);
      site.verifyShard=async part=>{seen.push([name,part]);return true;};
      const local=fault.native&&names(config).map(id=>fault.native(name,id));
      if(local) site.natives=Object.fromEntries(local.map(w=>[w.id,w]));
      const plan=gpuPlan(n,remoteCards(config),profile,config.layerCounts,cap,limits.rows,limits.draftMode,limits.returnHead,[],limits.policy,siteLayers(config));
      return {plan,site,manifest:layerIndex(profile),gpu:plan.sites[config.site].gpus.map((g,i)=>({...cardsOf(config,name)[i],worker:g.index})),workers:local?.map(workerSummary)??names(config).map(id=>({id,backend:'vulkan'}))};
    },
    worker:(owner,_file,_threads,options)=>calculator(owner,{tail:Boolean(options.tailPath),onFrame:f=>fault.frame?.(name,f)}),
    decoder:standInDecoder({onRound:i=>fault.round?.(i)}),
    inventory:async(config,plan)=>cardsOf(config,name).map((c,i)=>({...c,worker:plan.sites[config.site].gpus[i].index}))
  });
  const cache=async cfg=>({held:await heldLayers(cfg.dir,cfg.profile),verifyMs:1,reusedBytes:0,fullCache:false,async recheck(){},async verify() {throw Error('Reached the model files');}});
  const hooks=name=>({peerOptions,log:line=>logs.push(name+': '+line),prepareLayers:cache,prepare:async()=>({reusedBytes:1,verifyMs:1,fullCache:false,async recheck(){}}),probe:async cfg=>cardsOf(cfg,name).map((c,i)=>({...c,card:fault.card?.(name,i)})),marks:async cfg=>fault.marks?.(name),
    ...(fault.native&&{resolveLocal:async cfg=>names(cfg).map(id=>fault.native(name,id)),testLocal:async(list,_file,{mayTest}={})=>{if(mayTest===false) fault.rechecked?.(name);return list;},time:async()=>({ms8:1,ms16:1.5})}),
    runFlash:fault.runFlash,flashProbe:fault.flashProbe,beating:fault.beating,...(!(fault.realStart&&name==='coordinator')&&{run:(args,channel)=>runSite(args,channel,fakes(name))}),
    sendFiles:async()=>({transferredBytes:0,reusedBytes:0}),receiveFiles:async()=>({transferredBytes:0,reusedBytes:0}),
    async sendLayer(socket,read,_dir,o) {fault.transfer?.(o);sent.push(o.parts);await send(socket,Buffer.from([o.parts.length,...o.parts]));return {transferredBytes:o.parts.length,reusedBytes:0};},
    async receiveLayer(_socket,read,to,{assigned,held=[]}) {
      const [n]=await read(1),parts=n?[...await read(n)]:[];
      assert.ok(parts.every(p=>assigned.includes(p))&&assigned.every(p=>held.includes(p)||parts.includes(p)),'Other layers than assigned');
      await files(to,parts);return {parts,transferredBytes:n,reusedBytes:0};}});
  const listener=createServer().listen(0,host);
  await once(listener,'listening');
  const {port}=listener.address();
  await new Promise(resolve=>listener.close(resolve));
  const server=await startServer({state,bind:host,port,profile,'model-dir':dir,...serverOptions},hooks('coordinator'));
  t.after(async()=>{await server.close();await rm(root,{recursive:true,force:true,maxRetries:5,retryDelay:100});});
  const status=id=>server.status().workers.find(w=>w.id===id);
  const until=async(id,wanted)=>{
    for(let i=0;i<1500;i++) {if(status(id)?.status===wanted) return;await delay(10);}
    assert.fail('Did not reach '+wanted+' but '+status(id)?.status+', '+status(id)?.last+'\n'+logs.slice(-12).join('\n'));
  };
  const place=name=>join(root,name,'chain4-'+profile);
  async function enroll(name,devices='Vulkan0',extra={}) {
    const job=joinServer({state:join(root,name),profile,join:host,port,pin:server.pin,hostname:name,'linux-devices':devices,'sync-only':true,...extra},hooks(name));
    job.catch(()=>{});
    while(!server.status().pending.length) await Promise.race([delay(10),job.then(()=>assert.fail('Ended early'))]);
    const {id}=server.status().pending[0];
    await control(state,{command:'approve',id});
    if(!extra['allow-inference']) await limit(job,15000);
    return id;
  }
  const start=(name,options=resident)=>{const job=joinServer({state:join(root,name),profile,...options},hooks(name));job.catch(()=>{});return job;};
  const run=(n,options={})=>control(state,{command:'run',tokens,outputTokens:40,rows:16,pipeline:4,out:join(root,'out'+n+'.json'),...options});
  const result=async n=>JSON.parse(await readFile(join(root,'out'+n+'.json'),'utf8'));
  const reports=async name=>Promise.all((await reportFiles(join(root,name,'reports'))).map(async f=>readReport(await readFile(f,'utf8'))));
  return {root,state,dir,port,server,logs,sent,seen,status,until,place,enroll,start,run,result,reports};
}

test('three machines give the tokens and hashes of two, keep their weights loaded and all get the report',async t=>{
  let probes=0;
  // Pin both formats for bitwise comparisons. Under CPU load, separate
  // loopback peers can fall on different sides of the WAN RTT threshold.
  const exact={'wan-format':'float32','lan-format':'float32'};
  const l=await lab(t,{server:{...exact,'internet-peer':host},fault:{card:name=>{if(name==='one') probes++;}}}),ids=[];
  for(const [name,devices] of [['one','Vulkan0,Vulkan1'],['two','Vulkan0'],['three','Vulkan0']]) {
    ids.push(await l.enroll(name,devices));
    await files(l.place(name),all);
  }
  const jobs=['one','two','three'].map(n=>l.start(n));
  for(const id of ids) await l.until(id,'ready');
  probes=0;
  const text=await l.run(1,{with:ids.slice(1),without:[ids[0]]});
  assert.equal(probes,0,'an excluded machine must not receive a probe');
  assert.match(text,/^Chain: coordinator layers 1-\d+, machine/);
  const {machines,layerCounts}=l.server.status().chain;
  for(const id of ids.slice(1)) assert.ok(machines.includes(id));
  for(const id of machines) await l.until(id,'resident');
  const first=await l.result(1);
  assert.equal(first.returnMode,'head');
  assert.deepEqual(first.linkFormats,['float32','float32']);
  assert.equal(sum(l.server.status().chain.layerCounts),28);
  assert.deepEqual(l.server.status().chain.layerCounts,layerCounts);
  // The same weights serve the next request. A code or other machines are refused.
  const opened=l.seen.length;
  await assert.rejects(l.run(2,{without:[machines[0]]}),/Release/);
  await l.run(2);
  for(const id of machines) await l.until(id,'running');
  for(const id of machines) await l.until(id,'resident');
  const second=await l.result(2);
  assert.equal(second.residency.reused,true);
  assert.equal(l.seen.length,opened);
  assert.deepEqual([second.tokens,second.logitHashes,second.prefixes],[first.tokens,first.logitHashes,first.prefixes]);
  // Every machine opened only its own layers, and only the last one the tail.
  let at=layerCounts[0],k=1;
  const held={one:2,two:1,three:1};
  for(const [i,id] of machines.entries()) {
    const name=['one','two','three'][ids.indexOf(id)],n=sum(layerCounts.slice(k,k+held[name]));
    assert.deepEqual(l.seen.filter(s=>s[0]===name&&s[1]!=='tail').map(s=>s[1]),range(at+1,at+n));
    assert.equal(l.seen.some(s=>s[0]===name&&s[1]==='tail'),i===machines.length-1);
    at+=n;k+=held[name];
  }
  // Any member's code releases all.
  await control(l.state,{command:'release',id:machines[1]});
  await limit(Promise.all(machines.map(id=>jobs[ids.indexOf(id)])),15000);
  for(const id of machines) await l.until(id,'offline');
  const reports=await l.reports('server');
  assert.equal(reports.length,2);
  for(const r of reports) {
    assert.deepEqual([r.complete,r.status,r.sites.length],[true,'ok',machines.length+1]);
    assert.deepEqual(r.sites.flatMap(p=>p.gpus.map(g=>g.layers)),layerCounts);
    assert.ok(r.summary.rounds.partsMs.links>=0);
    for(const id of ids) assert.ok(!JSON.stringify(r).includes(id));
    for(const w of r.sites.flatMap(p=>p.gpus)) assert.ok(render(r).includes('W'+w.index));
  }
  assert.match(compare(...reports),/output tok\/s/);
  for(const id of machines) assert.deepEqual(await l.reports(['one','two','three'][ids.indexOf(id)]),reports);
  // The reference: one other machine with every other layer.
  const again=l.status(ids[0]).status==='ready'?jobs[0]:l.start('one');
  await l.until(ids[0],'ready');
  await l.run(3,{id:ids[0],returnMode:'head'});
  await l.until(ids[0],'resident');
  const two=await l.result(3);
  assert.equal(two.linkFormat,'float32');
  assert.deepEqual([two.tokens,two.logitHashes,two.prefixes],[first.tokens,first.logitHashes,first.prefixes]);
  await control(l.state,{command:'release',id:ids[0]});
  await limit(again,15000);
});

// The status of a session on the server's own cards.
async function reached(l,wanted) {
  for(let i=0;i<1500&&l.server.status().alone?.status!==wanted;i++) await delay(10);
  assert.equal(l.server.status().alone?.status,wanted,l.logs.slice(-8).join('\n'));
}

test('one computer runs every layer without another site, with the same tokens and one report',async t=>{
  const l=await lab(t,{server:{'windows-device':'Vulkan0,Vulkan1','lan-format':'float32','wan-format':'float32'}});
  await assert.rejects(l.run(0,{alone:true,with:['0123456789abcdef']}),/no other machine/);
  await assert.rejects(l.run(0,{alone:true,wanFormat:'int8'}),/no link format/);
  assert.match(await l.run(1,{alone:true}),/^Starting on this computer with layers \d+\/\d+ on Vulkan0, Vulkan1/);
  await reached(l,'resident');
  const first=await l.result(1),opened=l.seen.length;
  assert.equal(sum(l.server.status().alone.layerCounts),28);
  assert.deepEqual(first.workers.map(w=>[w.site,w.device]),[['windows','Vulkan0'],['windows','Vulkan1']]);
  assert.deepEqual([first.returnMode,first.linkFormat,first.transfer],['full','float32',null]);
  // The same weights serve the next request, and nothing else gets the cards.
  await assert.rejects(l.run(2),/release alone/);
  await assert.rejects(l.run(2,{alone:true,returnMode:'head'}),/Release the loaded session/);
  await assert.rejects(l.run(2,{alone:true,rows:8}),/Resident session requires/);
  assert.match(await l.run(2,{alone:true}),/loaded session on this computer/);
  await assert.rejects(l.run(3,{alone:true}),/idle coordinator/);
  await reached(l,'resident');
  const second=await l.result(2);
  assert.equal(second.residency.reused,true);
  assert.equal(l.seen.length,opened);
  await control(l.state,{command:'release',id:'alone'});
  await reached(l,'offline');
  await l.run(3,{alone:true,returnMode:'head'});
  await reached(l,'resident');
  const short=await l.result(3);
  assert.equal(short.returnMode,'head');
  assert.ok(l.seen.some(s=>s[1]==='tail'));
  await control(l.state,{command:'release',id:'alone'});
  await reached(l,'offline');
  const reports=await l.reports('server');
  assert.equal(reports.length,3);
  for(const r of reports) {
    assert.deepEqual([r.complete,r.status,r.sites.length,r.links.length],[true,'ok',1,0]);
    assert.equal(r.sites[0].gpus.length,2);
    assert.match(render(r),/W1/);
  }
  // The reference: the same request with another machine behind these cards.
  const id=await l.enroll('one');
  await files(l.place('one'),all);
  const job=l.start('one');
  await l.until(id,'ready');
  for(const [n,returnMode,same] of [[4,'full',[first,second]],[5,'head',[short]]]) {
    await l.run(n,{id,returnMode});
    await l.until(id,'running');
    await l.until(id,'resident');
    const two=await l.result(n);
    for(const other of same) assert.deepEqual([two.tokens,two.logitHashes,two.prefixes],[other.tokens,other.logitHashes,other.prefixes]);
  }
  await assert.rejects(l.run(6,{alone:true}),/Release the loaded session first/);
  await control(l.state,{command:'release',id});
  await limit(job,15000);
});

test('a session on one computer reports a failure and a stop, and frees the cards',async t=>{
  const fault={},l=await lab(t,{server:{'windows-device':'Vulkan0,Vulkan1,Vulkan2'},fault});
  fault.frame=(_name,f)=>{if(f.owner.index===2&&f.pos>=2048) throw Error('Card lost');};
  await l.run(1,{alone:true});
  await reached(l,'offline');
  assert.match(l.server.status().alone.last,/Card lost/);
  const [failed]=await l.reports('server');
  assert.deepEqual([failed.status,failed.sites.length,failed.sites[0].error.worker],['failed',1,2]);
  // Stopping the server during a request ends it with a report too.
  const {promise,resolve}=Promise.withResolvers();
  fault.frame=async(_name,f)=>{if(f.pos>=tokens) {resolve();await delay(30);}};
  await l.run(2,{alone:true,outputTokens:1000});
  await limit(promise,15000);
  await l.server.close();
  assert.equal((await l.reports('server')).filter(r=>r.status==='stopped').length,1);
});

test('a small machine is sized to its memory and receives its own layers when a run needs it',async t=>{
  const free={coordinator:22,big:22,small:15},transfers=[],l=await lab(t,{free,fault:{transfer:details=>transfers.push(details)}});
  // Alone, the small one cannot hold the rest, so nothing is sent yet.
  const small=await l.enroll('small');
  assert.deepEqual(await heldLayers(l.place('small'),profile),[]);
  assert.ok(l.logs.some(x=>/cannot hold all remaining layers/.test(x)));
  const big=await l.enroll('big');
  transfers.length=0;
  const jobs=['small','big'].map(n=>l.start(n,{'allow-inference':true}));
  await l.until(small,'ready');await l.until(big,'ready');
  assert.deepEqual(transfers,[],'no model transfer before a request selects these machines');
  const text=await l.run(1);
  await limit(Promise.all(jobs),30000);
  const report=await l.result(1),{devices,ids,layerCounts}=report.placement;
  assert.deepEqual([...ids].sort(),[big,small].sort());
  assert.ok(transfers.length>0&&transfers.every(t=>!t.tail),'no unrequested tail during a run');
  for(const d of devices) assert.ok(d.spareBytes>=0);
  assert.match(text,/Starting/);
  let at=layerCounts[0];
  for(const [i,id] of ids.entries()) {
    const name=id===small?'small':'big',n=layerCounts[i+1],has=await heldLayers(l.place(name),profile);
    for(const p of range(at+1,at+n)) assert.ok(has.includes(p),name+' '+p);
    if(name==='small') assert.ok(has.length<=8,String(has));
    at+=n;
  }
});

test('a shortage, a forced machine without room and a missing machine are refused, and all stay ready',async t=>{
  const free={coordinator:12,a:12,b:6},l=await lab(t,{free}),ids=[];
  for(const name of ['a','b']) {ids.push(await l.enroll(name));await files(l.place(name),all);l.start(name);}
  for(const id of ids) await l.until(id,'ready');
  await assert.rejects(l.run(1),/Insufficient GPU memory.*short by \d+ bytes/);
  await assert.rejects(l.run(1,{with:['0'.repeat(16)]}),/not ready/);
  await assert.rejects(l.run(1,{with:[ids[0]],without:[ids[0]]}),/both included and excluded/);
  await assert.rejects(l.run(1,{without:ids}),/No machine is left/);
  await assert.rejects(l.run(1,{returnMode:'invalid'}),/Choose --return/);
  await assert.rejects(l.run(1,{returnMode:'head',pipeline:1}),/pipeline depth/);
  await assert.rejects(l.run(1,{id:ids[0],with:[ids[1]]}),/one worker code/);
  free.coordinator=free.a=31;
  free.b=1;
  await assert.rejects(l.run(1,{with:[ids[1]]}),/Insufficient.*short by/);
  for(const id of ids) assert.equal(l.status(id).status,'ready');
  free.b=0;
  const text=await l.run(1);
  assert.match(text,new RegExp('Machine '+ids[1]+' unused: '));
  assert.ok(!/\d+\.\d+\.\d+\.\d+/.test(text));
  await l.until(ids[0],'resident');
  assert.equal(l.status(ids[1]).status,'ready');
  await control(l.state,{command:'release',id:ids[0]});
});

test('unequal cards without layer times are named, and a machine that would refuse them is left out',async t=>{
  const fault={card:(name,i)=>name==='c'?'Card '+i:name},l=await lab(t,{fault}),ids=[];
  for(const [name,devices] of [['a','Vulkan0'],['b','Vulkan0'],['c','Vulkan0,Vulkan1']]) {ids.push(await l.enroll(name,devices));await files(l.place(name),all);l.start(name);}
  for(const id of ids) await l.until(id,'ready');
  await assert.rejects(l.run(1,{with:[ids[2]]}),new RegExp('Machine '+ids[2]+': Different GPU models.*--layer-ms'));
  const text=await l.run(1);
  assert.match(text,new RegExp('Machine '+ids[2]+' unused: Different GPU models'));
  assert.match(text,/general layer time for [a-f0-9]{16}, [a-f0-9]{16}\./);
  const used=ids.find(id=>l.status(id).status!=='ready');
  await l.until(used,'resident');
  await control(l.state,{command:'release',id:used});
});

// The first session of a Vulkan card runs a block test before the site answers.
test('a machine that prepares for longer than the silence limit is still waited for',async t=>{
  const l=await lab(t,{fault:{beating:{everyMs:50,silentMs:400},check:name=>name==='two'?delay(1500):undefined}});
  const ids=[await l.enroll('one'),await l.enroll('two')];
  for(const name of ['one','two']) {await files(l.place(name),all);l.start(name);}
  for(const id of ids) await l.until(id,'ready');
  await l.run(1,{with:ids});
  for(const id of ids) await l.until(id,'resident');
  assert.equal((await l.result(1)).tokens.length,40);
});

// The coordinator keeps its real site runner here, up to the check of the model
// files. Everything before that must work on Windows and Linux.
test('a run on either operating system reaches the real start of the coordinator',async t=>{
  const {HOME}=process.env,home=await mkdtemp(join(tmpdir(),'moenet-programs-')),bin=join(home,'.cache','moenet-phase0-vulkan','build','bin');
  t.after(async()=>{if(HOME===undefined) delete process.env.HOME;else process.env.HOME=HOME;await rm(home,{recursive:true,force:true});});
  await mkdir(bin,{recursive:true});
  for(const name of ['moenet-segment','moenet-decode']) await writeFile(join(bin,name),'');
  process.env.HOME=home;
  // A Windows source tree has no other folder for its programs.
  const reached=process.platform==='win32'?/Reached the model files|moenet-(segment|decode)\.exe/:/Reached the model files/;
  const l=await lab(t,{fault:{realStart:true}}),ids=[await l.enroll('one'),await l.enroll('two')];
  for(const name of ['one','two']) await files(l.place(name),all);
  l.start('two');
  for(const request of [{id:ids[0]},{with:ids}]) {
    const first=l.start('one');
    for(const id of ids) await l.until(id,'ready');
    assert.match(await l.run(1,request),/Starting/);
    for(const id of request.with??[ids[0]]) {await l.until(id,'offline');assert.match(l.status(id).last,reached);}
    // Offline marks the coordinator's socket close. The worker can still be
    // releasing its state lock before this test starts it again.
    await limit(Promise.allSettled([first]),15000);
  }
});

// Internet links pack the values and local ones don't, each on its own.
test('each link of a chain gets the usual format of its class, unless a run names one',async t=>{
  const l=await lab(t),ids=[await l.enroll('far'),await l.enroll('near')];
  for(const name of ['far','near']) await files(l.place(name),all);
  l.start('far',{...resident,'internet-peer':[l.server.pin]});
  l.start('near');
  for(const id of ids) await l.until(id,'ready');
  const formats=async n=>{
    for(const id of ids) await l.until(id,'resident');
    const {linkFormats}=await l.result(n),{machines}=l.server.status().chain;
    return ids.map(id=>linkFormats[machines.indexOf(id)]);
  };
  assert.match(await l.run(1,{with:ids}),new RegExp(ids[0]+' int8 over the internet'));
  assert.deepEqual(await formats(1),['int8','float32']);
  await l.run(2,{wanFormat:'float32',lanFormat:'bf16'});
  while(!await l.result(2).catch(()=>null)) await delay(10);
  assert.deepEqual(await formats(2),['float32','bf16']);
});

// What the site announced is checked again right before its workers start.
test('a card that changes after joining stops the start of a chain on every machine',async t=>{
  const checked=[];
  let changed;
  const native=(name,id)=>({id,name:'Test card',backend:'hip',path:'matrix',experts:'int8',arch:'gfx1201',driver:'HIP 7.2',index:0,slots:'0',
    pci:'0000:0'+(name===changed?9:1)+':00.0',pciId:'1002:7551',sha256:{worker:'a'.repeat(64),library:'b'.repeat(64)}});
  for(const name of [undefined,'coordinator','one','two']) {
    changed=undefined;checked.length=0;
    const l=await lab(t,{fault:{native,rechecked:n=>checked.push(n)}}),ids=[await l.enroll('one'),await l.enroll('two')];
    for(const n of ['one','two']) {await files(l.place(n),all);l.start(n);}
    for(const id of ids) await l.until(id,'ready');
    changed=name;
    await l.run(1,{with:ids});
    if(name) {
      for(const id of ids) await l.until(id,'offline');
      assert.ok(!checked.includes(name));
      await assert.rejects(l.result(1),/ENOENT/);
    } else {
      for(const id of ids) await l.until(id,'resident');
      assert.deepEqual(checked.sort(),['coordinator','one','two']);
    }
  }
});

test('the measured layer time of the coordinator counts for a chain too',async t=>{
  const counts=[];
  for(const ms of ['Vulkan0=1:0.5','Vulkan0=8:8']) {
    const l=await lab(t,{server:{'layer-ms':ms}}),ids=[];
    for(const name of ['a','b']) {ids.push(await l.enroll(name));await files(l.place(name),all);l.start(name);}
    for(const id of ids) await l.until(id,'ready');
    await l.run(1,{with:ids});
    counts.push(l.server.status().chain.layerCounts[0]);
    for(const id of ids) await l.until(id,'resident');
    await control(l.state,{command:'release',id:ids[0]});
  }
  assert.ok(counts[0]>counts[1],counts.join(' '));
});

test('one card in two containers of a computer is refused',async t=>{
  const l=await lab(t,{fault:{marks:name=>[(name==='c'?'c':'a').repeat(32)].map(m=>name==='coordinator'?'f'.repeat(32):m)}});
  const a=await l.enroll('a'),b=await l.enroll('b'),c=await l.enroll('c');
  for(const n of ['a','b','c']) await files(l.place(n),all);
  l.start('a');await l.until(a,'ready');
  await assert.rejects(l.start('b'),/already in use by machine/);
  l.start('c');await l.until(c,'ready');
  assert.equal(l.status(b).status,'offline');
});

for(const [name,victim] of [['first',0],['last',1]]) for(const moment of ['the prompt','the output','the pause between requests'])
  test('losing the '+name+' machine in '+moment+' ends the session for all, and the coordinator goes on',async t=>{
  let armed=true,order;
  const fault={},l=await lab(t,{fault}),ids=[];
  for(const name of ['a','b']) {ids.push(await l.enroll(name));await files(l.place(name),all);}
  const jobs=['a','b'].map(n=>l.start(n));
  for(const id of ids) await l.until(id,'ready');
  fault.frame=(who,{pos,owner})=>{
    if(!armed||moment.startsWith('the pause')||owner.box!==victim+1) return;
    if(moment==='the prompt'?pos===640:pos>=tokens+3) {armed=false;throw Error('device lost');}
  };
  await l.run(1,{with:ids});
  order=l.server.status().chain.machines;
  if(moment.startsWith('the pause')) {
    for(const id of ids) await l.until(id,'resident');
    await control(l.state,{command:'revoke',id:order[victim]});
    await l.until(order[1-victim],'offline');
  } else {
    for(const id of ids) await l.until(id,'offline');
    await limit(Promise.allSettled(jobs),20000);
    const [r]=await l.reports('server');
    assert.deepEqual([r.complete,r.status],[true,'failed']);
    assert.equal(r.sites[victim+1].error.reason,'device-lost');
    assert.deepEqual((await l.reports(['a','b'][ids.indexOf(order[1-victim])])),[r]);
  }
  await limit(Promise.allSettled(jobs),20000);
  assert.equal(l.server.status().chain,undefined);
  // The remaining machine comes back for a session of two.
  const left=order[1-victim],name2=['a','b'][ids.indexOf(left)];
  l.start(name2);
  await l.until(left,'ready');
  await l.run(2);
  await l.until(left,'resident');
  await control(l.state,{command:'release',id:left});
});

test('a worker without layer files never joins a chain, and a second command cannot interrupt planning',async t=>{
  const l=await lab(t,{segments:true}),ids=[];
  for(const name of ['a','b']) {ids.push(await l.enroll(name));await files(l.place(name),all);}
  await mkdir(join(l.root,'old'),{mode:0o700});
  await mkdir(l.place('old'));
  await writeFile(join(l.place('old'),'manifest.json'),'{}');
  const old=await l.enroll('old');
  for(const name of ['a','b','old']) l.start(name,{...resident,tail:undefined});
  for(const id of [...ids,old]) await l.until(id,'ready');
  assert.equal(l.status(old).moreMachines,undefined);
  assert.equal(l.status(ids[0]).moreMachines,true);
  assert.ok(l.status(ids[0]).speed.upMbps>0);
  await assert.rejects(l.run(1,{with:[old,ids[0]]}),/needs this version and one file per layer/);
  // Either command may arrive first. One starts, the other is refused.
  const both=await Promise.allSettled([1,2].map(n=>l.run(n,{with:ids})));
  const [started]=both.filter(r=>r.status==='fulfilled'),[refused]=both.filter(r=>r.status==='rejected');
  assert.match(started.value,new RegExp('Machine '+old+' unused: '));
  assert.match(refused.reason.message,/Need an idle coordinator/);
  assert.deepEqual([...l.server.status().chain.machines].sort(),[...ids].sort());
  for(const id of ids) await l.until(id,'resident');
  await assert.rejects(l.run(3,{with:[old]}),/Release/);
  assert.equal(l.status(old).status,'ready');
  await control(l.state,{command:'release',id:ids[0]});
  await l.until(ids[1],'offline');
});

// ---- Direct links between workers ----
async function freePort() {
  const s=createServer().listen(0,host);
  await once(s,'listening');
  const {port}=s.address();
  await new Promise(r=>s.close(r));
  return port;
}
const listening=port=>new Promise(resolve=>{
  const s=createConnection(port,host);
  s.once('connect',()=>{s.destroy();resolve(true);});
  s.once('error',()=>resolve(false));
});
// Without `broker` the machines know only the addresses that their owners named.
async function peerLab(t,options,server={'peer-links':true},free={},broker=false) {
  const l=await lab(t,{free,server,peerOptions:{address6:()=>undefined,...(!broker&&{observe:undefined})}}),ids=[],jobs=[];
  for(const [i,name] of ['one','two'].entries()) {
    ids.push(await l.enroll(name));
    await files(l.place(name),all);
    jobs.push(l.start(name,{...resident,...options[i]}));
  }
  for(const id of ids) await l.until(id,'ready');
  return {...l,ids,jobs};
}

test('only a connected worker learns from which address it is seen',async t=>{
  const on={'peer-links':true};
  // What a connection without a worker certificate gets.
  const ask=port=>new Promise(resolve=>{
    let text='';
    const socket=connectTls({host,port,rejectUnauthorized:false,ALPNProtocols:['moenet-observe/1'],minVersion:'TLSv1.3'});
    socket.on('data',d=>{text+=d.toString('latin1');});
    socket.on('error',()=>{});
    socket.on('close',()=>resolve([socket.alpnProtocol,text]));
  });
  const open=await lab(t,{server:on});
  assert.deepEqual(await ask(open.port),['moenet-observe/1','']);
  assert.ok(open.logs.some(x=>x.includes('Unknown worker')));
  const closed=await lab(t,{});
  assert.equal((await ask(closed.port))[1],'');
  assert.ok(!closed.logs.some(x=>x.includes('Unknown worker')));
});

// These cases need the direct connection. On loopback both ways take less than a
// millisecond, so jitter can pick the relay. Keep the real handshake and data
// path, but make the authenticated direct hop preferable.
function preferDirect(t) {
  const original=PeerSite.prototype.note;
  t.mock.method(PeerSite.prototype,'note',function(...args) {
    const result=original.apply(this,args);
    if(result.ok) result.rttMs=0;
    return result;
  });
}

test('two machines behind one address connect without a named address',async t=>{
  preferDirect(t);
  const on={'peer-links':true},l=await peerLab(t,[on,on],on,{},true),text=await l.run(1,{with:l.ids});
  assert.match(text,/Direct connection from machine [a-f0-9]{16} to [a-f0-9]{16}/);
  assert.ok(!text.includes(host));
  for(const id of l.ids) await l.until(id,'resident');
  await l.result(1);
  await control(l.state,{command:'release',id:l.ids[0]});
  await limit(Promise.all(l.jobs),15000);
  const [r]=await l.reports('server');
  assert.deepEqual([r.complete,r.links.find(x=>x.from===1&&x.to===2).path],[true,'direct']);
});

test('a direct link has its own class and gets the usual format of it',async t=>{
  preferDirect(t);
  // The first machine counts every connection of its own as internet.
  const on={'peer-links':true},l=await peerLab(t,[{...on,'internet-peer':[host]},on],on,{},true);
  await l.run(1,{with:l.ids});
  for(const id of l.ids) await l.until(id,'resident');
  const {machines}=l.server.status().chain,far=machines.indexOf(l.ids[0])+1,near=3-far;
  await control(l.state,{command:'release',id:l.ids[0]});
  await limit(Promise.all(l.jobs),15000);
  const [r]=await l.reports('server'),used=(from,to)=>{const x=r.links.find(k=>k.from===from&&k.to===to);return [x.path,x.format,x.link];};
  assert.equal(r.complete,true);
  const direct=used(1,2);
  assert.deepEqual(direct.slice(0,2),['direct','int8']);
  // The coordinator's own connections keep their class: the frame it sends to the
  // first machine, or the result that comes back from the last.
  const ends={1:used(0,1)[1],2:used(2,0)[1]};
  assert.deepEqual([ends[far],ends[near]],['int8','float32']);
});

// ---- Flash over the same port ----
// One card here and ten in the lab, on the real route, link and site runner. Only
// the native programs and the decoder are stand-ins.
function flashParts(calls,fault={},snapshot=flashSnapshot) {
  const batches=[[1,0,8],[2,8,8],[3,16,4],[4,17,4]];
  const frame=(seq,pos,rows,tail,value)=>{
    const b=Buffer.alloc(flashCodec.wireSize(rows,tail,'float32'));
    b.write('MSG1');b.writeUInt32LE(seq,4);b.writeUInt32LE(3,8);b.writeUInt32LE(pos*65536+rows,12);
    new Float32Array(b.buffer,16).fill(value);
    return b;
  };
  return name=>({
    verify:async()=>{await fault.verify?.(name);calls.push(name+' files');return flashPins;},
    async probe({devices}) {
      const cards=snapshot.sites.find(site=>site.id===name).devices.filter(d=>devices.includes(d.id));
      const short=fault.short?.(name)?2**30:undefined;
      const gpus=cards.map(d=>({id:d.id,type:'GPU',name:'card',deviceId:d.pci,totalBytes:d.freeBytes,freeBytes:short??d.freeBytes}));
      return {gpus,caps:{},workers:cards.map((d,i)=>({id:d.id,index:i,pci:d.pci,slots:String(i),path:'matrix',...d.worker})),
        inventory:{backends:['cuda','sycl','hip'].map(backend=>({backend,devices:gpus.map((g,i)=>({...g,index:i})).filter((_,i)=>cards[i].worker.backend===backend)}))}};
    },
    async open(_bin,_spec,_session,d,_move,_signal,onExit) {
      if(onExit) fault.exits?.push(onExit);
      calls.push(name+' opens '+d.deviceId);
      return {id:d.id,memory:{weights:1,cache:1,scratch:1,host:1},close:async()=>{calls.push(name+' closes '+d.deviceId);return 0;},
        // Numbers restart with each session. begin() announces that to the stage.
        begin(report) {calls.push(name+' begins '+d.deviceId);this.report=report;},
        async forward(b,{seq,pos,rows}) {await fault.stage?.(name,d,seq);this.report?.('MOENET_GPU_SEGMENT '+[seq,pos,rows,'0.250'].join(' '));assert.ok(Math.abs(b.readFloatLE(16)-seq-d.firstLayer+1)<.01);return frame(seq,pos,rows,d.tail,seq+d.lastLayer);}};
    },
    async drive(_config,_session,_manifest,connect,stages) {
      calls.push('coordinator loads the decoder');
      if(connect===null) return {allocations:[1]};
      await fault.admit?.();
      const {links,active:session}=await connect();
      await fault.drive?.();
      const early=fault.early;
      const pair=duplexPair({allowHalfOpen:true});
      for(const s of pair) s.on('error',()=>{});
      const [decoder,pipe]=pair,read=reader(decoder,true);
      const route=serveFlashHop(session,0,links,stages,{pipe});
      route.catch(()=>pipe.destroy());
      if(early) {decoder.end();await route;}
      // Allow both independent prefill batches in flight, then verify and roll back.
      if(session.relay) for(const b of batches.slice(0,2)) decoder.write(frame(...b,false,b[0]));
      for(const [i,b] of batches.entries()) {
        if(!session.relay||i>=2) decoder.write(frame(...b,false,b[0]));
        const back=await Promise.race([read(flashCodec.wireSize(b[2],true,'float32')),route.then(()=>assert.fail('Ended early'))]);
        assert.ok(Math.abs(back.readFloatLE(16)-b[0]-36)<.01);
        if(!i) await fault.pause?.();
      }
      decoder.end();
      // 16 prompt tokens in two batches, then two rounds.
      const step={draft:3,draftMs:1,targetMs:2,commitMs:1,headMs:.5,submitMs:.1,waitMs:1,tailMs:.4,syncMs:.5,hashMs:.1,ms:5,proposals:[7001,7002,7003]};
      const drained=await route;
      await fault.afterDrain?.();
      return {route:drained,...(fault.coverage&&{coverage:fault.coverage}),report:{promptTokens:16,generatedTokens:6,stop:'cap',firstTokenMs:20,wallMs:40,hashMs:.2,
        tokens:[7000,7001,7002,7003,7004,7005],text:'private words',steps:[{...step,accepted:0,committed:1,trimmed:3},{...step,accepted:3,committed:4,trimmed:0}]}};
    }
  });
}
async function flashLab(t,fault={},options={formats:{wan:'int8',lan:'float32'}},labFault={},snapshot=flashSnapshot) {
  const calls=[],parts=flashParts(calls,fault,snapshot),beating=fault.beating??{everyMs:20,silentMs:1500};
  const l=await lab(t,{server:fault.server??{'internet-peer':host},fault:{...labFault,beating,runFlash:(c,s,o,x)=>runFlashSite(c,s,o,{...x,...parts('coordinator')})}});
  const id=await l.enroll('one');
  const settings={epoch:1,manifestSha256:'c'.repeat(64),rows:8,pipeline:4,...options};
  const {session:{fingerprint}}=flashRoute(snapshot,settings);
  const route=join(l.root,'route.json'),local=join(l.root,'flash.json');
  const save=async(extra={})=>writeFile(local,JSON.stringify({site:'coordinator',coordinator:true,modelDir:l.root,prompt:'Hello',outputTokens:16,approvedFingerprint:fingerprint,...extra}));
  await writeFile(route,JSON.stringify({snapshot,options:settings}));
  await save();
  const said=[];
  const links=new Map();
  const worker=(extra={},name='one',more={})=>{
    const job=joinFlash({...more,state:join(l.root,name),config:{site:'lab',coordinator:false,modelDir:l.root,approvedFingerprint:fingerprint,...extra},snapshot,options:settings},
      {beating,log:x=>said.push(x),retryMs:20,waitMs:fault.waitMs,marks:fault.flashMarks,peerOptions:fault.peerOptions,run:(c,s,o,{path,again,...x})=>{
        const bind=value=>{links.set(c.site,value);return value;};
        return runFlashSite(c,s,o,{...x,path:bind(path),...(again&&{again:async(...a)=>bind(await again(...a))}),...parts(c.site)});
      }});
    job.catch(()=>{});
    return job;
  };
  const flashSocket=(site='lab')=>links.get(site).socket;
  const dropFlash=site=>flashSocket(site).destroy();
  let n=0;
  const run=async()=>{const out=join(l.root,'flash'+(++n)+'.json');await control(l.state,{command:'flash',route,settings:local,out});return async()=>JSON.parse(await readFile(out,'utf8'));};
  const ready=async(wanted='ready',who=id)=>{
    for(let i=0;i<1000;i++) {
      const entry=l.server.status().flash?.find(w=>w.id===who);
      if(wanted==='offline'?!entry:entry?.status===wanted) return;
      await delay(10);
    }
    assert.fail('Flash worker did not get '+wanted+'\n'+l.logs.slice(-8).join('\n'));
  };
  const logged=async pattern=>{for(let i=0;i<1000;i++) {if(l.logs.some(x=>pattern.test(x))) return;await delay(10);}assert.fail('No line '+pattern+'\n'+l.logs.slice(-8).join('\n'));};
  return {...l,id,calls,said,fault,flashSocket,dropFlash,save,worker,runFlash:run,ready,logged,fingerprint,route,local};
}

function relaySnapshot() {
  // Move one simulated GPU to another machine. Vulkan0 is local to each host.
  const snapshot=structuredClone(flashSnapshot),labCards=snapshot.sites[1].devices;
  snapshot.sites.push({id:'p620',devices:[{...labCards.pop(),id:'Vulkan0'}]});
  snapshot.include=['lab','p620'];
  return snapshot;
}

test('two outbound Flash sites use the enrollment port, in route order, with separate link formats and resident cards',async t=>{
  const snapshot=relaySnapshot();
  const marks=[],order=[],reports={lab:[],p620:[]};
  const l=await flashLab(t,{
    server:{'local-peer':host},
    flashMarks:async({boundCards})=>{marks.push(boundCards.map(c=>c.pci));},
    stage:(name,d,seq)=>{if(seq===1) order.push(name+'/'+d.deviceId);}
  },{relay:true,formats:{lan:'float32',wan:'int8'}},{},snapshot);
  const two=await l.enroll('two','Vulkan0',{'internet-peer':host});
  // No site opens a private listener after the registration server is up.
  t.mock.method(Server.prototype,'listen',()=>assert.fail('Unexpected Flash listener'));
  const stop=new AbortController(),jobs=[];
  const start=(site,name)=>jobs.push(l.worker({site},name,{keep:true,signal:stop.signal,onResult:r=>reports[site].push(r)}));
  const release=id=>control(l.state,{command:'release',id});
  const count=re=>l.calls.filter(c=>re.test(c)).length;
  try {
    start('p620','two');
    await l.ready('ready',two);
    await assert.rejects(l.runFlash(),/No enrolled worker waits/);
    start('lab','one');
    await l.ready();
    assert.deepEqual(marks,snapshot.sites.slice(1).reverse().map(s=>s.devices.map(d=>d.pci)));
    for(const workers of [{lab:l.id,p620:l.id},{unlisted:two}]) {
      await l.save({workers});
      await assert.rejects(l.runFlash(),/Invalid Flash worker pins/);
    }
    await l.save({workers:{lab:two,p620:l.id}});
    await assert.rejects(l.runFlash(),/No enrolled worker waits/);
    assert.equal(count(/^coordinator /),0);
    await l.save({workers:{lab:l.id,p620:two}});
    const bytes=(tail,format)=>sum([8,8,4,4].map(rows=>flashCodec.wireSize(rows,tail,format)));
    const full=bytes(false,'float32'),packed=bytes(false,'int8'),head=bytes(true,'int8');
    const wire=r=>[r.route.wire.sentBytes,r.route.wire.receivedBytes];
    const steps=snapshot.sites.flatMap(s=>s.devices.map(d=>s.id+'/'+d.id));
    for(const n of [1,2]) {
      const sockets=['lab','p620'].map(l.flashSocket);
      for(const socket of sockets) assert.deepEqual([socket.authorized,socket.remotePort],[true,l.port]);
      const report=await l.runFlash();
      for(let i=0;i<1500&&l.server.status().flashRun.status==='running';i++) await delay(10);
      assert.equal(l.server.status().flashRun.status,'completed',l.logs.slice(-8).join('\n'));
      await Promise.all([l.ready(),l.ready('ready',two)]);
      assert.ok(sockets.every(s=>s.destroyed));
      const ours=await report();
      assert.deepEqual([ours.completed,ours.fingerprint,ours.residency.request,ours.residency.reused],[true,l.fingerprint,n,n===2]);
      assert.deepEqual(ours.links.map(x=>[x.class,x.format]),[['local','float32'],['internet','int8']]);
      assert.deepEqual(order,Array(n).fill(steps).flat());
      assert.equal(count(/ opens /),11);
      assert.equal(count(/ closes /),0);
      assert.deepEqual([reports.lab.length,reports.p620.length],[n,n]);
      const middle=reports.lab.at(-1),last=reports.p620.at(-1);
      for(const r of [ours,middle,last]) assert.deepEqual([r.route.frames,r.fingerprint],[4,l.fingerprint]);
      // A non-final site returns the entire residual to the coordinator.
      // The tail alone returns one vector, also for the rollback batch.
      assert.deepEqual(wire(middle),[full,full]);
      assert.deepEqual(wire(last),[head,packed]);
      assert.deepEqual(wire(ours),[full+packed,full+head]);
      assert.deepEqual(ours.route.wire.peers.map(w=>[w.format,w.sentBytes,w.receivedBytes]),[['float32',full,full],['int8',packed,head]]);
    }
    await release(two);
    assert.deepEqual(await limit(jobs[0],15000),{finished:2});
    assert.equal(l.server.status().flashResident,undefined);
    await l.ready();
    await l.save();
    await assert.rejects(l.runFlash(),/No enrolled worker waits/);
    assert.equal(count(/^coordinator opens /),1);
    await release(l.id);
    assert.deepEqual(await limit(jobs[1],15000),{finished:2});
    assert.equal(count(/ closes /),11);
  } finally {
    stop.abort();
    await limit(Promise.allSettled(jobs),15000);
  }
});

// Use the same site order as the three-host trial. A single simulated HIP
// stage sits between the coordinator and the lab. The TCP/TLS links and
// enrollment broker are real loopback connections.
async function flashPeerLab(t,fault={}) {
  const snapshot=relaySnapshot();
  snapshot.sites.push(snapshot.sites.splice(1,1)[0]);
  const peerOptions={address6:()=>undefined};
  const l=await flashLab(t,{server:{'peer-links':true,'local-peer':host},...fault,peerOptions},
    {relay:true,formats:{lan:'float32',wan:'int8'}},{},snapshot);
  // Only the worker-to-worker edge is classified as internet, irrespective
  // of loopback RTT jitter. Both enrollment connections stay local.
  const two=await l.enroll('two','Vulkan0',{'internet-peer':l.id});
  const readyPair=()=>Promise.all([l.ready(),l.ready('ready',two)]);
  const finished=async wanted=>{
    for(let i=0;i<1500&&l.server.status().flashRun.status==='running';i++) await delay(10);
    assert.equal(l.server.status().flashRun.status,wanted,l.logs.slice(-8).join('\n'));
  };
  return {...l,two,readyPair,peerOptions,finished};
}

const flashBytes=(tail,format)=>sum([8,8,4,4].map(rows=>flashCodec.wireSize(rows,tail,format)));
function checkFlashPeerTraffic(ours,first,last,direct,format='int8') {
  const full=flashBytes(false,'float32'),head=flashBytes(true,'float32'),packed=flashBytes(false,format);
  const [a,b]=ours.route.wire.peers;
  assert.ok(ours.completed);
  for(const r of [ours,first,last]) assert.deepEqual([r.route.frames,r.fingerprint],[4,ours.fingerprint]);
  assert.deepEqual(ours.peerHops.map(h=>[h.from,h.to,h.mode]),[['p620','lab',direct?'direct':'relay']]);
  assert.ok(!JSON.stringify(ours.peerHops).includes(host));
  const hop=ours.peerHops[0];
  assert.deepEqual([a.sentBytes,a.receivedBytes,b.sentBytes,b.receivedBytes],[full,direct?0:full,direct?0:full,head]);
  const up=r=>[r.route.wire.upstream.sentBytes,r.route.wire.upstream.receivedBytes];
  assert.deepEqual(up(first),[a.receivedBytes,a.sentBytes]);
  assert.deepEqual(up(last),[b.receivedBytes,b.sentBytes]);
  if(direct) {
    assert.equal(a.direct,true);
    assert.equal(a.directFormat,format);
    assert.equal(hop.format,format);
    assert.ok(Number.isFinite(hop.rttMs)&&hop.rttMs>=0);
    const out=first.route.wire.direct.after,input=last.route.wire.direct.before;
    assert.deepEqual([out.format,input.format,out.sentBytes,input.receivedBytes],[format,format,packed,packed]);
  } else {
    assert.ok(!a.direct&&!first.route.wire.direct?.after&&!last.route.wire.direct?.before);
  }
}

test('Flash peer links bypass the coordinator on warm requests and fail closed on a lost hop',async t=>{
  const links=[],note=PeerSite.prototype.note;
  t.mock.method(PeerSite.prototype,'note',function(id,link,reason) {
    if(link) links.push(link);
    return note.call(this,id,link,reason);
  });
  let cut=false,broken=false;
  const l=await flashPeerLab(t,{pause(){
    if(cut&&!broken) {
      // Both independent prefill frames have been submitted. Losing this
      // socket must not transparently replay a frame on advanced GPU state.
      links.at(-1).socket.destroy();
      broken=true;
    }
  }});
  const stop=new AbortController(),reports={lab:[],p620:[]};
  const start=(site,name)=>l.worker({site,peerLinks:true},name,
    {keep:true,signal:stop.signal,onResult:r=>reports[site].push(r)});
  const jobs=[start('lab','one'),start('p620','two')];
  try {
    await l.readyPair();
    for(const n of [1,2,3,4]) {
      cut=n===3;
      const readReport=await l.runFlash();
      await l.finished(cut?'failed':'completed');
      await l.readyPair();
      if(cut) {
        assert.equal(broken,true);
        assert.deepEqual([reports.lab.length,reports.p620.length],[2,2]);
        continue;
      }
      const r=await readReport();
      assert.equal(r.fingerprint,l.fingerprint);
      if(n===2) assert.equal(r.residency.reused,true);
      const count=n>3?n-1:n;
      assert.deepEqual([reports.lab.length,reports.p620.length],[count,count]);
      checkFlashPeerTraffic(r,reports.p620.at(-1),reports.lab.at(-1),n<3);
      if(n<=2) {
        assert.equal(l.calls.filter(c=>c.includes(' opens ')).length,11);
        assert.equal(links.length,2*n,'each request uses a fresh authenticated pair');
        assert.ok(links.every(link=>link.lost));
      }
    }
    // A successful relay retry re-enables peer introductions. Release
    // must still reach workers waiting for their next control message.
    assert.ok(l.server.status().flash.every(w=>w.peerLinks));
    for(const id of [l.id,l.two]) await control(l.state,{command:'release',id});
    assert.deepEqual(await limit(Promise.all(jobs),15000),[{finished:3},{finished:3}]);
  } finally {
    stop.abort();
    await limit(Promise.allSettled(jobs),15000);
  }
});

test('Flash peer links retain both stages on opt-out, failed rendezvous or failed confirmation',async t=>{
  let attempts=0,corrupted=false,frames=0;
  const l=await flashPeerLab(t,{stage(name){if(name==='p620') frames++;}});
  l.peerOptions.observe=async()=>{attempts++;throw Error('Unreachable broker');};
  const handle=PeerSite.prototype.handle;
  t.mock.method(PeerSite.prototype,'handle',async function(message) {
    const answer=await handle.call(this,message);
    if(this.id===l.two&&answer.kept?.length) {
      // TLS and warm-up passed. Send the wrong route confirmation on the
      // peer socket. Neither side may process a batch before fallback.
      this.links.get(l.id).socket.write(Buffer.alloc(32));
      corrupted=frames===0;
    }
    return answer;
  });
  for(const mode of ['disabled','broker','confirmation']) {
    frames=0;
    if(mode==='confirmation') delete l.peerOptions.observe;
    const jobs=[l.worker({peerLinks:mode!=='disabled'}),l.worker({site:'p620',peerLinks:true},'two')];
    await l.readyPair();
    const report=await l.runFlash();
    const [last,first]=await limit(Promise.all(jobs),15000);
    await l.finished('completed');
    if(mode!=='confirmation') assert.equal(attempts>0,mode==='broker','only consenting neighbours may exchange addresses');
    assert.equal(corrupted,mode==='confirmation');
    assert.equal(frames,4,'no replay on fallback');
    checkFlashPeerTraffic(await report(),first,last,false);
  }
});

async function checkAutoFlashReport(l,session,direct,seen) {
  // Each host keeps its own filenames. Match complete reports by request ID,
  // even when two requests have the same timestamp or both use a warm route.
  const reports=await Promise.all(['server','p620','lab'].map(async name=>{
    const all=await flashReports(l,name,seen.size+1);
    assert.equal(all.length,seen.size+1,name);
    const fresh=all.filter(r=>!seen.has(r.id));
    assert.equal(fresh.length,1,name);
    return fresh[0];
  }));
  const [r,first,last]=reports;
  assert.equal(r.text,first.text);
  assert.equal(r.text,last.text);
  assert.match(r.id,/^[a-f0-9]{16}$/);
  seen.add(r.id);
  assert.deepEqual([r.status,r.complete,r.missing],['ok',true,[]]);
  assert.deepEqual(r.sites.map(s=>[s.site,s.status,s.gpus.length]),
    session.sites.map((s,i)=>[i,'ok',s.cards.length]));
  assert.doesNotMatch(r.text,/private words|This prompt belongs only on the coordinator|127\.0\.0\.1/);
  const {promptTokens,outputTokens,upBytes,downBytes}=r.sites[0].result;
  assert.deepEqual([promptTokens,outputTokens],[16,6]);
  const full=flashBytes(false,'float32'),head=flashBytes(true,'float32');
  const edge=(from,to)=>r.links.find(e=>e.from===from&&e.to===to);
  const bytes=(from,to)=>{
    const link=edge(from,to);
    assert.ok(link,from+' to '+to);
    return [link.format,link.sentBytes,link.receivedBytes];
  };
  const relay=direct?0:full;
  assert.deepEqual([bytes(0,1),bytes(1,0),bytes(0,2),bytes(2,0)],[
    ['float32',full,relay],['float32',relay,full],['float32',relay,head],['float32',head,relay]]);
  assert.deepEqual([upBytes,downBytes],[full+relay,head+relay]);
  if(direct) {
    assert.equal(r.links.length,6);
    for(const link of [edge(1,2),edge(2,1)]) {
      assert.equal(link.path,'direct');
      const start=link.rttMs?.start;
      assert.ok(start?.n>0&&Number.isFinite(start.p50)&&start.p50>=0);
    }
    assert.deepEqual([bytes(1,2),bytes(2,1)],[['float32',full,0],['float32',0,full]]);
    assert.match(render(r),/direct connection/);
  } else {
    assert.equal(r.links.length,5);
    assert.equal(edge(1,2).path,'relay');
    assert.match(render(r),/through the coordinator/);
  }
  // Count each physical transmission once. The relay marker has no bytes
  // of its own, and a direct hop never increments the coordinator totals.
  const wire=2*full+head+relay;
  for(const key of ['sentBytes','receivedBytes']) assert.equal(sum(r.links.map(e=>e[key]??0)),wire);
}

// A newly connected worker offers capacity on its enrolled socket, without
// needing an operator to exchange probes or prepare a per-site route file.
test('Flash auto assigns both enrolled sites in the requested order and runs with direct links or a relay',async t=>{
  const snapshot=relaySnapshot(),calls=[],probes=[],routes=[],jobs=[],stop=new AbortController();
  const seenReports=new Set();
  let capacity=24*GiB;
  const parts=flashParts(calls,{},snapshot),beating={everyMs:20,silentMs:2000};
  const pin='c'.repeat(64),prompt='This prompt belongs only on the coordinator.';
  const probe=async(config,coordinator)=>{
    assert.equal(coordinator,config.site==='coordinator');
    probes.push(config.site);
    const site=structuredClone(snapshot.sites.find(s=>s.id===config.site));
    // The next placement should shrink this site's assignment when its
    // free memory drops, while keeping the required site in the route.
    if(site.id==='p620') site.devices[0].freeBytes=capacity;
    return {snapshot:{...site,manifestSha256:pin}};
  };
  const run=(config,input,options,deps)=>{
    const {session}=flashRoute(input,options);
    assert.equal(config.approvedFingerprint,session.fingerprint);
    assert.deepEqual(session.sites.map(s=>s.id),['coordinator','p620','lab']);
    assert.equal(session.manifestSha256,pin);
    if(config.coordinator) {
      assert.equal(config.warmPrefix,2048+session.rows);
      if(routes.at(-1)?.fingerprint!==session.fingerprint) routes.push(session);
    } else {
      assert.equal(config.warmPrefix,undefined);
      assert.ok(!JSON.stringify({config,input,options}).includes(prompt));
      assert.equal(config.modelDir,join(l.root,config.site));
    }
    return runFlashSite(config,input,options,{...deps,...parts(config.site)});
  };
  const l=await lab(t,{server:{'peer-links':true},fault:{beating,flashProbe:probe,runFlash:run}});
  const enroll=site=>l.enroll(site,'Vulkan0',{'sync-only':false,'enroll-only':true});
  const ids={lab:await enroll('lab'),p620:await enroll('p620')};
  const settings=join(l.root,'local.json'),trial=join(l.root,'trial.json');
  await writeFile(settings,JSON.stringify({site:'coordinator',coordinator:true,modelDir:l.root,bin:l.root,prompt,outputTokens:16,manifestSha256:pin}));
  let workerError;
  const waitFor=async predicate=>{
    for(let i=0;i<2000;i++) {
      if(workerError) throw workerError;
      if(predicate(l.server.status())) return;
      await delay(10);
    }
    assert.fail('Unexpected Flash auto status\n'+l.logs.slice(-8).join('\n'));
  };
  try {
    for(const [epoch,direct] of [[1,true],[2,false]]) {
      await writeFile(trial,JSON.stringify({epoch,context:32768,rows:8,pipeline:12,format:'float32',manifestSha256:pin,include:['p620','lab']}));
      const answers={p620:[],lab:[]};
      // Connect the tail first. Neither the enrollment order nor arrival
      // order determines which GPU is responsible for each group.
      for(const site of ['lab','p620']) {
        const state=join(l.root,site),config={site,coordinator:false,modelDir:state,bin:state,manifestSha256:pin,peerLinks:site==='p620'||direct};
        const job=connectFlash({state,config,signal:stop.signal,keep:true,onResult:r=>answers[site].push(r)},
          {probe,run,beating,marks:async()=>undefined,
            // All three sites plan in this one process, which holds up a handshake for seconds.
            peerOptions:{address6:()=>undefined,brokerLimitMs:15000},log:x=>l.logs.push(x)});
        job.catch(e=>{workerError??=e;});
        jobs.push(job);
        await waitFor(s=>s.flashOffers?.some(w=>w.id===ids[site]&&w.site===site));
      }
      assert.equal(routes.length,epoch-1,'offers cannot start inference');
      const offers=l.server.status().flashOffers;
      assert.deepEqual(offers.map(w=>[w.site,w.devices]).sort(),[['lab',9],['p620',1]]);
      assert.ok(!JSON.stringify(offers).includes(JSON.stringify(l.root).slice(1,-1)));
      // The initial offer must not freeze the capacity used for placement.
      if(!direct) capacity=10*GiB;
      let cold;
      for(const n of [1,2]) {
        const out=join(l.root,'auto-'+epoch+'-'+n+'.json');
        const ticket=await control(l.state,{command:'flash-auto',settings,trial,out,track:true});
        await waitFor(s=>s.flashRun?.id===ticket.id&&s.flashRun.status!=='running');
        const status=await control(l.state,{command:'flash-status',id:ticket.id});
        assert.equal(status.status,'completed',l.logs.slice(-8).join('\n'));
        await waitFor(s=>answers.lab.length===n&&answers.p620.length===n&&s.flash?.filter(w=>w.status==='ready').length===2);
        const r=JSON.parse(await readFile(out,'utf8'));
        assert.equal(r.fingerprint,routes.at(-1).fingerprint);
        assert.equal(r.residency.reused,n===2);
        checkFlashPeerTraffic(r,answers.p620.at(-1),answers.lab.at(-1),direct,'float32');
        await checkAutoFlashReport(l,routes.at(-1),direct,seenReports);
        // The loaded stages serve the second request without a new offer,
        // a coordinator reprobe of now-occupied memory, or another load.
        const observed={fingerprint:r.fingerprint,probes:probes.length,opens:calls.filter(x=>x.includes(' opens ')).length};
        cold??=observed;
        assert.deepEqual(observed,cold);
      }
      for(const id of Object.values(ids)) await control(l.state,{command:'release',id});
      await limit(Promise.all(jobs),15000);
      await waitFor(s=>!s.flash?.length&&!s.flashOffers?.length);
    }
    const count=s=>s.sites[1].cards[0].last-s.sites[1].cards[0].first+1;
    assert.ok(count(routes[0])>count(routes[1])&&count(routes[1])>0);
    for(const id of ['coordinator','lab','p620']) assert.ok(probes.filter(site=>site===id).length>=(id==='coordinator'?2:4));
    assert.equal(l.sent.length,0,'Flash registration must not start a Nano transfer');
  } finally {
    stop.abort();
    await limit(Promise.allSettled(jobs),15000);
  }
});

test('Flash automatic four-host TLS mesh prepares standby links before warm inference',async t=>{
  const snapshot=relaySnapshot(),calls=[],jobs=[],stop=new AbortController();
  snapshot.sites.push({id:'extra',devices:[{...snapshot.sites[1].devices.pop(),id:'Vulkan0'}]});
  const names=['p620','extra','lab'],pin='c'.repeat(64),beating={everyMs:20,silentMs:3000};
  const parts=flashParts(calls,{},snapshot);
  const probe=async c=>({snapshot:{...snapshot.sites.find(s=>s.id===c.site),manifestSha256:pin}});
  const runFlash=(c,s,o,x)=>runFlashSite(c,s,o,{...x,...parts(c.site)});
  const l=await lab(t,{server:{'peer-links':true},fault:{beating,flashProbe:probe,runFlash}});
  const ids=[],links=[],note=PeerSite.prototype.note;
  // Observe writes after the real peer TLS handshake and initial RTT sample.
  // Neither an unused link nor an idle, prepared mesh may receive bulk data.
  t.mock.method(PeerSite.prototype,'note',function(id,link,reason) {
    if(link) {
      const from=ids.indexOf(this.id)+1,to=ids.indexOf(id)+1;
      const writes=[],tags=[],write=link.socket.write.bind(link.socket);
      t.mock.method(link.socket,'write',function(b,...args) {
        if(!isBeat(b)) {
          writes.push(b.length);
          tags.push(b.toString('latin1',0,4));
        }
        return write(b,...args);
      });
      links.push({from,to,link,writes,tags});
    }
    return note.call(this,id,link,reason);
  });
  const settings=join(l.root,'local.json'),trial=join(l.root,'trial.json');
  await writeFile(settings,JSON.stringify({site:'coordinator',coordinator:true,modelDir:l.root,bin:l.root,
    prompt:'Hello',outputTokens:16,manifestSha256:pin}));
  await writeFile(trial,JSON.stringify({epoch:1,context:32768,rows:8,pipeline:12,format:'float32',include:names}));
  let failure;
  const waitFor=async fn=>{
    for(let i=0;i<2500;i++) {
      if(failure) throw failure;
      if(fn(l.server.status())) return;
      await delay(10);
    }
    assert.fail('Flash mesh timeout\n'+l.logs.slice(-12).join('\n'));
  };
  const pairs=['12','13','21','23','31','32'];
  const verifyMesh=(mesh,idle)=>{
    assert.deepEqual(mesh.map(({from,to})=>''+from+to).sort(),pairs);
    for(const {link,from,to,writes,tags} of mesh) {
      if(idle) assert.equal(link.lost,false);
      if(idle||Math.abs(from-to)>1) assert.deepEqual(writes,[],from+' to '+to);
      else {
        const drained=tags.indexOf('FLE1'),isProbe=t=>t==='FEP1'||t==='FEA1';
        const first=tags.findIndex(t=>t==='MSG1'||t==='MSG2'||t==='FLE1');
        assert.ok(first>0&&drained>=first);
        assert.ok(tags.some((t,i)=>isProbe(t)&&i<first&&writes[i]>1000),'missing startup probe');
        assert.ok(!tags.slice(first,drained).some(isProbe),'unexpected probe during inference');
        assert.ok(tags.some((t,i)=>isProbe(t)&&i>drained&&writes[i]>1000),'missing closing probe');
      }
    }
  };
  try {
    for(const site of names) ids.push(await l.enroll(site,'Vulkan0',{'sync-only':false,'enroll-only':true}));
    for(const site of names) {
      const state=join(l.root,site);
      const config={site,coordinator:false,modelDir:state,bin:state,manifestSha256:pin,peerLinks:true};
      const job=connectFlash({state,config,keep:true,signal:stop.signal},
        {probe,run:runFlash,beating,marks:async()=>undefined,peerOptions:{address6:()=>undefined},log:x=>l.logs.push(x)});
      job.catch(e=>{failure??=e;});
      jobs.push(job);
    }
    await waitFor(s=>s.flashOffers?.length===3);
    const seen=new Set();
    for(const n of [1,2]) {
      const out=join(l.root,'mesh-'+n+'.json');
      const ticket=await control(l.state,{command:'flash-auto',settings,trial,out,track:true});
      await waitFor(s=>s.flashRun?.id===ticket.id&&s.flashRun.status!=='running');
      assert.equal(l.server.status().flashRun.status,'completed',l.logs.slice(-12).join('\n'));
      const result=JSON.parse(await readFile(out,'utf8'));
      assert.equal(result.residency.reused,n===2);
      assert.deepEqual(result.peerHops.map(h=>[h.from,h.to,h.mode]),[['p620','extra','direct'],['extra','lab','direct']]);
      // The next six endpoints are ready before another command. Checking
      // the very same sockets after the second request detects re-dialing.
      await waitFor(s=>s.flash?.length===3&&s.flash.every(w=>w.status==='ready'&&w.peerSetup==='prepared'));
      assert.equal(links.length,(n+1)*6);
      verifyMesh(links.slice((n-1)*6,n*6),false);
      verifyMesh(links.slice(n*6),true);
      const reports=await Promise.all(['server',...names].map(async name=>{
        const saved=await flashReports(l,name,n);
        assert.equal(saved.length,n);
        return saved.find(r=>!seen.has(r.id));
      }));
      const [r]=reports;
      for(const copy of reports) assert.equal(copy.text,r.text);
      seen.add(r.id);
      assert.deepEqual([r.status,r.complete,r.missing,r.sites.length],['ok',true,[],4]);
      for(const e of r.links.filter(e=>!e.from)) {
        assert.deepEqual([e.rttMs.start.n,e.rttMs.end.n],[5,3]);
        if(e.to===2) {
          assert.deepEqual([e.sentBytes,e.receivedBytes,e.batchBytes,e.upMbps,e.downMbps],[0,0,null,null,null]);
          assert.equal(e.startup,null);
        } else {
          assert.ok(e.upMbps>0&&e.downMbps>0);
          assert.ok(e.startup.upMbps>0&&e.startup.downMbps>0);
        }
      }
      const edges=r.links.filter(e=>e.from&&e.to);
      assert.deepEqual(edges.map(e=>''+e.from+e.to).sort(),pairs);
      for(const e of edges) {
        assert.equal(e.path,'direct');
        assert.ok(Number.isFinite(e.rttMs.start.p50));
        if(Math.abs(e.from-e.to)>1) {
          assert.deepEqual([e.standby,e.sentBytes,e.receivedBytes,e.rttMs.start.n],[true,0,0,1]);
          assert.equal(e.startup,null);
          assert.deepEqual([e.rttMs.end,e.batchBytes,e.upMbps,e.downMbps],[null,null,null,null]);
        } else {
          assert.ok(!e.standby);
          assert.deepEqual([e.rttMs.start.n,e.rttMs.end.n],[5,3]);
          assert.ok(e.upMbps>0&&e.downMbps>0&&Number.isFinite(e.rttMs.end.p50));
          assert.equal(e.batchBytes,flashCodec.wireSize(8,false,'float32'));
          const full=flashBytes(false,'float32');
          assert.deepEqual([e.sentBytes,e.receivedBytes],e.from<e.to?[full,0]:[0,full]);
          const back=edges.find(other=>other.from===e.to&&other.to===e.from);
          assert.ok(e.startup.upMbps>0&&e.startup.downMbps>0);
          assert.deepEqual([e.startup.upMbps,e.startup.downMbps,e.startup.batchBytes],
            [back.startup.downMbps,back.startup.upMbps,e.batchBytes]);
          assert.deepEqual([e.rttMs,e.upMbps,e.downMbps],[back.rttMs,back.downMbps,back.upMbps]);
        }
      }
    }
    for(const id of ids) await control(l.state,{command:'release',id});
    await limit(Promise.all(jobs),15000);
  } finally {
    stop.abort();
    await limit(Promise.allSettled(jobs),15000);
  }
});

test('a dropped Flash relay link fails the whole run and both enrollments can start a new one',async t=>{
  let drop=true;
  const l=await flashLab(t,{pause:()=>{if(drop) l.dropFlash('p620');}},{relay:true,format:'float32'},{},relaySnapshot());
  const two=await l.enroll('two');
  // With one waiting enrollment per site, no explicit worker IDs are needed.
  for(const status of ['failed','completed']) {
    const jobs=[l.worker(),l.worker({site:'p620'},'two')];
    await Promise.all([l.ready(),l.ready('ready',two)]);
    const report=await l.runFlash();
    const settled=await limit(Promise.allSettled(jobs),15000);
    await l.logged(drop?/Flash session failed/:/Finished Flash session/);
    assert.equal(l.server.status().flashRun.status,status);
    if(drop) {
      assert.deepEqual(settled.map(r=>r.status),['rejected','rejected']);
      assert.equal(l.server.status().flashResident,undefined);
    } else {
      for(const r of [await report(),...await Promise.all(jobs)]) assert.deepEqual([r.route.frames,r.link.format],[4,'float32']);
    }
    drop=false;
  }
});

test('Flash relay workers only report success after the coordinator accepts the drained request',async t=>{
  // Both sites have processed every frame and acknowledged the stop, but the
  // decoder can still reject its own final report (for example a wrong count).
  const l=await flashLab(t,{afterDrain:()=>{throw Error('Rejected decoder report after drain');}},
    {relay:true,format:'float32'},{},relaySnapshot());
  const two=await l.enroll('two'),stop=new AbortController(),reports=[];
  const resident=l.worker({},'one',{keep:true,signal:stop.signal,onResult:r=>reports.push(r)});
  const once=l.worker({site:'p620'},'two');
  try {
    await Promise.all([l.ready(),l.ready('ready',two)]);
    await l.runFlash();
    await l.logged(/Flash session failed. Rejected decoder report after drain/);
    assert.equal(l.server.status().flashRun.status,'failed');
    await assert.rejects(limit(once,15000),/request failed on the coordinator/);
    await l.ready();
    assert.equal(reports.length,0);
    await control(l.state,{command:'release',id:l.id});
    assert.deepEqual(await limit(resident,15000),{finished:0});
  } finally {
    stop.abort();
    await limit(Promise.allSettled([resident,once]),15000);
  }
});

test('Nano and Flash take turns on one server, port and enrollment, without a restart',async t=>{
  const l=await flashLab(t);
  await files(l.place('one'),all);
  const nano=async n=>{
    const job=l.start('one');
    await l.until(l.id,'ready');
    await l.run(n,{id:l.id});
    await l.until(l.id,'resident');
    return {job};
  };
  let {job}=await nano(1);
  // Neither side lets Flash in beside a loaded Nano session. No card is opened.
  await cp(join(l.root,'one'),join(l.root,'copy'),{recursive:true,filter:f=>!/worker\.lock$/.test(f)});
  await assert.rejects(l.worker(),/already runs a Nano worker.*Release the Nano session first/);
  await assert.rejects(l.worker({},'copy'),/Refused by the coordinator. Release the Nano session first/);
  await assert.rejects(l.runFlash(),/Release the loaded session/);
  assert.deepEqual(l.calls,[]);
  await control(l.state,{command:'release',id:l.id});
  await limit(job,15000);
  await l.until(l.id,'offline');
  const flash=l.worker();
  await l.ready();
  // And the other way round.
  await assert.rejects(l.start('one'),/already runs a Flash worker/);
  await assert.rejects(l.start('copy',{...resident,'model-dir':l.place('one')}),/waits with a Flash route/);
  await assert.rejects(l.run(3,{id:l.id}),/waits with a Flash route/);
  await assert.rejects(l.run(3,{with:[l.id]}),/waits with a Flash route/);
  const report=await l.runFlash();
  const theirs=await limit(flash,15000);
  await l.logged(/Finished Flash session/);
  const ours=await report();
  assert.equal(ours.completed,true);
  assert.equal((await control(l.state,{command:'flash-status',id:ours.runId})).status,'completed');
  for(const r of [ours,theirs]) assert.deepEqual([r.fingerprint,r.route.frames,r.link.class,r.link.format],[l.fingerprint,4,'internet','int8']);
  assert.ok(ours.route.received<4*flashCodec.wireSize(8,true,'float32')+4*flashCodec.wireSize(8,false,'float32'));
  assert.equal(l.calls.filter(c=>/^lab opens/.test(c)).length,10);
  assert.equal(l.calls.filter(c=>/closes/.test(c)).length,10);
  assert.equal(l.server.status().flashResident.worker,l.id);
  assert.equal(ours.residency.id,l.server.status().flashResident.id);
  await assert.rejects(l.run(3,{id:l.id}),/Release the resident Flash coordinator/);
  await control(l.state,{command:'release',id:l.id});
  assert.equal(l.server.status().flashResident,undefined);
  assert.equal(l.calls.filter(c=>/closes/.test(c)).length,11);
  ({job}=await nano(2));
  assert.deepEqual((await l.result(2)).tokens,(await l.result(1)).tokens);
  await control(l.state,{command:'release',id:l.id});
  await limit(job,15000);
});

test('a transfer of model files waits while a Flash request uses the link',async t=>{
  const held=Promise.withResolvers(),reached=Promise.withResolvers();
  const l=await flashLab(t,{pause:()=>{reached.resolve();return held.promise;}});
  const dir=join(l.root,'shared'),to=join(l.root,'fetched'),data=Buffer.alloc(24*2**20,7),sha=b=>createHash('sha256').update(b).digest('hex');
  const entry=(file,x={})=>({file,bytes:data.length,sha256:sha(data),...x});
  const layout=JSON.stringify({kind:'moenet-flash-layout-v1',license:entry('L.md'),spine:entry('s.gguf'),mtp:entry('m.gguf'),tail:entry('t.gguf'),layers:[entry('1.gguf',{layer:1})]});
  await mkdir(dir);
  await writeFile(join(dir,'flash-layout.json'),layout);
  await writeFile(join(dir,'L.md'),data);
  await writeFile(join(dir,'s.gguf'),data);
  const flash=l.worker(),stop=new AbortController();
  await l.ready();
  const sharing=shareFolder({state:join(l.root,'one'),'share-model':dir,'layout-sha256':sha(layout)},{log:x=>l.said.push(x),signal:stop.signal});
  sharing.catch(()=>{});
  t.after(()=>{stop.abort();held.resolve();});
  const seen=async pattern=>{for(let i=0;i<1000;i++) {if(pattern.test(l.server.status().fetch?.state)) return;await delay(10);}assert.fail('Never '+pattern);};
  for(let i=0;!l.server.status().shares;i++) {assert.ok(i<1000);await delay(10);}
  const report=await l.runFlash();
  await limit(reached.promise,15000);
  await control(l.state,{command:'fetch',id:l.id,model:'flash',pin:sha(layout),parts:'spine',dir:to});
  await seen(/paused/);
  const {doneBytes}=l.server.status().fetch;
  await delay(300);
  assert.equal(l.server.status().fetch.doneBytes,doneBytes);
  held.resolve();
  await limit(flash,15000);
  await seen(/complete/);
  assert.ok(data.equals(await readFile(join(to,'s.gguf'))));
  assert.equal((await report()).completed,true);
  stop.abort();
  await limit(sharing,15000);
});

test('no Flash start while the coordinator holds a Nano session with another worker',async t=>{
  const l=await flashLab(t),two=await l.enroll('two');
  await files(l.place('two'),all);
  const nano=l.start('two'),flash=l.worker();
  await l.ready();
  await l.until(two,'ready');
  await l.run(1,{id:two});
  await assert.rejects(l.runFlash(),/Release the loaded session/);
  await l.until(two,'resident');
  await assert.rejects(l.runFlash(),/Release the loaded session/);
  assert.ok(!l.calls.some(c=>/^coordinator/.test(c)));
  await control(l.state,{command:'release',id:two});
  await limit(nano,15000);
  await l.runFlash();
  assert.equal((await limit(flash,15000)).route.frames,4);
});

test('of Nano and Flash that arrive at once, one gets the worker',async t=>{
  let hold;
  // The server can report loading before the worker reaches verify.
  // Raise the simulated failure inside that worker, even when the test
  // has already released the gate by the time it starts verification.
  const l=await flashLab(t,{verify:async()=>{await hold.promise;throw Error('Enough');}});
  await files(l.place('one'),all);
  for(let i=0;i<8;i++) {
    hold=Promise.withResolvers();
    // With the same folder the lock decides, with a copy of it only the server.
    const name=i%2?'copy':'one';
    if(name==='copy') await cp(join(l.root,'one'),join(l.root,'copy'),{recursive:true,force:true});
    const nano=()=>l.start(name,{...resident,'model-dir':l.place('one')}),flash=()=>l.worker();
    const jobs=i%4<2?[nano(),flash()]:[flash(),nano()].reverse();
    const won=()=>[l.status(l.id)?.status==='ready',Boolean(l.server.status().flash)];
    const lost=await Promise.any(jobs.map((job,k)=>job.then(()=>k,()=>k)));
    for(let n=0;n<500&&!won().some(Boolean);n++) await delay(10);
    assert.deepEqual(won(),[lost===1,lost===0],'round '+i);
    assert.match(await jobs[lost].then(()=>'',e=>e.message),/already runs a|Release the Nano session first|waits with a Flash route/);
    for(const s of l.server.status().flash??[]) assert.equal(s.status,'loading');
    if(lost===1) {
      await l.run(i,{id:l.id});
      await l.until(l.id,'resident');
      await control(l.state,{command:'release',id:l.id});
    } else hold.resolve();
    await jobs[1-lost].catch(()=>{});
    for(let n=0;n<500&&won().some(Boolean);n++) await delay(10);
  }
});

test('Flash needs an approval on each side and an enrolled worker, and Nano waits for it',async t=>{
  const pause=Promise.withResolvers();
  let short=true,refuse=true;
  const l=await flashLab(t,{admit:()=>{if(refuse) throw Error('Missing Flash decoder memory evidence');},pause:()=>pause.promise,short:name=>name==='coordinator'&&short});
  await assert.rejects(l.worker({approvedFingerprint:'0'.repeat(64)}),/not approved/);
  await assert.rejects(l.worker({},'stranger'),/Enroll this machine first/);
  await assert.rejects(l.runFlash(),/No enrolled worker waits/);
  assert.deepEqual(l.calls,[]);
  const job=l.worker();
  await l.ready();
  await assert.rejects(l.worker(),/already runs a Flash worker/);
  await l.save({approvedFingerprint:undefined});
  await assert.rejects(l.runFlash(),/not approved/);
  await l.save({worker:'0'.repeat(16)});
  await assert.rejects(l.runFlash(),/No enrolled worker waits/);
  await l.save({worker:l.id});
  // Too little memory here is found before the handshake. The worker keeps its cards.
  await l.runFlash();
  await l.logged(/Flash session failed. Replan Flash for changed memory/);
  await l.ready();
  assert.ok(!l.calls.includes('coordinator loads the decoder'));
  // So are a wrong output budget and a decoder that doesn't fit with its draft model.
  await l.save({worker:l.id,outputTokens:3,fillContextFromPrefix:true});
  await l.runFlash();
  await l.logged(/Flash session failed. Invalid Flash output budget/);
  await l.ready();
  short=false;
  await l.save({worker:l.id});
  await l.runFlash();
  await l.logged(/Flash session failed. Missing Flash decoder memory evidence/);
  await l.ready();
  assert.equal(l.calls.filter(c=>/^lab closes/.test(c)).length,0);
  refuse=false;
  // The connection carries signs of life while the decoder has nothing to send.
  const report=await l.runFlash();
  await l.ready('running');
  await assert.rejects(l.run(1,{id:l.id}),/Flash session uses the cards/);
  await delay(2500);
  pause.resolve();
  assert.equal((await limit(job,15000)).route.frames,4);
  await l.logged(/Finished Flash session/);
  assert.equal((await report()).route.frames,4);
});

test('a revoked, silent or interrupted Flash worker ends the session, and the server stays usable',async t=>{
  let stop=true;
  const l=await flashLab(t,{drive:()=>{if(stop) throw Error('Decoder failed');}});
  let job=l.worker();
  await l.ready();
  await l.runFlash();
  await l.logged(/Flash session failed. Decoder failed/);
  assert.equal(l.server.status().flashRun.status,'failed');
  await assert.rejects(limit(job,15000),/request failed on the coordinator/);
  assert.equal(l.calls.filter(c=>/^lab closes/.test(c)).length,10);
  stop=false;
  job=l.worker();
  await l.ready();
  await l.runFlash();
  assert.equal((await limit(job,15000)).route.frames,4);
  job=l.worker();
  await l.ready();
  await control(l.state,{command:'revoke',id:l.id});
  await assert.rejects(limit(job,15000),/coordinator revoked this enrollment/);
  await assert.rejects(l.worker(),/EOF|closed|reset/i);
  assert.equal(l.server.status().flash,undefined);
});

test('a Flash worker keeps its loaded cards after a request, a failed one and a lost link',async t=>{
  let fail=false;
  const l=await flashLab(t,{drive:()=>{if(fail) throw Error('Decoder failed');}});
  const stop=new AbortController(),results=[];
  const job=l.worker({},'one',{keep:true,signal:stop.signal,onResult:(r,n)=>{results.push([n,r.route.frames,r.fingerprint,r.link.format]);if(n===1) throw Error('Disk full');}});
  const again=async n=>{for(let i=0;i<1000&&l.said.filter(x=>/^Ready/.test(x)).length<n;i++) await delay(10);await l.ready();};
  await again(1);
  for(const n of [1,2]) {
    const report=await l.runFlash();
    await again(n+1);
    await l.logged(/Finished Flash session/);
    assert.equal((await report()).route.frames,4);
  }
  // The coordinator's decoder fails at the first batch.
  fail=true;
  await l.runFlash();
  await l.logged(/Flash session failed. Decoder failed/);
  await again(4);
  fail=false;
  // The connection is lost while the worker waits.
  l.dropFlash();
  await again(5);
  const report=await l.runFlash();
  await again(6);
  assert.equal((await report()).completed,true);
  assert.deepEqual(results,[1,2,3].map(n=>[n,4,l.fingerprint,'int8']));
  const count=re=>l.calls.filter(c=>re.test(c)).length;
  assert.deepEqual([count(/^lab files/),count(/^lab opens/),count(/^lab closes/)],[1,10,0]);
  assert.equal(count(/^lab begins/),60);
  assert.ok(l.said.some(x=>/^No report for request 1. Disk full/.test(x)));
  // Ctrl+C while it waits.
  stop.abort();
  assert.deepEqual(await limit(job,15000),{finished:3});
  assert.equal(count(/^lab closes/),10);
  await l.logged(/Flash worker .* left/);
});

test('a stop during a stalled Flash reconnect releases all cards and the worker lock',async t=>{
  const l=await flashLab(t),stop=new AbortController();
  // Simulate a coordinator that accepts TCP while TLS is still unavailable.
  const retry=Promise.withResolvers(),listener=createServer(socket=>{
    socket.on('error',()=>{});
    socket.once('data',()=>retry.resolve());
  });
  t.after(()=>{stop.abort();if(listener.listening) listener.close();});
  const job=l.worker({},'one',{keep:true,signal:stop.signal,async onResult() {
    // Replace the endpoint between requests, before the first retry.
    await l.server.close();
    listener.listen(l.port,host);
    await once(listener,'listening');
  }});
  await l.ready();
  await l.runFlash();
  await limit(Promise.race([retry.promise,job.then(()=>assert.fail('worker exited before reconnect'))]),15000);
  stop.abort();
  assert.deepEqual(await limit(job,5000),{finished:1});
  assert.equal(l.calls.filter(c=>/^lab closes/.test(c)).length,10);
  await assert.rejects(readFile(join(l.root,'one','worker.lock')),{code:'ENOENT'});
});

test('a failed Flash stage, a stop during a request and an hour without one unload the cards',async t=>{
  const inside=Promise.withResolvers(),release=Promise.withResolvers();
  const fault={stage:()=>{throw Error('GPU lost');}},l=await flashLab(t,fault),keep={keep:true};
  const closes=()=>l.calls.filter(c=>/^lab closes/.test(c)).length;
  let job=l.worker({},'one',keep);
  await l.ready();
  fault.stage=name=>{if(name==='lab') throw Error('GPU lost');};
  await l.runFlash();
  await assert.rejects(limit(job,15000),/GPU lost/);
  assert.equal(closes(),10);
  await l.logged(/Flash session failed/);
  await l.ready('offline');
  // The frame that a card still computes ends before its stage closes.
  let done=false;
  fault.stage=async(name,d)=>{if(name==='lab'&&!d.tail) {inside.resolve();await release.promise;done=true;}};
  const stop=new AbortController();
  job=l.worker({},'one',{...keep,signal:stop.signal});
  await l.ready();
  await l.runFlash();
  await limit(inside.promise,10000);
  stop.abort();
  await delay(200);
  assert.deepEqual([closes(),done],[10,false]);
  release.resolve();
  assert.deepEqual(await limit(job,15000),{finished:0});
  assert.deepEqual([closes(),done],[20,true]);
  // The local worker can exit before the coordinator drains the report and
  // removes the old route. Reusing its enrollment while still listed is refused.
  await l.ready('offline');
  // Idle time counts across connections.
  fault.stage=undefined;
  fault.waitMs=600;
  job=l.worker({},'one',keep);
  await l.ready();
  l.dropFlash();
  await assert.rejects(limit(job,15000),/No Flash request was finished/);
  assert.ok(l.said.some(x=>/^No request for/.test(x)));
  assert.equal(closes(),30);
});

test('a Flash worker learns why the coordinator closed the connection',async t=>{
  const fault={},l=await flashLab(t,fault),keep={keep:true},closes=()=>l.calls.filter(c=>/^lab closes/.test(c)).length;
  const said=re=>l.said.some(x=>re.test(x));
  const again=async n=>{for(let i=0;i<1000&&l.said.filter(x=>/^Ready/.test(x)).length<n;i++) await delay(10);await l.ready();};
  let job=l.worker({},'one',keep);
  await l.ready();
  // The text of the error stays here. It can name local files.
  for(const [n,set,re] of [
    [2,{early:true},/decoder on the coordinator failed/],
    [3,{early:false,stage:name=>{if(name==='coordinator') throw Error('/home/me/secret');}},/GPU stage on the coordinator failed/],
    [4,{stage:undefined,drive:()=>{throw Error('/home/me/secret');}},/request failed on the coordinator/]]) {
    Object.assign(fault,set);
    await l.runFlash();
    await again(n);
    assert.ok(said(re),l.said.join('\n'));
  }
  assert.ok(!said(/secret/));
  assert.equal(closes(),0);
  // A release ends the worker, also without a finished request.
  assert.match(await control(l.state,{command:'release',id:l.id}),/Releasing Flash worker/);
  assert.deepEqual(await limit(job,15000),{finished:0});
  assert.ok(said(/coordinator released this worker. Unloading/));
  assert.equal(closes(),10);
  job=l.worker({},'one',keep);
  await l.ready();
  await control(l.state,{command:'revoke',id:l.id});
  await assert.rejects(limit(job,15000),/revoked this enrollment/);
  assert.equal(closes(),20);
});

test('the class of the link picks the Flash format, and one fixed format stays',async t=>{
  const near=await flashLab(t,{server:{'local-peer':host}});
  let job=near.worker();
  await near.ready();
  await near.runFlash();
  assert.deepEqual((await limit(job,15000)).link.format,'float32');
  const fixed=await flashLab(t,{},{format:'bf16'});
  job=fixed.worker();
  await fixed.ready();
  await fixed.runFlash();
  assert.deepEqual((await limit(job,15000)).link.format,'bf16');
});

test('a load check opens no connection, and a private chain keeps its own rules',async t=>{
  t.mock.method(console,'error',()=>{});
  const calls=[],parts=flashParts(calls),config={site:'lab',coordinator:false,modelDir:'local'};
  const listen={host,port:1,clientName:'coordinator.moenet.test'},next={host,port:1,servername:'linux.moenet.test'};
  const options={epoch:1,manifestSha256:'c'.repeat(64),formats:{wan:'int8',lan:'float32'}};
  const opened=[];
  const guards=[t.mock.method(Socket.prototype,'connect',()=>{opened.push('connect');throw Error('No connection');}),
    t.mock.method(Server.prototype,'listen',()=>{opened.push('listen');throw Error('No listener');})];
  const loaded=await runFlashSite({...config,listen},flashSnapshot,options,{...parts('lab'),loadOnly:true});
  assert.deepEqual([loaded.loadOnly,loaded.allocations.length,loaded.transferredBytes],[true,10,0]);
  const first=await runFlashSite({site:'coordinator',coordinator:true,modelDir:'local',next},flashSnapshot,options,{...parts('coordinator'),loadOnly:true});
  assert.deepEqual([first.loadOnly,first.allocations],[true,[1]]);
  assert.deepEqual(opened,[]);
  for(const g of guards) g.mock.restore();
  assert.equal(calls.filter(c=>/closes/.test(c)).length,11);
  calls.length=0;
  for(const o of [options,{epoch:1,manifestSha256:'c'.repeat(64),format:'float32'}]) {
    await assert.rejects(runFlashSite(config,flashSnapshot,o,parts('lab')),/Incorrect TLS endpoints/);
    await assert.rejects(runFlashSite({...config,listen},flashSnapshot,o,parts('lab')),/Pin the exact Flash peer certificate/);
  }
  assert.deepEqual(calls,[]);
});

// The decoder warms up before the first request, already in the formats of it.
test('a first session over direct internet links works with the usual format',async t=>{
  preferDirect(t);
  const on={'peer-links':true,'internet-peer':[host]},l=await peerLab(t,[on,on],{'peer-links':true},{},true);
  for(const [n,options] of [[1,{with:l.ids}],[2,{wanFormat:'float32'}]]) {
    await l.run(n,options);
    while(!await l.result(n).catch(()=>null)) {assert.notEqual(l.status(l.ids[0]).status,'offline',l.status(l.ids[0]).last);await delay(10);}
    for(const id of l.ids) await l.until(id,'resident');
  }
  await control(l.state,{command:'release',id:l.ids[0]});
  await limit(Promise.all(l.jobs),15000);
  const reports=await l.reports('server');
  for(const [i,format] of ['int8','float32'].entries())
    for(const [from,to] of [[0,1],[1,2],[2,0]]) assert.equal(reports[i].links.find(x=>x.from===from&&x.to===to).format,format);
});

test('introduced neighbours exchange data directly, with the tokens of the relay, and forget each other afterwards',async t=>{
  preferDirect(t);
  const port=await freePort(),on={'peer-links':true};
  const l=await peerLab(t,[on,{...on,'peer-address':host+':'+port,'peer-listen':host+':'+port}],
    {...on,'wan-format':'float32','lan-format':'float32'});
  assert.ok(l.logs.some(x=>x.startsWith('two: ')&&x.includes('and this one: '+host+':'+port)));
  assert.ok(l.logs.some(x=>x.startsWith('one: ')&&x.endsWith('will learn the public address of this machine')));
  const text=await l.run(1,{with:l.ids});
  assert.match(text,/Direct connection from machine [a-f0-9]{16} to [a-f0-9]{16}/);
  // Nobody can come in any more, and the coordinator's text names no address.
  assert.equal(await listening(port),false);
  assert.ok(!text.includes(host)&&!l.logs.some(x=>x.startsWith('coordinator: ')&&x.includes(':'+port)));
  for(const id of l.ids) await l.until(id,'resident');
  // Another format for the second request, on the direct link too.
  await l.run(2,{lanFormat:'int8:bf16',wanFormat:'int8:bf16'});
  for(const id of l.ids) await l.until(id,'running');
  for(const id of l.ids) await l.until(id,'resident');
  const first=await l.result(1);
  await control(l.state,{command:'release',id:l.ids[0]});
  await limit(Promise.all(l.jobs),15000);
  const [a,b]=await l.reports('server');
  for(const [r,format] of [[a,'float32'],[b,'int8+bf16']]) {
    assert.deepEqual([r.complete,r.status],[true,'ok']);
    const link=r.links.find(x=>x.from===1&&x.to===2);
    assert.deepEqual([link.path,link.format],['direct',format]);
    assert.ok(link.sentBytes>1e6&&link.sentBytes===r.links.find(x=>x.from===2&&x.to===1).receivedBytes);
    // A hop that only receives names what arrived.
    for(const [from,to] of [[2,1],[0,2],[1,0]]) assert.equal(r.links.find(x=>x.from===from&&x.to===to).format,format);
    // Nothing of it went through the coordinator.
    assert.equal(r.links.find(x=>x.from===0&&x.to===2).sentBytes,0);
    assert.equal(r.links.find(x=>x.from===0&&x.to===1).receivedBytes,0);
    assert.match(render(r),/1 to 2: direct connection/);
    assert.ok(!JSON.stringify(r).includes(host));
  }
  // The same machines through the coordinator.
  const jobs=['one','two'].map(n=>l.start(n));
  for(const id of l.ids) await l.until(id,'ready');
  assert.ok(!/Direct/.test(await l.run(3,{with:l.ids})));
  for(const id of l.ids) await l.until(id,'resident');
  const relayed=await l.result(3);
  assert.deepEqual([relayed.tokens,relayed.logitHashes,relayed.prefixes],[first.tokens,first.logitHashes,first.prefixes]);
  await control(l.state,{command:'release',id:l.ids[0]});
  await limit(Promise.all(jobs),15000);
});

for(const [name,options,server,reason] of [
  ['one owner without the switch',p=>[{},{'peer-links':true,'peer-address':host+':'+p,'peer-listen':host+':'+p}],{'peer-links':true},'not both machines were started with --peer-links'],
  ['no reachable machine',()=>[{'peer-links':true},{'peer-links':true}],{'peer-links':true},'neither machine has a --peer-address'],
  // The port that the neighbour is told leads nowhere.
  ['a closed port',(p,q)=>[{'peer-links':true},{'peer-links':true,'peer-address':host+':'+q,'peer-listen':host+':'+p}],{'peer-links':true},'no connection came about'],
  ['a coordinator without the switch',p=>[{'peer-links':true},{'peer-links':true,'peer-address':host+':'+p,'peer-listen':host+':'+p}],{},undefined]
]) test('the relay remains with '+name,async t=>{
  const l=await peerLab(t,options(await freePort(),await freePort()),server),text=await l.run(1,{with:l.ids});
  assert.ok(!text.includes('Direct connection'));
  if(reason) assert.match(text,new RegExp('through the coordinator, because '+reason));
  else assert.ok(!text.includes('through the coordinator'));
  for(const id of l.ids) await l.until(id,'resident');
  await control(l.state,{command:'release',id:l.ids[0]});
  await limit(Promise.all(l.jobs),15000);
  const [r]=await l.reports('server'),link=r.links.find(x=>x.from===1&&x.to===2);
  assert.equal(r.status,'ok');
  if(reason) assert.equal(link.path,'relay');
  else assert.equal(link,undefined);
});

test('the other direction is tried when the first one is closed',async t=>{
  preferDirect(t);
  const [p,q,closed]=[await freePort(),await freePort(),await freePort()],on={'peer-links':true};
  // Both have an address, and one of them is wrong.
  for(const [x,y] of [[p,closed],[closed,q]]) {
    const l=await peerLab(t,[{...on,'peer-address':host+':'+x,'peer-listen':host+':'+p},{...on,'peer-address':host+':'+y,'peer-listen':host+':'+q}]);
    assert.match(await l.run(1,{with:l.ids}),/Direct connection/);
    for(const id of l.ids) await l.until(id,'resident');
    await control(l.state,{command:'release',id:l.ids[0]});
    await limit(Promise.all(l.jobs),15000);
  }
});

test('unused machines and a plan that cannot start make no introductions',async t=>{
  const port=await freePort(),on={'peer-links':true},free={},kept=[];
  const l=await peerLab(t,[on,{...on,'peer-address':host+':'+port,'peer-listen':host+':'+port}],{'peer-links':true},free);
  t.mock.method(PeerSite.prototype,'handle',(original=>async function(m) {
    const opened=this.links.size,a=await original.call(this,m);
    if(m.keep) kept.push([opened,this.links.size]);
    return a;
  })(PeerSite.prototype.handle));
  free.coordinator=free.one=free.two=2;
  await assert.rejects(l.run(1,{with:l.ids}),/Insufficient GPU memory/);
  assert.deepEqual(kept.splice(0),[]);
  // Nothing fits on the second machine, so the first one works alone.
  Object.assign(free,{coordinator:31,one:31,two:0});
  assert.match(await l.run(2),/unused: /);
  assert.deepEqual(kept.splice(0),[]);
  const used=l.ids.find(id=>l.status(id).status!=='ready');
  await l.until(used,'resident');
  await control(l.state,{command:'release',id:used});
  await limit(l.jobs[l.ids.indexOf(used)],15000);
});

test('a failed configuration save releases already warmed direct links before reuse',async t=>{
  preferDirect(t);
  const on={'peer-links':true},l=await peerLab(t,[on,on],on,{},true);
  const kept=[],original=PeerSite.prototype.handle;
  t.mock.method(PeerSite.prototype,'handle',async function(m) {
    const answer=await original.call(this,m);
    if(m.keep) kept.push(this.links.size);
    return answer;
  });
  const conflict=join(l.state,'workers','chain.local.json');
  await mkdir(conflict);
  await assert.rejects(l.run(1,{with:l.ids}),/rename|EPERM|EISDIR|EACCES/);
  assert.deepEqual(kept,[1,1,0,0]);
  await rm(conflict,{recursive:true});
  assert.match(await l.run(2,{with:l.ids}),/Direct connection/);
  for(const id of l.ids) await l.until(id,'resident');
  await control(l.state,{command:'release',id:l.ids[0]});
  await limit(Promise.all(l.jobs),15000);
});

test('losing the direct link ends the session, and the coordinator goes on',async t=>{
  preferDirect(t);
  const port=await freePort(),on={'peer-links':true};
  let sites=[];
  const l=await peerLab(t,[on,{...on,'peer-address':host+':'+port,'peer-listen':host+':'+port}]);
  t.mock.method(PeerSite.prototype,'neighbours',(original=>function(c) {const n=original.call(this,c);sites.push(n);return n;})(PeerSite.prototype.neighbours));
  assert.match(await l.run(1,{with:l.ids}),/Direct connection/);
  for(const id of l.ids) await l.until(id,'resident');
  sites.find(n=>n.after).after.socket.destroy();
  for(const id of l.ids) await l.until(id,'offline');
  await limit(Promise.allSettled(l.jobs),15000);
  const jobs=['one','two'].map(n=>l.start(n));
  for(const id of l.ids) await l.until(id,'ready');
  await l.run(2,{with:l.ids});
  for(const id of l.ids) await l.until(id,'resident');
  await control(l.state,{command:'release',id:l.ids[0]});
  await limit(Promise.all(jobs),15000);
});

for(const error of ['unverified address','warm-up failure']) test('planning uses the relay after '+error,async t=>{
  const on={'peer-links':true},l=await peerLab(t,[on,on],on,{},true);
  if(error==='warm-up failure') preferDirect(t);
  let altered=false,attempted=false;
  const original=PeerSite.prototype.handle;
  t.mock.method(PeerSite.prototype,'handle',async function(m) {
    if(m.meet) attempted=true;
    if(error==='warm-up failure'&&m.keep?.length) {
      for(const link of this.links.values()) link.warm=async()=>{altered=true;throw Error('lost during warm-up');};
    }
    const answer=await original.call(this,m);
    if(error==='unverified address'&&answer.ports?.[0]?.seen) {
      answer.ports[0].seen.port=1;
      altered=true;
    }
    return answer;
  });
  const text=await l.run(1,{with:l.ids});
  assert.ok(altered,text);
  assert.equal(attempted,error==='warm-up failure');
  assert.match(text,/through the coordinator/);
  for(const id of l.ids) await l.until(id,'resident');
  await control(l.state,{command:'release',id:l.ids[0]});
  await limit(Promise.all(l.jobs),15000);
  const [report]=await l.reports('server');
  assert.equal(report.status,'ok');
  assert.equal(report.links.find(x=>x.from===1&&x.to===2).path,'relay');
});

test('overlapping physical GPU marks block distinct Nano and Flash enrollments before model loading',async t=>{
  const ids=Array.from({length:10},(_,i)=>i.toString().padStart(32,'0'));
  let claims=ids;
  const l=await flashLab(t,{flashMarks:async({boundCards})=>{
    assert.deepEqual(boundCards.map(c=>c.pci),flashSnapshot.sites[1].devices.map(c=>c.pci));
    return claims;
  }},undefined,{marks:name=>name==='coordinator'?['a'.repeat(32)]:[ids.at(-1)]});
  const two=await l.enroll('two');
  assert.notEqual(l.id,two);
  await files(l.place('two'),all);
  claims=['a'.repeat(32)];
  await assert.rejects(l.worker(),/already in use by the coordinator/);
  claims=ids;
  const nano=l.start('two');
  await l.until(two,'ready');
  await assert.rejects(l.worker(),/already in use by machine/);
  assert.deepEqual(l.calls,[]);
  await l.run(1,{id:two});
  await l.until(two,'resident');
  await control(l.state,{command:'release',id:two});
  await limit(nano,15000);
  await l.until(two,'offline');
  const flash=l.worker();
  await l.ready();
  await assert.rejects(l.start('two'),/already in use by a Flash route/);
  await assert.rejects(l.worker({},'two'),/already in use by a Flash route/);
  assert.equal(l.calls.filter(c=>/^lab opens/.test(c)).length,10);
  assert.ok(!JSON.stringify(l.server.status()).includes(ids.at(-1)));
  await l.runFlash();
  assert.equal((await limit(flash,15000)).route.frames,4);
});

test('Moenet Flash CLI waits for a final capacity verdict and keeps a partial report',async t=>{
  const coverage={filled:false,mtpExercised:true};
  const l=await flashLab(t,{coverage});
  const invoke=(...args)=>promisify(execFile)(process.execPath,
    [fileURLToPath(new URL('../tools/gpu-cli.mjs',import.meta.url)),...args,'--state',l.state],
    {timeout:30000,windowsHide:true});
  await l.save({fillContextFromPrefix:true});
  for(const [i,filled,mtpExercised] of [[1,false,true],[2,true,false],[3,true,true]]) {
    Object.assign(coverage,{filled,mtpExercised});
    const job=l.worker(),out=join(l.root,'result'+i+'.json');
    await l.ready();
    const cmd=invoke('flash','run',l.route,l.local,'--out',out,'--wait');
    if(i===3) assert.equal(JSON.parse((await cmd).stdout).status,'completed');
    else await assert.rejects(cmd,/incomplete/);
    await limit(job,15000);
    const r=JSON.parse(await readFile(out,'utf8'));
    const {flashRun}=JSON.parse((await invoke('list')).stdout);
    assert.equal(r.completed,i===3);
    assert.deepEqual(r.coverage,coverage);
    assert.equal(flashRun.id,r.runId);
    assert.equal(flashRun.status,i===3?'completed':'incomplete');
  }
});

test('shutdown waits for Flash startup to release its resources',async t=>{
  const hold=Promise.withResolvers(),entered=Promise.withResolvers();
  const l=await flashLab(t,{admit:async()=>{entered.resolve();await hold.promise;}});
  const worker=l.worker();
  await l.ready();
  await l.runFlash();
  await limit(entered.promise,10000);
  let closed=false;
  const closing=l.server.close().then(()=>{closed=true;});
  try {
    await assert.rejects(limit(worker,10000),/registration server is stopping/);
    assert.equal(closed,false);
  } finally {hold.resolve();}
  await limit(closing,10000);
  assert.equal(l.server.status().flashRun.status,'failed');
  assert.ok(l.calls.some(x=>x.startsWith('coordinator closes')));
});

// ---- The end report of a Flash request ----
const flashReports=async(l,name,wanted=1)=>{
  const dir=join(l.root,name,'reports');
  for(let i=0;i<500;i++) {
    const found=await reportFiles(dir),all=await Promise.all(found.map(f=>loadReport(f).catch(()=>null)));
    if(found.length>=wanted&&all.every(r=>r&&!r.missing.some(m=>m.reason==='pending'))) return Promise.all(found.map(async f=>({text:await readFile(f,'utf8'),...await loadReport(f)})));
    await delay(10);
  }
  assert.fail('Missing Flash reports\n'+l.logs.slice(-8).join('\n')+(l.said??[]).slice(-8).join('\n'));
};
const coordinatorState=()=>'server';
// Match the fixture's token IDs as values. Free-memory counters, timestamps
// and random run IDs can legitimately contain the same sequence of digits.
const flashPrivate=/private words|Hello|127\.0\.0\.1|"(?:tokens|proposals)"\s*:|[:,\[]\s*"?700[0-5]"?(?=\s*[,}\]])/;

test('Flash privacy checks distinguish fixture token IDs from digits inside telemetry',()=>{
  assert.doesNotMatch(JSON.stringify({freeMemoryBytes:65139970048,time:1.7003,id:'a70052f'}),flashPrivate);
  for(const leak of [{a:[7001]},{a:[0,7004]},{b:'7003'},{tokens:[1]},{proposals:[2]}])
    assert.match(JSON.stringify(leak),flashPrivate);
});

// Token ids 7000 to 7005 as whole numbers: their digits also occur in memory sizes and times.

test('after a Flash request both sites save and print the same report, without text or token ids',async t=>{
  const l=await flashLab(t,{stage:async(name,d,seq)=>{if(name==='lab'&&d.firstLayer>6&&seq===3) await delay(d.lastLayer===36?1100:1);}});
  const stop=new AbortController(),job=l.worker({},'one',{keep:true,signal:stop.signal,onResult:async()=>{}});
  // Otherwise a failure here would leave the worker running, and the file would never end.
  t.after(()=>{stop.abort();return limit(job,15000).catch(()=>{});});
  for(const n of [1,2]) {
    await l.ready();
    const done=await l.runFlash();
    await l.logged(/Finished Flash session/);
    const [ours,theirs]=[(await flashReports(l,coordinatorState(l),n)).at(-1),(await flashReports(l,'one',n)).at(-1)];
    assert.equal(ours.text,theirs.text);
    assert.equal(ours.status,'ok');
    assert.equal(ours.complete,true);
    assert.doesNotMatch(ours.text,flashPrivate);
    // The local result of the coordinator keeps its tokens.
    assert.match(JSON.stringify(await done()),/7005/);
    const {speed,rounds,workers,pauses}=ours.summary;
    assert.equal(speed.firstTokenMs,20);
    assert.equal(speed.outputTokensPerSecond,250);
    assert.equal(rounds.tokensPerRound,2.5);
    assert.equal(rounds.p99Ms,5);
    assert.deepEqual(rounds.acceptance.map(a=>[a.offered,a.accepted]),[[2,1],[2,1],[2,1]]);
    // One card here and ten there, more than a Nano site can have.
    assert.deepEqual(workers.map(w=>w.index),Array.from({length:11},(_,i)=>i));
    for(const w of workers) for(const phase of ['prompt','output']) {
      assert.equal(w[phase].batches,2);
      assert.equal(w[phase].gpuMs.p50,.25);
      assert.ok(w[phase].pipeMs.n===2&&w[phase].idleMs);
    }
    const slow=pauses.find(p=>p.seq===3);
    assert.equal(slow.waitedFor,'pipe of W10');
    assert.ok(slow.waitedMs>=1000&&slow.rows===4&&slow.output&&slow.firstWithRows);
    const [link,back]=ours.links;
    assert.deepEqual([link.format,link.network.class,back.from,back.to],['int8','internet',1,0]);
    assert.ok(link.rttMs.start.n===5&&link.rttMs.end.n===3&&link.upMbps>0);
    assert.equal(link.sentBytes,2*flashCodec.wireSize(8,false,'int8')+2*flashCodec.wireSize(4,false,'int8'));
    assert.equal(back.sentBytes,link.receivedBytes);
    const moved=ours.sites[1].gpus.filter(g=>g.moved);
    assert.equal(ours.sites[1].options.request,n===1?null:2);
    // The coordinator keeps its stage too, and still describes it.
    const {resident,request,reused}=ours.sites[0].options;
    assert.deepEqual([resident,request,reused],[true,n,n===2]);
    assert.equal(ours.sites[0].gpus[0].totalBytes>0,true);
    assert.equal(l.calls.filter(c=>/^coordinator opens/.test(c)).length,1);
    assert.ok(moved.every(g=>g.moved.to!==g.index));
    const printed=l.said.join('\n');
    assert.ok(printed.includes(render(ours)),printed);
    assert.ok(l.logs.join('\n').includes(render(ours)));
    assert.match(render(ours),/First token after 0\.02 s[\s\S]*Pauses of 1 s or more: [\s\S]*Waited for pipe of W10/);
  }
  stop.abort();
  await limit(job,15000);
});

test('a Flash request that fails on either site leaves a report with the reason on both',async t=>{
  let where;
  const l=await flashLab(t,{stage:(name,d,seq)=>{if(where==='worker'&&name==='lab'&&d.firstLayer>6&&seq===3) throw Error('Unexpected EOF in expert channel');},
    drive:()=>{if(where==='decoder') throw Object.assign(Error('Decoder exited: secret words'),{part:'decoder'});}});
  let job=l.worker({},'one',{keep:true});
  await l.ready();
  where='decoder';
  await l.runFlash();
  await l.logged(/Flash session failed. Decoder exited/);
  let ours=(await flashReports(l,coordinatorState(l)))[0],theirs=(await flashReports(l,'one'))[0];
  assert.equal(ours.text,theirs.text);
  assert.deepEqual([ours.status,ours.complete,ours.sites[0].error.reason,ours.sites[1].status,ours.sites[1].error.reason],['failed',true,'decoder-exited','stopped','other-site']);
  assert.doesNotMatch(ours.text,/secret/);
  // The worker heard why, kept its cards and is back.
  assert.ok(l.said.some(x=>/The decoder on the coordinator failed/.test(x)));
  await l.ready();
  where='worker';
  await l.runFlash();
  await assert.rejects(limit(job,15000),/Unexpected EOF/);
  await l.logged(/Flash session failed. The other GPU site failed/);
  [ours,theirs]=[(await flashReports(l,coordinatorState(l),2))[1],(await flashReports(l,'one',2))[1]];
  assert.equal(ours.text,theirs.text);
  assert.deepEqual([ours.sites[0].error.reason,ours.sites[1].error.reason],['other-site','worker-exited']);
  assert.ok(ours.sites[1].error.worker>1);
  assert.match(render(ours),/Error on site 1 .*worker exited, worker W\d/);
  // Ctrl+C on the worker during a request.
  where=undefined;
  const pause=Promise.withResolvers(),stop=new AbortController();
  l.fault.pause=()=>pause.promise;
  l.fault.exits=[];
  job=l.worker({},'one',{keep:true,signal:stop.signal});
  await l.ready();
  await l.runFlash();
  await l.ready('running');
  await delay(200);
  stop.abort();
  // In a terminal it reaches the native workers too. They exit while the report is on its way.
  for(const ms of [1,3,10]) setTimeout(()=>l.fault.exits.forEach(exit=>exit()),ms);
  setTimeout(()=>pause.resolve(),100);
  await limit(job,15000);
  [ours,theirs]=[(await flashReports(l,coordinatorState(l),3))[2],(await flashReports(l,'one',3))[2]];
  assert.equal(ours.text,theirs.text);
  assert.deepEqual([ours.sites[0].error.reason,ours.sites[1].status,ours.sites[1].error.reason],['other-site','stopped','stopped']);
  // A revoked worker is on its way out before the report of its request is shared.
  const held=Promise.withResolvers();
  l.fault.pause=()=>held.promise;
  await l.ready('offline');
  job=l.worker({},'one',{keep:true});
  const outcome=job.then(()=>null,e=>e);
  await l.ready();
  await l.runFlash();
  await l.ready('running');
  await delay(200);
  const revoked=control(l.state,{command:'revoke',id:l.id});
  await l.ready('leaving');
  held.resolve();
  assert.match(await limit(revoked,10000),/^Revoked/);
  assert.match((await limit(outcome,15000)).message,/revoked this enrollment/);
  [ours,theirs]=[(await flashReports(l,coordinatorState(l),4))[3],(await flashReports(l,'one',4))[3]];
  assert.equal(ours.text,theirs.text);
  assert.deepEqual([ours.complete,ours.sites.map(s=>[s.status,s.error.reason])],[true,[['stopped','stopped'],['stopped','other-site']]]);
});

test('a lost Flash connection, or a site without reports, leaves each its own report',async t=>{
  const pause=Promise.withResolvers(),fault={};
  const l=await flashLab(t,fault);
  let stop=new AbortController(),job=l.worker({},'one',{keep:true,signal:stop.signal,reports:false});
  await l.ready();
  await l.runFlash();
  await l.logged(/Finished Flash session/);
  let [ours]=await flashReports(l,coordinatorState(l));
  assert.deepEqual([ours.status,ours.missing],['ok',[{site:1,reason:'not-offered'}]]);
  assert.deepEqual(await reportFiles(join(l.root,'one','reports')),[]);
  stop.abort();
  await limit(job,15000);
  fault.pause=()=>pause.promise;
  stop=new AbortController();
  job=l.worker({},'one',{keep:true,signal:stop.signal});
  await l.ready();
  await l.runFlash();
  await l.ready('running');
  await delay(300);
  l.dropFlash();
  setTimeout(()=>pause.resolve(),100);
  ours=(await flashReports(l,coordinatorState(l),2))[1];
  const [theirs]=await flashReports(l,'one');
  for(const [r,site] of [[ours,1],[theirs,0]]) assert.deepEqual([r.status,r.missing[0].site,r.missing[0].reason,r.sites[0].error.reason],['failed',site,'connection-lost','connection-lost']);
  assert.ok(theirs.summary.workers.some(w=>w.prompt));
  assert.match(render(theirs),/GPU workers, prompt and output/);
  stop.abort();
  await limit(job,15000);
});

test('with a Flash relay every site saves the same report, with the times and the link of each worker',async t=>{
  let bad=false;
  const l=await flashLab(t,{server:{'local-peer':host},stage:(name,d,seq)=>{if(bad&&name==='p620'&&seq===3) throw Error('Card lost');}},
    {relay:true,formats:{lan:'float32',wan:'int8'}},{},relaySnapshot());
  const two=await l.enroll('two','Vulkan0',{'internet-peer':host}),stop=new AbortController(),names=['one','two'];
  const start=reports=>[l.worker({},'one',{keep:true,signal:stop.signal}),l.worker({site:'p620'},'two',{keep:true,signal:stop.signal,reports})];
  const all=async n=>{
    const found=await Promise.all(['server',...names].map(async name=>(await flashReports(l,name,n)).at(-1)));
    for(const r of found) assert.equal(r.text,found[0].text);
    assert.doesNotMatch(found[0].text,flashPrivate);
    return found[0];
  };
  let jobs=start();
  try {
    await Promise.all([l.ready(),l.ready('ready',two)]);
    await l.runFlash();
    await l.logged(/Finished Flash session/);
    const r=await all(1),bytes=(tail,format)=>sum([8,8,4,4].map(rows=>flashCodec.wireSize(rows,tail,format)));
    assert.deepEqual([r.status,r.complete,r.sites.map(p=>[p.site,p.role,p.status,p.gpus.length])],
      ['ok',true,[[0,'coordinator','ok',1],[1,'worker','ok',9],[2,'worker','ok',1]]]);
    assert.deepEqual(r.summary.workers.map(w=>[w.index,w.prompt.batches,w.output.batches]),Array.from({length:11},(_,i)=>[i,2,2]));
    // Both ends count the same bytes. The middle site returns every row.
    const link=(from,to)=>{const x=r.links.find(k=>k.from===from&&k.to===to);return [x.network.class,x.format,x.sentBytes,x.receivedBytes];};
    const full=bytes(false,'float32'),packed=bytes(false,'int8'),head=bytes(true,'int8');
    assert.deepEqual([link(0,1),link(1,0),link(0,2),link(2,0)],
      [['local','float32',full,full],['local','float32',full,full],['internet','int8',packed,head],['internet','int8',head,packed]]);
    assert.deepEqual([r.links.length,r.links.find(k=>k.from===1&&k.to===2).path],[5,'relay']);
    for(const to of [1,2]) assert.ok(r.links.find(k=>k.from===0&&k.to===to).rttMs.end);
    assert.deepEqual([r.sites[0].result.upBytes,r.sites[0].result.downBytes],[full+packed,full+head]);
    for(const p of ['worker W1','worker W10','links']) assert.ok(Number.isFinite(r.summary.rounds.partsMs[p]),p);
    assert.match(render(r),/through the coordinator/);
    // A card of one worker fails: the coordinator and the other worker learn it.
    bad=true;
    await Promise.all([l.ready(),l.ready('ready',two)]);
    await l.runFlash();
    await l.logged(/Flash session failed/);
    const failed=await all(2);
    assert.deepEqual([failed.complete,failed.sites.map(p=>[p.status,p.error?.reason,p.error?.worker??null])],
      [true,[['failed','other-site',null],['stopped','other-site',null],['failed','other',10]]]);
    bad=false;
    stop.abort();
    await limit(Promise.allSettled(jobs),15000);
  } finally {stop.abort();await limit(Promise.allSettled(jobs),15000);}
});

test('one Flash relay worker without reports is missing in the report of the others',async t=>{
  const l=await flashLab(t,{},{relay:true,format:'float32'},{},relaySnapshot()),two=await l.enroll('two');
  const jobs=[l.worker({},'one',{reports:false}),l.worker({site:'p620'},'two')];
  await Promise.all([l.ready(),l.ready('ready',two)]);
  await l.runFlash();
  await limit(Promise.all(jobs),15000);
  await l.logged(/Finished Flash session/);
  const [[ours],[theirs]]=await Promise.all(['server','two'].map(n=>flashReports(l,n)));
  assert.equal(ours.text,theirs.text);
  assert.deepEqual([ours.status,ours.complete,ours.missing,ours.sites.map(p=>p.site)],['ok',false,[{site:1,reason:'not-offered'}],[0,2]]);
  assert.deepEqual(await reportFiles(join(l.root,'one','reports')),[]);
});
