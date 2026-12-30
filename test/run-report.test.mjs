// Whole registered sessions over mutual TLS with the real site runner. Only
// the GPU workers, the decoder and the device probe are stand-ins.
import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {once} from 'node:events';
import {mkdir,mkdtemp,readFile,readdir,rm,writeFile} from 'node:fs/promises';
import {createConnection,createServer} from 'node:net';
import {hostname,tmpdir,userInfo} from 'node:os';
import {join} from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';
import {gzipSync} from 'node:zlib';
import {gpuModel} from '../runtime/wan/gpu-model.mjs';
import {profiles,replySize,routed,segmentRowBytes} from '../runtime/wan/network.mjs';
import {limit} from '../runtime/wan/peer.mjs';
import {RunRecorder,checkPart,measureLink,partKind,publicError,readPart,readParts,readReportHeader,reportFrame,frames,packPart} from '../runtime/wan/run-report.mjs';
import {RunSampler,amdSensors,nvidiaLine,tcpLine,tcpSince} from '../runtime/wan/run-sampler.mjs';
import {reader} from '../runtime/wan/transport.mjs';
import {gpuPlan,siteConfig} from '../tools/gpu-plan.mjs';
import {control,joinServer,startServer} from '../tools/gpu-registration.mjs';
import {combineParts,compare,readReport,render,reportFiles,reportMain,summarize,timingLines} from '../tools/gpu-report.mjs';
import {runSite} from '../tools/gpu-sites.mjs';
import {gpuTelemetry} from '../tools/gpu-telemetry.mjs';

const sha=x=>createHash('sha256').update(x).digest('hex'),host='127.0.0.1',tokens=4096,rows=16,profile='mxfp4';
const secret=4242,text='ORCHID LANTERN';
const drafts=[[7,7],[7,2],[3,3],[3,0],[7,7],[4,1]];

async function lab(t,{server:serverOptions={},worker:workerOptions={},fault={},requests=1}={}) {
  t.mock.method(console,'error',()=>{});
  t.mock.method(console,'log',()=>{});
  const root=await mkdtemp(join(tmpdir(),'moenet-report-')),state=join(root,'server'),client=join(root,'worker'),dir=join(root,'model');
  await mkdir(dir);
  const model=gpuModel(profile),manifest={modelSha256:model.sha256,modelBytes:model.bytes,version:4,chain:true,compact:true,segments:true,
    spine:'spine.gguf',spineBytes:1,spineTensors:103,spineSha256:sha('x'),banks:[]};
  for(let i=0;i<4;i++) {
    const file='segment-'+i+'.gguf';
    await writeFile(join(dir,file),String(i));
    manifest.banks.push({file,blocks:routed.slice(i*7,i*7+7),bytes:1,sha256:sha(String(i)),tensors:i===1?225:240});
  }
  const cards=site=>(site==='windows'?['Vulkan0']:['Vulkan0','Vulkan1']).map((id,i)=>({worker:site==='windows'?0:i+1,id,
    name:site==='windows'?'NVIDIA GeForce RTX 5090':'AMD Radeon AI PRO R9700 (RADV GFX1201)',freeBytes:32*2**30,totalBytes:32*2**30}));
  const check=async(config,n,_check,_cache,cap,limits)=>{
    if(fault.preflight===config.site) throw Object.assign(Error('Wrong model artifact /home/someone/models/a.gguf'));
    const site=siteConfig(config,n,cap,limits);
    site.verifyShard=async()=>true;
    return {plan:gpuPlan(n,2,profile,config.layerCounts,cap,limits.rows,limits.draftMode,limits.returnHead),site,manifest,
      gpu:cards(config.site),workers:cards(config.site).map(c=>({id:c.id,backend:'vulkan'}))};
  };
  const nativeMs=index=>4+index;
  const worker=(owner,_model,_threads,{observe}={})=>({pid:process.pid,async ready(){
    if(fault.load===owner.index) throw Error('Not enough GPU memory');
    observe?.('MOENET_GPU_SLICE 1 2 WEIGHT_BYTES 1000 CACHE_BYTES 200');
  },async close(){},async compute(frame,n){
    const [seq,at]=[frame.readUInt32LE(4),frame.readUInt32LE(12)],pos=Math.floor(at/65536),width=at%65536;
    if(pos>=tokens) await delay(nativeMs(owner.index)+1);
    if(fault.worker===owner.index&&pos>=tokens+8) throw Error('device lost at C:\\Users\\Somebody Else\\x.dll');
    if(fault.cut===owner.index&&pos>=tokens+8) fault.sockets();
    observe?.('MOENET_GPU_SEGMENT '+[seq,pos,width,pos>=tokens?nativeMs(owner.index):.001].join(' '));
    return frame.subarray(0,n);
  }});
  // Speaks the decoder's side of the local pipe.
  const decoder=async(_spine,_threads,hub,_head,_inputs,_context,{warmPrefix})=>{
    const {pipe,key}=hub.bridge,socket=createConnection(pipe);
    socket.on('error',()=>{});
    await once(socket,'connect');
    const read=reader(socket,true);
    socket.write(key);
    let seq=0;
    const submit=(pos,width)=>{
      const b=Buffer.alloc(16+width*segmentRowBytes);
      b.write('MSG1');b.writeUInt32LE(++seq,4);b.writeUInt32LE(routed[0],8);b.writeUInt32LE(pos*65536+width,12);
      socket.write(b);
    };
    const collect=width=>read(replySize(width,false)).catch(()=>{throw hub.error??Error('Decoder exited');});
    // A warm-up, which is not a request.
    submit(0,16);await collect(16);submit(16,8);await collect(8);
    return {pid:process.pid,sha256:sha('decoder'),warmupMs:12,warmupBatches:hub.startupCalls,warmup:true,warmupPrefix:warmPrefix,pipeline:5,
      async close(){socket.end();},
      async run(_name,cap) {
        hub.begin(profiles.loopback);
        const start=performance.now(),hash=sha('logits');
        for(let i=0,sent=0;i<tokens/rows;i++) {
          while(sent<tokens/rows&&sent-i<5) submit(rows*sent++,rows);
          await collect(rows);
        }
        const firstTokenMs=performance.now()-start,steps=[];
        let pos=tokens,left=cap-1;
        for(let i=0;left;i++) {
          const [d,a]=drafts[i%drafts.length],draft=Math.min(d,left-1),accepted=Math.min(a,draft);
          const t=performance.now();
          if(fault.decoder&&pos>=tokens+8) throw Error('Decoder exited: failed to open /home/someone/spine.gguf');
          if(fault.stop&&pos>=tokens+8) {fault.stop();fault.stop=undefined;}
          submit(pos,draft+1);await collect(draft+1);
          const targetMs=performance.now()-t+2;
          steps.push({draft,accepted,committed:accepted+1,replay:0,trimmed:left===accepted+1?0:draft-accepted,proposals:Array(draft).fill(secret),
            draftMs:3,targetMs,commitMs:4,headMs:.5,submitMs:.25,waitMs:targetMs-2.25,tailMs:1,syncMs:3.5,hashMs:.75,ms:targetMs+8});
          pos+=accepted+1;left-=accepted+1;
        }
        const generated=Array(cap).fill(secret),wallMs=firstTokenMs+steps.reduce((s,x)=>s+x.ms,0);
        const row={promptTokens:tokens,tokens:generated,logitHashes:generated.map(()=>hash),stop:'cap',k:'wan',steps,firstTokenMs,wallMs,hashMs:20,hostMs:wallMs,
          generatedTokens:cap,drafted:0,accepted:0,trimmed:0,draftMs:1,syncMs:1,checkpointBytes:0,text,eog:[1],
          prefixes:Array.from({length:tokens/64},(_,i)=>[64*(i+1),secret,hash])};
        row.network=hub.end(row);
        return row;
      }};
  };
  const fakes={check,worker,decoder,inventory:async config=>cards(config.site)};
  const hooks={log:()=>{},prepare:async cfg=>({reusedBytes:38292870976,verifyMs:1,async recheck(){}}),
    probe:async cfg=>cards(cfg.site).map(({id,freeBytes})=>({id,freeBytes})),
    receiveFiles:async()=>({transferredBytes:0,reusedBytes:0}),sendFiles:async()=>({transferredBytes:0,reusedBytes:0})};
  const failures=[];
  const run=(args,channel)=>{
    fault.sockets??=()=>channel.socket.destroy();
    return runSite(args,channel,fakes).catch(e=>{failures.push(e);throw e;});
  };
  const listener=createServer().listen(0,host);
  await once(listener,'listening');
  const {port}=listener.address();
  await new Promise(resolve=>listener.close(resolve));
  const server=await startServer({state,bind:host,port,profile,'model-dir':dir,...serverOptions},{...hooks,run});
  t.after(async()=>{await server.close();await rm(root,{recursive:true,force:true,maxRetries:5,retryDelay:100});});
  const common={state:client,profile,'model-dir':dir};
  const signup=joinServer({...common,join:host,port,pin:server.pin,hostname:'secret-hostname','linux-devices':'Vulkan0,Vulkan1','sync-only':true},hooks);
  signup.catch(()=>{});
  while(!server.status().pending.length) await delay(10);
  const {id}=server.status().pending[0];
  await control(state,{command:'approve',id});
  await signup;
  const joined=joinServer({...common,'allow-inference':true,'cache-only':true,resident:true,...workerOptions},{...hooks,run});
  joined.catch(()=>{});
  const status=()=>server.status().workers[0];
  const until=async wanted=>{
    for(let i=0;i<800;i++) {
      if(status().status===wanted) return;
      await delay(10);
    }
    assert.fail('Did not reach '+wanted+', '+status().last);
  };
  await until('ready');
  for(let i=0;i<requests;i++) {
    if(i) await until('resident');
    fault.stop&&=()=>void server.close();
    await control(state,{command:'run',id,tokens,outputTokens:40,out:join(root,'out'+i+'.json')});
    await until(fault.expect??'resident');
  }
  if(!fault.expect) await control(state,{command:'release',id});
  await limit(joined.catch(()=>{}),15000);
  if(!fault.stopped) await until('offline');
  const load=async where=>Promise.all((await reportFiles(join(where,'reports'))).map(f=>readFile(f,'utf8')));
  return {root,state,client,id,failures,coordinator:await load(state),worker:await load(client)};
}

test('after each request both sites hold the same complete report',async t=>{
  const x=await lab(t,{requests:2});
  assert.deepEqual(x.failures,[]);
  assert.equal(x.coordinator.length,2);
  assert.deepEqual(x.worker,x.coordinator);
  assert.deepEqual((await readdir(join(x.client,'reports'))).sort(),(await readdir(join(x.state,'reports'))).sort());
  const reports=x.coordinator.map(s=>JSON.parse(s));
  for(const [i,r] of reports.entries()) {
    assert.deepEqual([r.kind,r.complete,r.status,r.missing],['moenet-run-report-v1',true,'ok',[]]);
    assert.deepEqual(r.sites.map(p=>[p.site,p.role,p.gpus.map(g=>[g.index,g.layers])]),[[0,'coordinator',[[0,9]]],[1,'worker',[[1,9],[2,10]]]]);
    // The warm-up is not part of a request on either site.
    const [a,b]=r.sites.map(p=>p.batches.columns);
    assert.deepEqual(a.seq,b.seq);
    assert.equal(a.pos[0],0);
    assert.equal(a.pos.filter(p=>p<tokens).length,tokens/rows);
    assert.equal(r.sites[0].options.request,i+1);
    assert.equal(r.sites[0].software.decoderSha256,sha('decoder'));
    assert.equal(r.sites[0].result.outputTokens,40);
    const n=r.summary.rounds;
    // The parts of a round add up to the round.
    assert.equal(n.partsRounds,n.rounds);
    assert.ok(Math.abs(Object.values(n.partsMs).reduce((s,v)=>s+v,0)-n.meanMs)<.05,JSON.stringify(n.partsMs));
    assert.equal(n.partsMs['worker W1'],5);
    assert.equal(n.partsMs['worker W2'],6);
    assert.equal(n.partsMs['MTP sync'],3.5);
    assert.ok(n.partsMs.links>=0);
    assert.equal(n.acceptance[0].offered,n.byRows.filter(z=>z.rows>1).reduce((s,z)=>s+z.rounds,0));
    const w=r.summary.workers.find(z=>z.index===2);
    assert.equal(w.output.gpuMs.p50,6);
    assert.ok(w.output.byRows.some(z=>z.unchangedMs)&&w.output.byRows.some(z=>z.changedMs));
    assert.ok(w.output.idleMs.p50>0);
    const [link]=r.links;
    assert.deepEqual([link.from,link.to,link.rttMs.start.n,link.rttMs.end.n],[0,1,10,3]);
    assert.ok(link.upMbps>0&&link.downMbps>0);
    assert.ok(r.sites.every(p=>p.machine.cpus>0));
  }
  // Nothing private: no text, token ids, names, paths or enrollment.
  for(const s of x.coordinator) for(const bad of [text,String(secret),'secret-hostname',hostname(),'"'+userInfo().username+'",',x.root,tmpdir(),x.id,'127.0.0.1','logitHash'])
    assert.ok(!s.includes(bad),bad);
  assert.ok(render(reports[0]).includes('worker W2'));
  const same=compare(...reports);
  assert.ok(!same.includes('DIFFERENT MODELS'));
  assert.ok(same.includes('output tok/s'));
  // The existing analysis reads the same data without any log.
  const out=JSON.parse(await readFile(join(x.root,'out1.json'),'utf8'));
  const {windows,linux}=timingLines(readReport(x.coordinator[1]));
  const analysis=gpuTelemetry(out,windows,linux);
  assert.equal(analysis.detailed,true);
  assert.equal(analysis.decode.count,out.steps.length);
  assert.equal(analysis.decode.nativeMs.p50,11);
  // The newest report is the default. A saved report is checked again when read.
  assert.equal(await reportMain({dir:join(x.state,'reports')}),render(readReport(x.coordinator[1])));
  assert.ok((await reportMain({dir:join(x.state,'reports'),compare:true})).startsWith('A  '+reports[0].id));
});

for(const [name,options,reason] of [
  ['an older worker',{worker:{'no-report':true}},'not-offered'],['an older coordinator',{server:{'no-report':true}},'not-offered']
]) test(name+' keeps working and the other site says what is missing',async t=>{
  const x=await lab(t,{...options,requests:2});
  assert.deepEqual(x.failures,[]);
  const [kept,empty]=options.worker?[x.coordinator,x.worker]:[x.worker,x.coordinator];
  assert.equal(empty.length,0);
  assert.equal(kept.length,2);
  for(const s of kept) {
    const r=readReport(s);
    assert.equal(r.complete,false);
    assert.deepEqual(r.missing,[{site:options.worker?1:0,reason}]);
    assert.equal(r.sites.length,1);
    assert.equal(r.status,options.worker?'ok':'ended');
    assert.equal(r.summary.workers.at(-1).output.gpuMs.p50,options.worker?4:6);
    assert.ok(render(r).includes('INCOMPLETE'));
  }
});

for(const [name,fault,site,phase] of [
  ['a failing GPU worker on the other site',{worker:2,expect:'offline'},1,'output'],
  ['a failing decoder',{decoder:true,expect:'offline'},0,'output'],
  ['a card that cannot load',{load:1,expect:'offline'},1,'load'],
  ['a worker site that fails its checks',{preflight:'linux',expect:'offline'},1,'setup'],
  ['a coordinator that fails its checks',{preflight:'windows',expect:'offline'},0,'setup']
]) test(name+' still leaves both parts on both sites',async t=>{
  const x=await lab(t,{fault});
  assert.ok(x.failures.length>=1);
  assert.equal(x.coordinator.length,1);
  assert.deepEqual(x.worker,x.coordinator);
  const r=readReport(x.coordinator[0]);
  assert.deepEqual([r.complete,r.status,r.sites.length],[true,'failed',2]);
  assert.equal(r.sites[site].error.phase,phase);
  assert.ok(r.sites[site].error.message);
  for(const bad of ['someone','Somebody','Else','gguf','Users']) assert.ok(!x.coordinator[0].includes(bad),bad);
});

test('stopping the coordinator during output hands both parts over first',async t=>{
  const x=await lab(t,{fault:{stop:true,expect:'offline',stopped:true}});
  assert.equal(x.coordinator.length,1);
  assert.deepEqual(x.worker,x.coordinator);
  assert.notEqual(process.exitCode,130); // An ordinary stop is not a failure.
  assert.deepEqual([JSON.parse(x.coordinator[0]).complete,JSON.parse(x.coordinator[0]).status],[true,'stopped']);
});

test('a lost connection leaves each site its own part, marked incomplete',async t=>{
  const x=await lab(t,{fault:{cut:1,expect:'offline'}});
  for(const [files,other] of [[x.coordinator,1],[x.worker,0]]) {
    assert.equal(files.length,1);
    const r=readReport(files[0]);
    assert.deepEqual([r.complete,r.status,r.missing[0].site,r.sites.length],[false,'failed',other,1]);
    assert.ok(r.sites[0].batches.columns.seq.length>tokens/rows,JSON.stringify(r.sites[0].error));
  }
});

const minimal=(extra={})=>({kind:partKind,site:1,role:'worker',status:'ok',gpus:[],links:[],...extra});
test('another site\'s part is data: unknown fields vanish and bad values are refused',()=>{
  const clean=checkPart(minimal({prompt:text,options:{rows:16,secretPath:'/home/x'},gpus:[{index:1,device:'Vulkan0',serial:'123'}]}));
  assert.ok(!JSON.stringify(clean).match(/ORCHID|secretPath|serial/));
  const table=columns=>({batches:{omitted:0,columns:{seq:[1],pos:[0],rows:[8],...columns}}});
  checkPart(minimal(table({heldMs:[3]})));
  for(const bad of [{role:'boss'},{site:99},{status:'fine'},{options:{profile:'../../etc'}},{options:{rows:-1}},{options:{promptTokens:1.5}},
    {gpus:[{index:1,name:'\u001b[31mred'}]},{gpus:[{index:1},{index:1}]},{gpus:Array(65).fill({index:1})},{software:{modelSha256:'abc'}},
    {error:{message:'line\nbreak'}},table({heldMs:[3,4]}),table({heldMs:['3']}),table({heldMs:[Infinity]}),table({seq:Array(20000).fill(1)}),
    {batches:{omitted:0,columns:{pos:[1]}}},{links:[{from:0}]},{started:'yesterday'}])
    assert.throws(()=>checkPart(minimal(bad)),/Invalid run report/,JSON.stringify(bad).slice(0,80));
  assert.throws(()=>readPart(packPart(minimal({site:2})),1),/Unexpected/);
  assert.throws(()=>readPart(Buffer.from('junk'),1));
  assert.throws(()=>readPart(gzipSync(Buffer.alloc(40*2**20)),1),/larger|length/i); // a small body that inflates
  assert.throws(()=>readParts(gzipSync(JSON.stringify({parts:[minimal()]}))),/order/);
  for(const header of [reportFrame(9),reportFrame(frames.ask,Buffer.alloc(8)),reportFrame(frames.ping,undefined,2**30)])
    assert.throws(()=>readReportHeader(header.subarray(0,16)),/frame/);
  const huge=reportFrame(frames.part);
  huge.writeUInt32LE(2**31,12);
  assert.throws(()=>readReportHeader(huge),/frame/);
});

test('error text keeps its meaning and drops everything that could identify a machine',()=>{
  const of=e=>publicError(e,'load');
  assert.equal(of(Error('GPU worker W2 (Vulkan1, routed layers 19-28): Expert worker timed out')).message,
    'GPU worker W2 (Vulkan1, routed layers 19-28): Expert worker timed out');
  assert.equal(of(Error('Wrong model artifact C:\\Users\\Jane Q Doe\\m.gguf')).message,'Wrong model artifact ...');
  assert.equal(of(Error('cannot reach 10.1.2.3 now')).message,'cannot reach ...');
  assert.deepEqual(of(Object.assign(Error('getaddrinfo ENOTFOUND myhost'),{code:'ENOTFOUND',syscall:'getaddrinfo'})),
    {phase:'load',code:'ENOTFOUND',message:null});
  let assertion;
  try {assert.equal('a secret','b');} catch(e) {assertion=e;}
  assert.deepEqual(of(assertion),{phase:'load',code:'ERR_ASSERTION',message:null});
});

test('the format holds any number of sites and links',()=>{
  const columns=(held,start)=>({omitted:0,columns:{seq:[1,2],pos:[0,16],rows:[16,4],startMs:[start,start+50],heldMs:held,idle0Ms:[null,9],service0Ms:[5,6],gpu0Ms:[4,5]}});
  const link=(from,to,p50)=>({from,to,rttMs:{start:{n:10,min:1,p50,p95:p50,max:p50}}});
  const main={...minimal(),site:0,role:'coordinator',options:{promptTokens:16,rows:16},gpus:[{index:0}],links:[link(0,1,42),link(0,2,60)],
    batches:{omitted:0,columns:{seq:[1,2],pos:[0,16],rows:[16,4],startMs:[0,60],localMs:[3,3],writeMs:[1,1],replyMs:[60,50],service0Ms:[3,3],gpu0Ms:[2,2]}},
    rounds:{omitted:0,columns:{draft:[3],accepted:[2],committed:[3],ms:[70],draftMs:[5],targetMs:[60],commitMs:[4]}}};
  const parts=[main,...[1,2].map(site=>({...minimal(),site,gpus:[{index:site}],links:site===1?[link(1,2,18)]:[],batches:columns([8,site*10],site*1e6)}))].map(checkPart);
  const r=combineParts(parts);
  assert.deepEqual(r.links.map(l=>[l.from,l.to,l.rttMs.start.p50]),[[0,1,42],[0,2,60],[1,2,18]]);
  assert.equal(r.summary.transitMs.output.p50,51-30);
  assert.equal(r.summary.rounds.partsMs['worker W2'],5);
  assert.ok(Math.abs(Object.values(r.summary.rounds.partsMs).reduce((a,b)=>a+b)-70)<1e-6);
  assert.deepEqual(readReport(JSON.stringify(r)),JSON.parse(JSON.stringify(r)));
  assert.ok(render(r).includes('1 to 2'));
});

test('rounds sent ahead count thrown-away batches and show no sum of parts',()=>{
  const part=checkPart({...minimal(),site:0,role:'coordinator',options:{promptTokens:16,rows:16},gpus:[{index:0}],
    batches:{omitted:0,columns:{seq:[1,2,3,4],pos:[0,16,20,18],rows:[16,4,4,2],startMs:[0,1,2,3],gpu0Ms:[1,2,3,4],service0Ms:[1,2,3,4],localMs:[1,2,3,4],writeMs:[0,0,0,0],replyMs:[1,1,1,1]}},
    rounds:{omitted:0,columns:{batch:[2,4],draft:[3,1],accepted:[1,1],committed:[2,2],ms:[20,30],draftMs:[1,1],targetMs:[5,5],commitMs:[1,1],ahead:[0,2],discarded:[0,1]}}});
  const {rounds}=summarize([part]);
  assert.deepEqual(rounds.ahead,{none:1,used:0,discarded:1,batchesDiscarded:1});
  assert.equal(rounds.partsRounds,1);
  assert.equal(rounds.partsMeanMs,20);
  assert.equal(rounds.byRows.find(x=>x.rows===2).changedMs.p50,30);
});

test('comparing different models or kernels says so first',()=>{
  const make=(profile,gpu)=>combineParts([checkPart({...minimal(),site:0,role:'coordinator',options:{profile},gpus:[{index:0,device:'Vulkan0',...gpu}]})]);
  const base=make('mxfp4',{backend:'cuda',path:'matrix',experts:'int8'});
  for(const [other,word] of [[make('mxfp4-q8',{backend:'cuda',path:'matrix',experts:'int8'}),/profile: mxfp4 against mxfp4-q8/],
    [make('mxfp4',{backend:'vulkan'}),/backend: cuda against vulkan/],[make('mxfp4',{backend:'cuda',path:'dot',experts:'int8'}),/kernel path/],
    [make('mxfp4',{backend:'cuda',path:'matrix',experts:'nvfp4'}),/expert format: int8 against nvfp4/]]) {
    const s=compare(base,other);
    assert.ok(s.startsWith('DIFFERENT MODELS OR KERNELS'));
    assert.match(s,word);
  }
  assert.ok(compare(base,base).startsWith('A  '));
  assert.match(compare(base,base),/Same settings, versions and cards/);
  // Another build of the decoder is a difference, but not another model or kernel.
  const [a,b]=['a','b'].map(c=>combineParts([checkPart({...minimal(),site:0,role:'coordinator',software:{version:'0.1.0',decoderSha256:c.repeat(64)}})]));
  assert.match(compare(a,b),/^A  [^]*Different settings[^]*site 0 decoder +a{12} +b{12}/);
});

test('a very long prompt keeps its start, everything recent and the count of what is left out',()=>{
  const r=new RunRecorder({role:'coordinator'});
  r.begin();
  for(let seq=1;seq<=14000;seq++) r.batch({seq,pos:seq*8,rows:8,at:performance.now()});
  const {batches}=r.finish('ok');
  assert.equal(batches.omitted+batches.columns.seq.length,14000);
  assert.equal(batches.columns.seq[0],1);
  assert.equal(batches.columns.seq.at(-1),14000);
});

test('link rates come from batch-sized round trips beyond the small ones',async()=>{
  const x=await measureLink((up,down)=>delay(5+(up+down)/20000),{small:4,large:2,bytes:400000});
  assert.equal(x.rttMs.n,4);
  assert.ok(x.upMbps>100&&x.upMbps<200,x.upMbps);
});

test('card, processor and connection readings survive missing sources',async t=>{
  const root=await mkdtemp(join(tmpdir(),'moenet-sensors-'));
  t.after(()=>rm(root,{recursive:true}));
  await mkdir(join(root,'hwmon','hwmon3'),{recursive:true});
  for(const [name,value] of [['mem_info_vram_used',1048576],['gpu_busy_percent',97],['hwmon/hwmon3/freq1_input',3200000000],
    ['hwmon/hwmon3/temp2_input',61000],['hwmon/hwmon3/power1_average',59000000]]) await writeFile(join(root,name),value+'\n');
  assert.deepEqual(await amdSensors(root),{used:1048576,busy:97,mhz:3200,celsius:61,watts:59});
  assert.ok(Object.values(await amdSensors(join(root,'none'))).every(v=>v===undefined));
  assert.deepEqual(nvidiaLine('00000000:01:00.0, 12000, 55, 2700, 48, 210.55'),{bus:'0000:01:00.0',used:12000*2**20,busy:55,mhz:2700,celsius:48,watts:210.55});
  assert.equal(nvidiaLine('00000000:01:00.0, [N/A], 55, 2700, 48, [Not Supported]').used,undefined);
  assert.equal(nvidiaLine('No devices were found'),null);
  const tcp=tcpLine(' cubic rtt:42.5/0.5 retrans:0/7 data_segs_out:1200 rcv_ooopack:3 minrtt:41.9');
  assert.deepEqual(tcp,{rttMs:42.5,minRttMs:41.9,retransmits:7,segments:1200,outOfOrder:3});
  assert.equal(tcpSince(tcp,{retransmits:5,segments:200,outOfOrder:3}).retransmits,2);
  assert.equal(tcpSince(null,tcp),null);
  let stopped=0,line;
  const sampler=new RunSampler({everyMs:20,cards:[{index:1,vendor:'amd',bus:'x',root},{index:0,vendor:'nvidia',bus:'0000:01:00.0'}],platform:'linux',
    nvidia:onLine=>{line=onLine;return ()=>{stopped++;};}});
  sampler.begin();
  line(nvidiaLine('00000000:01:00.0, 100, 50, 2000, 40, 100'));
  line(nvidiaLine('00000000:01:00.0, 300, 50, 2000, 40, 100'));
  line(nvidiaLine('00000000:01:00.0, 200, 50, 2000, 40, 100'));
  await delay(120);
  const {gpus,machine}=sampler.finish();
  sampler.close();
  assert.deepEqual(gpus[0].usedBytes,{start:100*2**20,peak:300*2**20,end:200*2**20});
  assert.equal(gpus[1].coreMHz.p50,3200);
  assert.ok(machine.samples>1&&machine.cpuPercent.n>0);
  assert.equal(stopped,1);
});
