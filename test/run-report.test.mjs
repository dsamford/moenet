// Whole registered sessions over mutual TLS with the real site runner. Only
// the GPU workers, the decoder and the device probe are stand-ins.
import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {once} from 'node:events';
import fs,{mkdir,mkdtemp,readFile,readdir,rm,truncate,writeFile} from 'node:fs/promises';
import {createConnection,createServer} from 'node:net';
import {hostname,tmpdir,userInfo} from 'node:os';
import {join} from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';
import {gunzipSync,gzipSync} from 'node:zlib';
import {gpuModel} from '../runtime/wan/gpu-model.mjs';
import {profiles,replySize,routed,segmentRowBytes} from '../runtime/wan/network.mjs';
import {limit} from '../runtime/wan/peer.mjs';
import {loadPrompt} from '../runtime/wan/own-prompt.mjs';
import {RunRecorder,blame,checkPart,failures,measureLink,partKind,publicError,readPart,readParts,readReportHeader,reportFrame,frames,packPart,packParts,maxReportBytes} from '../runtime/wan/run-report.mjs';
import {RunSampler,amdSensors,nvidiaLine,tcpLine,tcpSince} from '../runtime/wan/run-sampler.mjs';
import {reader} from '../runtime/wan/transport.mjs';
import {gpuPlan,siteConfig} from '../tools/gpu-plan.mjs';
import {control,joinServer,startServer} from '../tools/gpu-registration.mjs';
import {RunReporter,combineParts,compare,readReport,render,reportFiles,reportMain,summarize,timingLines} from '../tools/gpu-report.mjs';
import {runSite} from '../tools/gpu-sites.mjs';
import {phaseFormats,usualFormat,wireSize} from '../runtime/wan/link-format.mjs';
import {gpuTelemetry} from '../tools/gpu-telemetry.mjs';
import {aheadPattern} from '../runtime/wan/context.mjs';
import {validate} from '../runtime/wan/decoder.mjs';
import {trace} from './ahead-trace.mjs';

const sha=x=>createHash('sha256').update(x).digest('hex'),host='127.0.0.1',tokens=4096,rows=16,profile='mxfp4';
const secret=103487,text='ORCHID LANTERN';
const drafts=[[7,7],[7,2],[3,3],[3,0],[7,7],[4,1]];

async function lab(t,{server:serverOptions={},worker:workerOptions={},fault={},hooks:extraHooks={},requests=1,drafting=Array(requests).fill({draftMode:'adaptive'})}={}) {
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
  await writeFile(join(dir,'manifest.json'),JSON.stringify(manifest));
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
    if(fault.load===owner.index) throw Error('ggml_vulkan: ErrorOutOfDeviceMemory');
    observe?.('MOENET_GPU_SLICE 1 2 WEIGHT_BYTES 1000 CACHE_BYTES 200');
  },async close(){},async compute(frame,n){
    const [seq,at]=[frame.readUInt32LE(4),frame.readUInt32LE(12)],pos=Math.floor(at/65536),width=at%65536;
    if(pos>=tokens) await delay(nativeMs(owner.index)+1);
    if(fault.worker===owner.index&&pos>=tokens+8) throw Error('device lost at C:\\Users\\Somebody Else\\x.dll');
    if(fault.cut===owner.index&&pos>=tokens+8) fault.sockets();
    if(fault.quiet&&owner.index===0&&pos>=tokens+8) await fault.quiet();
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
      async run(_name,cap,k,_profile,_oracle,_price,_format,ids) {
        const total=ids?.length??tokens,batches=Math.ceil(total/rows),width=i=>Math.min(rows,total-rows*i);
        hub.begin(profiles.loopback);
        const start=performance.now(),hash=sha('logits');
        for(let i=0,sent=0;i<batches;i++) {
          for(;sent<batches&&sent-i<5;sent++) submit(rows*sent,width(sent));
          await collect(width(i));
        }
        const firstTokenMs=performance.now()-start,steps=[];
        const pattern=aheadPattern(k);
        if(pattern) {
          // Keep the decoder's issue windows. In particular, drain every
          // discarded reply before submitting the corrected next chain.
          const {row,report,submitted}=trace(pattern,cap,i=>i%3!==0,{prompt:tokens,tile:rows});
          const sent=report.groupPositions.map((p,i)=>[p,report.groupRows[i]]).slice(tokens/rows);
          assert.equal(submitted.length,sent.length);
          for(let i=0,n=0;i<sent.length;i++) {
            assert.ok(submitted[i]>i&&submitted[i]<=i+4&&submitted[i]>=n);
            while(n<submitted[i]) submit(...sent[n++]);
            await collect(sent[i][1]);
          }
          const done={...row,k,firstTokenMs,wallMs:firstTokenMs+cap,hashMs:1,hostMs:firstTokenMs+cap,text,
            steps:row.steps.map(s=>({...s,draftMs:1,targetMs:1,commitMs:1})),prefixes:Array.from({length:tokens/64},(_,i)=>[64*(i+1),row.tokens[0],row.logitHashes[0]])};
          Object.assign(done,validate(done,k,cap,7));
          done.network=hub.end(done);
          return done;
        }
        let pos=total,left=cap-1;
        for(let i=0;left;i++) {
          const [d,a]=drafts[i%drafts.length],draft=Math.min(d,left-1,typeof k==='number'?k:7),accepted=Math.min(a,draft);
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
        const row={promptTokens:total,tokens:generated,logitHashes:generated.map(()=>hash),stop:'cap',k,steps,firstTokenMs,wallMs,hashMs:20,hostMs:wallMs,
          generatedTokens:cap,drafted:0,accepted:0,trimmed:0,draftMs:1,syncMs:1,checkpointBytes:0,text,eog:[1],...(ids?{answer:Buffer.from(text)}:{
          prefixes:Array.from({length:tokens/64},(_,i)=>[64*(i+1),secret,hash])})};
        row.network=hub.end(row);
        return row;
      }};
  };
  const fakes={check,worker,decoder,inventory:async config=>cards(config.site)};
  const hooks={log:()=>{},...extraHooks,prepare:async cfg=>({reusedBytes:38292870976,verifyMs:1,async recheck(){}}),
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
    await control(state,{command:'run',id,tokens,...drafting[i],outputTokens:40,out:join(root,'out'+i+'.json')});
    await until(fault.expect??'resident');
  }
  if(!fault.expect) await control(state,{command:'release',id});
  // What the worker's command ends with. The launcher turns an error into exit code 1.
  const ended=await limit(joined.then(()=>null,e=>e),15000);
  if(!fault.stopped) await until('offline');
  const load=async where=>Promise.all((await reportFiles(join(where,'reports'))).map(f=>readFile(f,'utf8')));
  assert.deepEqual(console.error.mock.calls.flatMap(c=>c.arguments).filter(l=>String(l).startsWith('Run report not written.')),[]);
  return {root,state,client,id,failures,ended,coordinator:await load(state),worker:await load(client)};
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
  // Inspect decoded values. A timestamp, timing fraction or hash may happen
  // to contain a token's digits, and JSON escapes Windows path separators.
  const privateStrings=[text,'secret-hostname',hostname(),x.root,tmpdir(),x.id,'127.0.0.1',sha('logits')],user=userInfo().username;
  const inspect=value=>{
    if(typeof value==='string') {
      for(const bad of privateStrings) assert.ok(!value.includes(bad),bad);
      assert.notEqual(value,user);
      assert.notEqual(value,String(secret));
    } else if(typeof value==='number') assert.notEqual(value,secret);
    else if(value&&typeof value==='object') for(const [key,child] of Object.entries(value)) {
      assert.doesNotMatch(key,/^(tokens|text|proposals|prefixes|logitHashes?|hostname|username)$/i);
      inspect(child);
    }
  };
  for(const r of reports) inspect(r);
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

for(const [name,fault,site,phase,reason,worker] of [
  ['a failing GPU worker on the other site',{worker:2,expect:'offline'},1,'output','device-lost',2],
  ['a failing decoder',{decoder:true,expect:'offline'},0,'output','decoder-exited',null],
  ['a card that cannot load',{load:1,expect:'offline'},1,'load','out-of-memory',1],
  ['a worker site that fails its checks',{preflight:'linux',expect:'offline'},1,'setup','wrong-file',null],
  ['a coordinator that fails its checks',{preflight:'windows',expect:'offline'},0,'setup','wrong-file',null]
]) test(name+' still leaves both parts on both sites',async t=>{
  const x=await lab(t,{fault});
  assert.ok(x.failures.length>=1);
  assert.equal(x.coordinator.length,1);
  assert.deepEqual(x.worker,x.coordinator);
  const r=readReport(x.coordinator[0]);
  assert.deepEqual([r.complete,r.status,r.sites.length],[true,'failed',2]);
  assert.equal(r.sites[site].error.phase,phase);
  assert.deepEqual([r.sites[site].error.reason,r.sites[site].error.worker],[reason,worker]);
  assert.match(render(r),new RegExp('Error on site '+site+'.* in phase '+phase+': '+reason.replaceAll('-',' ')+(worker===null?'':', worker W'+worker)));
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

test('the worker ends with an error when the connection is lost between two batches',async t=>{
  // The coordinator holds the next batch back, so every reply is out and the
  // connection ends exactly between two frames.
  let end;
  const x=await lab(t,{fault:{expect:'offline',sockets:undefined,async quiet(){
    await delay(100);
    if(!end) {end=true;this.sockets();}
  }}});
  assert.match(String(x.ended),/The connection ended before the report/);
  const r=readReport(x.worker[0]);
  assert.deepEqual([x.worker.length,r.status,r.complete],[1,'failed',false]);
});

test('the worker ends without an error after its requests, with and without reports',async t=>{
  for(const options of [{requests:2},{server:{'no-report':true}},{worker:{'no-report':true}}])
    await t.test(JSON.stringify(options),async t=>assert.equal((await lab(t,options)).ended,null));
});

test('own prompts of any length share one session with the built-in one',async t=>{
  const files=await mkdtemp(join(tmpdir(),'moenet-prompts-'));
  t.after(()=>rm(files,{recursive:true,force:true}));
  const ids=n=>Array.from({length:n},(_,i)=>1000+i),file=n=>join(files,'p'+n+'.json');
  const lengths=[1001,7,4096];
  for(const n of [...lengths,4097]) await writeFile(file(n),JSON.stringify(ids(n)));
  const readPrompt=(o,model)=>loadPrompt(o,model,async(_model,pieces)=>({ids:pieces.map(p=>p[1])}));
  const own=n=>({promptIds:file(n),tokens:undefined,answer:join(files,'a'+n+(n===7?'.json':'.txt'))});
  const x=await lab(t,{hooks:{readPrompt},requests:4,drafting:[own(1001),own(7),{},own(4096)]});
  assert.deepEqual(x.failures,[]);
  assert.deepEqual(x.worker,x.coordinator);
  const outs=await Promise.all([0,1,2,3].map(async i=>JSON.parse(await readFile(join(x.root,'out'+i+'.json'),'utf8'))));
  assert.deepEqual(outs.map(o=>[o.kind,o.promptTokens,o.residency.reused]),[['moenet-own-prompt-v1',1001,false],['moenet-own-prompt-v1',7,true],
    ['moenet-strict-gpu-v2',4096,true],['moenet-own-prompt-v1',4096,true]]);
  for(const [i,n] of [[0,1001],[1,7],[3,4096]]) {
    const o=outs[i];
    assert.equal(o.promptSha256,sha(JSON.stringify(ids(n))));
    assert.equal(o.steps[0].position,n);
    assert.deepEqual([o.localParity,o.comparison,o.quality],[null,null,null]);
    // Without an answer in the report, name neither its tokens nor the guesses.
    for(const key of ['tokens','text','prefixes']) assert.ok(!Object.hasOwn(o,key),key);
    assert.ok(!Object.hasOwn(o.steps[0],'proposals'));
  }
  assert.equal(await readFile(join(files,'a1001.txt'),'utf8'),text);
  assert.deepEqual(JSON.parse(await readFile(join(files,'a7.json'),'utf8')),{tokens:Array(40).fill(secret),text,stop:'cap'});
  const reports=x.coordinator.map(s=>JSON.parse(s)),main=r=>r.sites[0];
  assert.deepEqual(reports.map(r=>[main(r).options.promptTokens,main(r).options.sessionTokens,main(r).result.checkpoints]),
    [[1001,4096,null],[7,4096,null],[4096,null,64],[4096,4096,null]]);
  for(const [i,r] of reports.entries()) {
    const n=main(r).options.promptTokens;
    assert.deepEqual([r.complete,r.status],[true,'ok']);
    // Both sites split prompt and output at the real length.
    for(const w of r.summary.workers) assert.equal(w.prompt.batches,Math.ceil(n/rows));
    assert.equal(r.summary.rounds.partsRounds,r.summary.rounds.rounds);
    // The other site gets the length, never the hash.
    assert.ok(!x.coordinator[i].includes(outs[i].promptSha256));
  }
});

test('a request chooses the link format without a reload, and both reports name it',async t=>{
  // Which class loopback gets depends on how busy this machine is.
  const both=f=>({wanFormat:f,lanFormat:f});
  const x=await lab(t,{server:{'wan-format':'bf16','lan-format':'bf16'},requests:3,drafting:[both('int8'),{},both('float32')]});
  assert.deepEqual(x.failures,[]);
  assert.deepEqual(x.worker,x.coordinator);
  const reports=x.coordinator.map(readReport);
  const bytes=[0,1].map(side=>reports.map(r=>r.links[side]));
  for(const links of bytes) assert.deepEqual(links.map(l=>l.format),['int8','bf16','float32']);
  for(const [i,r] of reports.entries()) {
    const [a,b]=r.links;
    assert.deepEqual([a.sentBytes,a.receivedBytes],[b.receivedBytes,b.sentBytes]);
    assert.ok(['local','internet'].includes(a.network.class));
    assert.equal(a.network.class,b.network.class);
    const rows=r.sites[0].batches.columns.rows,values=rows.reduce((s,n)=>s+n,0)*segmentRowBytes;
    assert.equal(a.sentBytes,rows.length*16+values*[.28125,.5,1][i]);
    assert.equal(i<2,a.packMs>0);
    const out=JSON.parse(await readFile(join(x.root,'out'+i+'.json'),'utf8'));
    assert.equal(out.linkFormat,a.format);
    assert.equal(out.residency.reused,i>0);
    const {windows,linux}=timingLines(r);
    assert.equal(gpuTelemetry(out,windows,linux).decode.count,out.steps.length);
  }
  assert.match(render(reports[0]),/0 to 1: values as int8, [\d.]+ MB sent/);
  assert.match(compare(reports[0],reports[1]),/^DIFFERENT MODELS, KERNELS OR LINK FORMATS[\s\S]*link 0 to 1 format: int8 against bf16/);
});

test('phase formats follow absolute position across rollback and a resident format change',async t=>{
  for(const bad of [null,[],false,'','int8:','fp8:bf16','int8:bf16:float32',':bf16','float32:fp8'])
    assert.throws(()=>phaseFormats(bad),/Unknown link format/);
  assert.equal(phaseFormats('bf16:bf16').name,'bf16');
  const choices=['int8:bf16','bf16:float32','float32:int8'];
  const labRun=await lab(t,{requests:choices.length,drafting:choices.map(f=>({wanFormat:f,lanFormat:f}))});
  assert.deepEqual(labRun.failures,[]);
  assert.deepEqual(labRun.coordinator,labRun.worker);
  assert.equal(labRun.coordinator.length,choices.length);
  for(const [i,raw] of labRun.coordinator.entries()){
    const r=readReport(raw),[tx,rx]=r.links,cols=r.sites[0].batches.columns;
    const out=JSON.parse(await readFile(join(labRun.root,'out'+i+'.json'),'utf8'));
    assert.equal(out.residency.reused,i>0);
    assert.equal(out.linkFormat,choices[i]);
    assert.deepEqual([out.prefillFormat,out.decodeFormat],choices[i].split(':'));
    assert.equal(tx.format,choices[i].replace(':','+'));
    assert.equal(rx.format,tx.format);
    const bytes=cols.rows.reduce((s,n,j)=>s+wireSize(n,false,cols.pos[j]<tokens?out.prefillFormat:out.decodeFormat),0);
    assert.equal(tx.sentBytes,bytes);
    assert.equal(rx.receivedBytes,bytes);
    const {windows,linux}=timingLines(r);
    assert.equal(gpuTelemetry(out,windows,linux).decode.count,out.steps.length);
  }
});

test('a report names the drafting policy that ran, also when nobody asked for one',async t=>{
  const x=await lab(t,{requests:3,drafting:[{},{draftMode:'adaptive'},{policy:'fixed-6'}]});
  assert.deepEqual(x.failures,[]);
  assert.deepEqual(x.worker,x.coordinator);
  const [standard,adaptive,six]=x.coordinator.map(readReport),options=r=>r.sites[0].options;
  assert.deepEqual([standard,adaptive,six].map(r=>[options(r).policy,options(r).maxDraft]),[['fixed-4',7],[null,7],['fixed-6',7]]);
  assert.match(render(standard),/draft fixed-4 \(up to 4 guesses, rollback window 7\)/);
  assert.match(render(adaptive),/draft adaptive \(up to 7 guesses, rollback window 7\)/);
  assert.match(render(six),/draft fixed-6 \(up to 6 guesses, rollback window 7\)/);
  const out=compare(standard,adaptive);
  assert.match(out,/draft policy +fixed-4 +adaptive/);
  assert.match(out,/most guesses +4 +7/);
  assert.doesNotMatch(out,/rollback window|draftMode|maxDraft/);
});

test('one session sends ahead, waits with fixed-4 and sends ahead again',async t=>{
  const x=await lab(t,{requests:4,drafting:[{draftMode:'ahead'},{draftMode:'adaptive',policy:'fixed-4'},{draftMode:'ahead',policy:'ahead-1-4'},{}]});
  assert.deepEqual(x.failures,[]);
  assert.deepEqual(x.worker,x.coordinator);
  const reports=x.coordinator.map(s=>JSON.parse(s));
  assert.deepEqual(reports.map(r=>[r.complete,r.status,r.sites[0].result.ahead?.pattern??null,r.sites[0].dropped]),
    [[true,'ok','1-2',[]],[true,'ok',null,[]],[true,'ok','1-4',[]],[true,'ok','1-2',[]]]);
  for(const [i,r] of reports.entries()) {
    const out=JSON.parse(await readFile(join(x.root,'out'+i+'.json'),'utf8'));
    assert.equal(out.draftPolicy,['ahead-1-2','fixed-4','ahead-1-4','ahead-1-2'][i]);
    assert.equal(out.residency.request,i+1);
    assert.equal(out.residency.reused,i>0);
    // The other site saw the same batches, also those thrown away.
    const [a,b]=r.sites.map(p=>p.batches.columns);
    for(const name of ['seq','pos','rows']) assert.deepEqual(a[name],b[name]);
    const {ahead}=r.sites[0].result,after=a.pos.length-tokens/rows;
    assert.equal(ahead?ahead.batches:r.summary.rounds.rounds,after);
    if(ahead) assert.equal(r.summary.rounds.ahead.batchesDiscarded,after-r.summary.rounds.rounds);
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
    {error:'raw failure'},{role:'coordinator'},{site:0},{result:{stop:'MY_SECRET'}},{links:[{from:0}]},{links:[{from:0,to:1}]},{links:[{from:1,to:0},{from:1,to:0}]},
    {options:{rows:0}},{options:{pipeline:0}},{started:'yesterday'}])
    assert.throws(()=>checkPart(minimal(bad)),/Invalid run report/,JSON.stringify(bad).slice(0,80));
  // A bad table goes, and the report says which one. Nothing else is lost.
  for(const [columns,column] of [[{heldMs:[3,4]},'heldMs'],[{heldMs:['3']},'heldMs'],[{heldMs:[Infinity]},'heldMs'],[{seq:Array(20000).fill(1)},'seq'],
    [{seq:[0]},'seq'],[{seq:[1.5]},'seq'],[{pos:[1048575]},'pos'],[{rows:[0]},'rows'],[{rows:[65]},'rows'],[{rows:[null]},'rows'],
    [{inFlight:[-1]},'inFlight'],[{rows:undefined},'rows']]) {
    const part=checkPart(minimal({...table(columns),gpus:[{index:1}],options:{rows:16}}));
    assert.equal(part.batches,null);
    assert.deepEqual(part.dropped,[{table:'batches',column}],JSON.stringify(columns).slice(0,80));
    assert.deepEqual([part.gpus[0].index,part.options.rows],[1,16]);
    assert.deepEqual(checkPart(part),part);
  }
  assert.deepEqual(checkPart(minimal({batches:text})).dropped,[{table:'batches',column:null}]);
  assert.deepEqual(checkPart(minimal({dropped:[{table:'rounds',column:text},{table:text},{table:'later',column:'x'},null]})).dropped,[{table:'rounds',column:null}]);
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

test('dropped table notices use known string names and cannot conceal measurements',()=>{
  const strange=['constructor','__proto__','toString',['batches'],{toString:1},null,text].map(table=>({table,column:'seq'}));
  const dropped=[...strange,{table:'rounds',column:['draft']},{table:'rounds',column:'accepted'},{table:'batches',column:'seq'}];
  const batches={columns:{seq:[1],pos:[0],rows:[16]}};
  const part=checkPart(minimal({batches,dropped}));
  assert.deepEqual(part.dropped,[{table:'rounds',column:null}]);
  assert.deepEqual(part.batches.columns,batches.columns);
  assert.deepEqual(readPart(packPart(part),1),part);
  const invalid=checkPart(minimal({batches:{columns:{...batches.columns,rows:[0]}},dropped}));
  assert.deepEqual(invalid.dropped,[{table:'batches',column:'rows'},{table:'rounds',column:null}]);
  assert.deepEqual(checkPart(invalid),invalid);
});

test('only known failures cross the wire, including errors from older sites',()=>{
  const failed=(reason,worker=null,code=null)=>({phase:'load',code,reason,worker,message:'Failed during load'});
  const foreign={get code(){throw Error(text);},get message(){throw Error(text);},get gpuWorker(){throw Error(text);}};
  for(const e of [Error('cannot reach 10.1.2.3 now'),Error('user jane at myhost: ORCHID LANTERN 103487'),text,null,
    {code:'SECRET_HOSTNAME',message:text},foreign]) assert.deepEqual(publicError(e,'load'),failed('other'));
  const os=(message,code)=>Object.assign(Error(message),{code});
  for(const [error,reason,code=null] of [
    [Error('Wrong model artifact C:\\Users\\Jane Q Doe\\m.gguf'),'wrong-file'],[Error('Wrong GPU shard 2'),'wrong-file'],
    [Error('Decoder exited: ggml_vulkan: vk::Queue::submit: ErrorDeviceLost'),'device-lost'],[Error('Decoder exited: '+text),'decoder-exited'],
    [Error('device memory: out of memory'),'out-of-memory'],[Error('Insufficient GPU memory on Vulkan0'),'out-of-memory'],
    [Error('Peer deadline exceeded'),'timeout'],[Error('Wrong expert reply or sequence'),'protocol-error'],[Error('Unexpected EOF in expert channel'),'connection-lost'],
    [Error('The other GPU site failed'),'other-site'],[Error('Stopped by the operator'),'stopped'],
    [os('read ECONNRESET','ECONNRESET'),'connection-lost','ECONNRESET'],[os('getaddrinfo ENOTFOUND myhost','ENOTFOUND'),'other','ENOTFOUND']
  ]) assert.deepEqual(publicError(error,'load'),failed(reason,null,code),error.message);
  // The same events behind the pipe of a local worker, with its real wording.
  const worker=(cause,diag)=>blame(Error('GPU worker W2 (Vulkan1, routed layers 19-28): '+cause+' '+diag),2);
  for(const [cause,diag,reason] of [['Unexpected EOF in expert channel','','worker-exited'],['write EPIPE','','worker-exited'],
    ['Unexpected EOF in expert channel','moenet-segment: hipStreamSynchronize: device lost in /home/jane/x.cpp','device-lost'],
    ['Unexpected EOF in expert channel','moenet-segment: device memory: out of memory','out-of-memory'],
    ['Expert worker timed out','','timeout'],['Nonfinite expert reply','','protocol-error']])
    assert.deepEqual(publicError(worker(cause,diag),'load'),failed(reason,2),cause+diag);
  let assertion;
  try {assert.equal(text,'b');} catch(e) {assertion=e;}
  assert.deepEqual(publicError(assertion,'load'),failed('assertion',null,'ERR_ASSERTION'));
  assert.ok(failures.includes('other'));
  // An older site gives no reason. A newer one can give one we don't know.
  const through=error=>readPart(gzipSync(JSON.stringify(minimal({status:'failed',error}))),1).error;
  const old=minimal({status:'failed',error:{phase:text,code:'SECRET_HOSTNAME',message:'myhost 103487 '+text+'\n'+text}});
  const clean={phase:'request',code:null,reason:null,worker:null,message:'Failed during request'};
  assert.deepEqual(through(old.error),clean);
  assert.deepEqual(through({phase:'load',reason:text,worker:text}),failed('other'));
  assert.deepEqual(through({phase:'load',reason:'power-cut',worker:3}),failed('other',3));
  assert.deepEqual(JSON.parse(gunzipSync(packPart(old))).error,clean);
  const main=minimal({role:'coordinator',site:0}),parts=[main,old];
  assert.deepEqual(JSON.parse(gunzipSync(packParts(parts))).parts[1].error,clean);
  const saved=readReport(JSON.stringify(combineParts([main,old].map(checkPart))));
  assert.deepEqual(saved.sites[1].error,clean);
  assert.match(render(saved),/Error on site 1 .*no reason given/);
});

test('draft tables bound counts, preserve replay and reject impossible rounds',()=>{
  const part=columns=>minimal({site:0,role:'coordinator',rounds:{columns:{draft:[3],accepted:[1],committed:[2],...columns}}});
  for(const bad of [{draft:[null]},{draft:[1.5]},{draft:[8]},{draft:[1e15]},{accepted:[4]},{accepted:[-1]},
    {committed:[0]},{committed:[5]},{trimmed:[3]},{ahead:[3]},{discarded:[-1]},{batch:[0]},{accepted:undefined}])
    assert.deepEqual([checkPart(part(bad)).rounds,checkPart(part(bad)).dropped[0].table],[null,'rounds'],JSON.stringify(bad));
  assert.throws(()=>summarize([part({draft:[1e15]})]),/Invalid run report draft/);
  checkPart(part({draft:[0],accepted:[0],committed:[1]}));
  checkPart(part({accepted:[0],committed:[4]})); // forced replay
  checkPart(part({accepted:[2],committed:[2]})); // EOG matched
});

test('bound reports and reject duplicate, missing or misidentified sites',async t=>{
  const main=minimal({role:'coordinator',site:0}),worker=minimal();
  for(const [parts,missing] of [[[main,worker,worker],[]],[[main,worker],[{site:1,reason:'invalid'}]],
    [[main],[{site:1,reason:'pending'},{site:1,reason:'invalid'}]],[[main,{...worker,role:'coordinator'}],[]]]) {
    assert.throws(()=>readParts(gzipSync(JSON.stringify({parts,missing}))),/Invalid run report/);
    assert.throws(()=>readReport(JSON.stringify(combineParts(parts,missing))),/Invalid run report/);
  }
  assert.throws(()=>readPart(Buffer.alloc(4*2**20+1),1),/size/);
  assert.throws(()=>readParts(Buffer.alloc(16*2**20+1)),/size/);
  const dir=await mkdtemp(join(tmpdir(),'moenet-oversize-')),file=join(dir,'report.json');
  t.after(()=>rm(dir,{recursive:true,force:true}));
  await writeFile(file,'');
  await truncate(file,maxReportBytes+1);
  await assert.rejects(reportMain({files:[file]}),/size/);
});

test('a transient Windows sharing violation does not strand a pending report',async t=>{
  const dir=await mkdtemp(join(tmpdir(),'moenet-busy-'));
  t.after(()=>rm(dir,{recursive:true,force:true}));
  const main=new RunReporter({peer:true,dir,log:()=>{}});
  main.begin('load');
  const part=await main.conclude('failed',{error:Error('load failed')});
  const [file]=await reportFiles(dir);
  const original=fs.rename,errors=['EBUSY','EPERM','EACCES','EBUSY','EPERM','EACCES','EPERM','EPERM'];
  let attempts=0;
  t.mock.method(fs,'rename',async (from,to)=>{
    if(to===file&&attempts++<errors.length) {
      assert.equal(JSON.parse(await readFile(file,'utf8')).missing[0].reason,'pending');
      throw Object.assign(Error('sharing violation'),{code:errors[attempts-1]});
    }
    return original(from,to);
  });
  await main.combine(packParts([part,checkPart(minimal({status:'failed'}))]));
  await main.close();
  assert.equal(attempts,errors.length+1);
  assert.equal((await readdir(dir)).length,1);
  const report=readReport(await readFile(file,'utf8'));
  assert.equal(report.complete,true);
  assert.equal(report.status,'failed');
});

test('a combined report cannot substitute another request for our own part',async t=>{
  const dir=await mkdtemp(join(tmpdir(),'moenet-received-'));
  t.after(()=>rm(dir,{recursive:true,force:true}));
  const worker=new RunReporter({site:1,role:'worker',peer:true,dir,log:()=>{},now:()=>new Date(0)});
  const main=minimal({role:'coordinator',site:0,id:'0123456789abcdef',started:new Date(0).toISOString()});
  worker.begin();
  const one=await worker.conclude('ok');
  await worker.combine(packParts([main,one]));
  worker.begin();
  const two=await worker.conclude('failed',{error:Error(text)});
  await worker.combine(packParts([main,{...two,status:'ok'}]));
  // A subsequent request with an exact local copy but an old coordinator
  // id cannot overwrite the previously completed report either.
  worker.begin();
  const three=await worker.conclude('stopped');
  await worker.combine(packParts([main,three]));
  const reports=await Promise.all((await reportFiles(dir)).map(async p=>readReport(await readFile(p,'utf8'))));
  assert.equal(reports.length,3);
  assert.equal(reports.find(r=>r.complete).status,'ok');
  const incomplete=reports.filter(r=>!r.complete);
  assert.deepEqual(incomplete.map(r=>r.status).sort(),['failed','stopped']);
  for(const r of incomplete) assert.deepEqual(r.missing,[{site:0,reason:'invalid'}]);
});

// One site, as an older or newer release would pass its part on.
async function handover(t,{sent=p=>p,returned=p=>p,rounds}={}) {
  const dir=await mkdtemp(join(tmpdir(),'moenet-versions-')),log=[];
  t.after(()=>rm(dir,{recursive:true,force:true}));
  const open=(site,role)=>{
    const r=new RunReporter({site,role,peer:true,dir:join(dir,role),log:x=>log.push(x)});
    r.timing=false;
    r.set({promptTokens:16,rows:16,maxDraft:7});
    r.begin();
    r.gpu(site,{layers:9});
    r.batch({seq:1,pos:0,rows:16,at:performance.now()});
    r.batch({seq:2,pos:16,rows:4,at:performance.now(),heldMs:3});
    return r;
  };
  const main=open(0,'coordinator'),worker=open(1,'worker');
  await main.conclude('ok',{rounds,result:{promptTokens:16,outputTokens:8,stop:'cap',firstTokenMs:10,wallMs:90}});
  const part=await worker.conclude('ok'),wire=JSON.parse(JSON.stringify(sent(structuredClone(part))));
  // What the worker sends has to be readable, whatever it added.
  const seen=readPart(gzipSync(JSON.stringify(wire)),1);
  const body=JSON.parse(gunzipSync(packParts([main.part(),seen])));
  returned(body.parts[1]);
  const packed=gzipSync(JSON.stringify(body));
  await main.combine(packed);
  await worker.combine(packed);
  const load=async role=>readReport(await readFile((await reportFiles(join(dir,role))).at(-1),'utf8'));
  assert.deepEqual(log.filter(l=>l.startsWith('Run report not written.')),[]);
  return {main:await load('coordinator'),worker:await load('worker'),log};
}

test('sites of different releases still agree on a report when one knows more fields',async t=>{
  // An earlier coordinator lacks dropped. Both versions can shorten by size.
  for(const returned of [p=>{delete p.dropped;},p=>{p.batches=p.rounds=null;}]) {
    const x=await handover(t,{returned});
    assert.deepEqual([x.main.complete,x.worker.complete],[true,true],returned.toString());
  }
  const newer=await handover(t,{sent:p=>{p.fan=3;p.gpus[0].fan=4;p.batches.columns.fanMs=[1,2];return p;}});
  assert.deepEqual([newer.main.complete,newer.worker.complete],[true,true]);
  // An older worker: a newer coordinator adds fields to what it returns.
  const older=await handover(t,{returned:p=>{p.fan=null;p.gpus[0].fan=null;p.batches.columns.fanMs=[1,2];}});
  assert.deepEqual([older.main.complete,older.worker.complete],[true,true]);
  assert.deepEqual(older.worker,older.main);
  // Changed measurements or another request are still refused.
  for(const returned of [p=>{p.gpus[0].layers=8;},p=>{p.gpus=[];},p=>{p.batches.columns.heldMs[1]=4;},p=>{p.batches.columns.pos=[0];},
    p=>{delete p.gpus;},p=>{delete p.gpus[0].layers;},p=>{delete p.batches.columns.heldMs;},p=>{delete p.batches;},
    p=>{p.batches.columns.gpu0Ms=[1,2];},p=>{p.batches.columns.gpu0Ms=[1];},p=>{p.dropped=[{table:'rounds',column:'ms'}];},
    p=>{p.status='failed';},p=>{p.started=new Date(0).toISOString();},p=>{delete p.started;},p=>{p.id='0123456789abcdef';}]) {
    const x=await handover(t,{returned});
    assert.equal(x.worker.complete,false,returned.toString());
    assert.deepEqual(x.worker.missing,[{site:0,reason:'invalid'}]);
  }
});

test('only missing version extensions and the paired size fallback may shorten an echo',()=>{
  const main=minimal({role:'coordinator',site:0});
  const own=checkPart(minimal({status:'failed',machine:{cpus:4},error:{phase:'output',reason:'device-lost',worker:1,code:'EIO'},
    dropped:[{table:'batches',column:'seq'}],rounds:{columns:{draft:[3],accepted:[2],committed:[3]}}}));
  const returned=change=>{
    const back=structuredClone(own);
    change(back);
    return readParts(gzipSync(JSON.stringify({parts:[main,back]})),own).parts[1];
  };
  const old=returned(p=>{delete p.dropped;delete p.error.reason;delete p.error.worker;});
  assert.deepEqual([old.dropped,old.error.reason,old.error.worker,old.error.code,old.machine.cpus],[[],null,null,'EIO',4]);
  assert.deepEqual(returned(p=>{p.error.future=text;p.rounds.columns.future=[1];}),own);
  assert.equal(returned(p=>{p.batches=p.rounds=null;}).rounds,null);
  for(const change of [p=>{delete p.machine;},p=>{delete p.error.code;},p=>{p.error.reason='timeout';},
    p=>{p.error.worker=0;},p=>{p.dropped=[];},p=>{delete p.ended;},p=>{delete p.batches;p.rounds=null;}])
    assert.throws(()=>returned(change),/own part/);
});

test('an impossible count costs its table on both sites and nothing else',async t=>{
  const round={draft:3,accepted:3,committed:4,trimmed:0,ms:40};
  const x=await handover(t,{rounds:[round,{...round,trimmed:undefined}]});
  assert.deepEqual(x.worker,x.main);
  assert.equal(x.main.complete,true);
  const [main,worker]=x.main.sites;
  assert.deepEqual(main.dropped,[{table:'rounds',column:'trimmed'}]);
  assert.deepEqual([main.rounds,main.batches.columns.seq,main.gpus[0].layers,main.result.outputTokens,worker.dropped],[null,[1,2],9,8,[]]);
  assert.equal(x.main.summary.speed.outputTokensPerSecond,87.5);
  assert.match(render(x.main),/Left out on site 0 .*the rounds table, impossible value in trimmed/);
  assert.deepEqual(x.log.filter(l=>/without the/.test(l)),['Run report without the rounds table, impossible value in trimmed']);
});

test('render distinguishes application round trips from Linux TCP metrics',()=>{
  const main=checkPart(minimal({site:0,role:'coordinator'}));
  const worker=checkPart(minimal({links:[{from:1,to:0,tcp:{rttMs:42.5,minRttMs:41.9,retransmits:0,segments:731,outOfOrder:2}}]}));
  const out=render(combineParts([main,worker]));
  assert.match(out,/round trip start.*TCP RTT ms.*retransmits/);
  assert.match(out,/1 to 0\s+-\s+-\s+-\s+-\s+42\.5\s+41\.9\s+0\s+731\s+2/);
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

test('send-ahead widths use the transmitted batch and include the last abandoned tail',()=>{
  const part=checkPart({...minimal(),site:0,role:'coordinator',options:{promptTokens:16,rows:16},
    result:{ahead:{pattern:'1-2',batches:3,rows:6,discardedBatches:1,discardedRows:2}},
    batches:{omitted:0,columns:{seq:[1,2,3,4],pos:[0,16,18,20],rows:[16,2,2,2],startMs:[0,1,2,3]}},
    rounds:{omitted:0,columns:{batch:[2,3],draft:[2,2],accepted:[2,1],committed:[2,2],ms:[20,30],ahead:[0,1],discarded:[0,0]}}});
  const {rounds}=summarize([part]);
  assert.equal(rounds.ahead.batchesDiscarded,1);
  assert.deepEqual(rounds.byRows.map(x=>[x.rows,x.rounds]),[[2,2]]);
});

test('comparing different models or kernels says so first',()=>{
  const make=(profile,gpu)=>combineParts([checkPart({...minimal(),site:0,role:'coordinator',options:{profile},gpus:[{index:0,device:'Vulkan0',...gpu}]})]);
  const base=make('mxfp4',{backend:'cuda',path:'matrix',experts:'int8'});
  for(const [other,word] of [[make('mxfp4-q8',{backend:'cuda',path:'matrix',experts:'int8'}),/profile: mxfp4 against mxfp4-q8/],
    [make('mxfp4',{backend:'vulkan'}),/backend: cuda against vulkan/],[make('mxfp4',{backend:'cuda',path:'dot',experts:'int8'}),/kernel path/],
    [make('mxfp4',{backend:'cuda',path:'matrix',experts:'nvfp4'}),/expert format: int8 against nvfp4/]]) {
    const s=compare(base,other);
    assert.ok(s.startsWith('DIFFERENT MODELS, KERNELS OR LINK FORMATS'));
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
  // A simulated clock avoids the 15.6 ms Windows timer granularity.
  let ms=0;
  const x=await measureLink((up,down)=>{ms+=5+up/20000+down/10000;},{small:4,large:2,bytes:400000,now:()=>ms});
  assert.equal(x.rttMs.n,4);
  assert.deepEqual([x.rttMs.min,x.upMbps,x.downMbps],[5,160,80]);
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
  // Each tick awaits several filesystem reads. On a busy host the first
  // tick can take longer than an entire fixed 120 ms sampling window.
  const deadline=performance.now()+5000;
  while(!sampler.cpu.length&&performance.now()<deadline) await delay(20);
  const {gpus,machine}=sampler.finish();
  sampler.close();
  assert.deepEqual(gpus[0].usedBytes,{start:100*2**20,peak:300*2**20,end:200*2**20});
  assert.equal(gpus[1].coreMHz.p50,3200);
  assert.ok(machine.samples>1&&machine.cpuPercent.n>0);
  assert.equal(stopped,1);
});

test('a resident session changes public quality cases without sharing answers or prompts',async t=>{
  const {qualityFixture}=await import('../tools/quality-cases.mjs');
  const ids=['meeting','ledger'];
  const x=await lab(t,{requests:2,drafting:ids.map(qualityCase=>({qualityCase,policy:'fixed-4'}))});
  assert.deepEqual(x.failures,[]);
  assert.deepEqual(x.worker,x.coordinator);
  for(const [i,id] of ids.entries()){
    const r=JSON.parse(await readFile(join(x.root,'out'+i+'.json'),'utf8'));
    assert.equal(r.promptSha256,sha(qualityFixture(id,tokens,40).inputs.check));
    assert.equal(r.qualityCase,id);
    assert.equal(r.workload,'quality-suite');
    assert.equal(r.quality.id,id);
    assert.equal(r.quality.gates.passed,false);
    assert.equal(r.residency.reused,i===1);
    assert.ok(!x.worker[i].includes('qualityCase')&&!x.worker[i].includes(text));
  }
});

test('without a choice, internet links use int8 and everything else stays exact',async t=>{
  const all=['float32','bf16','int8'];
  assert.equal(usualFormat('wan','mxfp4',all),'int8');
  assert.equal(usualFormat('wan','mxfp4-q8',all),'int8');
  assert.equal(usualFormat('lan','mxfp4',all),'float32');
  assert.equal(usualFormat('wan','iq2',all),'float32');
  for(const older of [['float32'],['float32','bf16']]) assert.equal(usualFormat('wan','mxfp4',older),'float32');
  // A setting of the server or the request always wins.
  const x=await lab(t,{server:{'wan-format':'float32','lan-format':'float32'},requests:2,drafting:[{},{wanFormat:'bf16',lanFormat:'bf16'}]});
  assert.deepEqual(x.failures,[]);
  assert.deepEqual(x.coordinator.map(f=>readReport(f).links[0].format),['float32','bf16']);
});

// Force the class independently of loopback timing and check the negotiated
// format on both ends. A missing format is never evidence of float32.
for(const [side,network,format] of [['server','internet','int8'],['worker','local','float32']])
  test('the '+network+' link defaults to '+format+' when classified by the '+side,async t=>{
    const x=await lab(t,{[side]:{[network+'-peer']:host}});
    assert.deepEqual(x.failures,[]);
    assert.deepEqual(x.worker,x.coordinator);
    const links=readReport(x.coordinator[0]).links;
    assert.deepEqual(links.map(l=>[l.network.class,l.format]),[[network,format],[network,format]]);
  });
