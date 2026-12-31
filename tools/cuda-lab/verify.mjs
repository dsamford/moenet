import {createHash} from 'node:crypto';
// Local wiring test. One real routed block, deliberately no remote layers.
// This cannot establish model quality or end-to-end inference throughput.
import assert from 'node:assert/strict';
import {execFile} from 'node:child_process';
import {parseArgs,promisify} from 'node:util';
import {join} from 'node:path';
import {readFile} from 'node:fs/promises';
import {openDecoder,mtp} from '../../runtime/wan/decoder.mjs';
import {gpuBin} from '../../runtime/wan/gpu-bin.mjs';
import {resolveWorkers} from '../../runtime/wan/gpu-native.mjs';
import {cacheReceipt,prepareCache,prepareLayerCache} from '../../runtime/wan/gpu-transfer.mjs';
import {gpuModel} from '../../runtime/wan/gpu-model.mjs';
import {coordinatorFor} from '../../runtime/wan/cuda-coordinator.mjs';
import {launch,startCluster} from '../../runtime/wan/transport.mjs';
import {profiles} from '../../runtime/wan/network.mjs';
import {RunReporter} from '../gpu-report.mjs';
import {describeCards} from '../gpu-sites.mjs';
import {lanes} from '../../runtime/wan/lanes.mjs';
import {siteConfig} from '../gpu-plan.mjs';
import {makeReplay} from '../../runtime/wan/gpu-experiment.mjs';
import {stageFixture} from '../native-long.mjs';

if(process.platform!=='win32') throw Error('Requires the Windows CUDA build');
const example=JSON.parse(await readFile(new URL('../../examples/gpu-windows-2gpu.json',import.meta.url)));
const wide=process.argv[2]==='--wide'?await import('./wide-prefill.mjs'):undefined;
const flags=wide?parseArgs({args:process.argv.slice(3),options:{
  root:{type:'string'},'model-dir':{type:'string'},profile:{type:'string',default:'mxfp4'},
  'fixture-dir':{type:'string'},'strict-hashes':{type:'boolean'}
}}).values:{};
const profile=flags.profile??'mxfp4',fixture=flags['fixture-dir'];
assert.ok(['mxfp4','mxfp4-q8'].includes(profile),'Choose mxfp4 or mxfp4-q8');
if(fixture!==undefined) assert.ok(fixture&&profile==='mxfp4','Synthetic BF16 fixtures use the original mxfp4 expert layer');
const probe=process.argv[2]==='--replay'?JSON.parse(await readFile(process.argv[3],'utf8')):undefined;
const layerFiles=Boolean(wide)||process.argv[2]==='--layers';
const root=(wide?flags.root:process.argv[probe?4:layerFiles?3:2])??join(process.env.LOCALAPPDATA,'Moenet/models');
const dir=flags['model-dir']??join(root,'phase0/chain4-'+profile);
const head=fixture?join(fixture,'mtp.gguf'):join(profile==='mxfp4'?root:dir,gpuModel(profile).head.file);
const spine=join(fixture??dir,'spine.gguf');
const config={...example,dir,head,...(layerFiles&&{layerFiles}),profile,backend:'native',layerCounts:[1,13,14]};
const pipeline=wide?.widePipeline??12,rows=16,prompt=probe?16384:2112;
const {owners,context}=siteConfig(config,16384,4096,{rows,depth:pipeline,draftMode:probe||wide?'adaptive':'ahead'});
const {stdout}=await promisify(execFile)(join(gpuBin(),'moenet-vulkan-info.exe'),[],{windowsHide:true});
const {devices}=JSON.parse(stdout);
const workers=await resolveWorkers(config,async()=>devices);
const binding=coordinatorFor(config.windowsDevice,workers,devices,{...process.env,MOENET_COORDINATOR:'cuda'});
const model=join(dir,layerFiles?'layer-01.gguf':'segment-0.gguf');
let cache;
if(wide) {
  // Hash only the three files this local slice loads, never a whole bank.
  const {layerIndex}=await import('../../runtime/wan/layer-files.mjs');
  const {layers:[first],spineBytes,spineSha256,head:mtpPin}=layerIndex(profile);
  const pins=fixture?await (await import('./bf16-fixture.mjs')).fixturePins(fixture):
    [[spine,spineBytes,spineSha256],[head,mtpPin.bytes,mtpPin.sha256]];
  cache=await cacheReceipt([...pins,[model,first.bytes,first.sha256]]);
  console.log(JSON.stringify({scope:'local-one-real-block-synthetic-prompt',profile:fixture?'synthetic-bf16-from-mxfp4':profile,
    spineSha256:pins[0][2],headSha256:pins[1][2],layerSha256:first.sha256,worker:workers[0].sha256}));
} else if(layerFiles) {
  cache=await prepareLayerCache(config);
  const {layerIndex}=await import('../../runtime/wan/layer-files.mjs');
  const [first]=layerIndex('mxfp4').layers;
  await cache.verify(model,first.bytes,first.sha256);
} else cache=await prepareCache(config,mtp,true);
await cache.recheck();
assert.deepEqual(owners[0].blocks,[3]);
const inputs=probe?(await stageFixture(prompt,4096,true)).inputs:{check:'x'+' apple'.repeat(prompt-2)};
const tape=probe?makeReplay(probe,probe,159):undefined;
if(probe) assert.equal(createHash('sha256').update(inputs.check).digest('hex'),probe.promptSha256);

async function run(overlap,mode=binding.draftKernels,width,control) {
  if(wide) await cache.recheck();
  const lane=lanes().lane(),frames=[];
  const reporter=new RunReporter({dir:join('results','local','alpha12','native-mtp','reports'),sites:1,version:'cuda-slice'});
  const card=devices.find(c=>c.id===config.windowsDevice);
  describeCards(reporter,{gpu:[{...card,worker:0}],workers,owners});
  reporter.set({profile,context,promptTokens:prompt,rows,pipeline,layerCounts:[1],maxDraft:7,returnMode:'full',warmup:true,warmPrefix:prompt});
  let measuring=false,number=0;
  let worker,hub,decoder;
  try {
    worker=launch({...owners[0],warmPrefix:prompt},model,2,{native:workers[0],...(layerFiles&&{layerFiles:[model]})});
    await worker.ready();
    const route={depth:pipeline,localPipe:true,begin(){return {finish(){return {}}};},
      compute(frame,info) {
        frames.push([info.position,info.rows]);
        const seq=frames.length,at=performance.now();
        return lane(async()=>{
          const start=performance.now();
          const reply=await worker.compute(frame,frame.length);
          if(measuring) reporter.batch({seq,at,pos:info.position,rows:info.rows,localMs:performance.now()-at,
            workers:[{index:0,serviceMs:performance.now()-start,queueMs:start-at}]});
          return reply;
        });
      }};
    hub=await startCluster(owners,null,null,null,null,route);
    const warm=!probe||mode==='native-q8';
    decoder=await openDecoder(spine,2,hub,head,inputs,context,{
      demand:true,longCheck:true,prefixCheck:prompt,warmup:warm,warmPrefix:warm?prompt:0,pipeline,
      maxDraft:7,rows,sendAhead:!probe&&!wide,strictDevice:config.windowsDevice,replayLab:Boolean(probe),
      headLimit:gpuModel(fixture?'mxfp4-q8':profile).head.bytes,
      cuda:mode==='vulkan'?undefined:{...binding,overlap,draftKernels:mode,...(wide&&{prefillRows:width})}});
    assert.equal(hub.startupCalls,warm?11:0);
    if(wide) return await wide.verifyWide(decoder,frames,prompt,width,control);
    if(probe) {
      const call=shadowDraft=>decoder.run('check',tape.prefix.length+1,'prefix-replay',profiles.loopback,{...tape,shadowDraft});
      const replay=await call(true);
      const evidence=({logitHashes,tokens,prefixes})=>({logitHashes,tokens,prefixes});
      assert.equal(replay.diagnostic.shadowProposals.length,tape.batches.length);
      const plain=mode==='native-q8'?await call(false):undefined;
      if(plain) assert.deepEqual(evidence(replay),evidence(plain));
      const count=replay.diagnostic.shadowProposals.flat().length;
      assert.ok(count>0);
      console.log(JSON.stringify({mode,count,sha:decoder.sha256,hashes:replay.logitHashes.length,
        matchedPlain:plain?true:undefined,stats:replay.cudaDraftStats}));
      return evidence(replay);
    }
    let reference;
    for(const [k,format] of [[4],[4],['cost','float32'],['cost','bf16'],['cost','int8'],['extend'],['ahead-1-2'],['ahead-1-4'],[4]]) {
      frames.length=0;
      if(k===4) {
        reporter.begin();
        reporter.software.decoderSha256=decoder.sha256;
        reporter.set({request:++number,policy:'fixed-4',outputCap:21,reused:number>1});
        measuring=true;
      }
      const result=await decoder.run('check',21,k,profiles.loopback,undefined,undefined,format);
      if(measuring) {
        measuring=false;
        const {promptTokens,stop,firstTokenMs,wallMs,hashMs,steps,tokens}=result;
        await reporter.conclude('ok',{rounds:steps,result:{promptTokens,outputTokens:tokens.length,stop,firstTokenMs,wallMs,hashMs}});
      }
      assert.equal(result.promptTokens,prompt);
      for(let p=0;p<prompt;p+=rows) assert.deepEqual(frames[p/rows],[p,rows]);
      const dropped=result.sendAhead?.discarded??0;
      assert.equal(frames.length,prompt/rows+result.steps.length+dropped);
      if(String(k).startsWith('ahead-')) {
        assert.equal(result.sendAhead.pattern.join('-'),k.slice(6));
        assert.equal(result.sendAhead.used,result.steps.length);
        for(const step of result.steps) assert.deepEqual(frames[step.batch-1]?.[1],step.rows);
        assert.equal(result.steps.reduce((sum,s)=>sum+s.committed,0),result.tokens.length-1);
      }
      const evidence={tokens:result.tokens,hashes:result.logitHashes,prefixes:result.prefixes};
      assert.equal(evidence.tokens.length,21);
      assert.equal(evidence.hashes.length,evidence.tokens.length);
      assert.ok(evidence.hashes.every(h=>/^[0-9a-f]{64}$/.test(h)));
      assert.ok(evidence.prefixes.length>0);
      console.log('EVIDENCE',createHash('sha256').update(JSON.stringify(evidence)).digest('hex'));
      if(k===4&&reference) assert.deepEqual(evidence,reference);
      reference??=evidence;
      console.log(JSON.stringify({overlap,k,format,prompt,draftKernels:binding.draftKernels,cudaDraftStats:result.cudaDraftStats,
        frames:frames.length,steps:result.steps.length,dropped,
        widths:result.steps.map(s=>s.draft),trimmed:result.trimmed}));
    }
    const prefix=reference.tokens.slice(0,5);
    assert.equal(prefix.length,5);
    const batches=[{rows:[...prefix.slice(0,2),2,3],keep:2},{rows:[...prefix.slice(2),4,5],keep:3}];
    const replay=await decoder.run('check',6,'prefix-replay',profiles.loopback,{prefix,batches,kind:'moenet-replay-input-v1'});
    assert.equal(replay.diagnostic.prefixLength,5);
    assert.equal(replay.diagnostic.firstMismatch,null);
    console.log(JSON.stringify({overlap,replay:replay.diagnostic}));
    return {reference,replay:replay.diagnostic};
  } finally {
    await reporter.close();
    await decoder?.close();
    await hub?.close();
    await worker?.close();
  }
}
if(wide) {
  let control;
  const runs=[];
  for(const width of wide.wideWidths) {
    const result=await run(true,'native-q8',width,control);
    control??=result;
    runs.push(result.summary);
    console.log('CUDA_PREFILL',JSON.stringify(result.summary));
  }
  wide.requireParity(runs,flags['strict-hashes']);
  console.log('PASSED one-block prefill checkpoint and token decisions, MTP verification and forced rollback. Logit hashes reported separately.');
} else if(probe) {
  const native=await run(true,'native-q8');
  const ggml=await run(true,'ggml');
  assert.deepEqual(native,ggml);
  const vulkan=await run(false,'vulkan');
  console.log('PASSED one-block shadow replay on CUDA and Vulkan',JSON.stringify({
    sameTargetHashes:native.logitHashes.length,
    crossTargetHashes:vulkan.logitHashes.filter((h,i)=>h===native.logitHashes[i]).length}));
} else {
  const sync=await run(false);
  const pipelined=await run(true);
  assert.deepEqual(pipelined,sync);
  console.log('PASSED real-weight CUDA coordinator and MTP, one routed block, synchronous vs overlapped prefill, repeat and prefix replay');
}
