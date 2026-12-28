import assert from 'node:assert/strict';
import test from 'node:test';
import {logEvidence, options, parseDevices, readStream, selectDevices, serverArgs, sizedPrompt, summarizeWarm} from '../runtime/text.mjs';

test('sized public fixture uses server template overhead and preserves zero reasoning budget',async()=>{
  const fixture=await sizedPrompt(512,async(path,body)=>{
    if(path==='/tokenize') return {tokens: Array(body.add_special ? body.content+28 : 1000).fill(1)};
    if(path==='/detokenize') return {content:String(body.tokens.length)};
    if(path==='/apply-template') {
      const text=body.messages[0].content;
      return {prompt:parseInt(text,10)+(text.match(/ rain/g)??[]).length};
    }
    throw Error('Unexpected path');
  });
  assert.equal(fixture.match(/ rain/g).length,32);
  assert.match(await sizedPrompt(null,null,opts('--lesson').lesson),/300-word/);
  const o=opts('--mode','cpu','--prompt-tokens','512','--predict','128','--reasoning-budget','0');
  assert.equal(o.promptTokens,512);
  const args=serverArgs(o,[],54321);
  assert.equal(args[args.indexOf('--reasoning-budget')+1],'0');
  assert.throws(()=>opts('--ctx','512','--predict','128','--prompt-tokens','512'));
});

const devices=parseDevices([
  'Available devices:',
  '  Vulkan0: NVIDIA GeForce RTX 5090 (32187 MiB, 25401 MiB free)',
  '  Vulkan1: AMD Radeon(TM) Graphics (13312 MiB, 12288 MiB free)',
  '  Vulkan2: Some other device (1024 MiB, 128 MiB free)'
].join('\n'));
const opts=(...args)=>options(['--model','fixture.gguf',...args]);

test('auto selects the pair or one active GPU, explicit NVIDIA fails closed with no match',()=>{
  assert.deepEqual(selectDevices(opts(), devices),[devices[1],devices[0]]);
  assert.deepEqual(selectDevices(opts(), devices.slice(0,1)),[devices[0]]);
  assert.throws(()=>selectDevices(opts(), []));
  const o=opts('--mode','nvidia','--threads','4','--gpu-layers','2','--out','report.json');
  assert.deepEqual(selectDevices(o,devices),[devices[0]]);
  assert.throws(()=>selectDevices(o,devices.slice(1)),/missing/);
  assert.throws(()=>selectDevices(opts('--mode','nvidia','--devices','Vulkan1'),devices),/vendor/);
  const args=serverArgs(o,selectDevices(o,devices),12345);
  const value=k=>args[args.indexOf(k)+1];
  assert.equal(value('--host'),'127.0.0.1');
  assert.equal(value('--port'),'12345');
  assert.equal(value('--n-gpu-layers'),'2');
  assert.equal(value('--threads'),'4');
  assert.equal(value('--load-mode'),'mmap');
  assert.equal(value('--device'),'Vulkan0');
  for(const flag of ['--offline','--no-repack','--no-warmup','--no-cache-prompt']) assert.ok(args.includes(flag));
});

test('CPU-only control disables all offload options',()=>{
  const o=opts('--mode','cpu');
  const args=serverArgs(o,selectDevices(o,devices),53212);
  assert.equal(args[args.indexOf('--device')+1],'none');
  assert.equal(args[args.indexOf('--n-gpu-layers')+1],'0');
  assert.ok(args.includes('--no-kv-offload'));
  assert.ok(args.includes('--no-op-offload'));
  assert.throws(()=>opts('--mode','cpu','--gpu-layers','1'));
  assert.throws(()=>opts('--predict','NaN'));
  assert.throws(()=>opts('--out','model.gguf'));
});

test('mixed layer mode requires two opposite vendors with explicit order',()=>{
  const mixed=ids=>opts('--mode','mixed','--split','2,39','--devices',ids);
  assert.throws(()=>opts('--mode','mixed'));
  assert.throws(()=>selectDevices(mixed('Vulkan0,Vulkan0'),devices));
  assert.throws(()=>selectDevices(mixed('Vulkan0,Vulkan2'),devices));
  const o=mixed('Vulkan1,Vulkan0');
  const args=serverArgs(o,selectDevices(o,devices),12345);
  assert.equal(args[args.indexOf('--device')+1],'Vulkan1,Vulkan0');
  assert.equal(args[args.indexOf('--tensor-split')+1],'2,39');
  assert.equal(args[args.indexOf('--split-mode')+1],'layer');
});

function fixture(order,blocks=40,width=3072) {
  const l=logEvidence();
  l.line('llama_model_loader: - kv 0: general.architecture str = nemochonk');
  l.line('llama_model_loader: - kv 2: nemochonk.block_count u32 = '+blocks);
  l.line('llama_model_loader: - kv 3: nemochonk.embedding_length u32 = '+width);
  for(let i=0;i<40;i++) {
    l.line('load_tensors: layer '+String(i).padStart(3,' ')+' assigned to device '+order[+(i>=20)]+', is_swa = 0');
  }
  return l;
}

test('matching arch and first 40 placements alone cannot qualify a different model size',()=>{
  assert.throws(()=>fixture(['CPU','CPU'],52).report([]),/architecture/);
  assert.throws(()=>fixture(['CPU','CPU'],40,4096).report([]),/architecture/);
});

test('device-matched reference requires evidence of both expert matrices for each override',()=>{
  const logs=fixture(['CPU','CPU']);
  const reference=[{blocks:[4],device:'Vulkan0'}];
  const line=w=>'tensor blk.4.ffn_'+w+'_exps.weight (400 MiB iq2_xs) buffer type overridden to Vulkan0';
  logs.line(line('up'));
  assert.throws(()=>logs.report([],reference),/Unverified/);
  logs.line(line('down'));
  logs.line('moenet_verify 4 1 0 0');
  logs.begin();
  logs.line('moenet_verify 4 24 0 2.5e-07');
  const r=logs.report([],reference);
  assert.equal(Object.keys(r.referenceTensors).length,2);
  assert.deepEqual(r.verified,[{block:4,rows:24,bad:0,maxAbs:2.5e-7}]);
  logs.begin();
  assert.equal(logs.report([],reference).verified,undefined);
});

test('both stages must be evidenced in the current graph in each run',()=>{
  for(const pair of [[devices[0],devices[1]],[devices[1],devices[0]]]) {
    const l=fixture(pair.map(x=>x.id));
    const first='## SPLIT #0: '+pair[0].id+' # 1 inputs';
    const second='## SPLIT #1: '+pair[1].id+' # 1 inputs';
    l.line(first);l.line(second);l.begin();
    assert.throws(()=>l.report(pair),/scheduler/);
    l.line(first); l.line('## SPLIT #1: Vulkan2 # 1 inputs');
    assert.throws(()=>l.report(pair),/scheduler/);
    l.line(first); l.line('## SPLIT #0: '+pair[1].id+' # 1 inputs');
    assert.throws(()=>l.report(pair),/scheduler/);
    l.line(first); l.line(second);
    assert.ok(l.report(pair).mixedGraphScheduled);
    assert.throws(()=>l.report(pair.slice().reverse()),/order/);
    l.begin();
    assert.throws(()=>l.report(pair),/scheduler/);
  }
});

test('partial GPU offload and CPU runs retain valid counts',()=>{
  const l=fixture(['CPU','Vulkan0']);
  assert.deepEqual(l.report([devices[0]]).trunkLayerCounts,{CPU:20,Vulkan0:20});
  assert.throws(()=>l.report([]));
  assert.deepEqual(fixture(['CPU','CPU']).report([]).trunkLayerCounts,{CPU:40});
  assert.throws(()=>logEvidence().report([]),/architecture/);
});

test('warm summary excludes initialization and weights output by wall time',()=>{
  const cold={phase:'cold-server',wallMs:5000,generatedTokens:1};
  const warm={phase:'warm-server',wallMs:50,generatedTokens:3,firstGeneratedChunkMs:15};
  assert.equal(summarizeWarm([cold]),null);
  const s=summarizeWarm([cold,warm,{...warm,wallMs:200,generatedTokens:2,firstVisibleTextMs:77}]);
  assert.equal(s.n,2);
  assert.equal(s.totalGeneratedTPS,20);
  assert.equal(s.firstVisibleTextMs.n,1);
  assert.equal(s.maxChunkGapMs,null);
  assert.equal(s.wallMs.p95,200);
});

test('stream handles packet boundaries, UTF-8, hidden reasoning and final accounting',async()=>{
  const events=[
    {choices:[{delta:{role:'assistant'}}]},
    {choices:[{delta:{reasoning_content:'omitted'}}]},
    {choices:[{delta:{content:'☁'}}]},
    {choices:[{delta:{},finish_reason:'stop'}],timings:{prompt_ms:3,predicted_per_second:5}},
    {usage:{completion_tokens:3,prompt_tokens:8}}
  ];
  const data=Buffer.from(events.map(e=>'data: '+JSON.stringify(e)+'\r\n\r\n').join('')+'data: [DONE]\r\n\r\n');
  const cuts=[...data].map((_,i)=>data.subarray(i,i+1));
  const times=[11,37,38];
  const r=await readStream(cuts,1,true,()=>times.shift());
  assert.equal(r.firstGeneratedChunkMs,10);
  assert.equal(r.firstVisibleTextMs,36);
  assert.equal(r.maxChunkGapMs,26);
  assert.equal(r.generatedTokens,3);
  assert.equal(r.prefillMs,3);
  assert.equal(r.serverDecodeTPS,5);
  assert.equal(r.text,'☁');
  assert.equal(r.finishReason,'stop');
  assert.equal((await readStream([data],0)).text,undefined);
  await assert.rejects(()=>readStream([Buffer.from('data: [DONE]\n')],0),/Incomplete/);
  await assert.rejects(()=>readStream([Buffer.from('data: {"error":"private"}\n')],0),/error$/);
});
