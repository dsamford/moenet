import assert from 'node:assert/strict';
import test from 'node:test';
import {createHash} from 'node:crypto';
import {dispatched,launchStats,ready,summarize,waitLimit} from './native/compare-full.mjs';
import {pins} from './native/full-case.mjs';
import {verifyVectors} from './native/verify-full.mjs';
import {readFileSync} from 'node:fs';

test('5090 controls detect a changed tokenizer, checkpoint, intermediate block or head',()=>{
  const vectors=JSON.parse(readFileSync(new URL('./native/full-vectors.json',import.meta.url)));
  for(const [family,n,count] of [['nano',1,40],['flash',3,52]]){
    const spec={family,prompt:vectors.prompt,shards:pins(n)};
    const {blocks,logits}=vectors[family];
    assert.equal(blocks.length,count);
    const trace=[...Array(n),{tokens:vectors.tokens},...blocks.map((digest,block)=>({block,digest})),
      {logits_sha256:logits}];
    verifyVectors(trace,spec);
    for(const change of [t=>t[n].tokens.pop(),t=>t[n+9].digest='0'.repeat(64),t=>t.at(-1).logits_sha256='']){
      const copy=structuredClone(trace);
      change(copy);
      assert.throws(()=>verifyVectors(copy,spec));
    }
    assert.throws(()=>verifyVectors(trace,{...spec,shards:[]}));
    assert.throws(()=>verifyVectors(trace,{...spec,prompt:'unrelated'}));
  }
});

test('whole checkpoint input cannot drop or append a Flash shard',()=>{
  assert.equal(pins(1)[0].bytes,53382640032);
  assert.deepEqual(pins(3).map(x=>x.bytes),[98845376256,98826193664,35673117280]);
  for(const n of [0,2,4])assert.throws(()=>pins(n));
});

test('qualification requires three stable, fully accounted samples',()=>{
  const load=(...values)=>values.map(busyPct=>({busyPct}));
  assert(ready(load(25,30,35)));
  for(const v of [[25,30],[0,3,15],[40,39,38],[null,30,35]])assert(!ready(load(...v)));
});

test('strict three-second waits still require the quiet gate',()=>{
  assert.equal(waitLimit([]),45);
  assert.equal(waitLimit(['--wait','3']),3);
  assert.equal(waitLimit(['--wait','7200']),7200);
  assert.equal(waitLimit(['--allow-loaded']),3);
  for(const opt of [['--wait','0'],['--wait','2'],['--wait','86401'],['--allow-loaded','--wait','5']])
    assert.throws(()=>waitLimit(opt));
});

test('CUDA runs require actual Rust and reference dispatch evidence on every block',()=>{
  const spec={path:'matrix',reference:{arch:'sm_120',path:'matrix',product:'A',index:0}};
  const log=[0,1].map(i=>[
    'loading_block,'+i,'native,cuda,sm_120,matrix,0,CUDA 13.3','cuda_device,0,sm_120,A',
    'rust_gpu,cuda,0,A','matrix_path,cuda-imma-s8,64,128',
    `native_rust_segment,${i},${i},dispatches,300,device_bytes,173560168`,
  ].join('\r\n')).join('\r\n');
  assert.equal(dispatched(log,spec,2),600);
  assert.equal(dispatched(log,spec,2,false,{blockTotals:[300,300]}),600);
  assert.throws(()=>dispatched(log,spec,2,false,{blockTotals:[301,299]}));
  const auto=log.replaceAll('matrix_path,','native_policy,auto,sm_120,matrix\r\ncuda_tiles,6,4,80\r\nmatrix_path,');
  const automatic={...spec,path:'auto'};
  assert.equal(dispatched(auto,automatic,2),600);
  for(const bad of [log,auto.replace('6,4,80','0,0,0'),auto.replace('6,4,80','0,0,301'),
    auto.replace('auto,sm_120','auto,sm_86')])assert.throws(()=>dispatched(bad,automatic,2));
  const direct=log.replaceAll('matrix_path,cuda-imma-s8,64,128','');
  assert.equal(dispatched(direct,{...spec,path:'direct'},2),600);
  for(const altered of [direct,log.replace('300','0'),log.replace('sm_120','sm_89'),
    log.replace('64,128','64,32'),log.replace('segment,0','segment,1'),log.replace('0,A','0,B')])
    assert.throws(()=>dispatched(altered,spec,2));
});

test('single-row and short verification passes keep rollback and packing out of the counts',()=>{
  const tokens=Array(33).fill(1);
  const blocks=Array.from({length:2},()=>({
    setup_dispatches:5,decode_dispatches:[100,110,120],replay_dispatches:40,
  }));
  for(const tile of [1,4,8,16]){
    const steps=Math.ceil(tokens.length/tile);
    const result=launchStats(blocks,{tile,repeats:2},{tile,tokens});
    assert.deepEqual(result,{tile,rows:33,stepsPerPass:steps,passes:3,warmPasses:2,
      setup:10,decode:[200,220,240],replay:80,total:750,blockTotals:[375,375],warmMedianPerStep:230/steps});
  }
  const spec={tile:1,repeats:2};
  for(const tile of [0,2,3,32,null,'1'])
    assert.throws(()=>launchStats(blocks,{...spec,tile},{tile,tokens}));
  assert.throws(()=>launchStats(blocks,spec,{tile:4,tokens}));
  assert.throws(()=>launchStats(blocks,spec,{tokens}));
  assert.equal(launchStats([{}],{repeats:2},{tokens}),undefined);
  assert.equal(launchStats(blocks,{repeats:2},{tile:16,tokens}).tile,16);
  for(const patch of [{decode_dispatches:[100,100]}, {decode_dispatches:[100,100,32]},
    {setup_dispatches:-1}, {replay_dispatches:0}, {setup_dispatches:Number.MAX_SAFE_INTEGER}])
    assert.throws(()=>launchStats([{...blocks[0],...patch}],spec,{tile:1,tokens}));
});

test('full model gate validates every layer, both timing columns, logits and predictions',()=>{
  const logits=Buffer.alloc(2*262144*4);
  const spec={family:'nano',repeats:2,path:'matrix',shards:[{sha256:'a'.repeat(64)}]};
  const trace=[
    {verified_shard:0,sha256:spec.shards[0].sha256},
    {family:spec.family,path:spec.path,blocks:40,width:9216,tokens:[1,0]},
    ...Array.from({length:40},(_,block)=>({block,values:18432,digest:'f'.repeat(64),
      load_ns:[100,200],decode_ns:[[20000,30000],[10000,20000],[30000,40000]]})),
    {verified_blocks:40,residual_values:737280,logits:524288,targets:1,correct:1,
      logits_sha256:createHash('sha256').update(logits).digest('hex'),predicted_ids:[0,0],nll:Math.log(262144)}
  ];
  assert.deepEqual(summarize(trace,spec,logits).warmMedianMs,[0.8,1.2]);
  for(const alter of [t=>t.splice(4,1),t=>t[4].block++,t=>t[10].decode_ns.pop(),t=>t[4].load_ns[0]=0,
    t=>t.at(-1).predicted_ids[0]++,t=>t.at(-1).nll++,t=>t.at(-1).logits_sha256='b'.repeat(64)]){
    const copy=structuredClone(trace);alter(copy);
    assert.throws(()=>summarize(copy,spec,logits));
  }
  assert.throws(()=>summarize(trace,spec,logits.subarray(4)));
});

test('fusion sweep accounts for all three timing arms and every measured Rust launch',()=>{
  const tokens=[1,2,3,4],spec={tile:1,repeats:2,fusion_sweep:true};
  const fusion_sweep=[1,4,8,16].map(tile=>({
    tile,ns:Array.from({length:7},()=>[10,20,30]),dispatches:Array.from({length:7},()=>[10,12])
  }));
  const block={setup_dispatches:1,decode_dispatches:[9,9,9],replay_dispatches:9,fusion_sweep};
  const run=b=>launchStats([b],spec,{tile:1,tokens});
  const r=run(block);
  assert.equal(r.total,37+7*4*22);
  assert.deepEqual(r.fusion[0].launchesPerStep,[2.5,3]);
  assert.deepEqual(r.fusion[1].warmMedianMsPerStep,[10/1e6,20/1e6,30/1e6]);
  for(const change of [x=>x.pop(),x=>x[0].tile=4,x=>x[1].ns[2].pop(),
    x=>x[2].dispatches[5][0]++,x=>x[3].ns[3][1]=0]){
    const copy=structuredClone(block);
    change(copy.fusion_sweep);
    assert.throws(()=>run(copy));
  }
});
