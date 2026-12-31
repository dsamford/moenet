import assert from 'node:assert/strict';
import test from 'node:test';
import { available, card, classify, compare, stats, timings, workerRecord } from './grouped-bench.mjs';

test('cold expert control binds the fixture, product, kernel and device image',()=>{
  const item={family:'flash',dtype:'mxfp4',rows:8,used:8,experts:15,fixture:'a',result:'b'};
  const r={...item,backend:'cuda',product:'gpu',device:0,path:'matrix',kernel:'matrix_project',
    slots:10,exact:true,repeats:3,expected:'b',dispatches:20,matrix:['cuda-imma-s8',64,128]};
  const run=(patch,image='cuda_image,sm_120,cubin')=>
    workerRecord(image+'\r\nrust_operator,'+JSON.stringify({...r,...patch}),item,'rust','gpu',3);
  assert.equal(run({}).dispatches,20);
  for(const patch of [{fixture:'b'},{result:'a'},{expected:'a'},{matrix:null},{kernel:'quant_project'},
    {product:'other'},{rows:16},{repeats:2},{device:1},{path:'direct'},{exact:false}])
    assert.throws(()=>run(patch));
  assert.throws(()=>run({},''));
});

test('select and guard the same PCI device even with a reordered mask', () => {
  const csv = [
    '1, 00000000:20:00.0, GPU-abc, A, 120, 4096, 0',
    '0, 00000000:01:00.0, GPU-abd, B, 120, 2561, 20',
  ].join('\r\n');
  const gpu = card(csv,0);
  assert.equal(gpu.identity.uuid,'GPU-abd');
  assert.equal(card(csv,0,'1,0').identity.uuid,'GPU-abc');
  assert.equal(card(csv,0,'GPU-abc').identity.name,'A');
  for (const mask of ['GPU-ab','2','1,1','-1','']) assert.throws(() => card(csv,0,mask));
  assert.throws(() => card(csv.replace('2561','N/A'),0));
  assert(available(gpu,1 << 20));
  assert(!available(gpu,(1 << 20)+1));
  assert(!available({...gpu,busyPct:21},0));
});

test('a quiet trio needs stable external load, valid child samples and a quiet GPU', () => {
  const sample = busyPct => ({busyPct,freeMiB:5000});
  const run = {before:[99,20,22,25].map(sample),after:sample(30),
    runs:[50,60,75].map(v=>({during:sample(v)})),gpuAfter:sample(15)};
  const check = changes => classify({...run,...changes},1 << 20);
  assert(check({}).qualified);
  for (const before of [[15,15],[15,36,15],[15,null,15],[10,15,25]]) {
    assert(!check({before:before.map(sample)}).qualified);
  }
  assert(!check({after:sample(null)}).qualified);
  assert(!check({after:sample(31)}).qualified);
  assert(!check({runs:[{during:sample(76)}]}).qualified);
  assert(!check({gpuAfter:sample(21)}).qualified);
  assert(!check({runs:[{during:sample(12),gpuWait:[sample(21)]}]}).qualified);
});

test('timing parser checks complete ordered records before sorting', () => {
  const lines = 'load_ns,100\r\nfirst_ns,50\r\nwarm_ns,0,20\r\nwarm_ns,1,10\r\n';
  assert.deepEqual(timings(lines,2),{
    loadNs:100,firstNs:50,coldNs:150,medianNs:15,p95Ns:20,minNs:10,maxNs:20,
  });
  assert.throws(() => timings(lines,3));
  assert.throws(() => timings(lines.replace('1,10','0,10'),2));
  assert.throws(() => timings(lines.replace('1,10','1,NaN'),2));
});

test('dispatch counts cover tails, repeated tiles and direct controls', () => {
  const statement = (jobs,experts,groups,mma=0,fp16=0) =>
    'Stats { batches: 2, jobs: '+jobs+', uploads: '+experts+', evictions: 0, groups: '+groups+
      ', mma_jobs: '+mma+', grouped_f16_jobs: '+fp16+' }';
  for (const [rows,used,experts,tiles] of [[1,10,10,10],[8,10,12,12],[8,8,15,15],[16,10,10,20],[16,1,1,2]]) {
    const jobs = 2*rows*used;
    for (const dtype of ['mxfp4','q8_0','f16']) {
      const shape = {dtype,rows,used,experts};
      const fp16 = dtype==='f16', direct = statement(jobs,experts,0);
      const grouped = fp16 && rows===1 ? direct :
        statement(jobs,experts,2*tiles,fp16?0:jobs,fp16?jobs:0);
      assert.equal(stats(grouped,'rust',shape,1).jobs,jobs);
      assert.equal(stats(direct,'direct',shape,1).groups,0);
      if (grouped!==direct) assert.throws(() => stats(direct,'rust',shape,1));
      assert.throws(() => stats(grouped.replace('evictions: 0','evictions: 1'),'rust',shape,1));
      assert.throws(() => stats('','rust',shape,1));
    }
  }
});

test('comparisons include signed zero and a stable cross-round oracle', () => {
  const plus = Buffer.alloc(4), minus = Buffer.from([0,0,0,128]);
  const same = {rust:plus,oracle:plus,direct:plus};
  assert(compare(same,plus).exact);
  for (const side of Object.keys(same)) assert(!compare({...same,[side]:minus},plus).exact);
  assert(!compare(same,minus).exact);
});
