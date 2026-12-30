// Manual CUDA or HIP hardware test. Confirm the GPU is idle first. Run from a
// checkout with "node tools/check-expert-overlap.mjs <native build directory>".
// No GGUF, registration or network access. The native checker emits synthetic
// residuals, exercises attention and recurrence, and checks rollback and
// observed vs unobserved decode. Counts are for generated geometry only.
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {mkdirSync,mkdtempSync,readFileSync,writeFileSync} from 'node:fs';
import {join,resolve} from 'node:path';
import {parseArgs} from 'node:util';
import {fileURLToPath} from 'node:url';

const {positionals,values}=parseArgs({allowPositionals:true,options:{
  backend:{type:'string',default:'cuda'},path:{type:'string',default:'matrix'},
  device:{type:'string',default:'0'},threads:{type:'string',default:'4'},full:{type:'boolean'},help:{type:'boolean'}
}});
if(values.help||positionals.length!==1){
  console.log('node tools/check-expert-overlap.mjs <native build directory> [--backend cuda|hip] [--path matrix|dot|dot-wave|baseline] [--device N] [--threads N] [--full]');
  process.exit(values.help?0:1);
}
assert.match(values.device,/^\d{1,3}$/);
assert.match(values.threads,/^[1-9]\d{0,2}$/);
const {backend,path}=values;
assert(['cuda','hip'].includes(backend));
assert(path==='matrix'||(backend==='hip'&&['dot','dot-wave','baseline'].includes(path)));
const marker='MNB_CHECK_'+backend.toUpperCase()+'_OVERLAP';
const exe=join(resolve(positionals[0]),process.platform==='win32'?'moenet-native-check.exe':'moenet-native-check');
const local=fileURLToPath(new URL('../results/local/',import.meta.url));
mkdirSync(local,{recursive:true});
const dir=mkdtempSync(join(local,backend+'-overlap-'));
console.log('Private logs and synthetic residuals in',dir);
const common=['--backend',backend,'--path',path,'--device',values.device,'--threads',values.threads,
  '--no-speed','--check-expert-stats',...(values.full?[]:['--small'])];
const results=[];
const digest=data=>createHash('sha256').update(data).digest('hex');
// The small fixture uses top 4 of 96. The full fixture uses top 10 of 24.
// Both have exactly two routed blocks and replay four rows after rolling back.
const k=values.full?10:4,experts=values.full?24:96;
function checkProfile(file,model,enabled){
  const p=JSON.parse(readFileSync(join(dir,file),'utf8'));
  assert.deepEqual([p.kind,p.model,p.backend,p.path,p.device,p.overlap],
    ['moenet-expert-stats-v1','synthetic-'+model,backend,path,Number(values.device),enabled]);
  assert.equal(p.batches.length,2);
  assert.equal(p.blocks.length,4);
  assert.equal(p.coactivations.length,4);
  const timing=t=>assert([t.mean,t.p50,t.p95].every(v=>Number.isFinite(v)&&v>=0)&&t.p50<=t.p95);
  for(const [phase,rows,count,back] of [['prefill',16,8,0],['verify',4,1,4]]){
    const batch=p.batches.find(b=>b.phase===phase);
    assert.deepEqual([batch.rows,batch.count,batch.rolledBackRows],[rows,count,back]);
    timing(batch.decodeMs);
    for(const block of [0,1]){
      const match=b=>b.phase===phase&&b.block===block;
      const b=p.blocks.find(match),c=p.coactivations.find(match);
      assert.deepEqual([b.rows,b.count,b.selections],[rows,count,rows*count*k]);
      timing(b.routedMs);
      if(enabled){
        timing(b.mainMs);
        timing(b.overlapMs);
        assert(b.overlapMs.mean<=Math.min(b.mainMs.mean,b.routedMs.mean));
      }else assert(!b.mainMs&&!b.overlapMs);
      const hits=b.activationCounts;
      assert.equal(hits.length,512);
      assert(hits.every((n,i)=>Number.isSafeInteger(n)&&n>=0&&n<=(i<experts?rows*count:0)));
      assert.equal(hits.reduce((s,n)=>s+n,0),b.selections);
      assert.equal(c.pairs,rows*count*k*(k-1)/2);
      assert(c.distinctPairs>0&&c.distinctPairs<=c.pairs);
      assert.equal(c.top.length,Math.min(c.distinctPairs,64));
      const seen=new Set();
      for(const [i,j,n] of c.top){
        assert(i<j&&Number.isSafeInteger(n)&&n>0&&n<=Math.min(hits[i],hits[j])&&!seen.has(i*512+j));
        seen.add(i*512+j);
      }
      if(c.distinctPairs<=64) assert.equal(c.top.reduce((s,pair)=>s+pair[2],0),c.pairs);
    }
  }
  // Compare the exact per-expert counts, distinct counts and exported pairs.
  // Routed and wall clock intervals naturally differ between processes.
  return digest(JSON.stringify(p,(name,v)=>['overlap','decodeMs','routedMs','mainMs','overlapMs'].includes(name)?undefined:v));
}
for(const model of ['nano','flash']){
  const args=model==='flash'?[...common,'--flash']:common;
  const width=values.full?(model==='flash'?5632:3072):512;
  const bytes=128*3*width*4;
  const run=enabled=>{
    const prefix=model+(enabled?'-overlap':'-serial');
    const profile=prefix+'.stats.json';
    const env={...process.env,MOENET_EXPERT_OVERLAP:enabled?'1':'0',[marker]:'1',MNB_EXPERT_FILE:profile};
    const r=spawnSync(exe,[...args,'--dump',prefix],{cwd:dir,windowsHide:true,env,encoding:'utf8',maxBuffer:16*1024*1024});
    if(r.error) throw r.error;
    writeFileSync(join(dir,prefix+'.log'),r.stdout+'\n'+r.stderr,{flag:'wx'});
    assert.equal(r.status,0,prefix+' checker failed, see its log');
    assert.match(r.stdout.trim(),/\nPASSED: 0 of [1-9]\d* checks failed$/);
    assert.match(r.stdout,/rollback by 1 to 7 rows\s+bit-identical/);
    assert.match(r.stdout,/continue after two rollbacks\s+bit-identical/);
    assert.match(r.stdout,/observed segment\s+bit-identical/);
    assert.match(r.stdout,/observed rollback replay\s+bit-identical/);
    assert.match(r.stdout,/whole segment, 4 blocks, 128 rows/);
    assert.equal(r.stdout.includes('Flash logit router v1, synthetic layers'),model==='flash');
    const proof=r.stderr.split(/\r?\n/).filter(s=>s.startsWith(marker));
    if(enabled) assert(proof.length>0&&proof.every(s=>s===marker+' joined '+model),
      'Missing expert stream join. Check that the new native library is installed.');
    else assert.equal(proof.length,0);
    const residual=readFileSync(join(dir,prefix+'.device'));
    assert.equal(residual.length,bytes);
    return {residual,stats:checkProfile(profile,model,enabled)};
  };
  const serial=run(false),parallel=run(true);
  assert(serial.residual.equals(parallel.residual),model+' serial and concurrent residuals differ');
  assert.equal(serial.stats,parallel.stats,model+' serial and concurrent expert counts differ');
  results.push({model,rows:128,replayedRows:4,bytes,sha256:digest(serial.residual),statsSha256:serial.stats,
    selections:2*132*k,pairs:2*132*k*(k-1)/2});
  console.log(model,backend,path,'residuals bit-identical, rollback passed, observed counts and pairs agree');
}
writeFileSync(join(dir,'comparison.json'),JSON.stringify({common,results},null,2)+'\n',{flag:'wx'});
