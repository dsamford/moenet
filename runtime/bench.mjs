import { parseArgs } from 'node:util';
import { mkdir,writeFile } from 'node:fs/promises';
import { dirname } from 'node:path';
import { pathToFileURL } from 'node:url';
import { nano } from '../tools/nano.mjs';
import { openNanoExperts } from './weights.mjs';
import { discover,selectDevices } from './devices.mjs';
import { compare,prepare } from './experts.mjs';

export function dist(samples) {
  if (!samples.length || !samples.every(x=>Number.isFinite(x)&&x>=0)) throw Error('Invalid sample');
  const sorted=[...samples].sort((a,b)=>a-b);
  const q=p=>sorted[Math.ceil(p*sorted.length)-1];
  return {n:sorted.length,mean:samples.reduce((a,b)=>a+b,0)/samples.length,p50:q(.5),p95:q(.95),p99:q(.99)};
}

export async function benchmark(bank,devices,runs,warmup,mode) {
  const start=performance.now();
  const session=await prepare(bank,devices);
  try {
    const prepareMs=performance.now()-start;
    const reference=await session.forward({oracle:true});
    let maxAbs=0,badValues=0,checked=0;
    const samples=[];
    for(let i=0;i<warmup+runs;i++) {
      const {values,replies,...metrics}=await session.forward();
      const results=[compare(values,reference.values)];
      for(const r of replies) {
        const expected=reference.replies.find(x=>x.id===r.id);
        results.push(compare(r.values,expected.values));
      }
      for (const c of results) {
        checked++;
        badValues+=c.bad;
        maxAbs=Math.max(maxAbs,c.maxAbs);
      }
      if(i>=warmup) samples.push(metrics);
    }
    const timings={};
    for(const key of ['wallMs','routerMs','expertWallMs','combineAndSharedMs'])
      timings[key]=dist(samples.map(s=>s[key]));
    const mixed=devices.length===2 && new Set(devices.map(d=>d.vendor)).size===2 &&
      devices.every(d=>['amd','nvidia'].includes(d.vendor));
    const contributions=devices.map((d,i)=>{
      const rows=samples.map(s=>s.contributions[i]);
      const {measuredGpuMs,...info}=rows[0];
      return {...info,gpuTimeMs:rows.every(r=>r.measuredGpuMs>0)?dist(rows.map(r=>r.measuredGpuMs)):null};
    });
    const gpuMeasured=contributions.every(r=>r.gpuTimeMs!==null&&r.consumedExperts>0);
    const isGpu=devices.some(d=>d.backend!=='cpu');
    return {
      mode,prepareMs,warmup,runs,oracleWallMs:reference.wallMs,contributions,timings,
      parity:{checkedVectors:checked,maxAbs,badValues,atol:1e-4,rtol:1e-3},
      mixedVerified:mixed && gpuMeasured && !badValues,
      passed:!badValues && (!isGpu || gpuMeasured),
      samples
    };
  } finally {await session.close();}
}

export async function main(args) {
  const specs=Object.fromEntries(['mode','api','runs','warmup','weights','out'].map(k=>[k,{type:'string'}]));
  const {values:v}=parseArgs({args,options:{...specs,list:{type:'boolean'},help:{type:'boolean'}}});
  if (v.help) {
    console.log('node runtime/bench.mjs [--list] [--mode auto|cpu|nvidia|amd|mixed|mixed-reverse|cross-api|cross-api-reverse|matrix] [--api auto|d3d11|cuda|hip] [--runs 10] [--warmup 2] [--weights DIR] [--out FILE.json]');
    return;
  }
  const runs=Number(v.runs??10),warmup=Number(v.warmup??2);
  if(!Number.isInteger(runs)||runs<1||runs>10000||!Number.isInteger(warmup)||warmup<0||warmup>100)
    throw Error('Invalid run or warmup count');
  if(v.out && !v.out.endsWith('.json')) throw Error('Expected new .json output');
  const {devices,failures}=v.mode==='cpu'?{devices:[],failures:[]}:await discover();
  if(v.list) {console.log(JSON.stringify({devices,failures},null,2));return;}
  const matrix=v.mode==='matrix';
  const cases=[];
  let bank;
  for (const mode of matrix?['cpu','nvidia','amd','mixed','mixed-reverse']:[v.mode??'auto']) {
    let placement;
    try {placement=selectDevices(devices,mode,v.api);}
    catch(e) {
      if(!matrix) throw e;
      cases.push({mode,skipped:e.message}); continue;
    }
    bank??=await openNanoExperts(v.weights);
    cases.push(await benchmark(bank,placement,runs,warmup,mode));
  }
  const report={kind:'nano-moe-site',created:new Date().toISOString(),node:process.version,
    model:nano.checkpoint,revision:nano.revision,layer:bank.layer,source:bank.source,
    input:'public deterministic residuals, one row',precision:'MXFP4 and BF16 weights expanded to FP32, host shared branch',
    probes:failures,cases};
  if(v.out) {
    await mkdir(dirname(v.out),{recursive:true});
    await writeFile(v.out,JSON.stringify(report,null,2)+'\n',{flag:'wx'});
  }
  console.log(JSON.stringify({...report,cases:cases.map(({samples,...c})=>c)},null,2));
  if (cases.some(c=>c.passed===false)) process.exitCode=1;
}
if(process.argv[1] && import.meta.url===pathToFileURL(process.argv[1]).href)
  main(process.argv.slice(2)).catch(e=>{console.error(e.message);process.exitCode=1;});
