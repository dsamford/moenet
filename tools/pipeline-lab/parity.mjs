// Lab only. Real model, one host: the native coordinator, both sites and a TLS
// loopback link. Runs the same requests at each depth and compares every token
// and logit digest. Usage: parity.mjs --dir CHAIN4 --head MTP --depths 1,4
//   --rows 8|16 times GPU batches without the link. Compare depths at
//   the same batch size, since different sizes can round differently.
//   --top prints the two best logits where methods differ.
//   [--device CPU|Vulkan0] [--chars N | --stage 4096] [--prefix N] [--context N] [--greedy-only]
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {createHash} from 'node:crypto';
import {readFile} from 'node:fs/promises';
import {homedir} from 'node:os';
import {join} from 'node:path';
import {createInterface} from 'node:readline';
import {setTimeout as delay} from 'node:timers/promises';
import {parseArgs} from 'node:util';
import {batchRows,defaultRows} from '../../runtime/wan/context.mjs';
import {connectGpuSite,startGpuListener} from '../../runtime/wan/gpu-site.mjs';
import {labTls} from '../../runtime/wan/lab-tls.mjs';
import {profiles,segmentRowBytes} from '../../runtime/wan/network.mjs';
import {lanes} from '../../runtime/wan/lanes.mjs';
import {launch as launchNative,startCluster} from '../../runtime/wan/transport.mjs';
import {stageContext,stageFixture} from '../native-long.mjs';
import {checkPromptRows,labDecoderEnvironment,labSite} from './batches.mjs';

const {values:v}=parseArgs({options:Object.fromEntries(['dir','head','depths','device','chars','stage','prefix',
  'context','threads','rows'].map(k=>[k,{type:'string'}]).concat([['greedy-only',{type:'boolean'}],['top',{type:'boolean'}],['warm-up',{type:'boolean'}]]))});
process.env.MOENET_GPU_TIMING??='0'; // Set it to 1 for one line per batch.
const device=v.device??'CPU',strict=device!=='CPU',threads=v.threads??'6';
const tokens=v.stage===undefined?undefined:Number(v.stage);
const context=Number(v.context??(tokens===undefined?4096:stageContext(tokens)));
const prefillRows=batchRows(Number(v.rows??defaultRows),context);
if(!strict&&prefillRows!==defaultRows) throw Error('16 prompt rows require a Vulkan device');
const root=join(homedir(),'.cache',strict?'moenet-pipeline-lab-vulkan':'moenet-pipeline-lab');
function launch(owner,path,n,options={}) {
  return launchNative(owner,path,n,{...options,lab:true});
}
const manifest=JSON.parse(await readFile(join(v.dir,'manifest.json'),'utf8'));
const tls=await labTls(1,true);

// The strict owners describe the deployment. On the CPU each site runs its two
// segments as two ordinary processes, one after the other.
function openCpu(owner,path,_,{secondModel}) {
  const parts=[path,secondModel].map((file,i)=>launch({device:'CPU',blocks:owner.blocks.slice(7*i,7*i+7),
    segment:true,compact:true,chain:true,context},file,Number(threads)));
  return {
    async ready(){for(const p of parts) await p.ready();},
    async compute(frame,n) {
      const first=frame.readUInt32LE(8);
      for(const [i,p] of parts.entries()) {
        frame.writeUInt32LE(owner.blocks[7*i],8);
        frame=await p.compute(frame,n);
      }
      frame.writeUInt32LE(first,8);
      return frame;
    },
    close:()=>Promise.all(parts.map(p=>p.close()))
  };
}

async function site(name,depth) {
  const config=JSON.parse(await readFile(new URL('../../examples/gpu-'+name+'.json',import.meta.url),'utf8'));
  config.network.linux.bind.host=config.network.linux.advertise.host='127.0.0.1';
  return labSite({...config,dir:v.dir,tls:v.dir,windowsDevice:strict?device:'Vulkan0',linuxDevices:[strict?device:'Vulkan0']},
    {rows:prefillRows,depth,context,tokens});
}

// Both workers behind a plain in-process route, for batch-size timing only.
async function direct(owners,depth) {
  const workers=owners.map(o=>launch(o,join(v.dir,manifest.banks[o.segments[0]].file),2,
    {secondModel:join(v.dir,manifest.banks[o.segments[1]].file)}));
  for(const w of workers) await w.ready();
  const flow=lanes(),queues=workers.map(()=>flow.lane()),timing={w0Ms:0,w1Ms:0,groupRows:[]};
  return {
    depth,timing,localPipe:true,
    begin(){timing.w0Ms=timing.w1Ms=0;timing.groupRows=[];return {finish:()=>timing};},
    compute(frame) {
      timing.groupRows.push((frame.length-16)/segmentRowBytes);
      let result=Promise.resolve(Buffer.from(frame));
      for(const [i,w] of workers.entries()) {
        const input=result;
        result=queues[i](async()=>{
          const b=await input,start=performance.now();
          b.writeUInt32LE(owners[i].blocks[0],8);
          const out=await w.compute(b,b.length);
          timing['w'+i+'Ms']+=performance.now()-start;
          return out;
        });
      }
      return result.then(b=>{b.writeUInt32LE(owners[0].blocks[0],8);return b;});
    },
    close:()=>Promise.all(workers.map(w=>w.close()))
  };
}

let cacheBytes;
async function session(depth,requests) {
  const windows=await site('windows',depth),linux=await site('linux',depth);
  Object.assign(linux.endpoint,tls.workers[0],{clientName:tls.clientName,port:0});
  const open=strict?launch:openCpu;
  let listener,route;
  if(strict&&v.rows!==undefined) {
    route=await direct(windows.owners,depth);
  } else {
    listener=await startGpuListener(manifest,linux,v.dir,open);
    Object.assign(windows.endpoint,tls.client,{servername:tls.workers[0].name,port:listener.port});
    route=await connectGpuSite(manifest,windows,v.dir,open,undefined,depth);
  }
  const hub=await startCluster(windows.owners,null,null,null,null,strict?route:{...route,localPipe:false});
  const {port,pipe,key,mask}=hub.bridge;
  const env={...labDecoderEnvironment(strict?device:undefined,windows.owners[0],depth),MOENET_SEGMENTS:'1',MOENET_COMPACT:'1',
    MOENET_CHAIN:'1',MOENET_THIN:'1',MOENET_KEY:key,MOENET_MASK:mask,
    MOENET_LONG_CHECK:'1',MOENET_GPU_TIMING:'1',...(v.top?{LAB_TOP:'1'}:{}),...(v['warm-up']?{MOENET_WARMUP:'1'}:{}),
    ...(v.prefix?{MOENET_PREFIX_CHECK:v.prefix}:{}),
    ...(strict?{MOENET_PIPE:'\\\\.\\pipe\\'+pipe.split('/').at(-1)}:
      {MOENET_PORT:String(port),GGML_VK_VISIBLE_DEVICES:''})};
  const child=spawn(join(root,'build/bin/moenet-decode'),[join(v.dir,manifest.spine),strict?'2':threads,v.head],{env});
  let diag='';
  child.stderr.on('data',b=>{diag=(diag+b).slice(-3000);});
  let top=[];
  createInterface({input:child.stderr}).on('line',l=>{
    if(l.startsWith('LAB_TOP token')) top.push(l.split(' ').slice(2).map(Number));
    if(/^MOENET_(GPU_|WARMUP )/.test(l)) console.error('depth',depth,l);
  });
  const lines=createInterface({input:child.stdout})[Symbol.asyncIterator]();
  async function line() {
    const {value,done}=await lines.next();
    if(done) throw hub.error??Error('Decoder exited '+diag);
    return JSON.parse(value);
  }
  const rows=[];
  try {
    const ready=await line();
    assert.equal(ready.pipeline,depth);
    assert.equal(ready.batchRows,prefillRows,'rebuild the lab decoder for the requested prompt rows');
    cacheBytes??=ready.cacheBytes;
    assert.equal(ready.cacheBytes,cacheBytes,'coordinator cache changed with pipeline depth');
    assert.equal(ready.warmup,Boolean(v['warm-up']));
    for(const request of requests) {
      hub.begin(profiles.loopback);
      const start=performance.now();
      child.stdin.write((typeof request==='function'?request(rows):request)+'\n');
      const row=await line();
      if(v.top) {
        // Standard error can arrive after the result.
        for(let i=0;top.length<row.tokens.length&&i<100;i++) await delay(20);
        row.top=top;
        top=[];
      }
      // Checks batch sizes, positions, commits and rollbacks against the trace.
      const network=hub.end(row);
      checkPromptRows(network.groupRows,row.promptTokens,prefillRows);
      console.error(JSON.stringify({depth,prefillRows,method:row.method,promptTokens:row.promptTokens,firstTokenMs:Math.round(row.firstTokenMs),
        wallMs:Math.round(performance.now()-start),batches:network.groupRows.length,cacheBytes:ready.cacheBytes,
        steps:row.steps.map(s=>s.draft+'/'+s.accepted).join(' '),route:route.timing}));
      rows.push(row);
    }
  } finally {
    child.stdin.end();
    await hub.close();
    await route.close();
    await listener?.close();
    await listener?.done.catch(e=>{if(rows.length===requests.length) throw e;});
  }
  return rows.map(({method,promptTokens,tokens,logitHashes,prefixes,stop,top})=>({method,promptTokens,tokens,logitHashes,prefixes,stop,top}));
}

const text=tokens!==undefined?(await stageFixture(tokens)).inputs.check:
  JSON.parse(await readFile(new URL('../paired-long.json',import.meta.url),'utf8')).handover.slice(0,Number(v.chars??1000));
const greedy='0 14 '+text;
// Forced acceptance of 0, 1, 2 and 3 drafts covers every rollback width.
const requests=v['greedy-only']?[greedy]:[greedy,rows=>'-2 14 '+rows[0].tokens.join(' ')+' '+text,'3 14 '+text];
let reference;
for(const depth of v.depths.split(',').map(Number)) {
  const rows=await session(depth,requests);
  // GPU kernels may round differently per batch shape, so a near tie can pick
  // another token in a 4-row verification than in a 1-row greedy step. Report
  // that. Between depths the batch shapes are equal and everything must match.
  for(const row of rows.slice(1)) {
    const at=row.tokens.findIndex((t,i)=>t!==rows[0].tokens[i]);
    const hash=row.logitHashes.findIndex((h,i)=>h!==rows[0].logitHashes[i]);
    if(!strict) assert.equal(at,-1,row.method+' differs from greedy at output '+at);
    if(at>=0||hash>=0) console.log('depth',depth,row.method,'against greedy: first other logits at output',hash,'first other token at output',at);
    if(at>=0&&v.top) for(const r of [rows[0],row]) console.log(' ',r.method,'best, logit, second, logit',r.top[at].join(' '));
  }
  const digest=r=>createHash('sha256').update(JSON.stringify(r)).digest('hex').slice(0,16);
  console.log('depth',depth,rows.map(r=>r.method+' '+digest([r.tokens,r.logitHashes,r.prefixes])).join(', '));
  for(const [i,row] of (reference??[]).entries()) if(digest(row)!==digest(rows[i])) {
    console.log('depth',depth,row.method,'DIFFERS from depth',v.depths.split(',')[0],'at output',
      row.logitHashes.findIndex((h,n)=>h!==rows[i].logitHashes[n]),'prompt checkpoint',
      (row.prefixes??[]).findIndex((h,n)=>JSON.stringify(h)!==JSON.stringify(rows[i].prefixes[n])));
    process.exitCode=1;
  }
  reference??=rows;
  console.log('depth',depth,'digests',rows.map(r=>r.logitHashes.length+(r.prefixes?.length??0)).join('+'),reference===rows?'reference':process.exitCode?'DIFFERENT':'IDENTICAL',
    createHash('sha256').update(JSON.stringify(rows.map(r=>[r.tokens,r.logitHashes]))).digest('hex').slice(0,16));
}
await tls.close();
