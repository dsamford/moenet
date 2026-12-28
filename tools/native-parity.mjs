// Native CPU correctness check. Use only previously verified local cache
// files. Recheck the pinned layout and file sizes, without rehashing, copying
// or staging gigabytes of model weights. This is not a deployment verifier.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {execFile,spawn} from 'node:child_process';
import {lstat,readFile,stat,writeFile} from 'node:fs/promises';
import {join,resolve} from 'node:path';
import {createInterface} from 'node:readline';
import {parseArgs,promisify} from 'node:util';
import {pathToFileURL} from 'node:url';
import {defaultContext} from '../runtime/wan/context.mjs';
import {cpuProfile,segmentReady} from '../runtime/wan/native-profile.mjs';
import {mtp,openDecoder,validateRecovery} from '../runtime/wan/decoder.mjs';
import {validateLayout} from '../runtime/wan/layout.mjs';
import {profiles,routed,segmentRowBytes} from '../runtime/wan/network.mjs';
import {limit,send} from '../runtime/wan/peer.mjs';
import {pinned} from '../runtime/wan/suite.mjs';
import {longInput,longIdentity,longCap,loadControl,saveControl,validateControl,stageFixture,firstPrefixDifference} from './native-long.mjs';
import {launch,reader,startCluster,validateReply} from '../runtime/wan/transport.mjs';

const wsl=['-d','Ubuntu-D','--exec'];
const base='NemoChonk-Nano-95B-A7B-Preview';
const files=[
  [1395221152,'e0526bc760f9beb426a9e9c088b4553ed5cc7bc0a770269b9d54031078115493'],
  [6458591168,'75b2c0a2ba5627f755cbe082a9ac171f3bdac9d594663ee13f06c82449c7b36f'],
  [6871085728,'a87cd66fd9db95902d5c3ee5b92ca629f70c0cd120e2a95237dfee4bc5a97e7a'],
  [6458591360,'9ae53712f36ee0a28c66c958d6637a459b959849ffeeaccf99824ca45bc2c112'],
  [5653284992,'65ac883bbe12d2f3902f434f872831ea8fe2561c9edd1ade8d37b79e75ad01ad']
];

export {files as chainFiles};
const compactFiles=[
  [1435711616,'3b3ef79ed0363e346821d932d8650297d76748f5454fbd9aac945d93834a1a1c'],
  [6418100704,'29ff68b39529f666ec008d4ee0a6a1b490cca6745b16ea225c5b4f8b3abfac67'],
  ...files.slice(2)
];

async function artifacts(cache,compact,context) {
  const dir=join(cache,'phase0',compact?'compact4':'chain4'),model=join(cache,base+'-UD-IQ2_XXS.gguf');
  const head=join(cache,'mtp-'+base+'-MXFP4.gguf');
  const m=JSON.parse(await readFile(join(dir,'manifest.json'),'utf8'));
  assert.equal(m.version,compact?3:4);
  assert.equal(validateLayout(m,Number.MAX_SAFE_INTEGER,pinned),28);
  assert.deepEqual([[m.spineBytes,m.spineSha256],...m.banks.map(b=>[b.bytes,b.sha256])],compact?compactFiles:files);
  const spine=join(dir,m.spine);
  const owners=m.banks.map(b=>({path:join(dir,b.file),blocks:b.blocks,device:'CPU',
    segment:true,compact:true,chain:!compact,context}));
  assert.deepEqual(owners.flatMap(o=>o.blocks),routed);
  for(const [path,bytes] of [[model,m.modelBytes],[head,mtp.bytes],[spine,m.spineBytes],
    ...owners.map((o,i)=>[o.path,m.banks[i].bytes])]) {
    const info=await stat(path);
    if(!info.isFile()||info.size!==bytes) throw Error('Unexpected model file '+path);
  }
  return {model,head,spine,owners};
}

// stdout carries only the native ready frame and binary residuals. No shell.
function linuxWorker(home,owner,threads,trace=false,longCheck=false) {
  const file='/mnt/'+owner.path[0].toLowerCase()+owner.path.slice(2).replaceAll('\\','/');
  const child=spawn('wsl.exe',[...wsl,'nice','-n','10','env','-i','HOME='+home,
    'OMP_WAIT_POLICY=PASSIVE','KMP_BLOCKTIME=0','MOENET_COMPACT=1',...(owner.chain?['MOENET_CHAIN=1']:[]),
    'MOENET_DEMAND_MMAP=1',...(trace?['MOENET_TRACE_OPS=1']:[]),'MOENET_CONTEXT='+owner.context,home+'/.cache/moenet-phase0/build/bin/moenet-segment',
    file,owner.device,String(threads),owner.blocks.join(',')],{windowsHide:true,stdio:'pipe'});
  const closed=new Promise(resolve=>child.once('close',resolve));
  const read=reader(child.stdout,true);
  const ops=[];
  let diag='',metadata;
  child.on('error',e=>{diag=e.message;});
  child.stdin.on('error',e=>{diag+=' '+e.message;});
  createInterface({input:child.stderr}).on('line',line=>{
    if(trace&&line.startsWith('MOENET_OP ')) ops.push(line);
    diag=(diag+line+'\n').slice(-1600);
  });
  async function bounded(job) {
    try {return await limit(job,longCheck?300000:180000);}
    catch(e) {throw Error('Native WSL worker '+owner.blocks[0]+': '+e.message+'\n'+diag);}
  }
  return {
    ops,
    get cacheBytes() {return metadata?.cacheBytes;},
    get cpuProfile() {return metadata?.cpuProfile;},
    async ready() {metadata=segmentReady(await bounded(read(24)),owner);},
    async compute(frame,n) {
      const result=await bounded(send(child.stdin,frame).then(()=>read(n)));
      validateReply(frame.subarray(0,16),result,n);
      return result;
    },
    async close() {
      child.stdin.end();
      const timer=setTimeout(()=>child.kill(),5000);
      try {await closed;} finally {clearTimeout(timer);}
    }
  };
}

// One serial chain over process pipes. Forward all three residual streams
// untouched. Only the destination block changes between adjacent workers.
function route(owners,workers) {
  let batches,visits,slot=0;
  return {
    begin() {
      batches=[];
      visits=workers.map(()=>0);
      return {finish(row) {
        assert.equal(slot,0,'Incomplete compact sweep');
        const expected=[];
        for(let p=0;p<row.promptTokens;p+=64) expected.push([p,Math.min(64,row.promptTokens-p)]);
        let p=row.promptTokens;
        for(const step of row.steps) {
          assert.equal(step.replay,0);
          expected.push([p,1+step.draft]);
          p+=step.committed;
        }
        assert.deepEqual(batches,expected,'Wrong prefill, commit or rollback sequence');
        assert.ok(visits.every(count=>count===batches.length),'Incomplete worker coverage');
        return {batches,visits};
      }};
    },
    async compute(frame,info) {
      assert.ok(info.segment&&info.block===owners[slot].blocks[0]);
      if(!owners[0].chain) {
        if(slot===0) batches.push([info.position,info.rows]);
        else assert.deepEqual([info.position,info.rows],batches.at(-1));
        const reply=await workers[slot].compute(frame,info.downBytes);
        visits[slot]++;
        slot=(slot+1)%workers.length;
        return reply;
      }
      for(const [i,worker] of workers.entries()) {
        frame.writeUInt32LE(owners[i].blocks[0],8);
        frame=await worker.compute(frame,info.downBytes);
        visits[i]++;
      }
      frame.writeUInt32LE(info.block,8);
      batches.push([info.position,info.rows]);
      return frame;
    }
  };
}

export function parity(ref,row) {
  for(const result of [ref,row]) {
    if(!Number.isInteger(result.promptTokens)||result.promptTokens<1||
       !Array.isArray(result.tokens)||!result.tokens.length||
       !Array.isArray(result.logitHashes)||result.logitHashes.length!==result.tokens.length||
       result.logitHashes.some(hash=>!/^[a-f0-9]{64}$/.test(hash)))
      throw Error('Incomplete token or FP32 logit evidence');
  }
  const firstDifference=(a,b)=>{
    for(let i=0;i<Math.max(a.length,b.length);i++) if(a[i]!==b[i]) return i;
    return null;
  };
  const firstTokenDifference=firstDifference(ref.tokens,row.tokens);
  const firstLogitDifference=firstDifference(ref.logitHashes,row.logitHashes);
  const equal=ref.promptTokens===row.promptTokens&&ref.text===row.text&&ref.stop===row.stop&&
    firstTokenDifference===null&&firstLogitDifference===null;
  return {equal,firstTokenDifference,firstLogitDifference};
}

function evidence(decoder,row) {
  const {k,promptTokens,tokens,text,logitHashes,stop,drafted,accepted,trimmed}=row;
  return {k,promptTokens,tokens,text,logitHashes,stop,drafted,accepted,trimmed,
    ...(row.prefixes?{prefixes:row.prefixes}:{}),batches:row.network?.batches,cacheBytes:decoder.cacheBytes,headCacheBytes:decoder.headCacheBytes,cpuProfile:decoder.cpuProfile};
}

// Reuse the original three-row synthetic fixture, isolating the same
// normalization, attention, recurrent and expert operations on both builds.
async function isolate(home,owner,threads,trace) {
  const frame=Buffer.alloc(16+3*segmentRowBytes);
  frame.write('MSG1');
  frame.writeUInt32LE(1,4);
  frame.writeUInt32LE(owner.blocks[0],8);
  frame.writeUInt32LE(3,12);
  for(let i=16;i<frame.length;i+=4) frame.writeFloatLE(Math.sin(i)*0.02,i);
  const hash=b=>createHash('sha256').update(b.subarray(16)).digest('hex');
  const result={kind:'moenet-segment-parity-v1',context:owner.context,threads,blocks:owner.blocks,input:hash(frame)};
  for(const name of ['windows','linux']) {
    const worker=name==='windows'?launch(owner,owner.path,threads,{demand:true,trace}):linuxWorker(home,owner,threads,trace);
    try {
      await worker.ready();
      const reply=await worker.compute(frame,frame.length);
      result[name]={residual:hash(reply),cacheBytes:worker.cacheBytes,cpuProfile:worker.cpuProfile};
    } finally {await worker.close();}
    if(trace) result[name].ops=worker.ops;
  }
  const a=result.windows,b=result.linux;
  result.passed=a.residual===b.residual&&a.cacheBytes===b.cacheBytes&&
    a.cpuProfile===cpuProfile&&b.cpuProfile===cpuProfile;
  return result;
}

export async function verify({cache,threads=1,probe=false,segmentOnly=false,trace=false,compact=false,
                              long=false,stage,reference,saveReference}) {
  if(stage!==undefined&&(long||compact)) throw Error('Use --stage alone for the direct layout');
  const fixture=stage===undefined?null:await stageFixture(stage);
  if(fixture) long=true;
  const context=fixture?.context??defaultContext;
  if((long&&(probe||segmentOnly||trace))||(!long&&(reference||saveReference))||(reference&&saveReference))
    throw Error('Use --long or --stage with at most one reference option and without synthetic probes');
  if(process.platform!=='win32'||!Number.isInteger(threads)||threads<1||threads>2)
    throw Error('Run from Windows with one or two threads');
  const root=resolve(cache??join(process.env.LOCALAPPDATA,'Moenet','models'));
  if(!/^[A-Za-z]:\\/.test(root)) throw Error('Use a local drive mounted under /mnt in WSL');
  const {model,spine,head,owners}=await artifacts(root,compact,context);
  const home=(await promisify(execFile)('wsl.exe',[...wsl,'printenv','HOME'],{windowsHide:true})).stdout.trim();
  if(!home.startsWith('/')) throw Error('Expected a Linux home directory');
  if(segmentOnly&&(compact||probe)) throw Error('Choose segment isolation or a full model check');
  if(segmentOnly) return isolate(home,owners[1],threads,trace);
  if(trace) throw Error('Trace is only available for the synthetic segment fixture');
  const inputs=fixture?fixture.inputs:long?await longInput():{check:probe?'Count to twenty: one, two, three,':'One plus one equals'};
  const cap=fixture?fixture.cap:long?longCap:probe?14:4;
  const options={demand:true,longCheck:long,prefixCheck:stage};
  const report={kind:'moenet-native-parity-v1',weights:'Trusted local files, manifest and size checks only',
    layout:compact?'compact':'direct',transport:'Serial process pipes via Windows and WSL2',device:'CPU',context,threads,inputs,cap};
  let ref;
  if(fixture) report.stage=stage;
  if(long) report.identity=await longIdentity(threads,context,fixture);
  if(reference) {
    report.local=ref=await loadControl(reference,report.identity);
  } else {
    if(long) console.error('Checking long-context local greedy output');
    const local=await openDecoder(model,threads,null,head,inputs,context,options);
    try {
      ref=await local.run('check',cap,0,profiles.loopback);
      assert.equal(ref.generatedTokens,cap,'Expected a complete control');
      if(probe) assert.equal(ref.stop,'cap','Recovery requires 14 nonterminal tokens');
      report.local=evidence(local,ref);
    } finally {await local.close();}
    if(long) validateControl(report,report.identity);
    if(saveReference) await saveControl(saveReference,report.identity,report.local);
  }
  if(long) console.error('Local reference verified. Starting native workers.');

  const workers=[];
  let hub,mixed;
  try {
    for(const [i,o] of owners.entries()) {
      const worker=i%2?linuxWorker(home,o,threads,false,long):launch(o,o.path,threads,options);
      workers.push(worker);
      await worker.ready();
    }
    hub=await startCluster(owners,null,threads,null,null,route(owners,workers));
    mixed=await openDecoder(spine,threads,hub,head,inputs,context,options);
    const row=await mixed.run('check',cap,mtp.width,profiles.loopback);
    report.mixed={...evidence(mixed,row),...parity(ref,row)};
    if(long) {
      report.mixed.visits=row.network.visits;
      report.mixed.steps=row.steps.map(({draft,accepted,committed,trimmed,proposals})=>
        ({draft,accepted,committed,trimmed,proposals}));
    }
    report.passed=report.mixed.equal;
    if(fixture) {
      report.mixed.firstPrefixDifference=firstPrefixDifference(ref,row,stage);
      report.passed&&=report.mixed.firstPrefixDifference===null;
    }
    if(probe) {
      const recovered=await mixed.run('check',14,'probe',profiles.loopback,ref.tokens);
      report.recovery={...evidence(mixed,recovered),...parity(ref,recovered)};
      try {validateRecovery(ref,recovered);}
      catch(e) {report.recovery.error=e.message;report.passed=false;}
      report.passed&&=report.recovery.equal;
    }
  } finally {
    await mixed?.close();
    await hub?.close();
    await Promise.all(workers.map(w=>w.close()));
  }
  report.workers=workers.map((w,i)=>({index:i,platform:i%2?'linux':'win32',blocks:owners[i].blocks,
    cacheBytes:w.cacheBytes,cpuProfile:w.cpuProfile}));
  const participants=[report.mixed,...report.workers];
  const distributed=participants.reduce((sum,item)=>sum+item.cacheBytes,0);
  report.state={local:report.local.cacheBytes,distributed,
    sameProfile:[report.local,...participants].every(p=>p.cpuProfile===cpuProfile),
    sameHead:report.local.headCacheBytes>0&&report.local.headCacheBytes===report.mixed.headCacheBytes};
  const {local:bytes,sameProfile,sameHead}=report.state;
  report.passed&&=sameProfile&&sameHead&&bytes>0&&distributed===bytes;
  return report;
}

if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url) {
  const {values:v}=parseArgs({options:{cache:{type:'string'},threads:{type:'string',default:'1'},
    stage:{type:'string'},long:{type:'boolean'},reference:{type:'string'},'save-reference':{type:'string'},
    compact:{type:'boolean'},trace:{type:'boolean'},'segment-only':{type:'boolean'},'probe-recovery':{type:'boolean'},out:{type:'string'}}});
  const outputs=[v.out,v['save-reference']].filter(Boolean).map(file=>resolve(file));
  if(new Set(outputs).size!==outputs.length) throw Error('Choose distinct evidence files');
  for(const path of outputs) if(await lstat(path).catch(e=>{if(e.code!=='ENOENT') throw e;}))
    throw Error('Choose a new evidence file: '+path);
  const report=await verify({cache:v.cache,threads:Number(v.threads),probe:v['probe-recovery'],
    segmentOnly:v['segment-only'],trace:v.trace,compact:v.compact,
    long:v.long,stage:v.stage===undefined?undefined:Number(v.stage),reference:v.reference,saveReference:v['save-reference']});
  const data=JSON.stringify(report,null,2);
  if(v.out) await writeFile(v.out,data+'\n',{flag:'wx'});
  if(v.stage&&v.out) console.log({stage:report.stage,context:report.context,passed:report.passed,
    firstPrefixDifference:report.mixed.firstPrefixDifference,firstTokenDifference:report.mixed.firstTokenDifference,
    firstLogitDifference:report.mixed.firstLogitDifference});
  else console.log(data);
  if(!report.passed) process.exitCode=2;
}
