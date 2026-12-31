// Use an idle, operator-approved card. Supply a fresh --id on every run.
// node rust-port/tests/native/draft-check.mjs --id mtp-nano --runner PATH_TO_MOENET_GPU \
//   --backend cuda --device 0 --family nano --checkpoint PATH_TO_MTP_GGUF
// --direct-only explicitly skips the matrix comparison on older devices.
// --helper HELPER.json [--transfer peer|auto|staged] adds split and staging trials.
// --budget-mib defaults to 8192 for Nano, 16384 for Flash. For devices without
// driver free-memory telemetry supply an independently observed --free-mib.
// Optional Nano CUDA projection comparison against draft-reference.cu:
//   --reference PATH_TO_DRAFT_REFERENCE --rows 1,16 --repeats 64 [--reference-only]
// Confirmed states are synthetic. The reference covers the two projections
// and token/gap choice only. This does not score end-to-end model quality.
import assert from 'node:assert/strict';
import {auditTransfer} from './transfer-audit.mjs';
import {spawnSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {mkdirSync,readFileSync,realpathSync,statSync,statfsSync,writeFileSync} from 'node:fs';
import {cpus,freemem} from 'node:os';
import {join} from 'node:path';
import {setTimeout as sleep} from 'node:timers/promises';
import {fileURLToPath} from 'node:url';
import {parseArgs} from 'node:util';
import {compareGraph} from './draft-ggml.mjs';
import {expertStage} from './segment-diff.mjs';

const vocab=262144;
const sha=b=>createHash('sha256').update(b).digest('hex');
function sequence(seed) {
  // Dyadic inputs with no zero states, exact after JSON -> f32 conversion.
  return ()=>{
    seed=(Math.imul(seed,1664525)+1013904223)>>>0;
    return ((seed>>>22)*2-1023)/512;
  };
}
function fixture(width){
  const next=sequence(0x14159265);
  return [[2,7],[1,1],[6,3],[2,2]].map(([rows,depth],r)=>({
    tokens:Array.from({length:rows},(_,i)=>7+(r*44129+i*9751)%(vocab-7)),
    states:Array.from({length:rows*width},next),
    pending:1000+317*r,depth,
  }));
}
function projections(rows){
  const n=rows*3072;
  const data=Buffer.alloc(4*(rows+2*n));
  for(let i=0;i<rows;i++) data.writeInt32LE(i===0?vocab-1:(i-1)*15503,i*4);
  const next=sequence(0x89765432);
  for(let i=0;i<2*n;i++) data.writeFloatLE(next(),4*(rows+i));
  return data;
}
function validate(result,rounds){
  assert.deepEqual(Object.keys(result),['rounds']);
  assert(Array.isArray(result.rounds)&&result.rounds.length===rounds.length);
  let position=0;
  return result.rounds.map(({timing_ns,...round},i)=>{
    const integer=(x,limit)=>Number.isSafeInteger(x)&&x>=0&&x<=limit;
    position+=rounds[i].tokens.length;
    assert(integer(timing_ns,Number.MAX_SAFE_INTEGER)&&timing_ns>0,'Missing duration');
    assert.deepEqual(Object.keys(round).sort(),['gaps','position','sha256','tokens']);
    assert.equal(round.position,position,'Speculative rows entered committed prefix');
    assert.match(round.sha256,/^[0-9a-f]{64}$/);
    assert(Array.isArray(round.tokens)&&round.tokens.every(x=>integer(x,vocab-1)));
    assert(Array.isArray(round.gaps)&&round.gaps.every(x=>integer(x,100000)));
    assert.equal(round.tokens.length,rounds[i].depth);
    assert.equal(round.gaps.length,round.tokens.length);
    return round;
  });
}
function rollback(long,short){
  assert.equal(short[0].tokens.length,1);
  for(const name of ['tokens','gaps']) assert.equal(short[0][name][0],long[0][name][0]);
  assert.deepEqual(short.slice(1),long.slice(1),'Rejected draft states leaked into subsequent rounds');
}
// Reuse the segment test's physical binding checks and odd-expert partition.
// The standalone checkpoint contains the single MTP block at the trunk end.
function splitPlan(owner,family,card,transfer){
  const flash=family==='flash';
  const [helper]=expertStage(owner,flash,card,transfer).helpers;
  const ids=Object.values(helper.blocks)[0];
  return {...helper,blocks:{[flash?52:40]:ids}};
}
function audit(log,owner,helper,rounds){
  const block=Number(Object.keys(helper.blocks)[0]);
  const unit=(block===40?768:1536)*4;
  const records=key=>log.split(/\r?\n/).filter(s=>s.startsWith(key+','));
  const native=records('native_draft');
  assert.equal(native.length,1);
  assert.match(native[0],new RegExp('^native_draft,block,'+block+',device_bytes,[1-9][0-9]*$'));
  const traffic=records('expert_exchange');
  assert.equal(traffic.length,1);
  const m=/^expert_exchange,block,(\d+),helper,0,tiles,(\d+),peer_bytes,(\d+),staged_bytes,(\d+),product_bytes_saved,(\d+)$/.exec(traffic[0]);
  assert(m,'Malformed MTP expert exchange');
  const counts=m.slice(1).map(Number);
  assert(counts.every(Number.isSafeInteger));
  const [id,tiles,peer,staged,saved]=counts;
  assert.equal(id,block);
  assert([peer,staged,saved].every(n=>n%unit===0),'Misaligned MTP payload');
  auditTransfer(owner.backend,helper.device.backend,helper.transfer,peer,staged);
  const launches=rounds.flatMap(r=>[r.tokens.length,...Array(r.depth).fill(1)]);
  assert(tiles>0&&tiles<=launches.length,'Missing or excessive helper activity');
  const activeRows=(peer+staged+saved)/(11*unit);
  const jobs=(peer+staged)/unit-activeRows;
  // Only launches with at least one helper job transfer their latent rows.
  // Each commit runs one multi-row tile; each prediction runs one singleton.
  const possible=Array.from({length:tiles+1},()=>new Set());
  possible[0].add(0);
  for(const rows of launches)for(let t=tiles;t>0;t--)
    for(const n of possible[t-1])possible[t].add(n+rows);
  assert(possible[tiles].has(activeRows),'Invalid MTP tile/row combination');
  assert(jobs>=tiles&&jobs<=10*activeRows&&jobs<10*launches.reduce((a,b)=>a+b,0),
    'Expected both MTP expert owners to run');
  return {block,tiles,peer,staged,saved,activeRows,jobs};
}
function compareBytes(expected,actual,rows){
  const ends=[6144,3072,vocab,2];
  const names=['normalized pair','input projection','logits','choice'];
  let pos=0;
  assert.equal(expected.length,4*rows*(3*3072+vocab+2));
  assert.equal(actual.length,expected.length);
  for(let i=0;i<ends.length;i++){
    const end=pos+4*rows*ends[i];
    for(let j=pos;j<end;j+=4){
      if(expected.readUInt32LE(j)!==actual.readUInt32LE(j)){
        const word=(j-pos)/4;
        assert.fail(names[i]+' row '+Math.floor(word/ends[i])+' word '+word%ends[i]+
          ' fork='+expected.readUInt32LE(j).toString(16)+' rust='+actual.readUInt32LE(j).toString(16));
      }
    }
    pos=end;
  }
}
function timings(log,source,repeats){
  const parts={};
  for(const line of log.split(/\r?\n/)){
    const [prefix,stage,...fields]=line.split(',');
    if(prefix!==source||!['input','head'].includes(stage))continue;
    assert(!parts[stage],'Duplicate stage timer');
    const values=Object.fromEntries(fields.map(x=>x.split('=')));
    assert.equal(Number(values.repeats),repeats);
    const wall=Number(values.wall_us);
    assert(Number.isFinite(wall)&&wall>0,'Invalid wall time');
    parts[stage]={wallUs:wall};
    if(source==='draft_reference'){
      const event=Number(values.event_us);
      assert(Number.isFinite(event)&&event>0,'Invalid event time');
      parts[stage].eventUs=event;
    }
  }
  assert(parts.input&&parts.head,'Missing projection timers for '+source);
  return parts;
}
function cudaSample(pci){
  // Match the probe by physical bus address. Ordinals can differ under
  // CUDA_VISIBLE_DEVICES and nvidia-smi commonly uses eight domain digits.
  const card=spawnSync('nvidia-smi',['--query-gpu=pci.bus_id,memory.free,utilization.gpu,driver_version',
    '--format=csv,noheader,nounits'],{encoding:'utf8',windowsHide:true});
  assert.equal(card.status,0,'GPU query failed');
  const canonical=x=>x.toLowerCase().replace(/^0+(?=[0-9a-f]+:)/,'');
  const match=card.stdout.trim().split(/\r?\n/).map(line=>line.split(',').map(x=>x.trim()))
    .filter(([bus])=>canonical(bus)===canonical(pci));
  assert.equal(match.length,1,'Missing or ambiguous GPU sample');
  const [,free,busy,driver]=match[0];
  assert(/^\d+$/.test(free)&&/^\d+$/.test(busy)&&/^[\d.]+$/.test(driver),'Invalid GPU sample');
  return {freeMiB:Number(free),gpuPct:Number(busy),driver};
}
function cpu(){
  return cpus().reduce(([idle,n],{times:t})=>[idle+t.idle,n+t.user+t.sys+t.idle+t.nice+t.irq],[0,0]);
}
function usage([idle,t]){
  const [idle2,end]=cpu();
  assert(end>t,'No CPU telemetry');
  return Math.round(1000*(1-(idle2-idle)/(end-t)))/10;
}

async function main(){
  const keys=['id','runner','family','checkpoint','backend','device','budget-mib','free-mib',
    'reference','rows','repeats','wait','max-cpu-pct','helper','transfer','helper-free-mib'];
  const {values:v}=parseArgs({options:{
    ...Object.fromEntries(keys.map(k=>[k,{type:'string'}])),
    'reference-only':{type:'boolean'},'require-ggml':{type:'boolean'},'direct-only':{type:'boolean'},
  }});
  const {id,backend,family}=v;
  const index=Number(v.device??0), budget_mib=Number(v['budget-mib']??(family==='nano'?8192:16384));
  const repeats=Number(v.repeats??64), wait=Number(v.wait??30);
  const maxCpuPct=Number(v['max-cpu-pct']??20);
  const sizes=(v.rows??'1,16').split(',').map(Number);
  const matrix=!v['direct-only'];
  assert(Number(process.versions.node.split('.')[0])>=22);
  assert(/^[\w-]{1,60}$/.test(id??''),'Use a fresh, simple --id');
  assert(['cuda','hip','intel'].includes(backend)&&['nano','flash'].includes(family));
  assert(Number.isInteger(index)&&index>=0&&index<=65535);
  assert(Number.isSafeInteger(budget_mib)&&budget_mib>=1&&budget_mib<2**30);
  assert(Number.isInteger(wait)&&wait>=0&&wait<=3600);
  assert(Number.isFinite(maxCpuPct)&&maxCpuPct>0&&maxCpuPct<=100);
  assert(Number.isInteger(repeats)&&repeats>=1&&repeats<=100000);
  assert(sizes.every(n=>Number.isInteger(n)&&n>=1&&n<=16)&&new Set(sizes).size===sizes.length);
  assert(!v['reference-only']||v.reference);
  assert(v.helper||(!v.transfer&&!v['helper-free-mib']),'--transfer and --helper-free-mib require --helper');
  assert(!v.helper||!v['reference-only'],'A helper must run the full MTP graph');
  const transfer=v.transfer??'auto';
  assert(['peer','auto','staged'].includes(transfer),'Invalid transfer choice');
  assert(!v.reference||(backend==='cuda'&&family==='nano'),'The fork projection adapter covers CUDA Nano only');
  const runner=realpathSync(v.runner),checkpoint=realpathSync(v.checkpoint);
  assert(!(v['require-ggml']&&v['reference-only']),'Full graph qualification requires draft rounds');
  const reference=v.reference&&realpathSync(v.reference);
  assert.equal(statSync(checkpoint).size,family==='nano'?3530462432:9437354304,'Wrong MTP checkpoint size');
  const root=fileURLToPath(new URL('../../../results/local/',import.meta.url));
  mkdirSync(root,{recursive:true});
  const out=join(root,id);
  mkdirSync(out,{mode:0o700});
  const write=(name,bytes)=>{const path=join(out,name);writeFileSync(path,bytes,{flag:'wx'});return path};
  const disk=statfsSync(out);
  assert(disk.bavail*disk.bsize>512*1024**2,'Need 512 MiB of local disk');
  const run=(name,exe,args,input)=>{
    const result=spawnSync(exe,args,{cwd:out,input,windowsHide:true,encoding:'utf8',maxBuffer:8<<20});
    write(name+'.log',(result.stdout??'')+'\n'+(result.stderr??''));
    if(result.error)throw result.error;
    assert.equal(result.status,0,'See '+name+'.log');
    return result;
  };
  const probe=JSON.parse(run('probe',runner,['probe',backend,String(index)]).stdout);
  const {product,pci}=probe;
  assert.equal(probe.backend,backend);
  assert(typeof product==='string'&&product.trim().length);
  if(matrix)assert(Array.isArray(probe.matrix),'No matrix implementation. Use --direct-only');
  const available=probe.free===null?Number(v['free-mib']):Math.floor(probe.free/2**20);
  assert(Number.isSafeInteger(available)&&available>=budget_mib+2048,
    'Need 2 GiB free above budget. Supply observed --free-mib only for devices with no free telemetry');
  const report={family,backend,index,product,pci,architecture:probe.architecture,budget_mib,
    path:matrix?(v['reference-only']?'matrix':'direct+matrix'):'direct',
    runnerSha256:sha(readFileSync(runner)),maxCpuPct,contested:false,runs:[]};
  if(reference) report.referenceSha256=sha(readFileSync(reference));
  const splitPath=matrix?'matrix':'direct';
  const owner={backend,index,product,pci,budget_mib,path:splitPath};
  let helper,helperProbe,helperFree;
  if(v.helper){
    helper=splitPlan(owner,family,JSON.parse(readFileSync(v.helper,'utf8').replace(/^\uFEFF/,'')),transfer);
    const h=helper.device;
    helperProbe=JSON.parse(run('helper-probe',runner,['probe',h.backend,String(h.index)]).stdout);
    for(const key of ['backend','product','pci'])assert.equal(helperProbe[key],h[key],'Wrong helper '+key);
    if(h.path==='matrix')assert(Array.isArray(helperProbe.matrix),'No helper matrix implementation');
    helperFree=helperProbe.free===null?Number(v['helper-free-mib']):Math.floor(helperProbe.free/2**20);
    assert(Number.isSafeInteger(helperFree)&&helperFree>=h.budget_mib+2048,
      'Need helper headroom. Supply --helper-free-mib for cards without free telemetry');
    report.helper={...h,architecture:helperProbe.architecture,transfer};
  }
  function plan(name,path,rounds,split){
    const device={backend,index,product,pci,budget_mib,path};
    return write(name+'.plan.json',JSON.stringify({family,checkpoint,device,rounds,...(name==="ggml-cuda"?{ggml:true}:{}),...(split?{helpers:[split]}:{})}));
  }
  async function idle(split){
    const start=Date.now();
    for(;;){
      const before=cpu();
      await sleep(500);
      const cpuPct=usage(before);
      let gpuPct=null,freeMiB=available,driver=null;
      if(backend==='cuda'){
        assert(pci,'Require physical PCI device evidence');
        ({freeMiB,gpuPct,driver}=cudaSample(pci));
      }
      const h=split?.device;
      const other=h?.backend==='cuda'?cudaSample(h.pci):{freeMiB:helperFree,gpuPct:null};
      const ready=!h||(other.freeMiB>=h.budget_mib+2048&&(other.gpuPct===null||other.gpuPct<=20));
      if(ready&&cpuPct<=maxCpuPct&&(gpuPct===null||gpuPct<=20)&&freeMiB>=budget_mib+2048&&freemem()>=2**31)
        return {cpuPct,gpuPct,freeMiB,driver,...(h?{helper:other}:{})};
      assert(Date.now()-start<wait*1000,'Busy machine or insufficient free memory');
      await sleep(500);
    }
  }
  async function trial(name,exe,args,path,input,split){
    const preflight=await idle(split);
    const start=performance.now(),sample=cpu();
    const {stderr,stdout}=run(name,exe,args,input);
    const elapsed=performance.now()-start;
    const item={name,preflight,wallMs:Math.round(elapsed),meanCpuPct:usage(sample)};
    item.contested=Math.max(preflight.cpuPct,item.meanCpuPct)>20;
    report.contested ||= item.contested;
    if(exe===runner){
      const lines=stderr.split(/\r?\n/);
      const devices=split?[owner,split.device]:[owner];
      assert.deepEqual(lines.filter(l=>l.startsWith('rust_gpu,')),
        devices.map(d=>['rust_gpu',d.backend,d.index,d.product].join(',')),'Wrong device bindings');
      const paths=path==='matrix'?['matrix_path,'+probe.matrix.join(',')]:[];
      if(split&&(split.device.path==='matrix'||(split.device.path==='auto'&&helperProbe.automatic==='matrix')))
        paths.push('matrix_path,'+helperProbe.matrix.join(','));
      assert.deepEqual(lines.filter(l=>l.startsWith('matrix_path,')),
        paths,'Wrong matrix path');
      if(!split)assert(!lines.some(l=>l.startsWith('expert_exchange,')),'Unexpected split');
    }
    report.runs.push(item);
    console.log(name,item.wallMs+' ms','mean CPU',item.meanCpuPct+'%',item.contested?'contested':'');
    return {item,stdout,stderr};
  }
  async function draft(name,path,rounds,stream=false,split){
    const output=join(out,name+'.result.json');
    const args=stream?['draft-serve',plan(name,path,[])]:['draft',plan(name,path,rounds,split),output];
    const input=stream?rounds.map(round=>JSON.stringify(round)+'\n').join(''):undefined;
    const {item,stdout,stderr}=await trial(name,runner,args,path,input,split);
    if(split)item.exchange=audit(stderr,owner,split,rounds);
    const result=stream?{rounds:stdout.trim().split(/\r?\n/).map(line=>JSON.parse(line))}:
      JSON.parse(readFileSync(output,'utf8'));
    const stable=validate(result,rounds);
    item.timingNs=result.rounds.map(r=>r.timing_ns);
    item.digest=sha(JSON.stringify(stable));
    return stable;
  }
  if(!v['reference-only']){
    const rounds=fixture(family==='nano'?3072:5632);
    const baseline=await draft('direct','direct',rounds);
    assert.deepEqual(await draft('repeat-stream','direct',rounds,true),baseline);
    report.streamExact=true;
    report.nativeVsGgml=compareGraph(family,baseline);
    // The upstream graph uses GGML MMVQ/MMQ arithmetic. The fork's native
    // projection tests below exercise their own unchanged rounding profile.
    if(v['require-ggml']&&backend==='cuda'&&probe.matrix){
      const actual=await draft('ggml-cuda','direct',rounds);
      report.ggml=compareGraph(family,actual);
      report.ggmlProfile='ggml-cuda';
    }else{
      report.ggml=report.nativeVsGgml;
      report.ggmlProfile='native';
    }
    console.log('GGML CUDA draft control',report.ggml);
    // An adversarial target rejects a suffix after two matched choices.
    // Submit all eight target states then replay only the three kept rows.
    // Confirm the pending correction through a zero-proposal round too.
    const width=family==='nano'?3072:5632;
    const seed=rounds[0], guesses=baseline[0].tokens;
    const target=[...guesses,1234];
    target[2]=(target[2]+1)%vocab;
    const states=rounds.slice(1).flatMap(r=>r.states).slice(0,width*8);
    const next={tokens:[seed.pending,...target.slice(0,2)],states:states.slice(0,width*3),pending:target[2],depth:0};
    const last={tokens:[target[2]],states:rounds[1].states,pending:111,depth:2};
    const replay=await draft('corrected','direct',[seed,next,last]);
    const requests=[seed,{position:2,target,states,depth:0},
        {position:5,target:[last.pending],states:last.states,depth:last.depth}];
    const verify=await trial('verified-stream',runner,['draft-serve',plan('verified-stream','direct',[])],
      'direct',requests.map(x=>JSON.stringify(x)+'\n').join(''));
    const verified=verify.stdout.trim().split(/\r?\n/).map(line=>JSON.parse(line));
    assert.deepEqual(verified[1].emitted,target.slice(0,3));
    assert.deepEqual(verified[2].emitted,[last.pending]);
    for(const r of verified)delete r.emitted;
    assert.deepEqual(validate({rounds:verified},[seed,next,last]),replay);
    report.targetReplayExact=true;
    rollback(baseline,await draft('rollback','direct',[{...rounds[0],depth:1},...rounds.slice(1)]));
    if(matrix) assert.deepEqual(await draft('matrix','matrix',rounds),baseline);
    report.rollbackExact=true;
    report.matrixExact=matrix?true:null;
    if(helper){
      assert.deepEqual(await draft('split',splitPath,rounds,false,helper),baseline);
      const current=report.runs.at(-1).exchange;
      if(transfer!=='staged'){
        const forced={...helper,transfer:'staged'};
        assert.deepEqual(await draft('staged',splitPath,rounds,false,forced),baseline);
        assert.deepEqual(report.runs.at(-1).exchange,{...current,peer:0,staged:current.peer+current.staged},
          'MTP routing changed under forced staging');
      }
      report.splitExact=true;
      console.log('Matched MTP split',current);
    }
  }
  if(reference) for(const n of sizes){
    const label='projection-'+n, path=matrix?'matrix':'direct';
    const input=write(label+'.bin',projections(n));
    const rust=join(out,label+'.rust.bin'), control=join(out,label+'.fork.bin');
    const ref=await trial(label+'-fork',reference,[checkpoint,String(n),input,control,String(repeats),String(index)]);
    assert(ref.stdout.includes('draft_reference,nano,device='+index+',name='+product+','));
    assert(ref.stdout.includes('rows='+n+',warmups=8,graph=0'));
    const candidate=await trial(label+'-rust',runner,
      ['draft-check',plan(label,path,[]),input,rust,String(repeats)],path);
    const expected=readFileSync(control),actual=readFileSync(rust);
    compareBytes(expected,actual,n);
    ref.item.digest=sha(expected);
    candidate.item.digest=sha(actual);
    ref.item.stages=timings(ref.stdout,'draft_reference',repeats);
    candidate.item.stages=timings(candidate.stdout+'\n'+candidate.stderr,'draft_check',repeats);
    report.repeats=repeats;
    console.log(label,expected.length/4,'bit-exact words');
  }
  write('summary.json',JSON.stringify(report,null,2)+'\n');
  if(v['require-ggml'])assert(report.ggml.exact,'Full GGML draft parity failed, see summary.json');
  console.log('Passed requested native checks in results/local/'+id);
}

if(process.argv.length===3&&process.argv[2]==='--self-test'){
  for(const width of [3072,5632]){
    const rounds=fixture(width);
    assert.deepEqual(rounds,fixture(width));
    assert(rounds.every(r=>r.states.length===r.tokens.length*width&&r.states.every(x=>x!==0&&Math.fround(x)===x)));
    let position=0;
    const result={rounds:rounds.map(r=>({tokens:r.tokens.slice(0,1).concat(Array(r.depth-1).fill(3)),
      gaps:Array(r.depth).fill(0),position:position+=r.tokens.length,timing_ns:1,sha256:'f'.repeat(64)}))};
    const baseline=validate(result,rounds);
    const copy=structuredClone(baseline);
    copy[0].tokens.length=copy[0].gaps.length=1;
    rollback(baseline,copy);
    copy[1].sha256='0'.repeat(64);
    assert.throws(()=>rollback(baseline,copy));
    result.rounds[1].position+=1;
    assert.throws(()=>validate(result,rounds));
    const owner={backend:'cuda',index:0,product:'GPU',pci:'0000:01:00.0',budget_mib:8192,path:'direct'};
    const card={...owner,index:1,pci:'0000:02:00.0'};
    const family=width===3072?'nano':'flash';
    const block=family==='nano'?40:52, unit=family==='nano'?3072:6144;
    const helper=splitPlan(owner,family,card,'peer');
    assert.deepEqual(helper.blocks,{[block]:Array.from({length:256},(_,i)=>2*i+1)});
    assert.throws(()=>splitPlan(owner,family,{...card,pci:owner.pci},'auto'));
    assert.throws(()=>splitPlan(owner,family,{...card,index:owner.index},'staged'));
    assert.throws(()=>splitPlan(owner,family,{...card,backend:'hip'},'peer'));
    const evidence=(peer,staged,tiles=17,saved=120)=>
      'native_draft,block,'+block+',device_bytes,12345\nexpert_exchange,block,'+block+
      ',helper,0,tiles,'+tiles+',peer_bytes,'+peer*unit+',staged_bytes,'+staged*unit+',product_bytes_saved,'+saved*unit;
    const check=(s,transfer='peer')=>audit(s,owner,{...helper,transfer},rounds);
    assert.equal(check(evidence(144,0)).jobs,120);
    assert.equal(check(evidence(0,144),'staged').activeRows,24);
    assert.equal(check(evidence(72,72),'auto').jobs,120);
    const hipOwner={...owner,backend:'hip'};
    const hipHelper=splitPlan(hipOwner,family,{...card,backend:'hip'},'auto');
    assert.equal(audit(evidence(0,144),hipOwner,hipHelper,rounds).jobs,120);
    assert.throws(()=>audit(evidence(72,72),hipOwner,hipHelper,rounds),/unexpected direct/);
    delete hipHelper.transfer;
    assert.throws(()=>audit(evidence(144,0),hipOwner,hipHelper,rounds),/unexpected direct/);
    assert.equal(check(evidence(4,0,1,7)).activeRows,1);
    assert.throws(()=>check(evidence(144,0),'staged'));
    assert.throws(()=>check(evidence(0,144)));
    assert.throws(()=>check(evidence(144,0,1)));
    assert.throws(()=>check(evidence(144,0,17,119)));
    assert.throws(()=>check(evidence(264,0,17,0)));
    assert.throws(()=>check(evidence(144,0)+'\n'+evidence(144,0)));
  }
  assert.equal(projections(16).length,4*16*6145);
  const timers=['input','head'].map(stage=>'draft_reference,'+stage+',repeats=2,event_us=3.2,wall_us=4.5').join('\r\n');
  assert.equal(timings(timers,'draft_reference',2).head.wallUs,4.5);
  assert.throws(()=>timings(timers,'draft_reference',1));
  const a=Buffer.alloc(4*(3*3072+vocab+2)), b=Buffer.from(a);
  compareBytes(a,b,1);
  b[b.length-1]=1;
  assert.throws(()=>compareBytes(a,b,1),/choice row 0 word 1/);
  console.log('Draft host fixture, comparison, split audit and rejection checks passed');
}else await main();
