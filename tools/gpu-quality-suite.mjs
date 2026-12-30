// Local Windows coordinator only. Send a public fixture ID over local IPC.
// Remote workers continue to receive ordinary authenticated activation frames.
import {recordFormat} from './quality-cases.mjs';
import {defaultAhead} from '../runtime/wan/context.mjs';
import {createHash} from 'node:crypto';
import {mkdir,readFile,writeFile} from 'node:fs/promises';
import {join,resolve} from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';
import {pathToFileURL} from 'node:url';
import {isDeepStrictEqual,parseArgs} from 'node:util';
import {control,defaultState} from './gpu-registration.mjs';
import {experiment} from '../runtime/wan/gpu-experiment.mjs';
import {routed} from '../runtime/wan/network.mjs';
import {phaseFormats} from '../runtime/wan/link-format.mjs';
import {validatePrefixes} from './native-long.mjs';
import {qualityCaseIds,qualitySuiteVersion,qualityFixture,scoreQualityCase} from './quality-cases.mjs';

const hash=text=>createHash('sha256').update(text).digest('hex');
const read=async file=>JSON.parse(await readFile(file,'utf8'));
const save=(file,data)=>writeFile(file,JSON.stringify(data,null,2)+'\n',{flag:'wx'});
const filename=({id,format})=>id+'-'+format.replace(':','-')+'.json';
function unique(items) {
  return Array.isArray(items)&&items.length>0&&new Set(items).size===items.length;
}

// Rotate which format runs first. Each public item is scored once per format.
export function qualityOrder(cases,formats) {
  if(!unique(cases)||!cases.every(id=>qualityCaseIds.includes(id))) throw Error('Invalid quality cases');
  if(!unique(formats)||!formats.every(f=>{
    try {return phaseFormats(f).name===f;} catch {return false;}
  })) throw Error('Invalid formats');
  return cases.flatMap((id,i)=>formats.map((_,j)=>({id,format:formats[(i+j)%formats.length]})));
}
export function validateAnswer(report,{id,format},plan) {
  const stage=qualityFixture(id,plan.tokens,plan.cap);
  const {prefill,decode}=phaseFormats(format);
  const {draftMode,policy}=experiment(plan.draft);
  const expectedPolicy=policy??(draftMode==='ahead'?defaultAhead:draftMode==='adaptive'?'wan-v1':'fixed');
  if(report.kind!=='moenet-strict-gpu-v2'||!report.strictGpu||report.workload!=='quality-suite'||
    (report.draftPolicy??report.draftMode)!==expectedPolicy||
    (report.prefillFormat??format)!==prefill||(report.decodeFormat??format)!==decode||
    report.qualityCase!==id||report.promptSha256!==hash(stage.inputs.check)||report.linkFormat!==format||
    report.promptTokens!==plan.tokens||report.outputTokens!==plan.cap||report.pipeline!==12||
    report.prefillRows!==16||report.returnMode!=='head'||report.context!==stage.context||
    !Array.isArray(report.tokens)||report.generatedTokens!==report.tokens.length||
    !report.tokens.every(x=>Number.isInteger(x)&&x>=0&&x<262144)||
    !Array.isArray(report.logitHashes)||!report.logitHashes.every(x=>typeof x==='string'&&/^[a-f0-9]{64}$/.test(x))||
    report.tokens.length<1||report.tokens.length>plan.cap||report.logitHashes.length!==report.tokens.length||
    !(report.stop==='eog'||(report.stop==='cap'&&report.tokens.length===plan.cap))||
    report.transfer?.transferredBytes>0||!report.residency?.enabled||
    !Array.isArray(report.coverage)||!isDeepStrictEqual(report.coverage.flatMap(w=>w.blocks),routed))
      throw Error('Mismatched quality trial evidence for '+id+' '+format);
  validatePrefixes(report,plan.tokens);
  const score=scoreQualityCase(stage,report);
  if(!isDeepStrictEqual(score,report.quality)) throw Error('Quality score changed for '+id);
  return score;
}
export function qualitySummary(plan,rows) {
  const order=qualityOrder(plan.cases,plan.formats);
  if(rows.length!==order.length||plan.version!==qualitySuiteVersion) throw Error('Incomplete quality suite');
  const base=plan.formats[0],first=rows[0];
  const results=order.map(({id,format},i)=>{
    const row=rows[i],score=validateAnswer(row,{id,format},plan);
    if(!row.modelSha256||!row.headSha256||row.modelSha256!==first.modelSha256||row.headSha256!==first.headSha256)
      throw Error('Model changed during quality suite');
    const ref=rows[order.findIndex(o=>o.id===id&&o.format===base)];
    const choices=row.prefixes.filter((p,j)=>p[1]===ref.prefixes[j][1]).length;
    return {id,format,domain:score.domain,wellFormed:recordFormat(score),record:score.value,expected:score.expected,stop:row.stop,
      continuation:score.continuation,generated:row.generatedTokens,passed:score.gates.passed,
      checks:score.gates.checks,failed:score.gates.failed,matchedChoices:choices,checkpoints:row.prefixes.length,
      sameRecord:score.value===ref.quality.value,sameOutput:isDeepStrictEqual(row.tokens,ref.tokens),
      samePlacement:isDeepStrictEqual(row.coverage.map(w=>w.blocks),ref.coverage.map(w=>w.blocks)),
      backend:row.coordinator?.backend,policy:row.draftPolicy??row.draftMode,split:row.coverage.map(w=>w.blocks.length),
      draftKernels:row.coordinator?.draftKernels,file:filename({id,format})};
  });
  const byFormat=plan.formats.map(format=>{
    const items=results.filter(r=>r.format===format),reference=id=>results.find(r=>r.format===base&&r.id===id);
    const count=fn=>items.filter(fn).length,total=k=>items.reduce((s,r)=>s+r[k],0);
    return {format,n:items.length,matched:count(r=>r.checks.answer),wellFormed:count(r=>r.wellFormed),passed:count(r=>r.passed),
      continuation:count(r=>r.continuation),rawPass:count(r=>r.passed&&!r.continuation),
      copied:count(r=>!r.checks.promptCopy),repeated:count(r=>!r.checks.repetition),
      sameRecord:count(r=>r.sameRecord),sameOutput:count(r=>r.sameOutput),
      changedPlacement:count(r=>!r.samePlacement),matchedChoices:total('matchedChoices'),checkpoints:total('checkpoints'),
      regressions:items.filter(r=>!r.passed&&reference(r.id).passed).map(r=>r.id),
      improvements:items.filter(r=>r.passed&&!reference(r.id).passed).map(r=>r.id)};
  });
  return {kind:'moenet-quality-suite-v1',plan,baseline:base,modelSha256:first.modelSha256,headSha256:first.headSha256,
    byFormat,results};
}
export function renderQuality(summary) {
  const {baseline,byFormat,results}=summary;
  const lines=['# Paired quality trial','',
    'Each case contributes once per WAN format. The baseline is '+baseline+'. A correct record must give the exact answer, include [END] and pass the copying and repetition checks. Raw passes also require no text after [END]. Form checks the structure and marker independently of correctness. The original instructions gate also requires the right value.',
    '', '| Format | Cases | Value matches | Format with marker | Record passes | Raw passes | Copy | Repetition | Same record | Same tokens | Shared prefix choices | Placement changes |',
    '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'];
  for(const s of byFormat) lines.push('| '+[s.format,s.n,s.matched,s.wellFormed,s.passed,s.rawPass,s.copied,s.repeated,s.sameRecord,
    s.sameOutput,s.matchedChoices+'/'+s.checkpoints,s.changedPlacement].join(' | ')+' |');
  lines.push('','## Results by case','',
    '| Case | Format | Value | Form | Record | Continued | Checks failed | Placement |','|---|---|---|---|---|---|---|---|');
  for(const r of results) lines.push('| ['+r.id+']('+r.file+') | '+[r.format,r.checks.answer?'yes':'no',r.wellFormed?'yes':'no',r.passed?'pass':'fail',
    r.continuation?'yes':'no',r.failed.join(', ')||'none',r.split.join('/')].join(' | ')+' |');
  lines.push('','The generated answers use free decoding. Checkpoint agreement compares greedy choices on identical prompt prefixes. A changed placement or coordinator can affect output. Use this small suite to find regressions, not to claim model equivalence.');
  return lines.join('\n')+'\n';
}
export async function runQuality(dir,plan,{worker,reuse=false,keep=false,request=msg=>control(defaultState,msg),log=console.log,pause=delay}={}) {
  const order=qualityOrder(plan.cases,plan.formats),settings=experiment(plan.draft);
  qualityFixture(plan.cases[0],plan.tokens,plan.cap);
  const status=async()=>{
    const server=await request({command:'list'});
    const w=server.workers.find(x=>x.id===worker);
    if(server.qualitySuite!==qualitySuiteVersion) throw Error('Upgrade the coordinator for the public quality fixtures');
    if(!w?.allowInference||!w.cacheOnly||!w.resident||!w.tail||w.link?.class!=='internet'||
       !plan.formats.every(f=>f.split(':').every(x=>w.linkFormats?.includes(x))))
      throw Error('Expected a cache-only resident WAN worker offering head returns and all requested formats');
    return w;
  };
  const initial=await status();
  if(reuse?initial.status!=='resident'||initial.session?.tokens!==plan.tokens||initial.session?.returnMode!=='head':
    initial.status!=='ready') throw Error('Need a ready worker, or use --reuse with a compatible idle resident session');
  let count=initial.requests,last;
  await mkdir(resolve(dir,'..'),{recursive:true});
  await mkdir(dir);
  await save(join(dir,'plan.json'),plan);
  for(const entry of order) {
    const {id,format}=entry,out=join(dir,filename(entry));
    const current=await status();
    if(current.requests!==count||current.status!==(last?'resident':initial.status)||last&&current.last!==last)
      throw Error('Resident session changed between quality cases');
    await request({command:'run',id:worker,tokens:plan.tokens,outputTokens:plan.cap,out,qualityCase:id,
      pipeline:12,rows:16,warmup:true,returnMode:'head',wanFormat:format,...settings});
    const until=Date.now()+1200000;
    while(true) {
      await pause(400);
      const w=await status();
      if(w.status==='resident'&&w.requests===count+1&&w.last==='Report written to '+out) {count++;last=w.last;break;}
      if(!['starting','running','rebalancing'].includes(w.status)||w.requests!==count||Date.now()>until)
        throw Error('Quality trial interrupted during '+id+' '+format+' ('+w.status+')');
    }
    const score=validateAnswer(await read(out),entry,plan);
    log(id+' '+format+' '+(score.gates.passed?'pass':score.gates.failed.join(',')));
  }
  if(!keep){
    const w=await status();
    if(w.status==='resident'&&w.requests===count&&w.last===last) await request({command:'release',id:worker});
  }
}
export async function scoreDirectory(dir) {
  const plan=await read(join(dir,'plan.json'));
  const rows=await Promise.all(qualityOrder(plan.cases,plan.formats).map(entry=>read(join(dir,filename(entry)))));
  return qualitySummary(plan,rows);
}

async function main() {
  const {values:v}=parseArgs({options:{worker:{type:'string'},formats:{type:'string'},tokens:{type:'string'},
    'output-tokens':{type:'string'},cases:{type:'string'},draft:{type:'string'},out:{type:'string'},
    keep:{type:'boolean'},reuse:{type:'boolean'},score:{type:'string'},list:{type:'boolean'}}});
  if(v.list) return console.log(qualityCaseIds.join(','));
  if(v.score) {
    if(Object.keys(v).length!==1) throw Error('Use --score DIR alone');
    return console.log(renderQuality(await scoreDirectory(resolve(v.score))));
  }
  if(!v.out||!/^[a-f0-9]{16}$/.test(v.worker??'')) throw Error('Supply --worker CODE --out NEW_DIRECTORY');
  const dir=resolve(v.out);
  const plan={version:qualitySuiteVersion,tokens:Number(v.tokens??4096),cap:Number(v['output-tokens']??32),
    cases:v.cases?.split(',')??qualityCaseIds,draft:v.draft??'fixed-4',
    formats:(v.formats??'float32,bf16,int8').split(',')};
  await runQuality(dir,plan,{worker:v.worker,reuse:v.reuse,keep:v.keep});
  const result=await scoreDirectory(dir);
  await save(join(dir,'summary.json'),result);
  await writeFile(join(dir,'summary.md'),renderQuality(result),{flag:'wx'});
  console.log(JSON.stringify(result.byFormat,null,2));
}
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url)
  main().catch(e=>{console.error(e.message);process.exitCode=1;});
