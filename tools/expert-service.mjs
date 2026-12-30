// Offline comparison using regular Nano and Flash run reports. No native
// profiler, device access or cross-machine clock synchronization required.
import {pathToFileURL} from 'node:url';
import {parseArgs} from 'node:util';
import {round,spread} from '../runtime/wan/run-report.mjs';
import {loadReport} from './gpu-report.mjs';

function timings(samples,divisor=1) {
  const stats=spread(samples);
  if(!stats) return null;
  return {mean:round(samples.reduce((a,b)=>a+b,0)/stats.n/divisor),
    p50:round(stats.p50/divisor),p95:round(stats.p95/divisor)};
}

function shapesOf(columns,prompt) {
  const groups=new Map();
  for(let i=0;i<columns.seq.length;i++) {
    const rows=columns.rows[i],pos=columns.pos[i];
    const phase=prompt==null?'inference':pos>=prompt?'verify':pos+rows<=prompt?'prefill':'inference';
    const key=phase+'/'+rows;
    if(!groups.has(key)) groups.set(key,{phase,rows,indices:[]});
    groups.get(key).indices.push(i);
  }
  return [...groups.values()];
}

// Use only the checked parts from loadReport/readReport. Slot k is the kth
// GPU listed on *this site*, even when its worker index is much larger.
export function summarizeService({sites,missing,status}) {
  const coordinator=sites.find(s=>s.role==='coordinator');
  const prompt=coordinator?.options?.promptTokens??coordinator?.result?.promptTokens;
  const profile=coordinator?.options?.profile??sites[0].options?.profile;
  const reference=coordinator?.batches?.columns;
  const summaries=sites.map(part=>{
    const c=part.batches?.columns,retained=c?.seq.length??0,omitted=part.batches?.omitted??0;
    const table=part.dropped.some(d=>d.table==='batches')?'dropped':!c?'missing':!retained?'empty':'present';
    // The first sequence number can include previous requests in a session.
    const gaps=retained?c.seq.at(-1)-c.seq[0]+1-retained:0;
    const matched=!!(reference&&c&&reference.seq.length===retained&&c.seq.every((n,i)=>
      n===reference.seq[i]&&c.rows[i]===reference.rows[i]&&c.pos[i]===reference.pos[i]));
    const shapes=c?shapesOf(c,prompt??part.options?.promptTokens):[];
    const complete=table==='present'&&part.status==='ok'&&!omitted&&!gaps&&matched&&part.gpus.length>0;
    const cards=part.gpus.map((g,k)=>{
      const split=!!g.moved||part.gpus.some(owner=>owner.moved?.to===g.index);
      const groups=g.layers>0&&(g.firstLayer==null||g.lastLayer==null||g.lastLayer-g.firstLayer+1===g.layers)?g.layers:null;
      const widths=shapes.map(({phase,rows,indices})=>{
        const read=key=>{
          const column=c?.[key+k+'Ms'];
          return indices.map(i=>column?.[i]).filter(n=>Number.isFinite(n)&&n>=0);
        };
        const samples=read('service'),gpu=read('gpu'),queue=read('queue');
        const absent=indices.length-samples.length;
        return {phase,rows,batches:indices.length,samples:samples.length,absent,serviceMs:timings(samples),
          gpuSamples:gpu.length,gpuMs:timings(gpu),queueSamples:queue.length,queueMs:timings(queue),
          msPerGroup:complete&&groups&&!split&&!absent?timings(samples,groups):null};
      });
      return {worker:g.index,backend:g.backend,arch:g.arch,path:g.path,firstLayer:g.firstLayer,lastLayer:g.lastLayer,groups,split,widths};
    });
    return {site:part.site,status:part.status,table,retained,omitted,gaps,matched,cards,
      partial:!complete||cards.some(g=>g.widths.some(w=>w.absent))};
  });
  return {profile,status,missingSites:missing.map(m=>m.site),sites:summaries,
    partial:status!=='ok'||missing.length>0||summaries.some(s=>s.partial)};
}

const format=t=>t?[t.mean,t.p50,t.p95].map(n=>n.toFixed(3)).join('/'):'-';
export function renderService(report) {
  const lines=[(report.profile??'unknown')+'  '+report.status+(report.partial?'  partial':''),
    'Worker service includes the local pipe. Values are milliseconds (mean/p50/p95).'];
  if(report.missingSites.length) lines.push('Missing sites  '+report.missingSites.join(', '));
  for(const s of report.sites) {
    lines.push('Site '+s.site+'  '+s.status+(s.partial?'  partial':'')+'  batches '+s.table+'  retained '+s.retained+
      '  omitted '+s.omitted+'  gaps '+s.gaps+(s.matched?'':'  unmatched with coordinator'));
    for(const g of s.cards) {
      lines.push('  Worker '+g.worker+'  '+[g.backend,g.arch,g.path].filter(Boolean).join(' ')+
        '  groups '+(g.groups??'?')+(g.firstLayer!=null&&g.lastLayer!=null?'  layers '+g.firstLayer+'-'+g.lastLayer:'')+
        (g.split?'  split':''));
      for(const w of g.widths) lines.push('    '+w.phase+'  rows '+w.rows+'  samples '+w.samples+'/'+w.batches+
        '  service '+format(w.serviceMs)+'  per group '+format(w.msPerGroup)+
        '  GPU '+format(w.gpuMs)+' ('+w.gpuSamples+'/'+w.batches+')  queue '+format(w.queueMs)+' ('+w.queueSamples+'/'+w.batches+')');
    }
  }
  return lines.join('\n');
}

if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url) {
  const usage='node tools/expert-service.mjs [--json] REPORT.json [MORE.json ...]';
  try {
    const {values,positionals}=parseArgs({allowPositionals:true,options:{json:{type:'boolean'},help:{type:'boolean'}}});
    if(values.help) console.log(usage);
    else {
      if(!positionals.length) throw Error();
      const reports=[];
      for(const file of positionals) reports.push(summarizeService(await loadReport(file)));
      console.log(values.json?JSON.stringify(reports,null,2):reports.map(renderService).join('\n\n'));
    }
  } catch {
    console.error('Could not read run reports. Check files and options.\n'+usage);
    process.exitCode=1;
  }
}
