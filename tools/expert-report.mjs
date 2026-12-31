// Private coordinator supplement to a completed run. Ordinary reports still
// go to every site. Only explicitly opted-in sites send their stream totals.
import {open,mkdir,link,unlink,writeFile} from 'node:fs/promises';
import {basename,dirname,join} from 'node:path';
import {randomUUID} from 'node:crypto';
import {setTimeout as sleep} from 'node:timers/promises';
import {extractExpertTotals,validateExpertTotals,summarizeExpertTotals,renderExpertTotals} from './expert-totals.mjs';
import {routed} from '../runtime/wan/network.mjs';
import {sharesCounts} from '../runtime/wan/private-experts.mjs';
import {flashRouted} from '../runtime/wan/flash-model.mjs';

const kind='moenet-expert-report-v1';
const modelOf=part=>part.options?.profile==='flash-mxfp4'?'flash':'nano';
// A machine with a private expert list also needs MOENET_EXPERT_SHARE_PRIVATE=1.
export const shareExpertCounts=(env=process.env)=>!!env.MOENET_EXPERT_PROFILE&&sharesCounts(env);

// An atomic rename can expose a previous snapshot. Never substitute the
// latest stream or use process totals for an absent per-request stream.
async function localJSON(path,maxBytes) {
  const file=await open(path,'r');
  try {
    const stat=await file.stat();
    if(!stat.isFile()||stat.size>maxBytes) throw Error('Invalid expert file size');
    const bytes=Buffer.alloc(stat.size);
    let offset=0;
    while(offset<bytes.length) {
      const {bytesRead}=await file.read(bytes,offset,bytes.length-offset,offset);
      if(!bytesRead) throw Error('Incomplete expert file');
      offset+=bytesRead;
    }
    return JSON.parse(bytes.toString('utf8'));
  } finally {await file.close();}
}

async function snapshot(source,model,until) {
  let latest=null;
  do {
    try {
      const profile=await localJSON(source.file,64*2**20);
      const found=extractExpertTotals(profile,source.stream);
      if(found) {
        latest=validateExpertTotals(found,model);
        if(profile.streams.find(s=>s.stream===source.stream).open===false) return latest;
      }
    } catch { /* No file yet, stale, unsupported or malformed. */ }
    if(performance.now()>=until) break;
    await sleep(Math.min(100,until-performance.now()));
  } while(performance.now()<until);
  return latest;
}

// Called only at a request boundary. One deadline for the whole site. A
// failed diagnostic cannot turn a valid inference result into a failure.
export async function finishExperts(sources,part,finalPosition,share,timeout=2400) {
  const until=performance.now()+timeout;
  const active=new Map();
  for(const [index,source] of sources) {
    try {
      source.finish?.({status:part.status,result:part.result,options:part.options,finalPosition});
      active.set(index,source);
    } catch { /* Never count a stream we could not close. */ }
  }
  if(!active.size||(!share&&part.role!=='coordinator')) return;
  let timer;
  try {
    const values=await Promise.race([
      Promise.all(part.gpus.map(async g=>{
        const source=active.get(g.index);
        if(!source) return null;
        const totals=await snapshot(source,modelOf(part),until);
        if(totals&&part.status!=='ok') totals.complete=false;
        return totals;
      })),
      new Promise(resolve=>{timer=setTimeout(resolve,timeout+125);})
    ]);
    if(values?.some(Boolean)) return values;
  } finally {clearTimeout(timer);}
}

// Only the per-worker part can contain this extension. Reject the extension
// as a unit on malformed input. The rest of the timing report stays valid.
export function cleanExpertSite(value,part) {
  if(!Array.isArray(value)||!value.length||value.length>flashRouted.length||value.length!==part.gpus.length) return;
  try {
    if(value.reduce((n,t)=>n+(t?.blocks?.length??0),0)>36*3) return;
    const model=modelOf(part),ids=model==='flash'?flashRouted:routed;
    const totals=value.map((x,i)=>{
      if(x===null) return null;
      const clean=validateExpertTotals(x,model);
      const {firstLayer:first,lastLayer:last}=part.gpus[i];
      if(first!=null||last!=null) {
        if(!Number.isInteger(first)||!Number.isInteger(last)||first<1||last<first||last>ids.length) return null;
        const assigned=new Set(ids.slice(first-1,last));
        for(const b of clean.blocks) if(!assigned.has(b.block)) return null;
        if(new Set(clean.blocks.map(b=>b.block)).size!==assigned.size) clean.complete=false;
      }
      return clean;
    });
    if(totals.some(Boolean)) return totals;
  } catch { /* Local or remote diagnostic rejected. */ }
}

export async function saveExperts(reportPath,report,local,received) {
  const model=modelOf(report.sites[0]);
  const workers=[];
  for(const part of report.sites) {
    const values=part.site===0?local:received.find(p=>p.site===part.site)?.expertTotals;
    const clean=modelOf(part)===model&&cleanExpertSite(values,part);
    if(!clean) {workers.push(...Array(Math.min(flashRouted.length,Math.max(1,part.gpus.length))).fill(null));continue;}
    workers.push(...clean);
  }
  if(!workers.some(Boolean)) return;
  for(const ignored of report.missing) workers.push(null);
  const payload=JSON.stringify({kind,model,ok:report.status==='ok'&&report.complete,workers});
  if(Buffer.byteLength(payload)>16*2**20) throw Error('Oversized expert totals');
  const path=expertPath(reportPath),dir=dirname(path);
  await mkdir(dir,{recursive:true,mode:0o700});
  const temp=join(dir,randomUUID()+'.tmp');
  await writeFile(temp,payload+'\n',{mode:0o600,flag:'wx'});
  try {await link(temp,path);}
  finally {await unlink(temp).catch(()=>{});}
}

const expertPath=file=>join(dirname(file),'experts',basename(file));
export async function expertsMain({file,json=false}) {
  let data;
  try {
    if(file) data=await localJSON(expertPath(file),16*2**20+1);
  } catch { /* The selected run itself must have a supplement. */ }
  if(!data) throw Error('No expert totals for this run. Use a coordinator report and enable profiling and sharing on the workers.');
  if(data.kind!==kind||typeof data.ok!=='boolean') throw Error('Invalid coordinator expert report');
  const summary=summarizeExpertTotals(data.workers,data.model);
  summary.complete&&=data.ok;
  return json?JSON.stringify(summary,null,2):renderExpertTotals(summary);
}
