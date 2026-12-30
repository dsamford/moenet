// Offline join of a single Windows request with one Linux route's stderr.
// All time differences are computed at the originating host. No NTP needed.
import {readFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import {parseArgs} from 'node:util';
import {maxCards} from '../runtime/wan/layer-files.mjs';
import {maxGpuDraft} from '../runtime/wan/context.mjs';
import {finishLedger} from '../runtime/wan/network.mjs';
import {phaseFormats,wireSize} from '../runtime/wan/link-format.mjs';
import {summarizeWanCosts} from '../runtime/wan/wan-marginal.mjs';

function check(ok,message) {
  if(!ok) throw Error(message);
}

const ms=n=>Number.isFinite(n)&&n>=0;
const round=n=>Number(n.toFixed(3));
const sum=values=>values.reduce((s,x)=>s+x,0);
function stats(values) {
  const sorted=values.sort((a,b)=>a-b);
  return {mean:round(sum(values)/values.length),
    p50:Number(((sorted[(values.length-1)>>1]+sorted[values.length>>1])/2).toFixed(4)),
    p95:sorted[Math.ceil(.95*values.length)-1]};
}

function logs(text,windows) {
  const records=new Map(),segments=new Map(),ids=new Set();
  const prefix=windows?'MOENET_GPU_EXCHANGE ':'MOENET_GPU_REMOTE ';
  for(const line of text.split(/\r?\n/)) {
    if(line.startsWith('MOENET_GPU_TIMING_ID ')) {
      const id=line.slice('MOENET_GPU_TIMING_ID '.length);
      check(/^[a-f0-9]{32}$/.test(id),'Invalid timing session ID');
      ids.add(id);
    } else if(line.startsWith(prefix)) {
      const item=JSON.parse(line.slice(prefix.length));
      check(Number.isSafeInteger(item.seq)&&item.seq>0&&!records.has(item.seq),
        'Invalid or duplicate timing sequence. Supply one route per log');
      records.set(item.seq,item);
    } else if(!windows&&/^W\d+ MOENET_GPU_SEGMENT /.test(line)) {
      const match=/^W([1-9]\d*) MOENET_GPU_SEGMENT (\d+) (\d+) (\d+) ([0-9]+(?:\.\d+)?)$/.exec(line);
      check(match,'Invalid Linux native timing line');
      const [index,seq,pos,rows,nativeMs]=match.slice(1).map(Number);
      check(index<2*maxCards&&Number.isSafeInteger(seq)&&seq>0,'Invalid Linux worker or sequence');
      const key=index+'/'+seq;
      check(!segments.has(key)&&ms(nativeMs),'Invalid or duplicate Linux segment '+key);
      segments.set(key,{index,seq,pos,rows,nativeMs});
    }
  }
  check(ids.size<=1,'Multiple GPU routes in log. Select one route');
  return {records,segments,id:[...ids][0]};
}

function summarize(frames,devices,detailed) {
  if(!frames.length) return null;
  const series=f=>stats(frames.map(f));
  const metrics=keys=>Object.fromEntries(keys.map(key=>[key,series(f=>f[key])]));
  return {
    count:frames.length,...(frames[0].replyBytes===frames[0].bytes?
      {bytesEachWay:sum(frames.map(f=>f.bytes))}:
      {requestBytes:sum(frames.map(f=>f.bytes)),replyBytes:sum(frames.map(f=>f.replyBytes))}),
    ...metrics(['wanAndRemoteMs','nativeMs',...(detailed?
      ['remoteMs','queueMs','replyQueueMs','ipcAndHostMs','transportResidualMs']:['transportQueueAndHostMs'])]),
    workers:devices.map(({index,device},i)=>({index,device,nativeMs:series(f=>f.workers[i].nativeMs),
      ...(detailed&&{queueMs:series(f=>f.workers[i].queueMs),serviceMs:series(f=>f.workers[i].serviceMs)})}))
  };
}

// Reuse the execution ledger to account for every transmitted batch,
// including rejected chains. Such batches have no corresponding step.
function aheadBatches(report,selected,prefill) {
  const {sendAhead,steps}=report;
  const used=new Map();
  let abandoned=sendAhead.discarded;
  for(const step of steps) {
    check(Number.isSafeInteger(step.batch)&&step.batch>prefill&&step.batch<=selected.length&&
      Number.isSafeInteger(step.rows)&&step.rows>0&&step.rows<=maxGpuDraft+1&&
      Number.isSafeInteger(step.discarded)&&step.discarded>=0&&step.discarded<=3&&
      Number.isSafeInteger(step.committed)&&step.committed>0&&step.committed<=step.rows&&
      Array.isArray(step.proposals)&&[step.rows-1,step.rows].includes(step.proposals.length),
      'Invalid send-ahead step');
    abandoned-=step.discarded;
    used.set(step.batch,step);
  }
  check(abandoned>=0&&abandoned<=3&&used.size===steps.length&&sendAhead.used===steps.length,
    'Invalid send-ahead counts');
  const ledger=finishLedger({profile:{},calls:selected.length,workers:report.coverage.filter(w=>w.site==='linux'),
    prefillCalls:0,decodeCalls:0,groupRows:selected.map(f=>f.rows),groupPositions:selected.map(f=>f.pos)},
    {...report,abandoned},1,true);
  check(ledger.discardedRows===sendAhead.discardedRows,'Invalid send-ahead discarded rows');
  return used;
}

export function gpuTelemetry(report,windowsLog,linuxLog,{frames=false}={}) {
  const win=logs(windowsLog,true);
  // The same resident TLS connection can contain multiple native routes.
  // Sequence numbers restart on reload. Select by the negotiated nonce.
  const parts=linuxLog.split(/(?=^MOENET_GPU_TIMING_ID )/m);
  const sessions=parts.filter(p=>p.startsWith('MOENET_GPU_TIMING_ID '));
  if(sessions.length>1) {
    const matching=sessions.filter(p=>p.split(/\r?\n/,1)[0]==='MOENET_GPU_TIMING_ID '+win.id);
    check(win.id&&matching.length===1,'Expected one matching Linux timing session');
    linuxLog=matching[0];
  }
  const linux=logs(linuxLog,false);
  const paired=Boolean(win.id&&linux.id),detailed=linux.records.size>0;
  if(paired) check(win.id===linux.id,'Windows and Linux timing sessions differ');
  const {promptTokens,prefillRows,steps,coverage,returnMode='full'}=report,formats=phaseFormats(report.linkFormat);
  check(['full','head'].includes(returnMode),'Unknown GPU return mode');
  const returnHead=returnMode==='head';
  check(report.strictGpu&&Number.isSafeInteger(promptTokens)&&promptTokens>0&&[8,16].includes(prefillRows)&&
    Array.isArray(steps)&&Array.isArray(coverage),'Expected a strict GPU inference report');
  // Positions in a timing part are local slots. Indices in coverage
  // and stderr are global, starting after the last Windows card.
  // Older Linux-only coverage omits the single coordinator entry.
  const local=coverage.filter(x=>x.site==='windows'),offset=local.length||1;
  const devices=coverage.filter(x=>x.site==='linux');
  const discarded=report.sendAhead?report.sendAhead.discarded:0;
  check(Number.isSafeInteger(discarded)&&discarded>=0&&discarded<=steps.length*3,'Invalid send-ahead batch count');
  const prefill=Math.ceil(promptTokens/prefillRows),count=prefill+steps.length+discarded;
  check(local.length<=maxCards&&local.every((d,i)=>d.index===i&&d.calls===count),
    'Windows worker count or calls disagree with report');
  check(devices.length>=1&&devices.length<=maxCards&&devices.every((d,i)=>d.index===i+offset&&d.calls===count),
    'Linux worker count or calls disagree with report');
  const skip=win.records.size-count;
  check(skip===0||(skip>0&&skip===report.timings?.startupBatches),
    'Expected Windows exchange lines from one measured request');
  const selected=[...win.records.values()].slice(skip);
  const first=selected[0].seq,last=selected.at(-1).seq;
  const ahead=report.sendAhead?aheadBatches(report,selected,prefill):null;
  for(const {index,seq} of linux.segments.values())
    if(seq>=first&&seq<=last) check(index>=offset&&index<offset+devices.length,'Unexpected extra Linux worker');
  const rows=selected.map((exchange,i)=>{
    const {seq,pos,rows,bytes,replyBytes,writeMs,replyMs}=exchange;
    const step=ahead?ahead.get(i+1):steps[i-prefill];
    const dropped=ahead&&i>=prefill&&!step;
    const position=i<prefill?i*prefillRows:dropped?pos:step.position;
    const width=i<prefill?Math.min(prefillRows,promptTokens-position):ahead?step?.rows??rows:1+step.proposals.length;
    if(dropped) check(Number.isSafeInteger(rows)&&rows>0&&rows<=maxGpuDraft,'Invalid discarded batch width');
    const same=f=>f?.pos===pos&&f.rows===rows;
    const linkFormat=position<promptTokens?formats.prefill:formats.decode;
    check(seq===selected[0].seq+i&&pos===position&&rows===width&&bytes===wireSize(rows,false,linkFormat)&&
      wireSize(rows,returnHead,linkFormat)===replyBytes&&ms(writeMs)&&ms(replyMs),'Windows sequence or frame disagrees with report at '+seq);
    const detail=linux.records.get(seq);
    if(detailed) check(same(detail)&&ms(detail.remoteMs)&&ms(detail.replyQueueMs)&&
      Array.isArray(detail.workers)&&detail.workers.length===devices.length,'Missing or invalid Linux supervisor timing at '+seq);
    const workers=devices.map(({index},j)=>{
      const native=linux.segments.get(index+'/'+seq);
      check(same(native),'Missing or mismatched Linux W'+index+' segment at '+seq);
      const worker={index,nativeMs:native.nativeMs};
      if(detailed) {
        const metric=detail.workers[j];
        check(metric?.index===index&&ms(metric.queueMs)&&ms(metric.serviceMs)&&
          metric.serviceMs+.002>=worker.nativeMs,'Invalid Linux worker timing at '+seq);
        Object.assign(worker,{queueMs:metric.queueMs,serviceMs:metric.serviceMs});
      }
      return worker;
    });
    const nativeMs=round(sum(workers.map(w=>w.nativeMs)));
    const wanAndRemoteMs=round(writeMs+replyMs);
    const frame={seq,pos,rows,bytes,replyBytes,workers,nativeMs,wanAndRemoteMs};
    if(ahead&&i>=prefill) frame.discarded=dropped;
    if(detailed) {
      const {remoteMs,replyQueueMs}=detail;
      const queueMs=round(sum(workers.map(w=>w.queueMs))+replyQueueMs);
      const serviceMs=sum(workers.map(w=>w.serviceMs));
      // Each worker contributes two independently rounded times. Add
      // half a microsecond each for the reply queue and remote total.
      const tolerance=Math.max(.004,(workers.length+1)*.001+1e-9);
      check(Math.abs(queueMs+serviceMs-remoteMs)<tolerance,'Linux stage totals disagree at '+seq);
      Object.assign(frame,{remoteMs,queueMs,replyQueueMs,ipcAndHostMs:round(serviceMs-nativeMs),
        transportResidualMs:round(wanAndRemoteMs-remoteMs)});
    } else frame.transportQueueAndHostMs=round(wanAndRemoteMs-nativeMs);
    check(wanAndRemoteMs+.005>=(detailed?detail.remoteMs:nativeMs),
      'Linux timing exceeds Windows exchange at '+seq);
    return frame;
  });
  const decode=rows.slice(prefill);
  const timed=!ahead&&steps.length&&steps.every(s=>['ms','draftMs','targetMs','accepted','committed']
    .every(key=>s[key]!==undefined));
  const reduce=items=>summarize(items,devices,detailed);
  const retained=ahead?steps.map(s=>rows[s.batch-1]):decode;
  const proposals=steps.map(s=>s.proposals.length);
  return {
    kind:'moenet-gpu-telemetry-v1',sessionIdMatched:paired,detailed,
    sequence:[selected[0].seq,selected.at(-1).seq],
    prefill:reduce(rows.slice(0,prefill)),decode:reduce(decode),
    ...(ahead&&{discarded:reduce(decode.filter(f=>f.discarded))}),
    byProposals:Object.fromEntries([...new Set(proposals)].map(n=>
      [n,reduce(retained.filter((_,i)=>proposals[i]===n))])),
    ...(timed&&{marginalCosts:summarizeWanCosts(steps,decode,returnHead,formats.decode)}),
    ...(frames&&{frames:rows})
  };
}

if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url) {
  const {values:v}=parseArgs({options:{report:{type:'string'},windows:{type:'string'},
    linux:{type:'string'},run:{type:'string'},frames:{type:'boolean'}}});
  check(v.report&&(v.run?!v.windows&&!v.linux:v.windows&&v.linux),
    'Usage: node tools/gpu-telemetry.mjs --report inference.json (--run run-report.json | --windows request.log --linux worker.log) [--frames]');
  const report=await readFile(v.report,'utf8');
  let windows,linux;
  // A run report holds the same timings as both logs.
  if(v.run) {
    const {loadReport,timingLines}=await import('./gpu-report.mjs');
    ({windows,linux}=timingLines(await loadReport(v.run)));
  } else [windows,linux]=await Promise.all([v.windows,v.linux].map(path=>readFile(path,'utf8')));
  console.log(JSON.stringify(gpuTelemetry(JSON.parse(report),windows,linux,v),null,2));
}
