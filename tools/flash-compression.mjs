// Offline only. Use the same frames as serveFlashHop, including the tail reply.
import {performance} from 'node:perf_hooks';
import {pathToFileURL} from 'node:url';
import {parseArgs} from 'node:util';
import {flashCodec} from '../runtime/wan/flash-codec.mjs';
import {flashGeometry} from '../runtime/wan/flash-model.mjs';
import {openHeader} from '../runtime/wan/link-format.mjs';
import {loadReport} from './gpu-report.mjs';

const rates=[10,25,35,50,100,250,1000,8000];
const formats=['float32','bf16','int8'];
const values=b=>new Float32Array(b.buffer,b.byteOffset+16,(b.length-16)/4);

function input(rows,tail) {
  const frame=Buffer.alloc(flashCodec.wireSize(rows,tail,'float32'));
  frame.write('MSG1');
  frame.writeUInt32LE(1,4);
  frame.writeUInt32LE(3,8);
  frame.writeUInt32LE(rows,12);
  // Repeatable centered values with occasional larger magnitudes. No model data.
  const x=values(frame);
  let seed=42;
  for(let i=0;i<x.length;i++) {
    seed=(Math.imul(seed,1664525)+1013904223)>>>0;
    x[i]=(seed/2**31-1)*(i%127===0?8:1);
  }
  return frame;
}

function measure(frame,rows,tail,format,samples) {
  const pack=[],unpack=[];
  let wire,decoded;
  for(let i=-5;i<samples;i++) {
    const start=performance.now();
    wire=flashCodec.packFrame(frame,rows,tail,format);
    const packed=performance.now();
    const header=openHeader(wire.subarray(0,16)),body=wire.subarray(16);
    if(header.format!==format||!header.head.equals(frame.subarray(0,16))) throw Error('Wrong Flash header');
    const read=performance.now();
    decoded=flashCodec.unpackFrame(header.head,body,rows,tail,format);
    const end=performance.now();
    if(i>=0) {pack.push(packed-start);unpack.push(end-read);}
  }
  const x=values(frame),y=values(decoded);
  let maxAbs=0,squared=0,norm=0;
  for(let i=0;i<x.length;i++) {
    const d=x[i]-y[i];
    maxAbs=Math.max(maxAbs,Math.abs(d));
    squared+=d*d;
    norm+=x[i]*x[i];
  }
  const median=a=>a.sort((a,b)=>a-b)[samples>>1];
  return {format,bytes:wire.length,packMs:median(pack),unpackMs:median(unpack),maxAbs,relativeL2:Math.sqrt(squared/norm)};
}

export function benchmark(samples=21) {
  if(!Number.isInteger(samples)||samples<1||samples>501||samples%2===0) throw Error('Use an odd sample count from 1 to 501');
  return [false,true].flatMap(tail=>[8,4].map(rows=>{
    const frame=input(rows,tail);
    return {phase:rows===8?'prefill':'decode',rows,tail,streams:tail?1:flashGeometry.streams,
      codecs:formats.map(format=>measure(frame,rows,tail,format,samples))};
  }));
}

// A uniform format on a relay is forwarded unchanged. Both legs serialize the
// frame, but only the original sender and the final recipient run the codec.
export function estimate(shape,mbps) {
  if(!mbps.length||mbps.some(v=>!Number.isFinite(v)||v<=0)) return null;
  const options=shape.codecs.map(({format,bytes,packMs,unpackMs})=>{
    const times=mbps.map(rate=>bytes*8/(1000*rate));
    const serialMs=times.reduce((n,x)=>n+x,0);
    return {format,serialMs,rowsPerSecond:1000*shape.rows/Math.max(...times),cpuMs:packMs+unpackMs};
  });
  const base=options[0];
  for(const row of options) {
    row.wireSavedMs=base.serialMs-row.serialMs;
    row.netSavedMs=row.wireSavedMs-(row.cpuMs-base.cpuMs);
  }
  const best=options.reduce((a,b)=>b.netSavedMs>a.netSavedMs?b:a);
  return {options,trial:best.format,netSavedMs:best.netSavedMs};
}

// Only one endpoint of a coordinator connection probes the wire. Reverse
// the coordinator's measurement for replies. Peer reports mirror the probe.
function leg(find,from,to) {
  const tx=find(from,to),rx=find(to,from);
  if(tx?.standby||rx?.standby||!(tx?.sentBytes>0)||tx.sentBytes!==rx?.receivedBytes||
     tx.format!==rx.format||!formats.includes(tx.format))
    throw Error('Missing or inconsistent Flash activation counters for '+from+'->'+to);
  const sample=start=>{
    const a=start?tx.startup:tx,b=start?rx.startup:rx;
    const rate=a?.upMbps??b?.downMbps;
    return rate>0?rate:null;
  };
  const startupMbps=sample(true),endMbps=sample(false);
  return {from,to,format:tx.format,sentBytes:tx.sentBytes,startupMbps,endMbps,
    startupBatchBytes:tx.startup?.batchBytes??rx.startup?.batchBytes??null,
    endBatchBytes:tx.batchBytes??rx.batchBytes??null,
    startupRttMs:tx.rttMs?.start?.p50??rx.rttMs?.start?.p50??null,
    endRttMs:tx.rttMs?.end?.p50??rx.rttMs?.end?.p50??null,
    estimateMbps:startupMbps&&endMbps?Math.min(startupMbps,endMbps):startupMbps??endMbps};
}

export function route(report,shapes) {
  const {sites,links}=report;
  if(!report.complete||sites.length!==4||sites.some(s=>s.status!=='ok'||s.options?.profile!=='flash-mxfp4'))
    throw Error('Expected a complete successful four-site Flash run report');
  const find=(from,to)=>links.find(l=>l.from===from&&l.to===to);
  const hops=[];
  for(let from=0;from<4;from++) {
    const to=(from+1)%4,tail=to===0;
    const path=tail?'tail':from===0?'input':find(from,to)?.path;
    if(!path) throw Error('Missing Flash worker boundary');
    const legs=path==='relay'?[leg(find,from,0),leg(find,0,to)]:[leg(find,from,to)];
    const estimates=shapes.filter(s=>s.tail===tail).map(shape=>({
      phase:shape.phase,
      startup:estimate(shape,legs.map(l=>l.startupMbps)),
      end:estimate(shape,legs.map(l=>l.endMbps)),
      advisory:estimate(shape,legs.map(l=>l.estimateMbps))
    }));
    hops.push({from,to,path,legs,estimates});
  }
  const active=hops.flatMap(h=>h.legs);
  if(links.some(l=>l.sentBytes>0&&!active.some(a=>a.from===l.from&&a.to===l.to)))
    throw Error('Unexpected Flash activation traffic');
  return {sentBytes:active.reduce((sum,l)=>sum+l.sentBytes,0),hops};
}

const ms=x=>x.toFixed(3);
function render({shapes,runs,samples,width}) {
  const lines=[
    'Flash offline CPU benchmark, width '+width+', '+samples+' samples after warmup',
    'Synthetic round-trip error only. No model quality or WAN test.',
    'Frame      rows streams format   bytes  pack ms unpack ms  relative L2  max abs'
  ];
  for(const s of shapes) for(const c of s.codecs)
    lines.push([s.phase.padEnd(10),String(s.rows).padEnd(4),String(s.streams).padEnd(7),c.format.padEnd(7),
      String(c.bytes).padStart(6),ms(c.packMs).padStart(8),ms(c.unpackMs).padStart(9),
      c.relativeL2.toExponential(3).padStart(12),c.maxAbs.toExponential(3)].join(' '));
  lines.push('','Single-link serialization ms / wire ceiling in rows/s. Trial savings vs float32 include CPU.',
    'No format changes applied. Verify lossy candidates against model output.',
    'Frame               Mbps        float32           bf16           int8   Trial    net ms saved');
  for(const s of shapes) for(const point of s.sweep) {
    const label=s.phase+(s.tail?' tail':' residual');
    lines.push([label.padEnd(17),String(point.mbps).padStart(6),...point.options.map(c=>
      (ms(c.serialMs)+'/'+Math.round(c.rowsPerSecond)).padStart(14)), ' ',point.trial.padEnd(7),
      ms(point.netSavedMs).padStart(12)].join(' '));
  }
  if(runs.length) lines.push('','Directional probe Mbps (startup/end), approximate. Missing readings shown as -.',
    'Trial per boundary at the lower available rate per leg, including local CPU cost.');
  for(const [i,run] of runs.entries()) {
    lines.push('Report '+(i+1)+', '+run.sentBytes+' activation bytes across physical links');
    for(const h of run.hops) {
      const legs=h.legs.map(l=>l.from+'->'+l.to+' '+l.format+' '+(l.startupMbps??'-')+'/'+(l.endMbps??'-'));
      const advice=h.estimates.map(({phase,advisory:a})=>phase+' '+(a?a.trial+' saves '+ms(a.netSavedMs)+' ms':'unknown'));
      lines.push('  '+h.path+' '+legs.join(', ')+' | '+advice.join(', '));
    }
  }
  return lines.join('\n');
}

export async function compressionMain(args) {
  const {values,positionals}=parseArgs({args,allowPositionals:true,options:{
    samples:{type:'string'},json:{type:'boolean'},help:{type:'boolean'}}});
  if(values.help) return 'node tools/flash-compression.mjs [--samples 21] [--json] [SHARED_RUN.json ...]';
  const samples=Number(values.samples??21),shapes=benchmark(samples),runs=[];
  for(const shape of shapes) shape.sweep=rates.map(mbps=>({mbps,...estimate(shape,[mbps])}));
  for(const path of positionals) runs.push(route(await loadReport(path),shapes));
  const result={width:flashGeometry.width,samples,shapes,runs};
  return values.json?JSON.stringify(result,null,2):render(result);
}

if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url)
  compressionMain(process.argv.slice(2)).then(console.log).catch(error=>{console.error(error.message);process.exitCode=1;});
