import { nano } from '../tools/nano.mjs';
import { startWorker } from './devices.mjs';

function matrixVector(w, x, rows) {
  if (w.length!==rows*x.length) throw Error('Unexpected matrix shape');
  const y=new Float32Array(rows);
  for (let i=0, offset=0; i<rows; i++) {
    let s=0;
    for (let j=0; j<x.length; j++) s+=w[offset++]*x[j];
    y[i]=s;
  }
  return y;
}

export function referenceExpert({w1,w2},x) {
  const h=matrixVector(w1,x,nano.expertHidden);
  for (let i=0;i<h.length;i++) h[i]=Math.max(0,16*Math.tanh(h[i]/16))**2;
  return matrixVector(w2,h,nano.latent);
}

export function compare(actual,reference,abs=1e-4,rel=1e-3) {
  if (!actual.length || actual.length!==reference.length) throw Error('Comparison shape mismatch');
  let maxAbs=0, sumSquare=0, bad=0;
  for (let i=0; i<actual.length; i++) {
    const diff=Math.abs(actual[i]-reference[i]);
    if (!Number.isFinite(diff)) throw Error('Non-finite result');
    maxAbs=Math.max(maxAbs,diff);
    sumSquare+=diff*diff;
    if (diff>abs+rel*Math.abs(reference[i])) bad++;
  }
  return {maxAbs,rmse:Math.sqrt(sumSquare/actual.length),bad};
}

export function partition(ids, devices) {
  if (!devices.length || new Set(ids).size!==ids.length || ids.length<devices.length)
    throw Error('Incomplete or ambiguous assignment');
  return devices.map((device,i)=>({device,ids:ids.filter((_,j)=>j%devices.length===i)}));
}

// Resolve every selected expert exactly once. Accumulate in router order, never
// arrival order. The runtime never fills a missing response with a zero or CPU retry.
export function gather({ids,weights}, replies) {
  const byId=new Map(replies.map(r=>[r.id,r]));
  if (ids.length!==nano.topK || new Set(ids).size!==nano.topK ||
      weights.length!==ids.length || replies.length!==ids.length || byId.size!==ids.length)
    throw Error('Incomplete or duplicate dispatch');
  const sum=new Float64Array(nano.latent);
  for(const [rank,id] of ids.entries()) {
    const y=byId.get(id)?.values;
    if (!(y instanceof Float32Array) || y.length!==nano.latent || !y.every(Number.isFinite) ||
        !Number.isFinite(weights[rank]) || weights[rank]<0) throw Error('Invalid contribution');
    for(let i=0;i<y.length;i++) sum[i]+=weights[rank]*y[i];
  }
  return Float32Array.from(sum);
}

export async function prepare(bank,devices,shortcut,create=startWorker) {
  // A single resident routing set. A different set requires explicit re-admission.
  const {ids}=await bank.route(shortcut);
  const groups=partition(ids,devices);
  async function close(){await Promise.all(groups.map(g=>g.worker?.close()));}
  try {
    for (const group of groups) {
      group.experts=[];
      for(const id of group.ids) {
        const e=await bank.load(id);
        if (e.id!==id || e.layer!==bank.layer) throw Error('Wrong weights for route');
        group.experts.push(e);
      }
      if (group.device.backend!=='cpu') {
        group.worker=create(group.device);
        await group.worker.load(group.experts);
      }
    }
  } catch (e) {await close();throw e;}
  let busy=false, closed=false;
  async function forward({shortcut:row=shortcut,ffnInput,oracle=false}={}) {
    if(busy || closed) throw Error('Session busy or closed');
    busy=true;
    try {
      const start=performance.now();
      const route=await bank.route(row);
      if (route.ids.length!==ids.length || route.ids.some(id=>!ids.includes(id))) throw Error('Unreserved expert');
      const routed=performance.now();
      const pending=groups.map(async group=>{
        const replies=[];
        for (const [slot,e] of group.experts.entries()) {
          const reply=(oracle || !group.worker)
            ? {values:referenceExpert(e,route.input),deviceMs:null}
            : await group.worker.run(slot,route.input);
          if (group.worker && !oracle && (!Number.isFinite(reply.deviceMs) || reply.deviceMs<0))
            throw Error('Invalid GPU timer');
          replies.push({...reply,id:e.id});
        }
        return replies;
      });
      const sets=await Promise.all(pending);
      const computed=performance.now();
      const replies=sets.flat();
      const latent=gather(route,replies);
      const projected=await bank.finish(latent);
      const shared=await bank.shared(ffnInput);
      if (projected.length!==nano.width || shared.length!==nano.width) throw Error('Invalid branch width');
      const values=projected.map((v,i)=>v+shared[i]);
      if (!values.every(Number.isFinite)) throw Error('Invalid combined output');
      const end=performance.now();
      const contributions=groups.map(({device,ids},i)=>({
        vendor:oracle?'cpu':device.vendor, backend:oracle?'cpu':device.backend,
        adapter:oracle?'reference':device.name, index:oracle?0:device.index,
        consumedExperts:ids.length,
        measuredGpuMs:sets[i].every(r=>r.deviceMs>0) ? sets[i].reduce((v,r)=>v+r.deviceMs,0) : null
      }));
      return {values,replies,contributions,wallMs:end-start,routerMs:routed-start,
        expertWallMs:computed-routed,combineAndSharedMs:end-computed};
    } catch (e) {
      closed=true;
      await close();
      throw e;
    } finally {busy=false;}
  }
  return {forward,async close(){closed=true;await close();}};
}
