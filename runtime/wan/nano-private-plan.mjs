// Checks a finished Nano layout with private expert sets, for a coordinator and one
// other machine. Nothing is searched or replaced. The receiving host checks its own
// part again in nano-split.mjs, against its own cards and limits.
import {readFileSync} from 'node:fs';
import {gpuPlan} from '../../tools/gpu-plan.mjs';
import {runtimeReserve} from './gpu-cards.mjs';
import {kernelPolicy,poolPair} from './expert-pool.mjs';
import {validatePrivateRoute} from './private-experts.mjs';
import {nanoExpertBytes,nanoIpcBytes,nanoMargin} from './nano-split.mjs';

const same=(a,b)=>a.length===b.length&&a.every((v,i)=>v===b[i]);

// The route file of the coordinator. It holds digests, never numbers.
export function loadPrivateNano(file,model) {
  if(file===undefined) return;
  let route;
  try {route=JSON.parse(readFileSync(file,'utf8'));} catch(e) {throw Error('Cannot read --private-experts. '+(e.code??'It is not valid JSON'));}
  validatePrivateRoute(route,'nano',model.sha256);
  const sites=[...new Set(route.layers.map(([id])=>id.split('/')[0]))];
  if(sites.length!==2||sites[0]!=='coordinator'||!/^[a-f0-9]{16}$/.test(sites[1]))
    throw Error('A private Nano route needs "coordinator", then one worker by its 16-character code');
  return {route,worker:sites[1]};
}

export function planPrivateNano({route,worker},id,{tokens,profile,devices,outputCap,rows,draftMode,returnHead=false,layers}) {
  if(id!==worker) throw Error('The private expert route is for machine '+worker+', not '+id);
  if(!layers) throw Error('A private expert route needs one file per layer on both sites');
  const local=layers.localCards,name=(d,i)=>(i<local?'coordinator':id)+'/'+d.id,layerCounts=route.layers.map(l=>l[1]);
  if(!same(devices.map(name),route.layers.map(l=>l[0]))) throw Error('The private expert route names other cards than '+devices.map(name).join(', '));
  const mine=layerCounts.slice(0,local).reduce((a,b)=>a+b,0);
  if(mine<(layers.remoteFrom??0)||mine>(layers.localTo??Infinity)) throw Error('A site lacks layer files for the private expert route');
  const {sites}=gpuPlan(tokens,devices.length-local,profile,layerCounts,outputCap,rows,draftMode,returnHead,devices.map(d=>runtimeReserve(d.worker)),undefined,layers);
  const budgets=[...sites.windows.gpus,...sites.linux.gpus];
  const cards=devices.map((d,i)=>{
    const {freeBytes,vramLimitBytes,worker:w,layerMs}=d,{estimatedVramBytes}=budgets[i];
    if(!Number.isSafeInteger(freeBytes)||freeBytes<0||(vramLimitBytes!==undefined&&(!Number.isSafeInteger(vramLimitBytes)||vramLimitBytes<=0)))
      throw Error('Invalid memory of '+name(d,i));
    const budgetBytes=Math.min(freeBytes,vramLimitBytes??freeBytes);
    return {id:d.id,...(w&&{worker:w}),freeBytes,vramLimitBytes,layerMs,budgetBytes,estimatedVramBytes,spareBytes:budgetBytes-estimatedVramBytes,
      stageMs:layerMs===undefined?null:layerMs*layerCounts[i]};
  });
  const at=new Map(devices.map((d,i)=>[name(d,i),i])),pairs=new Set();
  const expertMoves=route.moves.map(({site,from,to,layer,experts,set})=>{
    const [a,b]=[from,to].map(v=>at.get(site+'/'+v)),bytes=experts*nanoExpertBytes,pair=a+' '+b;
    if(devices[a].nanoSplit!==true||devices[b].nanoSplit!==true||!poolPair(cards[a].worker,cards[b].worker))
      throw Error('A private expert set needs native INT8 pools on '+site+'/'+from+' and '+site+'/'+to+', with MOENET_EXPERT_OVERLAP=1');
    const mixed=kernelPolicy(cards[a].worker,cards[b].worker,route.inexact);
    for(const [c,delta] of [[cards[a],-bytes],[cards[b],bytes]]) {
      const ipc=pairs.has(pair)?0:nanoIpcBytes;
      c.ipcBytes=(c.ipcBytes??0)+ipc;
      c.estimatedVramBytes+=delta+ipc;
      c.spareBytes-=delta+ipc;
    }
    pairs.add(pair);
    return {site:site==='coordinator'?site:'remote',from,to,layer,experts,bytes,set,...mixed};
  });
  for(const [i,c] of cards.entries()) {
    const lack=(c.ipcBytes?nanoMargin:0)-c.spareBytes;
    if(lack>0) throw Error('Insufficient GPU memory for the private expert route. '+name(c,i)+' lacks '+lack+' bytes');
  }
  return {layerCounts,devices:cards,expertMoves,policy:'private-experts',bottleneckMs:null,linuxBottleneckMs:null};
}
