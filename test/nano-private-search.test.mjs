import test from 'node:test';
import assert from 'node:assert/strict';
import {chooseChain} from '../tools/gpu-chain-plan.mjs';
import {nanoAdmission,nextNanoMessage,privateMode} from '../tools/private-nano.mjs';
import {nanoAssignment,nanoReportSplits,publicNanoPlacement} from '../runtime/wan/nano-split.mjs';
import {choosePrivateNano,choosePrivateNanoChain,privateNanoRoster} from '../runtime/wan/nano-private-search.mjs';
import {gpuPlan} from '../tools/gpu-plan.mjs';
import {runtimeReserve} from '../runtime/wan/gpu-cards.mjs';
import {nanoExpertBytes,nanoMargin,nanoIpcBytes} from '../runtime/wan/nano-split.mjs';
const GiB=2**30,MiB=2**20;
const worker='1234567890abcdef';
const base={tokens:16384,outputCap:4096,profile:'mxfp4',rows:16,draftMode:'fixed',depth:12};
const card=(i=0,backend='hip')=>({id:'Vulkan'+i,freeBytes:64*GiB,layerMs:1,nanoSplit:true,
  worker:{expertPoolV1:true,backend,index:i,arch:backend==='hip'?'gfx1201':'sm_120',path:'matrix',experts:'int8'}});
const two=()=>({...base,layers:{localCards:1,localTo:10,remoteFrom:10},devices:[card(),card(),card(1)]});
const machine={rttMs:11,upMbps:4000,downMbps:4000,format:'int8'};
const shapes=[{phase:'verify',rows:4,share:1},{phase:'prefill',rows:8,share:.5},{phase:'prefill',rows:16,share:.5}];
function fixture({allow=()=>true,split=()=>null,whole=()=>[1000,1500,2500]}={}) {
  const answers=new Map(),calls=[];
  function cache(site) {
    if(!answers.has(site)) answers.set(site,{whole:new Map(),splits:new Map()});
    return answers.get(site);
  }
  function ask(site,q) {
    calls.push({site,q});
    return {version:1,modelSha256:q.modelSha256,shapes,
      whole:q.cards.map(card=>({card,us:Array.from({length:28},(_,i)=>whole(site,card,i+1))})),
      splits:q.splits.map(p=>{
        const us=split(site,p);
        return us&&{sets:p.helpers.map(([id],i)=>(p.layer*10+i).toString(16).padStart(64,'0')),us};
      })};
  }
  return {priced:allow,cache,ask,calls};
}

function tight(options,sizes,spares) {
  const {tokens,rows,profile,outputCap,draftMode,devices,layers}=options;
  const budgets=gpuPlan(tokens,devices.length-1,profile,sizes,outputCap,rows,draftMode,false,
    devices.map(d=>runtimeReserve(d.worker)),undefined,layers).sites.linux.gpus;
  for(const [i,d] of budgets.entries()) devices[i+1].vramLimitBytes=d.estimatedVramBytes+spares[i]*MiB;
  return options;
}

function chain() {
  const roster=(id,start,count,cards=[card()])=>({...machine,id,held:Array.from({length:count},(_,i)=>start+i),cards});
  return {...base,coordinator:roster('coordinator',0,8),
    machines:[roster('lab',8,10,[card(),card(1)]),roster('mac',18,5),{...roster('dale',23,5),tail:true},roster('away',18,5)],
    links:[{ids:['lab','mac'],rttMs:1,mbps:8000,format:'int8'}],
    order:['lab','mac','dale'],include:['lab','dale'],exclude:['away'],returnMode:'head'};
}
const rapid=(site,{from,helpers})=>from==='Vulkan0'&&helpers.length===1&&helpers[0][1]===64?
  [[100,90,40],[100,80,50],[200,150,90]]:null;
const costly=[[1100,900,400],[1500,800,500],[2600,1500,900]];

test('Nano private and whole-only sites compare at a common width',async()=>{
  const options=chain();
  for(const m of [options.coordinator,...options.machines]) for(const c of m.cards) c.layerMs=1.4;
  const make=async allow=>(await privateNanoRoster({options,...fixture({allow,whole:()=>[700,950,1400]})})).expertPlan;
  const mixed=await make(id=>id==='lab');
  assert.ok(mixed.cards.every(c=>c.us.every(v=>v===1400)&&c.prefillUs.every(v=>v===1400)));
  const full=await make(()=>true);
  assert.ok(full.cards.every(c=>c.us.every(v=>v===700)&&c.prefillUs.every(v=>v===1400)));
});
const plan=(options,f,extra)=>choosePrivateNano({worker,options,machine,pipeline:12,...f,...extra});
const close=(actual,expected)=>assert.ok(Math.abs(actual-expected)<1e-8,actual+' != '+expected);

test('private Nano two-site uses exact active widths, scopes digests and rechecks cached plans',async()=>{
  const f=fixture({allow:site=>site===worker,split:rapid}),options=two();
  const a=await plan(options,f);
  assert.deepEqual(a.placement.layerCounts,[10,9,9]);
  assert.equal(a.route.moves.length,9);
  assert.ok(a.route.moves.every(m=>m.site===worker&&m.layer>10&&m.layer<=19&&m.experts===64));
  const sent=nanoAssignment(a.placement,'remote',options.profile).nanoSplit;
  assert.equal(sent.version,3);
  assert.deepEqual(sent.moves,a.route.moves.map(({site,...m})=>m));
  assert.deepEqual(nanoAssignment(a.placement,'coordinator',options.profile),{});
  assert.ok(f.calls.every(c=>c.site===worker));
  assert.doesNotMatch(JSON.stringify([a.route,sent,a.placement]),/"(?:ids|whole|us|sets|expertCostMs|expertPrefillMs|expertServiceMs)"/);
  assert.equal(a.placement.devices[1].ipcBytes,nanoIpcBytes);
  assert.equal(a.placement.devices[2].ipcBytes,nanoIpcBytes);
  // The coordinator supplies only a 16-row measurement. Use the same
  // width for both the whole and split alternatives on the worker.
  close(a.wholeRoundMs-a.roundMs,9*(2.5-.2));
  close(a.costs.expertPrefillMs[1],9*.2);
  close(a.costs.expertServiceMs[1],9*.15);
  close(a.costs.expertServiceMs[2],9*(2.5+.09));
  const b=await plan(options,f,{previous:a.route});
  assert.equal(b.kept,true);
  assert.deepEqual(b.route,a.route);
  assert.deepEqual(b.trips,{});
  const c=await plan({...options,rows:8},f);
  assert.deepEqual(c.trips,{});
  close(c.costs.expertServiceMs[2],9*(1.5+.05));
  const stale=structuredClone(a.route);
  stale.moves[0].set='a'.repeat(64);
  assert.equal((await plan(options,f,{previous:stale})).kept,false);
  options.devices[1].worker.pci='0000:61:00.0';
  await assert.rejects(plan(options,f),/binding changed/);
});

test('private Nano honours worker opt-in, mixed pair permission and capacity independently',async()=>{
  const options=tight(two(),[10,9,9],[-100,1490]);
  const f=fixture({split:(site,{from,helpers:[[,n]]})=>from==='Vulkan0'&&n===256?costly:null});
  await assert.rejects(plan(options,f,{priced:()=>false}),/memory|budgets/);
  assert.equal(f.calls.length,0);
  options.devices[2].worker=card(1,'cuda').worker;
  await assert.rejects(plan(options,f),/memory|budgets/);
  assert.ok(f.calls.every(c=>!c.q.splits.length));
  const a=await plan(options,f,{inexact:true});
  assert.equal(a.wholeRoundMs,null);
  assert.equal(a.placement.expertMoves.length,1);
  assert.equal(a.placement.expertMoves[0].inexact,true);
  assert.equal(a.placement.devices[1].spareBytes,-100*MiB+256*nanoExpertBytes-nanoIpcBytes);
  assert.ok(a.placement.devices.every(c=>c.spareBytes>=nanoMargin));
  await assert.rejects(plan(options,f,{previous:a.route}),/memory|budgets/);
  options.devices[2].vramLimitBytes-=150*MiB;
  const b=await plan(options,f,{previous:a.route,inexact:true});
  assert.equal(b.kept,false);
  assert.notDeepEqual(b.placement.layerCounts,a.placement.layerCounts);
  assert.ok(b.placement.devices.every(c=>c.spareBytes>=nanoMargin));
  options.devices[2].vramLimitBytes-=500*MiB;
  await assert.rejects(plan(options,f,{previous:a.route,inexact:true}),/memory|budgets/);
});

test('private Nano asks one grouped quote when only two helpers together can carry the layer',async()=>{
  const options=tight({...two(),devices:[card(),card(),card(1),card(2)]},[10,6,6,6],[-100,960,960]);
  const f=fixture({split:(site,{from,helpers})=>from==='Vulkan0'&&helpers.length===2&&helpers.every(([,n])=>n===128)?
    [[1100,900,400,400],[1500,800,500,500],[2600,1500,900,700]]:null});
  const {route,placement,costs}=await plan(options,f);
  assert.deepEqual(placement.layerCounts,[10,6,6,6]);
  assert.equal(route.moves.length,2);
  const [a,b]=route.moves;
  assert.equal(a.layer,b.layer);
  assert.notEqual(a.to,b.to);
  assert.notEqual(a.set,b.set);
  assert.equal(placement.devices[1].ipcBytes,2*nanoIpcBytes);
  close(costs.expertCostMs[1],6.1);
  close(costs.expertServiceMs[1],14);
  close(costs.expertServiceMs[2]+costs.expertServiceMs[3],31.6);
});

test('private Nano can admit a capacity-only group with four small helpers',async()=>{
  const options=tight({...two(),layers:{localCards:1,localTo:23,remoteFrom:23},
    devices:[card(),...Array.from({length:5},(_,i)=>card(i))]},[23,1,1,1,1,1],[-100,750,750,750,750]);
  const f=fixture({split:(site,{helpers})=>shapes.map(()=>[1100,900,...helpers.map(()=>300)])});
  const {route,placement}=await plan(options,f);
  assert.equal(route.moves.length,4);
  assert.ok(route.moves.every(m=>m.layer===24&&m.experts===64));
  assert.equal(placement.devices[1].ipcBytes,4*nanoIpcBytes);
  assert.ok(placement.devices.every(c=>c.spareBytes>=nanoMargin));
  assert.equal((await plan(options,f,{previous:route})).kept,true);
});

test('private Nano allows a shared HIP helper only for capacity and charges it once per owner',async()=>{
  const options=tight({...two(),devices:[card(),card(),card(1),card(2)]},[10,6,6,6],[-50,-50,2250]);
  const f=fixture({split:(site,{helpers:h})=>h.length===1&&h[0][0]==='Vulkan2'&&h[0][1]===256?costly:null});
  const {route,placement,costs}=await plan(options,f);
  assert.equal(route.moves.length,2);
  assert.equal(placement.devices[3].ipcBytes,2*nanoIpcBytes);
  close(costs.expertServiceMs[3],6*2.5+2*.9);
  close(costs.expertCostMs[3],6);
  const plain=await plan({...two(),devices:[card(),card(),card(1),card(2)]},f);
  assert.deepEqual(plain.route.moves,[]);
});

test('private Nano reprices an ordered four-site chain with direct and relay links',async()=>{
  const f=fixture({allow:site=>site==='lab',split:rapid});
  const options=await privateNanoRoster({options:chain(),...f});
  assert.equal(options.expertPlan.cards.length,5);
  assert.equal(f.calls.length,1);
  assert.equal(f.calls[0].q.splits.length,0);
  const coarse=chooseChain(options);
  assert.deepEqual(coarse.expertCostMs,[8,12.5,12.5,5,5]);
  assert.deepEqual(coarse.expertPrefillMs,[8,12.5,12.5,5,5]);
  const narrow=await privateNanoRoster({options:{...chain(),rows:8},...f});
  assert.deepEqual(chooseChain(narrow).expertPrefillMs,[8,7.5,7.5,5,5]);
  const {route,placement,costs}=await choosePrivateNanoChain({options:{...options,order:coarse.ids},...f});
  assert.deepEqual(placement.ids,['lab','mac','dale']);
  assert.deepEqual(placement.layerCounts,[8,5,5,5,5]);
  assert.deepEqual(placement.hops,['direct','relay']);
  assert.equal(placement.returnMode,'head');
  assert.equal(placement.fetch,0);
  assert.ok(route.moves.length&&route.moves.every(m=>m.site==='lab'&&m.layer>=9&&m.layer<=18));
  assert.deepEqual(nanoAssignment(placement,'mac',base.profile),{});
  assert.ok(publicNanoPlacement(placement).expertMoves.every(m=>!m.set&&!m.ids));
  const assignment=nanoAssignment(placement,'lab',base.profile).nanoSplit;
  assert.ok(assignment.moves.every(m=>m.set));
  const reports=nanoReportSplits(assignment,new Map([['Vulkan1',{index:2}]]),'Vulkan0');
  assert.equal(reports.length,assignment.moves.length);
  assert.ok(reports.every(m=>m.kind==='private'&&m.experts===64&&m.to===2&&!('set' in m)&&!('ids' in m)));
  close(costs.expertServiceMs[2],5*2.59);
  assert.ok(f.calls.every(c=>c.site==='lab'));
  assert.equal(f.calls.filter(c=>c.q.cards.length).length,1);
  await assert.rejects(choosePrivateNanoChain({options:{...options,order:['lab','away','dale']},...f}),/approved ordered chain/);
  options.machines[1].held.pop();
  await assert.rejects(choosePrivateNanoChain({options,...f}),/files and memory/);
});

test('Nano private placement refuses conflicting modes and unnegotiated price requests',async()=>{
  assert.equal(privateMode(undefined,'iq2'),undefined);
  for(const a of [['auto','mxfp4'],['exact','iq2'],['exact','mxfp4',{}],['exact','mxfp4',undefined,{}]])
    assert.throws(()=>privateMode(...a),/private-placement/);
  assert.deepEqual(privateMode('inexact','mxfp4'),{inexact:true});
  const get=async()=>({op:'price',request:{}});
  await assert.rejects(nextNanoMessage({get},500),/Unexpected private/);
});

function splitOnly() {
  const c=chain(),site=c.machines[0];
  delete c.links;
  const weights=gpuPlan(c.tokens,4,c.profile,[8,5,5,5,5],c.outputCap,c.rows,c.draftMode,true,
    [c.coordinator,...c.machines].flatMap(m=>m.cards.map(d=>runtimeReserve(d.worker))),undefined,
    {localCards:1,boxes:[2,1,1]}).sites.linux.gpus;
  site.cards[0].vramLimitBytes=weights[0].estimatedVramBytes-100*MiB;
  site.cards[1].vramLimitBytes=weights[1].estimatedVramBytes+1490*MiB;
  const f=fixture({split:(id,{from,helpers:[[,n]]})=>from==='Vulkan0'&&n===256?costly:null});
  const live=new Map(c.machines.map(m=>[m.id,{privatePrices:m===site,priceCache:f.cache(m.id)}]));
  let request;
  const admission=nanoAdmission({mode:{inexact:false},profile:c.profile,live,local:c.coordinator.cards,
    put:async(_,msg)=>{request=msg.request;},get:async()=>({price:f.ask(site.id,request)}),log(){}});
  return {c,admission,f,live};
}

test('a private split can admit a tight Nano chain and reprice direct links without another owner request',async()=>{
  const {c,admission,f}=splitOnly();
  c.machines=c.machines.slice(0,3);
  c.exclude=[];
  c.include=c.machines.map(m=>m.id);
  delete c.order;
  assert.throws(()=>chooseChain(c),/Insufficient GPU memory/);
  const rank=await admission.rank(c),questions=f.calls.length;
  const direct=rank({...c,links:chain().links});
  assert.deepEqual(direct.hops,['direct','relay']);
  assert.deepEqual(rank(c).hops,['relay','relay']);
  assert.equal(direct.expertMoves.length,1);
  assert.equal(f.calls.length,questions);
});

test('Nano split-only admission respects partial caches in reverse join order and excludes optional offers',async()=>{
  const {c,admission,live}=splitOnly();
  delete c.order;
  c.machines.reverse();
  live.get('away').privatePrices=true;
  const rank=await admission.rank(c),placement=rank(c);
  assert.deepEqual(placement.ids,['lab','mac','dale']);
  assert.equal(placement.fetch,0);
  assert.equal(placement.expertMoves.length,1);
  assert.equal(live.get('away').priceCache.whole.size,0);
  const ready=await admission.chain({...c,order:placement.ids});
  assert.deepEqual(ready.layerCounts,placement.layerCounts);
});

test('Nano split-only admission preserves an explicit order and never rescues an impossible one by rerouting',async()=>{
  const {c,admission}=splitOnly();
  c.exclude=[];
  c.machines.reverse();
  const rank=await admission.rank(c);
  assert.deepEqual(rank(c).ids,c.order);
  await assert.rejects(admission.rank({...c,order:['mac','lab','dale']}),/No layer split fits/);
});

test('Nano retries another eligible order if the smallest shortfall is on a whole-only site',async()=>{
  const {c,admission}=splitOnly();
  const other=structuredClone(c.machines[0]);
  other.id='whole-only';
  other.cards[0].vramLimitBytes+=50*MiB;
  c.machines.unshift(other);
  c.include=['mac','dale'];
  c.most=3;
  delete c.order;
  const rank=await admission.rank(c);
  assert.deepEqual(rank(c).ids,['lab','mac','dale']);
});

test('private Nano rejects unknown price fields and impossible layer bounds without admitting a plan',async()=>{
  const f=fixture(),options=two();
  await assert.rejects(plan(options,f,{ask:(s,q)=>({...f.ask(s,q),ids:[1]})}),/unknown answer/);
  options.layers.remoteFrom=-1;
  await assert.rejects(plan(options,f),/layer file bounds/);
});
