// Enrolled Flash workers offer capacity. The coordinator refreshes selected
// inventories, sends a canonical placement and waits for worker-side validation.
// Only enrollment sockets carry this exchange. No paths or prompts cross it.
import {limit} from '../runtime/wan/peer.mjs';
import {checkWindow,joinScope,prefillOffer,prefillWindow,readOffer} from '../runtime/wan/prefill-capacity.mjs';
import {decoderPipelineLimit} from '../runtime/wan/decoder.mjs';
import {maxPipeline} from '../runtime/wan/lanes.mjs';
import {heartbeat} from '../runtime/wan/heartbeat.mjs';
import {savedFlashLimits} from '../runtime/wan/flash-budget.mjs';
import {flashCoordinatorProbe,flashLayout,flashRoute} from '../runtime/wan/flash-runtime.mjs';
import {assembleFlash,exactPlanner,sanitizeFlashProbe,validateFlashAssignment} from './flash-auto.mjs';
import {flashFetchBudget,flashFetchLayoutSha256,ensureFlashLayers} from '../runtime/wan/flash-fetch.mjs';
import {maxBoxes} from '../runtime/wan/layer-files.mjs';
import {priceRoster} from './resident-planner.mjs';
import {poolWorker} from '../runtime/wan/expert-pool.mjs';
import {validatePrivateRoute} from '../runtime/wan/private-experts.mjs';
import {choosePrivateFlash} from '../runtime/wan/private-search.mjs';
import {orderFlashSites} from '../runtime/wan/placement-topology.mjs';
import {localPricer} from './private-prices.mjs';
import {logHelperPressure} from '../runtime/wan/phase-costs.mjs';
import {automaticCosts,automaticHistory} from '../runtime/wan/automatic-costs.mjs';
import {flashGeometry} from '../runtime/wan/flash-model.mjs';
import {flashFormats} from '../runtime/wan/flash-codec.mjs';
import {requiresDirectBorder} from '../runtime/wan/border.mjs';

const waitMs=3600000;

// The initial offer and any refresh with an older participant use the
// original strict schema. Every site replays the entire inventory, even
// the ones without a local split. Never transmit native device indices.
function withoutPool(d) {
  if(!d.worker.expertPoolV1) return d;
  const {backend,arch}=d.worker;
  return {...d,worker:{backend,arch,expertIpc:backend==='hip'}};
}
function legacyProbe(probe) {
  return {...probe,devices:probe.devices.map(withoutPool)};
}
export async function automaticProbe(config,state,probe,signal,limits,exact=false) {
  const {snapshot,workers}=await probe(config,config.coordinator,signal);
  if(snapshot.id!==config.site) throw Error('Unexpected local Flash site');
  const caps=limits??await savedFlashLimits(state);
  const devices=snapshot.devices.filter(d=>!config.excludeDevices?.includes(d.id)).map(d=>{
    const cap=caps[d.id];
    if(cap!==undefined&&(!Number.isSafeInteger(cap)||cap<=0)) throw Error('Invalid saved VRAM limit');
    return {...d,...(cap!==undefined&&{vramLimitBytes:Math.min(cap,d.vramLimitBytes??Infinity)}),
      ...(config.flashLayerMs?.[d.id]&&{flashLayerMs:config.flashLayerMs[d.id]})};
  });
  if(config.fetchLayers&&devices.length===1&&!config.coordinator)
    devices[0].fetchBudget=await flashFetchBudget(config.modelDir);
  const manifestSha256=config.manifestSha256??(config.fetchLayers?flashFetchLayoutSha256:
    (await flashLayout(config.modelDir)).manifestSha256);
  if(snapshot.manifestSha256&&snapshot.manifestSha256!==manifestSha256) throw Error('Wrong local Flash split');
  // Match the wire representation even when optional properties are undefined.
  const clean=sanitizeFlashProbe(JSON.parse(JSON.stringify({id:config.site,devices,manifestSha256})),{coordinator:config.coordinator});
  if(!exact) return clean;
  // The protocol acknowledgement means this supervisor can replay exact
  // routes. Only a current native host can open inline lists. Keep older
  // cards available for whole layers without advertising them as helpers
  // or owners on this refresh. V1-only refreshes retain their wire format.
  return {...clean,devices:clean.devices.map(d=>{
    const w=workers?.find(w=>w.id===d.id);
    return w?.expertAdmissionV2===true&&poolWorker(w)&&w.pci===d.pci&&
      w.backend===d.worker.backend&&w.arch===d.worker.arch&&w.path===d.worker.path?d:withoutPool(d);
  })};
}

export function flashDiscovery({offerWindow=prefillOffer,pipelineLimit=decoderPipelineLimit,put,get,beat,beating,log,busy,pricing:prices,pricer=localPricer}) {
  const phases=automaticHistory();
  const offers=new Map();
  let lastPrivate; // the route of the last private choice, which wins against a small gain
  async function offer(socket,read,{id,inventory,intermediate=false,pools,exact,privateExperts,privatePrices}) {
    const probe=sanitizeFlashProbe(inventory);
    if(typeof intermediate!=='boolean') throw Error('Invalid Flash site role');
    if(busy(id)||offers.has(id)) throw Error('Flash enrollment already in use');
    if(offers.size>=maxBoxes) throw Error('Flash capacity offers full');
    const done=Promise.withResolvers(),entry={id,site:probe.id,probe,socket,read,done,intermediate,pools:pools===1,exact:exact===exactPlanner,privateExperts:privateExperts===1,
      // Its own capability: a machine can hold private sets without telling what they cost.
      privatePrices:privatePrices===1,priceCache:{whole:new Map(),splits:new Map()}};
    offers.set(id,entry);
    const closed=()=>done.resolve();
    socket.once('close',closed);socket.once('end',closed);
    const life=heartbeat(socket,beat,beating);
    try {
      await put(socket,{offered:true});
      log('Flash capacity available from '+entry.site+' ('+probe.devices.length+' GPUs)');
      await done.promise;
    } finally {
      life.stop();
      if(offers.get(id)===entry) offers.delete(id);
    }
  }
  async function ask(e,msg,timeout=60000) {
    if(offers.get(e.id)!==e||e.socket.destroyed) throw Error('Lost Flash site '+e.site);
    try {
      await put(e.socket,msg);
      const reply=await limit(get(e.read,timeout),timeout);
      if(reply?.failed) throw Error('Worker refused '+msg.op);
      return reply;
    } catch(cause) {
      e.socket.destroy();
      throw Error('Flash '+msg.op+' failed at '+e.site+'. Check the worker log.',{cause});
    }
  }
  function select(trial,config) {
    const pins=config.workers??{};
    const names=trial.include?.length?trial.include:[...new Set(Array.from(offers.values(),e=>e.site))].sort();
    if(!Array.isArray(names)||!names.length||new Set(names).size!==names.length) throw Error('Expected available Flash worker sites');
    const selected=names.map(name=>{
      const matches=[...offers.values()].filter(e=>e.site===name&&(!Object.hasOwn(pins,name)||pins[name]===e.id));
      if(matches.length!==1) throw Error('Expected a single connected Flash offer from '+name);
      return matches[0];
    });
    // A public range cache does not provide the output head. Give a full
    // split the final slot regardless of which machine connected first.
    if(!trial.include?.length) selected.sort((a,b)=>Number(b.intermediate)-Number(a.intermediate));
    if(selected.at(-1).intermediate) throw Error('The last Flash site requires a local split with the tail');
    return selected;
  }
  // Chooses layers and private sets from the prices of their owners. This happens before
  // anything loads. Prices are asked in full frames and kept as long as a machine is connected.
  async function choosePrivate(trial,{inexact},sites,selected,links) {
    const byName=new Map(selected.map(e=>[e.site,e])),home=sites[0].id,own=pricer(sites[0]),mine={whole:new Map(),splits:new Map()};
    const {formats,format,context,rows,pipeline}=trial;
    if(trial.peerCosts!==undefined&&!Array.isArray(trial.peerCosts)) throw Error('Invalid Flash peer cost count');
    const formatOf=link=>{
      const kind=link==='local'?'lan':'wan';
      return format??formats?.[kind]??flashFormats[kind];
    };
    const peerCosts=trial.peerCosts?.map(p=>({...p,format:formatOf(p?.link)}));
    const choose=order=>{
      const machines=order.slice(1).map(({id})=>{
        const {class:link='internet',...sample}=links[id]??{};
        return {id,link,...sample,format:formatOf(link)};
      });
      return choosePrivateFlash({sites:order,include:trial.include,modelSha256:sites[0].manifestSha256,inexact,context,rows,pipeline,machines,peerCosts,previous:lastPrivate,log,
        priced:id=>id===home?!!own:byName.get(id).privatePrices,cache:id=>id===home?mine:byName.get(id).priceCache,
        ask:async(site,request)=>site===home?own.answer(request):(await ask(byName.get(site),{op:'price',request})).price});
    };
    // Select the order before binding digests to layer owners. Keep the
    // original order available for cache-only or memory-constrained sites.
    let order=orderFlashSites(sites,{...trial,links,relay:true}),r;
    try {r=await choose(order);}
    catch(error) {
      if(order===sites||error.code!=='PRIVATE_FLASH_NO_FIT') throw error;
      order=sites;
      try {r=await choose(order);}
      catch(fallback) {
        if(error.quoteBudget&&fallback.code==='PRIVATE_FLASH_NO_FIT'&&!fallback.quoteBudget) throw error;
        throw fallback;
      }
    }
    log('Private Flash placement estimate '+r.batchMs+' ms per prompt batch, '+r.roundMs+' ms per round'+
      (r.wholeRoundMs===null?'':' ('+r.wholeRoundMs+' with whole layers)')+', '+r.route.moves.length+' private sets'+(r.kept?', unchanged':''));
    return {order,privateExperts:r.route};
  }
  async function assign(trial,config,coordinator,run) {
    // A private route names its sites itself, in order. All of them have to take part, and
    // each has to understand it. It is never replaced by shared numbers or another split.
    const fixed=trial.privateExperts&&validatePrivateRoute(trial.privateExperts,'flash',coordinator.manifestSha256);
    if(fixed) {
      const named=[...new Set(fixed.layers.map(([id])=>id.split('/')[0]))];
      if(named[0]!==coordinator.id) throw Error('The private expert route has to start with '+coordinator.id);
      for(const id of trial.include??[]) if(!named.includes(id)) throw Error('The private expert route does not include '+id);
      trial={...trial,include:named.slice(1)};
    }
    const auto=trial.privatePlacement;
    if(auto!==undefined&&(fixed||auto===null||typeof auto!=='object'||Array.isArray(auto)||Object.keys(auto).some(k=>k!=='inexact')||
      ![undefined,true,false].includes(auto.inexact))) throw Error('Expected privatePlacement as {} or {"inexact":true}, without privateExperts');
    const closed=Boolean(fixed||auto),pricing=closed?undefined:prices,selected=select(trial,config);
    const old=closed&&selected.find(e=>!e.privateExperts);
    if(old) throw Error('Flash site '+old.site+' is too old for private expert sets. Update it');
    // Layers between two machines. Only such a route asks the sites for it, so nothing else changes
    // on the wire. An older site answers without it.
    const shared=(fixed?.moves??[]).filter(m=>m.toSite!==undefined).flatMap(m=>[[m.site,m.from],[m.toSite,m.to]]);
    const exact=pricing?.plan?.exact;
    // No new format in an old assignment. Reuse only measurements bound
    // to this enrolment, local PCI inventory, manifest and serving widths.
    const scope={model:'flash',profile:'flash-mxfp4',digest:coordinator.manifestSha256,
      rows:trial.rows??8,verifyRows:flashGeometry.mtpDepth+1,context:trial.context};
    const automatic=!closed&&selected.every(e=>e.exact);
    const bind=site=>({...site,binding:selected.find(e=>e.site===site.id)?.id});
    const pools=Boolean(closed||exact||pricing?.plan?.splits?.length)&&selected.every(e=>e.pools);
    const negotiate=pools&&Boolean(closed||exact)&&selected.every(e=>e.exact);
    let supported=true,poolReady=pools,exactReady=negotiate,stageReady=automatic,splitReady=automatic;
    const remote=await Promise.all(selected.map(async e=>{
      const {inventory,prices,pools:confirmed,exact:ack,borders,stageCosts,splitCosts,prefill}=await ask(e,{op:'refresh',prefill:1,...((pricing||closed)&&{prices:1}),
        ...(pools&&{pools:1}),...(negotiate&&{exact:exactPlanner}),...(shared.length&&{borders:1}),...(automatic&&{stageCosts:1,splitCosts:1})});
      for(const [site,card] of shared) if(site===e.site&&!(Array.isArray(borders)&&borders.includes(card)))
        throw Error(site+'/'+card+' cannot share a layer with another machine. Check --peer-links and the worker version or choose another card');
      // Every participant replays the planner, including peers without fixed costs of their own.
      e.prefill=readOffer(prefill);
      if(stageCosts!==1) stageReady=false;
      if(stageCosts!==1||splitCosts!==1) splitReady=false;
      if(prices!==1) supported=false;
      if(prices!==1||confirmed!==1) poolReady=false;
      if(ack!==exactPlanner) exactReady=false;
      const p=sanitizeFlashProbe(inventory);
      if(!pools&&p.devices.some(d=>d.worker.expertPoolV1))
        throw Error('Unnegotiated Flash expert pool inventory at '+e.site);
      if(p.id!==e.site||p.manifestSha256!==coordinator.manifestSha256) throw Error('Wrong Flash site or split at '+e.site);
      return e.probe=p;
    }));
    // Optional idle sites must not prevent a smaller roster from running.
    // Keep their registrations available for a later refresh. Named sites
    // and slots in a fixed expert map are binding.
    const omitted=new Set();
    for(let i=selected.length-1;i>=0;--i) {
      const {site,prefill}=selected[i];
      if(!prefill||prefill.rows>=2*scope.rows) continue;
      if(trial.include?.includes(site)||exact?.fixed?.some(m=>m.site===site)||fixed?.layers?.some(([id])=>id.startsWith(site+'/')))
        throw Error('Insufficient prefill queue memory at required Flash site '+site);
      omitted.add(site);
      selected.splice(i,1);
      remote.splice(i,1);
      log('Skipping '+site+' with insufficient Flash prefill queue memory.');
    }
    if(omitted.size) {
      if(!selected.length||selected.at(-1).intermediate) throw Error('No Flash tail site with sufficient prefill queue memory');
      trial={...trial};
      if(trial.links) {
        trial.links={...trial.links};
        for(const site of omitted) delete trial.links[site];
      }
      if(Array.isArray(trial.peerCosts))
        trial.peerCosts=trial.peerCosts.filter(m=>!Array.isArray(m?.ids)||!m.ids.some(id=>omitted.has(id)));
    }
    const windows=selected.map(e=>e.prefill);
    const window=prefillWindow({model:'flash',rows:scope.rows,requested:trial.pipeline,offers:windows,
      local:offerWindow('flash',{cards:coordinator.devices.length,relays:selected.length-1}),
      decoder:windows.every(Boolean)&&config.decoderBin?await pipelineLimit(scope.rows,{flashBin:config.decoderBin}):maxPipeline});
    // This field belongs to negotiation, never to a user-provided trial.
    trial={...trial,pipeline:window.depth,prefill:window.prefill};
    Object.assign(scope,joinScope(scope.rows,window.depth,window.prefill));
    coordinator=flashCoordinatorProbe(coordinator,config,{rows:scope.rows,pipeline:window.depth,context:trial.context});
    if(trial.manifestSha256&&trial.manifestSha256!==coordinator.manifestSha256) throw Error('Wrong coordinator model');
    const sites=[coordinator,...(poolReady?remote:remote.map(legacyProbe))];
    if(pricing&&!supported) log('An older Flash site needs standard automatic placement.');
    // Even a site without helpers independently verifies all other sites'
    // assignments. Never send it an exact map unless it confirmed support.
    let source=supported?pricing:undefined;
    if(closed&&(!exactReady||!poolReady)) throw Error('Every Flash site must confirm the private expert route');
    if(exact&&(!exactReady||!poolReady)) {
      if(exact.fixed?.length) throw Error('Every Flash site must support fixed expert maps');
      log('An older Flash site cannot replay exact expert maps. Using compatible placement.');
      if(source) {
        const {exact:ignored,cards,links,...plan}=source.plan;
        const legacy=({prefillUs,us,...record})=>({...record,us:prefillUs??us});
        source={...source,plan:{...plan,cards:cards.map(legacy),links:links?.map(legacy)}};
      }
    }
    const configured=priceRoster(source,coordinator.manifestSha256,sites,
      {log,rows:scope.rows,verifyRows:scope.verifyRows,phaseCosts:splitReady});
    const capture=automatic&&(!pricing||configured&&splitReady)&&sites.every(s=>s.devices.every(d=>!d.flashLayerMs));
    const expertPlan=capture?automaticCosts(phases,scope,sites.map(bind),
      {fixed:stageReady,partial:splitReady,expertPlan:configured}):configured;
    if(expertPlan&&expertPlan!==configured) log('Flash Automatic using confirmed prefill and generation measurements.');
    if(exact?.fixed?.length&&!expertPlan?.exact) throw Error('Missing fixed Flash expert prices for this roster');
    // Probe before admission on the already authenticated control sockets.
    // The later bandwidth probes still belong to the actual execution links.
    const links=expertPlan||auto?{...trial.links}:trial.links;
    if(expertPlan||auto) await Promise.all(selected.map(async e=>{
      if(Object.hasOwn(links,e.site)&&links[e.site].rttMs!==undefined) return;
      const samples=[];
      for(let ping=1;ping<=3;ping++) {
        const before=performance.now();
        const reply=await ask(e,{op:'pricePing',ping},10000);
        if(reply?.pong!==ping) throw Error('Unexpected Flash pricing reply');
        samples.push(performance.now()-before);
      }
      const rttMs=Math.round(samples.sort((a,b)=>a-b)[1]*1000)/1000;
      links[e.site]={...links[e.site],rttMs};
    }));
    const chosen=auto&&await choosePrivate(trial,auto,sites,selected,links);
    if(chosen) trial={...trial,privateExperts:chosen.privateExperts};
    const route=assembleFlash({...trial,links,expertPlan,epoch:trial.epoch??Date.now(),relay:true,
      manifestSha256:coordinator.manifestSha256},chosen?.order??sites);
    const {session,plan}=flashRoute(route.snapshot,route.options);
    logHelperPressure(plan,log);
    if(plan.expertCostMs) log('Flash resident expert estimates (ms) '+plan.expertCostMs.join(', ')+' local splits '+plan.expertMoves.length);
    if(plan.expertPrefillMs) log('Flash estimated prefill stages (ms) '+plan.expertPrefillMs.join(', ')+
      ' GPU service (ms) '+plan.expertServiceMs.join(', '));
    const group=session.sites.slice(1).map(s=>selected.find(e=>e.site===s.id));
    if(group.at(-1).intermediate) throw Error('The last Flash site requires a local split with the tail');
    const ids=Object.fromEntries(group.map(e=>[e.site,e.id]));
    run.fingerprint=session.fingerprint;run.phase='provisioning';
    run.sites=session.sites.map(s=>({site:s.id,groups:[s.cards[0].first,s.cards.at(-1).last],devices:s.cards.length}));
    log('Flash automatic placement '+run.sites.map(s=>s.site+' '+s.groups.join('-')).join(', '));
    try {
      await Promise.all(group.map(async e=>{
        const ack=await ask(e,{op:'assign',route,fingerprint:session.fingerprint,...(auto&&{privatePlacement:1}),...(poolReady&&{pools:1}),
          ...((closed||expertPlan?.exact)&&{exact:exactPlanner})},waitMs);
        if(ack.accepted!==session.fingerprint) throw Error('Assignment refused by '+e.site);
      }));
      // Release the offer reservation before the ordinary worker redials.
      for(const e of group) offers.delete(e.id);
      await Promise.all(group.map(async e=>{
        await put(e.socket,{op:'load',fingerprint:session.fingerprint});
        e.done.resolve();
      }));
    } catch(e) {
      for(const m of group) m.socket.destroy();
      throw e;
    }
    if(auto) lastPrivate=trial.privateExperts;
    // A site may offer more GPUs than the session uses. Report indices
    // follow the chosen stages, including any omitted interior card.
    const active=session.sites.map(({id})=>bind({id,devices:plan.devices.filter(d=>d.site===id)}));
    // A fixed border never takes prices from the automatic planner. Keep
    // eligible interior observations for later requests on this connection.
    const watchBorder=shared.length>0&&exactReady&&sites.every(s=>s.devices.every(d=>!d.flashLayerMs));
    return {route,ids,session,...((capture||watchBorder)&&{onPhaseSample:sample=>phases.record(scope,active,sample)})};
  }
  return {offer,assign,has:id=>offers.has(id),drop(id){offers.get(id)?.socket.destroy();},
    status:()=>Array.from(offers.values(),e=>({id:e.id,site:e.site,devices:e.probe.devices.length}))};
}

// The worker trusts only its pinned coordinator, local model identity,
// device envelope and operator-set permissions. A server can't enable
// outbound downloads or direct links through its placement message.
export async function receiveFlashAssignment({offerWindow=prefillOffer,config,state,id,socket,read,probe,signal,log,put,get,beat,beating,inventory,pricer=localPricer}) {
  const life=heartbeat(socket,beat,beating),gone=new AbortController();
  const closed=()=>gone.abort(Error('Flash offer ended'));
  socket.once('end',closed);socket.once('close',closed);
  const until=signal?AbortSignal.any([signal,gone.signal]):gone.signal;
  try {
    const own=pricer(inventory);
    inventory=legacyProbe(inventory);
    await put(socket,{offer:1,id,inventory,intermediate:config.fetchLayers===true,startupProbe:1,pools:1,exact:exactPlanner,privateExperts:1,...(own&&{privatePrices:1})});
    if((await get(read)).offered!==true) throw Error('The coordinator refused Flash discovery');
    log('Connected as '+inventory.id+'. Waiting for automatic placement.');
    let exact=false,splitCosts=false,offer;
    for(;;) {
      const msg=await get(read,waitMs);
      if(msg.op==='refresh') {
        const pools=msg.prices===1&&msg.pools===1;
        exact=pools&&msg.exact===exactPlanner;
        splitCosts=msg.stageCosts===1&&msg.splitCosts===1;
        let workers;
        const next=await automaticProbe(config,state,async(...args)=>{
          const found=await probe(...args);
          workers=found.workers;
          return found;
        },until,undefined,exact);
        // A re-enumeration must not switch to a GPU the operator had excluded
        // or substitute an unqualified device between offer and assignment.
        if(next.devices.some(d=>!inventory.devices.some(old=>old.id===d.id&&old.pci===d.pci&&
          old.worker.backend===d.worker.backend&&old.worker.arch===d.worker.arch)))
          throw Error('Local Flash device identity changed. Reconnect with the new inventory.');
        inventory=pools?next:legacyProbe(next);
        offer=msg.prefill===1?offerWindow('flash',{cards:inventory.devices.length}):undefined;
        await put(socket,{inventory,...(offer&&{prefill:offer}),...(msg.prices===1&&{prices:1}),...(pools&&{pools:1}),...(exact&&{exact:exactPlanner}),
          ...(exact&&msg.borders===1&&{borders:config.peerLinks===true?
            next.devices.filter(d=>d.worker.expertPoolV1&&workers?.find(w=>w.id===d.id)?.borderV1===true).map(d=>d.id):[]}),
          ...(msg.stageCosts===1&&{stageCosts:1}),...(splitCosts&&{splitCosts:1})});continue;
      }
      if(msg.op==='pricePing'&&Number.isInteger(msg.ping)&&msg.ping>=1&&msg.ping<=3) {
        await put(socket,{pong:msg.ping});continue;
      }
      if(msg.op==='price'&&own&&exact) {
        await put(socket,{price:own.answer(msg.request)});continue;
      }
      if(msg.op!=='assign') throw Error('Expected Flash placement');
      // Every participant replays the chosen route. An older coordinator
      // may send exact price tables or whole-layer intercepts separately.
      const plan=msg.route?.snapshot?.expertPlan,card=plan?.cards?.[0];
      if(!splitCosts&&(plan?.splitCosts===1||(plan?.exact?card?.fixedUs!==undefined:
        card?.prefillUs!==undefined&&(plan?.splits?.length||plan?.links?.length))))
        throw Error('Unnegotiated Flash split costs');
      if(msg.route?.snapshot?.expertPlan?.exact&&(!exact||msg.pools!==1||msg.exact!==exactPlanner))
        throw Error('Unnegotiated Flash exact expert map');
      if(msg.route?.snapshot?.privateExperts&&(!exact||msg.pools!==1||msg.exact!==exactPlanner))
        throw Error('Unnegotiated private expert route');
      if(typeof msg.fingerprint!=='string') throw Error('Flash assignment fingerprint mismatch');
      const saveSets=own&&msg.privatePlacement===1?moves=>own.keep(moves,process.env.MOENET_EXPERT_PRIVATE):undefined;
      const {session}=validateFlashAssignment(config,msg.pools===1?inventory:legacyProbe(inventory),msg.route,
        {fingerprint:msg.fingerprint,saveSets});
      checkWindow(session.rows,session.pipeline,session.prefill,offer);
      const index=session.sites.findIndex(s=>s.id===config.site);
      requiresDirectBorder(session,index,config.peerLinks);
      const cards=session.sites[index].cards;
      log('Local assignment '+config.site+' groups '+cards[0].first+'-'+cards.at(-1).last);
      if(config.fetchLayers===true) await ensureFlashLayers({dir:config.modelDir,session,index,signal:until,log});
      until.throwIfAborted();
      await put(socket,{accepted:session.fingerprint});
      const start=await get(read,waitMs);
      if(start.op!=='load'||start.fingerprint!==session.fingerprint) throw Error('Flash assignment was withdrawn');
      return {...msg.route,fingerprint:session.fingerprint};
    }
  } catch(e) {
    if(!socket.destroyed&&socket.writable) await put(socket,{failed:true}).catch(()=>{});
    throw e;
  } finally {life.stop();socket.destroy();}
}

export {exactPlanner};
