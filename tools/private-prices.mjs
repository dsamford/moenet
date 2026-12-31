// Prices for private expert sets, made on the machine that owns the cards. The usage
// profile, the ranking of the experts and their numbers stay here. An answer holds times
// per layer, sums over whole sets, and a keyed digest for each set. Nothing in this file
// sends anything: the caller does, and only if the owner of the machine allowed it.
import {existsSync,readFileSync} from 'node:fs';
import {dirname,resolve} from 'node:path';
import {inflateRawSync} from 'node:zlib';
import {flashGeometry,flashRouted} from '../runtime/wan/flash-model.mjs';
import {routed} from '../runtime/wan/network.mjs';
import {exactExpertBytes} from '../runtime/wan/resident-exact.mjs';
import {newPrivateKey,privateListKind,privateSet,readPrivateDocument,writePrivateDocument} from '../runtime/wan/private-experts.mjs';
import {maxPriceAnswer,maxSessionSplits,splitKey,validatePriceRequest} from '../runtime/wan/private-prices.mjs';
import {compileOwnerPrices} from './resident-planner.mjs';
import nano from './nano-profile.json' with {type:'json'};

const need=(ok,why)=>{if(!ok) throw Error('Private expert prices: '+why);};
const add=(a,b)=>a.map((v,i)=>v+b[i]);

// `settings` has the form of one model in the file for --resident-experts, for the cards of
// this machine alone. `layerMs` holds measured whole-layer times: {Vulkan0:{8:0.9}}.
export function privatePricer(model,settings,profiles,{key=newPrivateKey(),layerMs={}}={}) {
  const blocks=model==='flash'?flashRouted:routed,latent=model==='flash'?flashGeometry.latent:nano.latent;
  const {exact:_exact,...local}=settings,reference=[];
  need(new Set(local.cards?.map(c=>c.site)).size===1,'the settings have to describe the cards of one machine');
  // The compiler wants two cards and a link. A machine with one card only prices whole layers,
  // so it gets a stand-in that nobody can ask for.
  const [first]=local.cards,site=first.site,alone=!local.links?.some(l=>l.split),extra='stand-in';
  const full=alone?{...local,cards:[...local.cards,{site,id:extra,memoryGBps:first.memoryGBps,computeTops:first.computeTops}],
    links:[...local.links??[],{site,from:first.id,to:extra,latencyUs:0,bandwidthGBps:1,split:true}]}:local;
  const plan=compileOwnerPrices(model,{...full,exact:true},profiles,reference),x=plan.exact;
  const shapes=x.shapes??[{phase:'inference',rows:0,count:1}],bytes=exactExpertBytes(model);
  need(x.blocks.length===blocks.length,'the usage profile does not cover every layer');
  const total=phase=>shapes.reduce((n,s)=>n+(s.phase===phase?s.count:0),0);
  const at=new Map(local.cards.map((c,i)=>[c.id,i])),links=new Map(x.edges.map(([a,b,latency,bandwidth])=>[a+'/'+b,{latency,bandwidth}]));
  // Time around the experts, which no split changes: given, or what a measured layer leaves.
  const base=local.cards.map((c,i)=>{
    // Prefer a matched measurement. Widths 1..7 often have no benchmark.
    // Carry over the nearest measured non-expert residual, never the
    // entire layer time (which would charge the experts a second time).
    const seen=Object.entries(layerMs[c.id]??{}).filter(([,ms])=>Number.isFinite(ms)&&ms>0);
    const residuals=seen.flatMap(([width,ms])=>{
      const floor=reference[i].get(Number(width));
      return floor===undefined?[]:[{width:Number(width),us:Math.max(0,Math.round((ms-floor)*1000))}];
    });
    return shapes.map(({rows})=>{
      if(c.baseMs!==undefined) return c.baseMs*1000;
      const distance=w=>Math.abs(w-rows);
      if(residuals.length) return residuals.reduce((a,b)=>distance(a.width)<=distance(b.width)?a:b).us;
      // Single-shape v1 quotes use rows=0. The compiler still knows the
      // observed shape. Anchor that subtotal to the closest whole sample.
      if(!seen.length) return 0;
      const [,ms]=seen.reduce((a,b)=>distance(a[0])<=distance(b[0])?a:b);
      const floor=reference[i].get(rows)??reference[i].values().next().value;
      return Math.max(0,Math.round((ms-floor)*1000));
    });
  });
  const layers=x.blocks.map(b=>{
    const packed=Buffer.from(b.tiles,'base64'),raw=Buffer.from(b.usage,'base64'),use=x.shapes?inflateRawSync(raw):raw;
    const tiles=Array.from({length:16},(_,t)=>({ids:[],jobs:shapes.map((_,k)=>use.readUInt32LE(128*k+8*t)/1e6),
      reads:shapes.map((_,k)=>use.readUInt32LE(128*k+8*t+4)/1e6)}));
    for(let id=0;id<512;id++) tiles[packed[id>>1]>>((id&1)*4)&15].ids.push(id);
    const sum=(from,to)=>tiles.slice(from,to).reduce((a,t)=>({ids:[...a.ids,...t.ids],jobs:add(a.jobs,t.jobs),reads:add(a.reads,t.reads)}),
      {ids:[],jobs:shapes.map(()=>0),reads:shapes.map(()=>0)});
    return {sum,all:sum(0,16)};
  });
  // The same terms as exactLayout() in resident-exact.mjs. A test compares the two.
  const work=(card,reads,jobs)=>{
    const [bandwidth,tops]=x.rates[card];
    return Math.max(reads*bytes/(1000*bandwidth),jobs*bytes*(64/17)/(1e6*tops));
  };
  const whole=(card,layer)=>shapes.map((_,k)=>Math.max(1,Math.round(base[card][k]+work(card,layers[layer-1].all.reads[k],layers[layer-1].all.jobs[k]))));
  const offered=new Map(),quoted=new Set(),questions=new Set();
  const signature=({layer,from,helpers},sets)=>JSON.stringify([layer,from,helpers,sets]);
  // All helpers of one split work at the same time. The owner waits for the slowest branch.
  // Host copies share the memory bus, so they add up.
  function split({layer,from,helpers}) {
    const a=at.get(from),l=layers[layer-1],ways=helpers.map(([to])=>links.get(a+'/'+at.get(to)));
    if(ways.includes(undefined)) return null;
    let start=0;
    const parts=helpers.map(([,experts])=>l.sum(start/32,(start+=experts)/32));
    const sets=parts.map(p=>{
      const ids=p.ids.sort((x,y)=>x-y),set=privateSet(key,local.modelSha256,layer,ids);
      offered.set(set,{layer,ids});
      return set;
    });
    quoted.add(signature({layer,from,helpers},sets));
    const slowest=Math.min(...ways.map(w=>w.bandwidth));
    return {sets,us:shapes.map((_,k)=>{
      const left=name=>Math.max(0,l.all[name][k]-parts.reduce((n,p)=>n+p[name][k],0));
      const own=work(a,left('reads'),left('jobs')),help=helpers.map(([to],i)=>work(at.get(to),parts[i].reads[k],parts[i].jobs[k]));
      const copy=ways.reduce((n,w,i)=>n+Math.min(1,parts[i].reads[k])*w.latency+4*parts[i].jobs[k]*(3*latent+2)/(1000*w.bandwidth),
        4*(l.all.jobs[k]/10)*(latent+10)/(1000*slowest));
      return [Math.max(1,Math.ceil(base[a][k]+Math.max(own,...help)+copy)),Math.max(1,Math.round(base[a][k]+own)),...help.map(Math.round)];
    })};
  }
  return {
    site,key,cards:new Map(local.cards.map(c=>[c.id,{pci:c.pci,arch:c.arch}])),
    // Every name in a request is checked here, on the machine that answers. A question may be
    // repeated, but the number of different ones is limited for the life of this offer.
    answer(request) {
      const {cards,splits}=validatePriceRequest(request,model,local.modelSha256);
      need(cards.every(id=>at.has(id)),'the request names a card that has no price');
      const fresh=splits.map(splitKey).filter(q=>!questions.has(q));
      need(questions.size+fresh.length<=maxSessionSplits,'too many different questions in one session');
      fresh.forEach(q=>questions.add(q));
      const answer={version:1,modelSha256:local.modelSha256,
        shapes:shapes.map(({phase,rows,count})=>({phase,rows,share:Math.round(count/total(phase)*1e6)/1e6})),
        whole:cards.map(id=>({card:id,us:layers.map((_,i)=>whole(at.get(id),i+1))})),splits:splits.map(split)};
      need(Buffer.byteLength(JSON.stringify(answer))<=maxPriceAnswer,'the answer would be too long. Ask for fewer splits at once');
      return answer;
    },
    // Remembers the sets of a route that came from these prices. Others may be in the list already.
    keep(moves,file) {
      const mine=moves.filter(m=>m.site===site);
      // A matching digest alone doesn't authorize another card pair or a
      // different grouping of helpers. Recheck before persisting anything.
      for(const layer of new Set(mine.map(m=>m.layer))) {
        const group=mine.filter(m=>m.layer===layer),from=group[0].from;
        const helpers=group.map(m=>[m.to,m.experts]);
        need(group.every(m=>m.from===from)&&quoted.has(signature({layer,from,helpers},group.map(m=>m.set))),
          'the route uses a split that was not offered');
      }
      if(mine.length) keepSets(file,model,local.modelSha256,key,this.sets(mine));
    },
    // The numbers behind the digests of a route, for the private list of this machine.
    sets(moves) {
      return moves.filter(m=>m.site===site).map(m=>{
        const found=offered.get(m.set);
        need(found&&found.layer===m.layer&&found.ids.length===m.experts,'the route names a set that was not offered');
        return found;
      });
    }
  };
}

// Adds sets to the private list of this machine. A new file with its own mode, then one step
// into place: never half a list. Sets that an earlier route used stay in it.
export function keepSets(file,model,modelSha256,key,sets) {
  let old=[];
  if(existsSync(file)) {
    const {value:list}=readPrivateDocument(file,model,modelSha256);
    need(list.key===key,'the private list has another key');
    old=list.sets;
  }
  const known=new Set(old.map(s=>privateSet(key,modelSha256,s.layer,s.ids)));
  const fresh=sets.filter(s=>!known.has(privateSet(key,modelSha256,s.layer,s.ids)));
  if(!fresh.length) return;
  writePrivateDocument(file,model,{kind:privateListKind,modelSha256,key,sets:[...old,...fresh]});
}

// Naming `file` is the owner's consent as well: without it there are no prices. Its paths
// and its content never appear in a message.
export function loadPricer(file,listFile,model,modelSha256,options={}) {
  need(listFile,'MOENET_EXPERT_PRIVATE has to name the private list, even if the file does not exist yet');
  let settings,profiles;
  try {
    const json=path=>JSON.parse(readFileSync(path,'utf8').replace(/^\uFEFF/,''));
    settings=json(file)[model];
    profiles=settings.profiles.map(p=>json(resolve(dirname(file),p)));
  } catch {need(false,'cannot read the settings or a usage profile on this machine');}
  need(settings.modelSha256===modelSha256,'the settings were made for another model');
  const key=existsSync(listFile)?readPrivateDocument(listFile,model,modelSha256).value.key:undefined;
  return privatePricer(model,settings,profiles,{...options,key});
}

// The prices of this machine, if its owner set MOENET_EXPERT_PRIVATE_PRICES to the settings
// file. They have to describe every card that this machine offers.
export function localPricer({id:site,manifestSha256,devices},{source=process.env,model='flash'}={}) {
  const file=source.MOENET_EXPERT_PRIVATE_PRICES;
  if(!file) return;
  const pricer=loadPricer(file,source.MOENET_EXPERT_PRIVATE,model,manifestSha256,{
    layerMs:Object.fromEntries(devices.map(d=>[d.id,model==='flash'?d.flashLayerMs:d.layerMs]))});
  const enrolled=new Set(devices.map(d=>d.id));
  need(pricer.site===site,'the settings are for the site '+pricer.site+', not '+site);
  for(const d of devices) {
    const c=pricer.cards.get(d.id);
    need(c&&(c.pci===undefined||c.pci===(d.pci??d.worker?.pci))&&(c.arch===undefined||c.arch===d.worker?.arch),
      'the settings do not describe '+d.id+' as it is now');
  }
  return {...pricer,answer(q) {
    const {cards,splits}=validatePriceRequest(q,model,manifestSha256);
    need(cards.every(id=>enrolled.has(id))&&splits.every(s=>enrolled.has(s.from)&&s.helpers.every(([to])=>enrolled.has(to))),
      'the request names a card outside this offer');
    return pricer.answer(q);
  }};
}
