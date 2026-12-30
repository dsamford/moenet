// Plan which GPU runs which routed layers and predict the speed. Offline only:
// this command never opens sockets, loads model weights or touches a device.
import {readFile} from 'node:fs/promises';
import {parseArgs} from 'node:util';
import {pathToFileURL} from 'node:url';
import {addCopies,assignExperts,loadCounts,replay} from './expert-balance.mjs';
import {capacity,evaluate,pools,prepare,readInput,search} from './placement-search.mjs';

const usage=`Usage: node tools/placement.mjs INPUT.json [options]
  --mode serial|pipeline|both   One batch at a time, many in flight, or both (default)
  --counts DIR                  Expert usage counts (radiance-expert-stats/1)
  --holdout F                   Newest share of the count files kept for checking (0.5)
  --layers A=14,B+C=14          Evaluate this placement instead of searching. First of B+C leads
  --splits A,B                  Table of every cut between two cards or pools, in that order
  --set PATH=NUMBER             Replace one input, for example cards.a.freeBytes=2e10. Repeatable.
                                It counts as assumed. --measured PATH=NUMBER counts as measured
  --no-sharing                  Whole layers per card only
  --across-systems              Let cards of different systems share a layer (off by default)
  --json                        Machine-readable result, including each expert's card`;

const gib=n=>(n/2**30).toFixed(2)+' GiB';
const ms=n=>n.toFixed(1)+' ms';
const rate=n=>n.toFixed(1)+' tok/s';
const span=s=>s.end-s.start===1?'layer '+s.start:'layers '+s.start+'-'+(s.end-1);
const names=s=>s.cards.map(c=>c.id).join('+');

function table(rows) {
  const width=rows[0].map((_,i)=>Math.max(...rows.map(r=>String(r[i]).length)));
  return rows.map(r=>('  '+r.map((v,i)=>i?String(v).padStart(width[i]):String(v).padEnd(width[i])).join('  ')).trimEnd()).join('\n');
}

// Paths use card ids and link ends: cards.ID.key, links.A-B.key.
export function override(input,path,value,kind='assumed') {
  if(!Number.isFinite(value)) throw Error('Expected a number for '+path);
  const parts=path.split('.');
  let at=input;
  while(parts.length>1) {
    if(Array.isArray(at)) {
      // IDs may include dots. Match the longest complete ID first.
      let match;
      for(let n=parts.length-1;n>0;n--) {
        const id=parts.slice(0,n).join('.');
        match=at.find(x=>x?.id===id||(x?.a!==undefined&&x.a+'-'+x.b===id));
        if(match) { parts.splice(0,n); break; }
      }
      at=match;
    } else at=Object.hasOwn(at,parts[0])?at[parts.shift()]:undefined;
    if(!at||typeof at!=='object') throw Error('Unknown input path: '+path);
  }
  const optional=path==='model.cutEvery'||(parts[0]==='vramLimitBytes'&&Array.isArray(input.cards)&&input.cards.includes(at));
  if(!parts.length||Array.isArray(at)||(!Object.hasOwn(at,parts[0])&&!optional)) throw Error('Unknown input path: '+path);
  at[parts[0]]={[kind]:value,note:'set on the command line'};
}

function parseStages(p,text) {
  let next=0;
  return text.split(',').map(part=>{
    const [ids,count,extra]=part.split('='),n=Number(count);
    if(extra!==undefined||!Number.isInteger(n)||n<1) throw Error('Expected CARD=LAYERS or CARD+CARD=LAYERS');
    const cards=ids.split('+').map(p.find),s={cards,lead:cards[0],start:next,end:next+n};
    next+=n;
    return s;
  });
}

// Judge each shared stage on counts that were not used to place it.
function balance(p,plan,test) {
  const f=p.model.expertTimeFraction,size={tokens:p.model.batchTokens,picks:p.model.expertsPerToken};
  return plan.stages.filter(s=>s.experts).map(s=>{
    const times=s.cards.map(c=>c.layerMs*f),offsets=s.cards.map(c=>c.offsetMs);
    const none=s.cards.map(()=>[]),spare=s.cards.map(c=>c.copySlots),rows=[];
    for(const [i,x] of s.experts.entries()) {
      const l=s.start+i,seen=(test??p.shares)[l],n=seen.length;
      // Baseline: consecutive expert ids, with the same planned share per card.
      const cut=[];let sum=0;
      for(const share of x.load) cut.push(Math.round(n*(sum+=share)));
      const byId=Int16Array.from({length:n},(_,e)=>cut.findIndex(c=>e<c));
      const copies=addCopies(p.shares[l],x.owner,spare);
      const mean=owner=>{
        const load=times.map(()=>0);
        for(const [e,o] of owner.entries()) load[o]+=seen[e];
        return Math.max(...load.map((v,k)=>v?offsets[k]+v*times[k]:0));
      };
      const run=(owner,copies)=>replay(seen,owner,copies,times,offsets,{...size,seed:l+1}).ms;
      rows.push({layer:l,counts:s.cards.map((_,k)=>x.owner.reduce((c,o)=>c+Number(o===k),0)),
        load:s.cards.map((_,k)=>x.owner.reduce((c,o,e)=>c+(o===k?seen[e]:0),0)),copies:copies.map(c=>c.length),
        meanMs:{byId:mean(byId),placed:mean(x.owner)},
        batchMs:{byId:run(byId,none),placed:run(x.owner,none),copies:run(x.owner,copies)}});
    }
    const mean=get=>rows.reduce((a,r)=>a+get(r),0)/rows.length;
    return {cards:s.cards.map(c=>c.id),start:s.start,end:s.end,heldOut:!!test,
      experts:s.cards.map((_,k)=>mean(r=>r.counts[k])),load:s.cards.map((_,k)=>mean(r=>r.load[k])),
      copies:s.cards.map((_,k)=>mean(r=>r.copies[k])),
      meanMs:{byId:mean(r=>r.meanMs.byId),placed:mean(r=>r.meanMs.placed)},
      batchMs:{byId:mean(r=>r.batchMs.byId),placed:mean(r=>r.batchMs.placed),copies:mean(r=>r.batchMs.copies)}};
  });
}

function describe(p,plan,mode,test) {
  const out=[],{model}=p,home=p.cards[p.coordinator.card].id;
  out.push(table([['stage','layers','count','compute','format','weights','state','spare'],
    ...plan.stages.flatMap(s=>s.cards.map((c,k)=>[c.id+(s.cards.length>1?(c.lead?' (shared, lead)':' (shared)'):''),
      k?'':s.start+'-'+(s.end-1),k?'':s.layers,k?'':ms(s.ms),c.format,gib(c.weightBytes),gib(c.stateBytes),gib(c.spareBytes)]))]));
  out.push('  cycle '+ms(plan.cycleMs)+' = coordinator '+ms(p.coordinator.fixedMs)+
    plan.stages.map(s=>' + '+names(s)+' '+ms(s.ms)).join('')+
    plan.hops.map(h=>' + '+h.from+'>'+h.to+' '+ms(h.ms)+' ('+h.serialMs.toFixed(1)+' send, '+h.latencyMs.toFixed(1)+' latency)').join(''));
  out.push('  one batch at a time: '+rate(plan.serialTokensPerSecond));
  out.push('  pipelined: '+rate(plan.pipelineTokensPerSecond)+', limited by '+plan.bottleneck.name+' at '+ms(plan.bottleneck.ms)+
    ', needs about '+plan.inFlight+(plan.inFlight===1?' batch':' batches')+' in flight');
  for(const b of balance(p,plan,test)) {
    out.push('  experts on '+b.cards.join('+')+', mean per layer'+(b.heldOut?', judged on held-out counts':p.uniform?', no counts given so all equally popular':', judged on the counts used to place')+':');
    out.push(table([['card','experts','share of work','second copies'],...b.cards.map((id,k)=>
      [id,b.experts[k].toFixed(0),(100*b.load[k]).toFixed(1)+'%',b.copies[k].toFixed(0)])]).replace(/^/gm,'  '));
    out.push('    expert time per layer in simulated '+model.batchTokens+'-token batches: '+b.batchMs.byId.toFixed(3)+' ms split by id, '+
      b.batchMs.placed.toFixed(3)+' ms placed, '+b.batchMs.copies.toFixed(3)+' ms with copies (copies are not in the prediction)');
  }
  // Explain each choice by what the best alternative would cost.
  if(mode) {
    const used=new Set(plan.stages.flatMap(s=>s.cards.map(c=>c.index))),better=mode==='serial'?'cycleMs':'bottleneck';
    const cost=x=>better==='cycleMs'?x.cycleMs:x.bottleneck.ms,what=mode==='serial'?'cycle':'slowest step';
    const room=capacity(p);
    for(const [i,c] of p.cards.entries()) {
      if(used.has(i)) continue;
      const other=room[i].reason?null:search(p,mode,{must:[i]});
      out.push('  '+c.id+' is unused: '+(room[i].reason??(!other?'no route or placement can include it':
        cost(other)>cost(plan)+.05?'the best placement with it has a '+what+' of '+ms(cost(other))+' instead of '+ms(cost(plan)):
        'it does not make the '+what+' shorter')));
    }
    if(plan.stages.some(s=>s.cards.length>1)) {
      const other=search({...p,stages:p.stages.filter(t=>t.cards.length===1)},mode);
      out.push('  sharing layers: '+(other?'without it the best '+what+' is '+ms(cost(other)):'nothing fits without it')+
        '. Shared layers are available only in the offline planner');
    }
    if(!plan.complete) out.push('  The search stopped at its size limit. This is the best placement found, not a proven optimum.');
    if(!used.has(p.coordinator.card)) out.push('  '+home+' still runs the coordinator');
  }
  return out.join('\n');
}

export function noFit(p) {
  const room=capacity(p),total=room.reduce((n,c)=>n+c.layers,0),L=p.model.layers;
  const home=room[p.coordinator.card];
  if(home.spareBytes<0) return 'Nothing fits: the coordinator and overhead need '+gib(-home.spareBytes)+' more than the VRAM budget on '+home.id+'.';
  return 'Nothing fits: '+L+' layers are needed. Alone, the cards can hold '+
    room.map(c=>c.id+' '+c.layers+(c.reason?' ('+c.reason+')':'')).join(', ')+
    (total>=L?'. Check for a missing link, incompatible cuts or formats, or a split that would revisit a system or site.':'.');
}

async function main(argv) {
  const {values:v,positionals}=parseArgs({args:argv,allowPositionals:true,options:{mode:{type:'string',default:'both'},
    counts:{type:'string'},holdout:{type:'string',default:'0.5'},layers:{type:'string'},splits:{type:'string'},
    set:{type:'string',multiple:true,default:[]},measured:{type:'string',multiple:true,default:[]},
    'no-sharing':{type:'boolean'},'across-systems':{type:'boolean'},json:{type:'boolean'},help:{type:'boolean'}}});
  if(v.help) return console.log(usage);
  if(positionals.length!==1||!['serial','pipeline','both'].includes(v.mode)||(v.layers&&v.splits)) throw Error(usage);
  const input=JSON.parse(await readFile(positionals[0],'utf8'));
  for(const kind of ['set','measured']) for(const text of v[kind]) {
    const i=text.indexOf('=');
    if(i<1||i===text.length-1) throw Error('Expected PATH=NUMBER after --'+kind);
    override(input,text.slice(0,i),Number(text.slice(i+1)),kind==='set'?'assumed':'measured');
  }
  if(v['across-systems']) input.pool={...input.pool,acrossSystems:true};
  const holdout=Number(v.holdout);
  if(!(holdout>0&&holdout<1)) throw Error('Expected --holdout between 0 and 1');
  const counts=v.counts&&await loadCounts(v.counts,readInput(input).model,holdout);
  const p=prepare(input,{expertShares:counts?.train.shares,sharing:!v['no-sharing']});
  const test=counts?.test.shares;

  if(v.splits) {
    const ids=v.splits.split(','),L=p.model.layers,rows=[['split','cycle','serial tok/s','slowest step','pipelined tok/s','limited by']];
    if(ids.length!==2) throw Error('Expected two cards or pools after --splits');
    const cards=ids.flatMap(group=>group.split('+').map(p.find));
    if(new Set(cards).size!==cards.length) throw Error('Each card must appear once in --splits');
    let fits=false;
    for(let n=0;n<=L;n++) {
      if(n<L&&n%p.model.cutEvery) continue;
      const text=[[ids[0],n],[ids[1],L-n]].filter(x=>x[1]).map(x=>x.join('=')).join(',');
      try {
        const e=evaluate(p,parseStages(p,text));
        fits=true;
        rows.push([n+'/'+(L-n),ms(e.cycleMs),e.serialTokensPerSecond.toFixed(1),ms(e.bottleneck.ms),e.pipelineTokensPerSecond.toFixed(1),e.bottleneck.name]);
      } catch(error) { rows.push([n+'/'+(L-n),error.message,'','','','']); }
    }
    if(!fits) process.exitCode=1;
    if(v.json) return console.log(JSON.stringify({assumed:p.assumed,rows},null,2));
    console.log(ids.join(' / ')+'\n'+table(rows));
  } else {
    const plans=v.layers?{given:evaluate(p,parseStages(p,v.layers))}:
      Object.fromEntries((v.mode==='both'?['serial','pipeline']:[v.mode]).map(m=>[m,search(p,m)]));
    const missing=Object.values(plans).some(x=>!x);
    if(missing) process.exitCode=1;
    if(v.json) return console.log(JSON.stringify({kind:'moenet-placement-v1',assumed:p.assumed,capacity:capacity(p),
      ...(missing?{error:noFit(p)}:{plans:Object.fromEntries(Object.entries(plans).map(([k,x])=>[k,
        {...x,plan:undefined,experts:balance(p,x,test),stages:x.stages.map(s=>({...s,experts:s.experts?.map(e=>[...e.owner])}))}]))})},null,2));
    const room=capacity(p);
    console.log('Cards');
    console.log(table([['card','ms per layer','format','free','budget','room for layers','layers alone'],...room.map(c=>
      [c.id,c.fastestMs?.toFixed(2)??'-',c.format??'none',gib(c.freeBytes),gib(c.budgetBytes),gib(Math.max(0,c.spareBytes)),c.layers+(c.reason?' ('+c.reason+')':'')])]));
    console.log('Pools '+(p.acrossSystems?'(across systems allowed)':'(one system each)')+' within '+p.maxRttMs+' ms: '+pools(p).map(g=>g.map(i=>p.cards[i].id).join('+')).join(', '));
    if(counts) console.log('Expert counts: placed on '+counts.train.files+' files ('+(counts.train.tokens/1e6).toFixed(0)+'M tokens), judged on '+
      counts.test.files+' later files ('+(counts.test.tokens/1e6).toFixed(0)+'M tokens)');
    if(missing) console.log('\n'+noFit(p));
    else for(const [mode,plan] of Object.entries(plans)) {
      console.log('\n'+({serial:'Best for one batch at a time',pipeline:'Best for a pipeline',given:'Given placement'})[mode]);
      console.log(describe(p,plan,mode==='given'?undefined:mode,test));
    }
  }
  if(p.assumed.length) console.log('\nAssumed, not measured. The predictions depend on these:\n'+
    p.assumed.map(a=>'  '+a.name+' = '+a.value+(a.note?' ('+a.note+')':'')).join('\n'));
  console.log('\nPredictions cover batches of '+p.model.batchTokens+' known tokens. A pipeline helps prompt processing or several sequences. '+
    'It does not speed up\none sequence that generates one token after another.');
}

if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url) {
  main(process.argv.slice(2)).catch(error=>{ console.error(error.message); process.exitCode=1; });
}
