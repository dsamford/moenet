// Local diagnostic only. Never merge histograms across files: an ordinal
// can belong to another machine and snapshots of one worker are cumulative.
import {readFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {pathToFileURL} from 'node:url';
import {parseArgs} from 'node:util';

const phases=['prefill','verify','inference','warmup'];
const nat=n=>Number.isSafeInteger(n)&&n>=0;
const label=s=>typeof s==='string'&&/^[A-Za-z0-9_.:+-]{1,96}$/.test(s);
function check(ok) { if(!ok) throw Error('Invalid native expert profile'); }

// Older writers have no completeness signal. Never turn absence into a
// guarantee, or a positive loss count into a complete sample.
function status(p) {
  check(p?.kind==='moenet-expert-stats-v1');
  check(p.complete===undefined||typeof p.complete==='boolean');
  check(p.droppedBatches===undefined||nat(p.droppedBatches));
  return {complete:p.droppedBatches>0?false:p.complete??null,droppedBatches:p.droppedBatches??null};
}

// Only this error's fixed text and validated counts are safe for the CLI.
export class IncompleteProfile extends Error {}
export function requireCompleteProfile(p) {
  const s=status(p);
  if(s.complete===false)
    throw new IncompleteProfile('Incomplete profile. Dropped batches '+(s.droppedBatches??'unknown')+'. Collect a complete snapshot before analysis.');
}

function timing(t) {
  check([t?.mean,t?.p50,t?.p95].every(x=>Number.isFinite(x)&&x>=0)&&t.p50<=t.p95);
  return {mean:t.mean,p50:t.p50,p95:t.p95};
}

function intervals(b,overlap) {
  const routedMs=b.routedMs==null?null:timing(b.routedMs);
  if(b.mainMs==null&&b.overlapMs==null) return {routedMs};
  check(overlap&&routedMs);
  const mainMs=timing(b.mainMs),overlapMs=timing(b.overlapMs);
  for(const key of ['mean','p50','p95'])
    check(overlapMs[key]<=Math.min(mainMs[key],routedMs[key])+1e-6);
  return {routedMs,mainMs,overlapMs};
}

// Use the same block-wide baseline on both devices, including when the
// helper only hosts a few IDs. A zero count is absence of evidence.
function demand(used,slots,mean,top) {
  const cold=used.filter(([,n])=>n<=mean/2).sort((a,b)=>a[1]-b[1]||a[0]-b[0]);
  return {selections:used.reduce((sum,[,n])=>sum+n,0),hot:used.filter(([,n])=>n>=2*mean).length,
    cold:cold.length,unused:slots-used.length,mostUsed:used.slice(0,top),coldest:cold.slice(0,top)};
}

export function summarizeProfile(p,top=5) {
  check(nat(top)&&top>=1&&top<=64&&p?.kind==='moenet-expert-stats-v1');
  const {model,backend,arch,path,device,overlap,helper,placed}=p;
  check([model,backend,arch,path].every(label)&&nat(device)&&typeof overlap==='boolean');
  const header={model,backend,arch,path,device,overlap,...status(p)};
  // Recording can stop before even one batch, or midway through a group.
  // Report the failure without ranking a potentially biased subset.
  if(header.complete===false) return {...header,batches:[],blocks:[]};
  const coactivations=p.coactivations??[];
  check(Array.isArray(p.batches)&&p.batches.length>0&&Array.isArray(p.blocks)&&Array.isArray(coactivations));
  // Old writers omitted the switch. A writer that declares it must agree
  // with the actual data before a missing table can mean counts only.
  if(p.pairs!==undefined) {
    check(typeof p.pairs==='boolean');
    check(p.pairs?(!p.blocks.length||coactivations.length>0):coactivations.length===0);
  }
  // The isolated checker stores all 512 counters too. Its fixture geometry
  // follows host/check.cpp, never inferred from the highest observed ID.
  const synthetic=model==='synthetic-nano'||model==='synthetic-flash',firstBlock=p.blocks[0];
  const topK=synthetic&&firstBlock?.selections===4*firstBlock?.count*firstBlock?.rows?4:10;
  const experts=synthetic?(topK===4?96:24):512,pairsPerRow=topK*(topK-1)/2;
  const mixed=helper?.backend!==undefined;
  if(mixed) check(['cuda','hip','sycl'].includes(helper.backend)&&['cuda','hip','sycl'].includes(backend)&&helper.backend!==backend);
  if(helper!==undefined) check(nat(helper?.block)&&helper.block<64&&nat(helper.device)&&(mixed||helper.device!==device)&&
    nat(helper.firstExpert)&&helper.firstExpert>0&&helper.firstExpert<experts);
  // An expert list instead of a suffix: which experts each helper of a block holds.
  const lists=new Map();
  if(placed!==undefined) {
    check(helper===undefined&&Array.isArray(placed)&&placed.length>0);
    for(const x of placed) {
      check(nat(x?.block)&&x.block<64&&label(x.backend)&&Array.isArray(x.experts)&&x.experts.length>0&&
        x.experts.every((e,i)=>nat(e)&&e<experts&&(!i||e>x.experts[i-1])));
      if(!lists.has(x.block)) lists.set(x.block,[]);
      check(!lists.get(x.block).some(o=>o.experts.some(e=>x.experts.includes(e))));
      lists.get(x.block).push(x);
    }
  }
  const shapes=new Map(),groups=new Map();
  for(const {phase,rows,count,rolledBackRows,decodeMs} of p.batches) {
    const key=phase+'/'+rows;
    check(phases.includes(phase)&&nat(rows)&&rows>=1&&rows<=16&&nat(count)&&count&&nat(rolledBackRows)&&!shapes.has(key));
    shapes.set(key,{phase,rows,count,rolledBackRows,decodeMs:decodeMs==null?null:timing(decodeMs)});
  }
  for(const b of p.blocks) {
    const {block,phase,rows,count,selections,activationCounts,helperBatches,helperSelections,helperRows,distinctExpertSum}=b;
    check(nat(block)&&block<64&&phases.includes(phase)&&nat(rows)&&nat(count)&&shapes.get(phase+'/'+rows)?.count===count);
    check(nat(selections)&&selections===rows*count*topK&&nat(helperSelections)&&helperSelections<=selections&&
      nat(helperBatches)&&helperBatches<=count&&nat(distinctExpertSum)&&distinctExpertSum>=count*topK&&
      distinctExpertSum<=Math.min(selections,count*experts));
    check(Array.isArray(activationCounts)&&activationCounts.length===512&&activationCounts.every((n,i)=>nat(n)&&n<=(i<experts?rows*count:0))&&
      activationCounts.reduce((a,n)=>a+n,0)===selections);
    const start=helper?.block===block?helper.firstExpert:experts,list=lists.get(block);
    const delegated=(n,batches,rowCount,ids)=>check(ids.reduce((a,e)=>a+activationCounts[e],0)===n&&nat(rowCount)&&nat(batches)&&
      batches<=rowCount&&rowCount<=batches*rows&&rowCount<=n&&n<=rowCount*Math.min(topK,ids.length));
    delegated(helperSelections,helperBatches,helperRows,list?list.flatMap(x=>x.experts):Array.from({length:experts-start},(_,i)=>start+i));
    check(list?Array.isArray(b.placed)&&b.placed.length===list.length:b.placed===undefined);
    if(list) for(const [i,x] of list.entries()) delegated(b.placed[i]?.selections,b.placed[i]?.batches,b.placed[i]?.rows,x.experts);
    const key=block+'/'+phase;
    if(!groups.has(key)) groups.set(key,{block,phase,counts:new Float64Array(512),selections:0,widths:[]});
    const g=groups.get(key);
    check(!g.widths.some(x=>x.rows===rows));
    g.selections+=selections;
    for(let i=0;i<512;i++) g.counts[i]+=activationCounts[i];
    g.widths.push({rows,count,...intervals(b,overlap),meanDistinct:distinctExpertSum/count,helperBatches,helperSelections,helperRows,
      ...(list&&{placed:b.placed.map(({selections,batches,rows})=>({selections,batches,rows}))})});
  }
  for(const {block,phase,pairs,distinctPairs,top:list} of coactivations) {
    const g=groups.get(block+'/'+phase);
    check(g&&g.block===block&&g.phase===phase&&!g.strongest&&nat(pairs)&&pairs===g.selections/topK*pairsPerRow&&
      nat(distinctPairs)&&distinctPairs>=pairsPerRow&&distinctPairs<=pairs&&
      Array.isArray(list)&&list.length===Math.min(distinctPairs,64));
    const seen=new Set(),incident=new Float64Array(512);
    let exportedEvents=0;
    for(const item of list) {
      check(Array.isArray(item)&&item.length===3);
      const [a,b,n]=item;
      check(nat(a)&&nat(b)&&a<b&&b<512&&nat(n)&&n>0&&n<=Math.min(g.counts[a],g.counts[b])&&!seen.has(a*512+b));
      seen.add(a*512+b);
      exportedEvents+=n;
      incident[a]+=n;
      incident[b]+=n;
    }
    // Each selection participates in topK-1 pairs. No missing pair can have
    // more votes than the last entry in the native top-64 export.
    const ranked=list.slice().sort((a,b)=>b[2]-a[2]||a[0]-b[0]||a[1]-b[1]);
    const omitted=distinctPairs-ranked.length,remaining=pairs-exportedEvents;
    const active=g.counts.filter(n=>n>0).length;
    check(distinctPairs<=active*(active-1)/2&&remaining>=omitted&&remaining<=omitted*ranked.at(-1)[2]&&
      incident.every((n,id)=>n<=(topK-1)*g.counts[id]));
    g.strongest=ranked.slice(0,top);
    g.coactivation={pairs,distinctPairs,exportedPairs:ranked.length,exportedEvents,truncated:omitted>0};
  }
  const blocks=Array.from(groups.values(),({block,phase,counts,selections,widths,strongest=null,coactivation=null})=>{
    // A disabled export is distinct from a partial or malformed export.
    check((!coactivations.length||strongest)&&nat(selections));
    const used=Array.from(counts,(n,id)=>[id,n]).filter(([,n])=>n>0).sort((a,b)=>b[1]-a[1]||a[0]-b[0]);
    const mean=selections/experts,first=helper?.block===block?helper.firstExpert:experts;
    const list=lists.get(block)??[],where=new Map(list.flatMap((x,i)=>x.experts.map(e=>[e,x.backend+' helper '+(i+1)])));
    const owner=id=>where.get(id)??(id<first?device:helper.device);
    const runtime=id=>id<first?backend:helper.backend;
    const range=(lo,hi)=>({device:owner(lo),...(mixed&&{backend:runtime(lo)}),firstExpert:lo,lastExpert:hi-1,
      ...demand(used.filter(([id])=>id>=lo&&id<hi),hi-lo,mean,top)});
    // Listed experts are no range. Then every device gives their number instead.
    const devices=list.length?[device,...list.map((x,i)=>x.backend+' helper '+(i+1))].map((at,i)=>{
      const n=i?list[i-1].experts.length:experts-where.size;
      return {device:at,experts:n,...demand(used.filter(([id])=>owner(id)===at),n,mean,top)};
    }):[range(0,first)];
    if(!list.length&&first<experts) devices.push(range(first,experts));
    if(coactivation) coactivation.top=strongest.map(([a,b,count])=>({experts:[a,b],devices:[owner(a),owner(b)],count,...(mixed&&{backends:[runtime(a),runtime(b)]}),
      // Jaccard similarity across observed rows, including speculative rows.
      jaccard:count/(counts[a]+counts[b]-count)}));
    return {block,phase,observedRows:selections/topK,meanSelections:mean,...demand(used,experts,mean,top),strongest,coactivation,devices,
      widths:widths.sort((a,b)=>a.rows-b.rows)};
  });
  return {...header,experts,topK,...(helper&&{helper:{device:helper.device,...(mixed&&{backend:helper.backend}),block:helper.block,firstExpert:helper.firstExpert}}),
    ...(placed&&{placed:placed.map(({block,backend,experts})=>({block,backend,experts}))}),
    batches:[...shapes.values()],blocks};
}

const times=t=>t?[t.mean,t.p50,t.p95].map(x=>x.toFixed(3)).join('/'):'unavailable';
export function renderProfile(p) {
  const lines=[p.model+'  '+p.backend+' '+p.device+'  '+p.arch+'  '+p.path+'  overlap '+(p.overlap?'on':'off'),
    'Profile complete '+(p.complete??'unknown')+'  dropped batches '+(p.droppedBatches??'unknown')];
  if(p.complete===false) return [...lines,'Incomplete profile. Rankings and timings withheld.'].join('\n');
  lines.push('Top '+p.topK+' of '+p.experts,'Phase   rows   batches   decode ms (mean/p50/p95)   rolled back rows');
  for(const b of p.batches) lines.push([b.phase,b.rows,b.count,times(b.decodeMs),b.rolledBackRows].join('   '));
  const ranking=list=>list.map(([id,n])=>id+' × '+n).join(', ')||'-';
  for(const b of p.blocks) {
    const co=b.coactivation;
    lines.push('Block '+b.block+'  '+b.phase+'  observed rows '+b.observedRows+'  selections '+b.selections+
      '  mean/expert '+b.meanSelections.toFixed(3)+'  hot (>=2x mean) '+b.hot+'  cold (>0 to half mean) '+b.cold+'  unused '+b.unused,
      '  Most used  '+ranking(b.mostUsed),'  Coldest observed  '+ranking(b.coldest));
    if(b.meanSelections<2) lines.push('  Too few observations to classify any selected expert as cold.');
    if(b.devices.length>1) for(const d of b.devices) lines.push('  GPU '+(d.backend?d.backend+' ':'')+d.device+'  experts '+(d.experts??d.firstExpert+'-'+d.lastExpert)+
      '  selections '+d.selections+'  hot '+d.hot+'  cold '+d.cold+'  unused '+d.unused+
      '  most used '+ranking(d.mostUsed)+'  coldest '+ranking(d.coldest));
    if(!co) lines.push('  Same-row pairs unavailable');
    else lines.push('  Exported pairs '+co.exportedPairs+'/'+co.distinctPairs+'  events '+co.exportedEvents+'/'+co.pairs+
      (co.truncated?'  truncated':''),'  Same-row pairs  '+co.top.map(({experts,count,jaccard,devices,backends})=>
        experts.join('+')+' × '+count+' (Jaccard '+jaccard.toFixed(3)+(devices[0]!==devices[1]||backends?.[0]!==backends?.[1]?', split':'')+')').join(', '));
    for(const w of b.widths) lines.push('  '+w.rows+' rows  routed ms (mean/p50/p95) '+times(w.routedMs)+
      (w.mainMs?'  main ms '+times(w.mainMs)+'  overlap ms '+times(w.overlapMs):'')+
      '  distinct/batch '+w.meanDistinct.toFixed(2)+(p.helper?.block===b.block?'  helper GPU '+(p.helper.backend?p.helper.backend+' ':'')+p.helper.device+
        '  calls '+w.helperBatches+'/'+w.count+'  rows '+w.helperRows+'  products '+w.helperSelections:'')+
      (w.placed??[]).map((x,i)=>'  helper '+(i+1)+' calls '+x.batches+'/'+w.count+'  rows '+x.rows+'  products '+x.selections).join(''));
  }
  return lines.join('\n');
}

// Hardware qualification compares two fresh processes. Require the full
// observations even when ordinary profile readers accept counts alone.
// Hash counters and rollback state, excluding process IDs, model fingerprints
// and clocks (including timestamps on individual streams).
export function qualificationDigest(p) {
  requireCompleteProfile(p);
  const summary=summarizeProfile(p);
  check(summary.batches.every(b=>b.decodeMs)&&summary.blocks.length>0&&
    summary.blocks.every(g=>g.coactivation&&g.widths.every(w=>w.routedMs&&(!p.overlap||w.overlapMs))));
  const streams=p.streams?.map(({stream,open,complete,promptTokens,finalPosition,blocks})=>{
    check(complete===true);
    return {stream,open,complete,promptTokens,finalPosition,blocks};
  });
  const counters={
    batches:p.batches.map(({decodeMs,...counts})=>counts),
    blocks:p.blocks.map(({routedMs,mainMs,overlapMs,...counts})=>counts),
    coactivations:p.coactivations,totals:p.totals,streams
  };
  return createHash('sha256').update(JSON.stringify(counters)).digest('hex');
}

if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url) {
  const usage='node tools/expert-profile.mjs [--top 1..64] [--json] PROFILE.json [MORE.json ...]';
  try {
    const {values,positionals}=parseArgs({allowPositionals:true,options:{top:{type:'string',default:'5'},json:{type:'boolean'},help:{type:'boolean'}}});
    if(values.help) console.log(usage);
    else {
      check(positionals.length>0);
      const reports=[];
      for(const file of positionals) reports.push(summarizeProfile(JSON.parse(await readFile(file,'utf8')),Number(values.top)));
      console.log(values.json?JSON.stringify(reports,null,2):reports.map(renderProfile).join('\n\n'));
    }
  } catch {
    // Avoid quoting private filenames or fragments of malformed JSON.
    console.error('Could not summarize private expert profile. Check input files and options.\n'+usage);
    process.exitCode=1;
  }
}
