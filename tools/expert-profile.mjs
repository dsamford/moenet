// Local diagnostic only. Never merge histograms across files: an ordinal
// can belong to another machine and snapshots of one worker are cumulative.
import {readFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import {parseArgs} from 'node:util';

const phases=['prefill','verify','inference','warmup'];
const nat=n=>Number.isSafeInteger(n)&&n>=0;
const label=s=>typeof s==='string'&&/^[A-Za-z0-9_.:+-]{1,96}$/.test(s);
function check(ok) { if(!ok) throw Error('Invalid native expert profile'); }
function timing(t) {
  check([t?.mean,t?.p50,t?.p95].every(x=>Number.isFinite(x)&&x>=0)&&t.p50<=t.p95);
  return {mean:t.mean,p50:t.p50,p95:t.p95};
}

export function summarizeProfile(p,top=5) {
  check(nat(top)&&top>=1&&top<=64&&p?.kind==='moenet-expert-stats-v1');
  const {model,backend,arch,path,device,overlap,helper}=p;
  check([model,backend,arch,path].every(label)&&nat(device)&&typeof overlap==='boolean');
  check(Array.isArray(p.batches)&&p.batches.length>0&&Array.isArray(p.blocks)&&Array.isArray(p.coactivations));
  if(helper!==undefined) check(nat(helper?.block)&&nat(helper.device)&&nat(helper.firstExpert)&&helper.firstExpert<512);
  const shapes=new Map(),groups=new Map();
  for(const {phase,rows,count,rolledBackRows,decodeMs} of p.batches) {
    const key=phase+'/'+rows;
    check(phases.includes(phase)&&nat(rows)&&rows>=1&&rows<=16&&nat(count)&&count&&nat(rolledBackRows)&&!shapes.has(key));
    shapes.set(key,{phase,rows,count,rolledBackRows,decodeMs:timing(decodeMs)});
  }
  for(const b of p.blocks) {
    const {block,phase,rows,count,selections,activationCounts,helperBatches,helperSelections,distinctExpertSum}=b;
    check(nat(block)&&block<64&&phases.includes(phase)&&nat(rows)&&nat(count)&&shapes.get(phase+'/'+rows)?.count===count);
    check(nat(selections)&&selections===rows*count*10&&nat(helperSelections)&&helperSelections<=selections&&
      nat(helperBatches)&&helperBatches<=count&&nat(distinctExpertSum)&&distinctExpertSum<=selections);
    check(Array.isArray(activationCounts)&&activationCounts.length===512&&activationCounts.every(n=>nat(n)&&n<=rows*count)&&
      activationCounts.reduce((a,n)=>a+n,0)===selections);
    const key=block+'/'+phase;
    if(!groups.has(key)) groups.set(key,{block,phase,counts:new Float64Array(512),selections:0,widths:[]});
    const g=groups.get(key);
    check(!g.widths.some(x=>x.rows===rows));
    g.selections+=selections;
    for(let i=0;i<512;i++) g.counts[i]+=activationCounts[i];
    g.widths.push({rows,count,routedMs:timing(b.routedMs),meanDistinct:distinctExpertSum/count,helperBatches,helperSelections});
  }
  for(const {block,phase,pairs,top:list} of p.coactivations) {
    const g=groups.get(block+'/'+phase);
    check(g&&g.block===block&&g.phase===phase&&!g.strongest&&nat(pairs)&&pairs===g.selections/10*45&&
      Array.isArray(list)&&list.length>0&&list.length<=64);
    const seen=new Set();
    for(const item of list) {
      check(Array.isArray(item)&&item.length===3);
      const [a,b,n]=item;
      check(nat(a)&&nat(b)&&a<b&&b<512&&nat(n)&&n>0&&n<=Math.min(g.counts[a],g.counts[b])&&!seen.has(a*512+b));
      seen.add(a*512+b);
    }
    g.strongest=list.slice().sort((a,b)=>b[2]-a[2]||a[0]-b[0]||a[1]-b[1]).slice(0,top);
  }
  const blocks=Array.from(groups.values(),({block,phase,counts,selections,widths,strongest})=>{
    check(strongest&&nat(selections));
    const used=Array.from(counts,(n,id)=>[id,n]).filter(([,n])=>n>0).sort((a,b)=>b[1]-a[1]||a[0]-b[0]);
    const hot=used.filter(([,n])=>n>=2*selections/512).length;
    return {block,phase,selections,hot,unused:512-used.length,mostUsed:used.slice(0,top),strongest,
      widths:widths.sort((a,b)=>a.rows-b.rows)};
  });
  return {model,backend,arch,path,device,overlap,...(helper&&{helper:{device:helper.device,block:helper.block,firstExpert:helper.firstExpert}}),
    batches:[...shapes.values()],blocks};
}

const times=t=>[t.mean,t.p50,t.p95].map(x=>x.toFixed(3)).join('/');
export function renderProfile(p) {
  const lines=[p.model+'  '+p.backend+' '+p.device+'  '+p.arch+'  '+p.path+'  overlap '+(p.overlap?'on':'off'),
    'Phase   rows   batches   decode ms (mean/p50/p95)   rolled back rows'];
  for(const b of p.batches) lines.push([b.phase,b.rows,b.count,times(b.decodeMs),b.rolledBackRows].join('   '));
  for(const b of p.blocks) {
    lines.push('Block '+b.block+'  '+b.phase+'  selections '+b.selections+'  hot (>=2x mean) '+b.hot+'  unused '+b.unused,
      '  Most used  '+b.mostUsed.map(([id,n])=>id+' × '+n).join(', '),
      '  Same-row pairs  '+b.strongest.map(([a,c,n])=>a+'+'+c+' × '+n).join(', '));
    for(const w of b.widths) lines.push('  '+w.rows+' rows  routed ms (mean/p50/p95) '+times(w.routedMs)+
      '  distinct/batch '+w.meanDistinct.toFixed(2)+(p.helper?.block===b.block?'  helper GPU '+p.helper.device+
        '  calls '+w.helperBatches+'/'+w.count+'  products '+w.helperSelections:''));
  }
  return lines.join('\n');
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
