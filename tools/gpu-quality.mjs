import {createHash} from 'node:crypto';
import {readFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';

// Offline, deterministic checks of the public Northport exercise. A claim
// counts only when it can be associated with an explicit dispatch number.
// Unseen, incomplete and unrecognized fields are unknown, not wrong.
function keyFor(prompt) {
  const rows=new Map();
  const pattern=/Dispatch (\d+), ([^.]+)\. The (\d\d:\d\d) inspection recorded (\d+) passengers waiting and (\d+) open bays\. ([^.]+)\. (No further action is required|The special recovery word is ([A-Z]+))\./g;
  for(const [source,id,station,time,p,b,maintenance,action,word] of prompt.matchAll(pattern)) {
    if(Number(id)!==rows.size+1) throw Error('Invalid source dispatch sequence');
    rows.set(Number(id),{source,station,time,passengers:Number(p),openBays:Number(b),maintenance,
      action:word?undefined:action,word});
  }
  const request=/recovery words for dispatches (\d+), (\d+) and (\d+), in that order/.exec(prompt);
  const expected=request?.slice(1).map(id=>rows.get(Number(id))?.word);
  if(rows.size!==48||!expected?.every(Boolean)) throw Error('Expected the Northport handover fixture');
  return {rows,expected};
}

function recoveryWords(text,expected) {
  const answer=text.trim().replace(/^(?:the )?(?:special )?recovery words(?: in order)?\s*:\s*/i,'');
  const observed=/^([a-z]+)\s*,\s*([a-z]+)\s*,\s*([a-z]+)(?=[.!;\n]|[ \t]*$)/i.exec(answer)?.slice(1)??[];
  return {expected,observed,exact:expected.every((word,i)=>word===observed[i])};
}

function sections(text) {
  // Accept prose dispatch labels and numbered lists. A list prefix on an
  // explicit label ("1. Dispatch 1") is a single section.
  const labels=/(?:^|\n)[ \t]*(?:[-+][ \t]+)?(\d{1,4})[.)][ \t]+(?:dispatch[ \t]+(?:no\.?[ \t]*)?#?(\d{1,4})\b)?|\bdispatch[ \t]*(?:no\.?[ \t]*)?#?(\d{1,4})\b/gi;
  const markers=[...text.matchAll(labels)];
  return markers.map(([label,list,explicit,id],i)=>({
    id:Number(explicit??id??list),
    body:text.slice(markers[i].index+label.length,markers[i+1]?.index??text.length)
  }));
}

const normalize=s=>s.replace(/\s+/g,' ').trim().toLowerCase();
function stationNames(text,names) {
  const station=text.replace(/^[\s.,:;#)\-–—]+/,'').replace(/^(?:station(?: name)?\s*[:\-]\s*|at )/i,'');
  // Recognize the name in the heading, never an arbitrary station mentioned
  // later as part of a transfer or a maintenance note.
  const known=names.find(n=>station.startsWith(n)&&!/[a-zA-Z]/.test(station[n.length]??''));
  if(known) return [known];
  // An unknown but complete title can conflict. A title cut off at the cap
  // or a phrase in free prose gives insufficient evidence.
  const title=/^([A-Z][a-z]+(?: [A-Z][a-z]+){0,3})\s*(?=[.,:;(–—\-]|\n)/.exec(station);
  return title&&!/^(Time|Passengers|Inspection|Station|Maintenance|Bays|Action)$/.test(title[1])?[title[1]]:[];
}

function times(text) {
  return [...text.matchAll(/\b([01]?\d|2[0-3]):([0-5]\d)(?:\s*([ap])\.?m\.?)?\b/gi)].map(([,h,m,period])=>{
    const hour=period?Number(h)%12+(period.toLowerCase()==='p'?12:0):Number(h);
    return String(hour).padStart(2,'0')+':'+m;
  });
}

// Restrict a claim to one line. "Passengers: 8" and "Open bays: 1"
// on adjacent lines must not become a claim of eight open bays.
const passengers=/(?<![\d:])\b(\d+)[ \t]+(?:waiting[ \t]+)?passengers?\b(?![ \t]*[:=])|\bpassengers?(?:[ \t]+(?:count|waiting))?[ \t]*[:=][ \t]*(\d+)\b/gi;
const openBays=/(?<![\d:])\b(\d+)[ \t]+(?:open[ \t]+)?bays?\b(?![ \t]*[:=])|\b(?:open[ \t]+)?bays?(?:[ \t]+open)?[ \t]*[:=][ \t]*(\d+)\b/gi;
function counts(text,pattern,capped) {
  const values=[];
  for(const found of text.matchAll(pattern)) {
    // A label followed by the last digit of the output may be incomplete.
    if(found[2]&&capped&&found.index+found[0].length===text.length) continue;
    values.push(Number(found[1]??found[2]));
  }
  return values;
}

function repetitions(tokens,text) {
  // Long repeated phrases are diagnostic. The source contains intentional
  // boilerplate, so this is not itself an error count.
  const seen=new Set(),lines=new Set();
  let repeated16Grams=0,repeatedLines=0;
  for(let i=16;i<=tokens.length;i++) {
    const key=tokens.slice(i-16,i).join(',');
    if(seen.has(key)) repeated16Grams++;
    seen.add(key);
  }
  for(const line of text.split('\n').map(normalize).filter(s=>s.length>=32)) {
    if(lines.has(line)) repeatedLines++;
    lines.add(line);
  }
  return {total16Grams:Math.max(0,tokens.length-15),repeated16Grams,repeatedLines};
}

// Extended handover gates apply to free generation. A capped answer can
// demonstrate the requested structure before covering all 48 stations.
// Report coverage separately and never treat an empty answer as a pass.
const words=s=>s.toLowerCase().match(/[a-z0-9]+(?:[-':][a-z0-9]+)*/g)??[];
function promptCopy(prompt,rows,text) {
  // Do not index the entire million-token filler. Use the public instructions,
  // dispatches and the fixed depot boilerplate. A single quoted maintenance
  // sentence is legitimate, so require 24 consecutive source words.
  const answer=words(text);
  function overlap(source,width) {
    const terms=words(source),windows=new Set();
    for(let i=width;i<=terms.length;i++) windows.add(terms.slice(i-width,i).join(' '));
    for(let i=width;i<=answer.length;i++) {
      if(windows.has(answer.slice(i-width,i).join(' '))) return true;
    }
    return false;
  }
  const instructions=prompt.slice(0,prompt.indexOf('Dispatch 1,'))+
    prompt.slice(prompt.lastIndexOf('End of handover.'));
  const thresholds={instructionWords:10,dispatchWords:24};
  const instructionEcho=overlap(instructions,thresholds.instructionWords);
  const dispatchCopy=overlap(Array.from(rows.values(),r=>r.source).join(' '),thresholds.dispatchWords);
  const depotCopy=/the depot supervisor checked the doors seats and mirrors all buses passed inspection/.test(answer.join(' '));
  return {passed:!instructionEcho&&!dispatchCopy&&!depotCopy,instructionEcho,dispatchCopy,depotCopy,thresholds};
}

function repetitionGate(tokens,summary) {
  // Compare identical tokens at every separation. Capping the running match
  // by that separation prevents a short loop from overlapping itself.
  let longest=0;
  for(let gap=1;gap+longest<tokens.length;gap++) {
    let run=0;
    for(let i=gap;i<tokens.length;i++) {
      run=tokens[i]===tokens[i-gap]?run+1:0;
      longest=Math.max(longest,Math.min(gap,run));
    }
  }
  // Northport repeats field names. Allow brief boilerplate, but flag a
  // station-sized loop or pervasive repetition in a substantial sample.
  const fraction=summary.repeated16Grams/Math.max(1,summary.total16Grams);
  const thresholds={spanTokens:128,minimumWindows:64,windowFraction:0.30};
  return {passed:longest<thresholds.spanTokens&&
    (summary.total16Grams<thresholds.minimumWindows||fraction<thresholds.windowFraction),
    longestRepeatedSpanTokens:longest,repeated16Fraction:fraction,thresholds};
}

// The public exercise uses two-digit counts. Recognize both "twenty-five"
// and "twenty five" without requiring a fixed sentence or field order.
const small='zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split(' ');
const tens='x x twenty thirty forty fifty sixty seventy eighty ninety'.split(' ');
const numbers=Array.from({length:100},(_,n)=>small[n]??tens[Math.floor(n/10)]+(n%10?' '+small[n%10]:''));
const spoken=new RegExp('\\b('+[...numbers].reverse().join('|')+')\\b','g');
const withHours=/\b(?:0 )?([01]?\d|2[0-3]) (hundred|[0-5]?\d) (?:hours?|hrs?)\b/g;
// Without "hours", require a time cue or field boundary and a complete
// clock field. "Zero six" alone is incomplete, and a passenger count
// immediately following the hour must never supply the minutes.
const withoutHours=/(?:^|[,;.] *|\b(?:at|inspection|time)[:=]? )(?:0 )?([1-9]|1\d|2[0-3]) (hundred|[0-5]?\d)(?=[,;.!?]|$)/g;
function inspectReadback(body,blocks,rows,id,conflicts) {
  const truth=rows.get(id);
  const marker=/\b(?:radio(?:\s+(?:read[ -]?back|confirmation))?|read[ -]?back)\s*[:=–—-]\s*/i.exec(body);
  const readback=marker?body.slice(marker.index+marker[0].length):blocks.length>=3?blocks.at(-1):'';
  if(!readback) return false;
  const raw=normalize(readback).replace(/[-‐‑]/g,' ');
  const numeric=raw.replace(spoken,w=>String(numbers.indexOf(w)));
  const time=times(raw);
  for(const pattern of [withHours,withoutHours]) {
    for(const [,h,m] of numeric.matchAll(pattern))
      time.push(h.padStart(2,'0')+':'+(m==='hundred'?'00':m.padStart(2,'0')));
  }
  const station=Array.from(rows.values(),r=>r.station).filter(name=>raw.includes(normalize(name)));
  const observed={station,time,passengers:counts(numeric,passengers,false),openBays:counts(numeric,openBays,false)};
  for(const [field,values] of Object.entries(observed)) {
    if(values.some(value=>value!==truth[field]))
      conflicts.push({id,field,expected:truth[field],observed:[...new Set(values)],source:'readback'});
  }
  return !/\d/.test(raw)&&
    Object.values(observed).every(values=>values.length>0)&&/\b(?:action|follow up|recovery|word)\b/.test(raw);
}

function extendedGates(prompt,rows,parts,text,tokens,quality,range={first:1,count:rows.size}) {
  const readbackConflicts=[],unsupportedNoAction=[];
  // Ignore an optional index of recovery names before Dispatch 1. Full
  // repeated dispatches, including contradictory claims, remain evidence.
  const records=parts.slice();
  while(records.length&&records[0].id!==range.first) {
    const {id,body}=records[0],word=rows.get(id)?.word;
    if(!word||!body.includes(word)||/\b(?:passengers?|bays?|inspection)\b/i.test(body)) break;
    records.shift();
  }
  const ordered=records.every(({id},i)=>rows.has(id)&&id===i+range.first);
  const clipped=quality.generation.hitCap&&records.length>0&&!/[.!?]["']?\s*$/.test(records.at(-1).body);
  const completed=clipped?records.slice(0,-1):records;
  let labeled=0,readbacks=0,paragraphs=0,inWordRange=0;
  for(const {id,body} of completed) {
    const truth=rows.get(id);
    if(!truth) continue;
    const brief=body.trim().replace(/\s+\d+[.)]$/,'');
    const blocks=brief.split(/\n\s*\n/),list=blocks[0];
    if(/\b(?:inspection(?: time)?|time)\s*[:=–—-]\s*\d\d?:\d\d/i.test(list)&&
       /\b(?:waiting )?passengers?(?: waiting| count)?\s*[:=–—-]\s*\d/i.test(list)&&
       /\b(?:open )?bays?(?: open)?\s*[:=–—-]\s*\d/i.test(list)&&
       /\bmaintenance(?: notes?)?\s*[:=–—-]/i.test(list)&&
       /\b(?:action|recovery word)(?: required)?\s*[:=–—-]/i.test(list)) labeled++;
    const count=words(brief).length+2; // Include "Dispatch N".
    if(count>=100&&count<=120) inWordRange++;
    if(blocks.length>=3&&blocks.slice(-2).every(p=>/[.!?]/.test(p)&&words(p).length>=5)) paragraphs++;
    if(inspectReadback(brief,blocks,rows,id,readbackConflicts)) readbacks++;
    if(truth.word&&/\bno (?:further )?action\b/i.test(brief)) unsupportedNoAction.push(id);
  }
  const checked=completed.length;
  const instructionCompliance={
    passed:quality.recovery.exact&&ordered&&checked>0&&
      (quality.generation.hitCap||checked===range.count)&&!unsupportedNoAction.length&&
      [labeled,readbacks,paragraphs,inWordRange].every(n=>n===checked),
    checked,excludedPartial:clipped,ordered,labeled,readbacks,paragraphs,inWordRange,unsupportedNoAction
  };
  const checks={instructionCompliance,promptCopy:promptCopy(prompt,rows,text),
    contradictions:{passed:!quality.conflicts.length&&!readbackConflicts.length,
      fieldConflicts:quality.conflicts,readbackConflicts},
    repetition:repetitionGate(tokens,quality.repetition)};
  const failed=Object.keys(checks).filter(name=>!checks[name].passed);
  return {passed:!failed.length,failed,checks};
}

export function scoreHandover(fixture,row) {
  const {rows,expected}=keyFor(fixture.inputs.check);
  const {stop,tokens}=row;
  const capped=stop==='cap';
  if(!['cap','eog'].includes(stop)||!Array.isArray(tokens)||!tokens.length||
     tokens.length>fixture.cap||(capped&&tokens.length!==fixture.cap)||typeof row.text!=='string')
    throw Error('Invalid handover completion');
  const text=row.text.replace(/[*_\x60]/g,'').replace(/^[ \t]*[>#]+[ \t]*/gm,'');
  const parts=sections(text),claims=new Map(),duplicates=new Set(),unexpected=new Set();
  const names=Array.from(rows.values(),d=>d.station);
  const fields=Object.fromEntries(['station','time','passengers','openBays'].map(k=>
    [k,{correct:0,conflicting:0,unknown:0}]));
  for(const part of parts) {
    const {id,body}=part;
    if(!rows.has(id)) {unexpected.add(id);continue;}
    if(claims.has(id)) duplicates.add(id);
    const claim=claims.get(id)??{station:[],time:[],passengers:[],openBays:[],notes:[]};
    claim.station.push(...stationNames(body,names));
    claim.time.push(...times(body));
    const partial=capped&&part===parts.at(-1);
    claim.passengers.push(...counts(body,passengers,partial));
    claim.openBays.push(...counts(body,openBays,partial));
    claim.notes.push(normalize(body));
    claims.set(id,claim);
  }

  const missing=[],conflicts=[],partial=[];
  let fullyCorrect=0,complete=0,verbatimMaintenance=0,verbatimAction=0,actionCount=0;
  for(const [id,truth] of rows) {
    const claim=claims.get(id);
    if(!claim) missing.push(id);
    const unknown=[];
    let correct=0;
    for(const [field,summary] of Object.entries(fields)) {
      const observed=[...new Set(claim?.[field])];
      if(!observed.length) {
        summary.unknown++;
        unknown.push(field);
      } else if(observed.length===1&&observed[0]===truth[field]) {
        summary.correct++;
        correct++;
      } else {
        summary.conflicting++;
        conflicts.push({id,field,expected:truth[field],observed});
      }
    }
    if(claim&&unknown.length) partial.push({id,unknown});
    if(!unknown.length) complete++;
    if(correct===4) fullyCorrect++;
    if(claim?.notes.some(note=>note.includes(normalize(truth.maintenance)))) verbatimMaintenance++;
    if(truth.action) {
      actionCount++;
      if(claim?.notes.some(note=>note.includes(normalize(truth.action)))) verbatimAction++;
    }
  }
  for(const summary of Object.values(fields)) {
    const observed=summary.correct+summary.conflicting;
    summary.accuracy=observed?summary.correct/observed:null;
  }
  const order=parts.map(p=>p.id);
  const quality={kind:'moenet-handover-quality-v1',
    generation:{requested:fixture.cap,generated:tokens.length,stop,hitCap:capped},
    recovery:recoveryWords(text,expected),
    coverage:{expected:rows.size,mentioned:claims.size,complete,fullyCorrect,missing,partial,
      duplicates:[...duplicates],unexpected:[...unexpected],
      inOrder:order.length?order.every((id,i)=>i===0||id>order[i-1]):null},
    fields,conflicts,
    verbatim:{maintenance:verbatimMaintenance,maintenanceExpected:rows.size,
      action:verbatimAction,actionExpected:actionCount},
    repetition:repetitions(tokens,text)};
  if(fixture.extended) quality.gates=extendedGates(fixture.inputs.check,rows,parts,text,tokens,quality,fixture.range);
  return quality;
}

// Recompute from the saved text and tokens, including reports predating
// these gates. Never rely on cached quality results or a caller's answer key.
export async function scoreSavedHandover(report) {
  const {stageFixture}=await import('./native-long.mjs');
  if(report?.workload!=='extended-handover'||!Array.isArray(report.tokens)||
     report.generatedTokens!==report.tokens.length||!report.tokens.every(id=>Number.isInteger(id)&&id>=0&&id<262144))
    throw Error('Expected an extended handover report');
  const fixture=await stageFixture(report.promptTokens,report.outputTokens,true);
  if(createHash('sha256').update(fixture.inputs.check).digest('hex')!==report.promptSha256)
    throw Error('Report prompt does not match the Northport exercise');
  return scoreHandover(fixture,report);
}

// node tools/gpu-quality.mjs REPORT.json [REPORT.json ...]
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url) {
  const files=process.argv.slice(2),results=[];
  if(!files.length) throw Error('Supply one or more extended handover reports');
  for(const file of files) {
    const quality=await scoreSavedHandover(JSON.parse(await readFile(file,'utf8')));
    results.push({file,quality});
    if(!quality.gates.passed) process.exitCode=1;
  }
  console.log(JSON.stringify(results,null,2));
}
