import {readFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import {compliantHandover,scoreCompliantHandover} from './compliant-handover.mjs';

// A second, read-only diagnostic for the paged Northport exercise. Never
// rewrite a completion to fit the grader. Even replacing a clock with its
// equivalent spoken form changes the 100–120 word test.
const small='zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split(' ');
const tens='x x twenty thirty forty fifty sixty seventy eighty ninety'.split(' ');
const numbers=Array.from({length:100},(_,n)=>small[n]??tens[Math.floor(n/10)]+(n%10?' '+small[n%10]:''));
const spoken=new RegExp('\\b(?:'+numbers.toReversed().join('|')+')\\b','g');

// Match a whole clock at a field boundary or after a time cue. A passenger
// count must never supply a missing minute. Keep four individual digits
// distinct from grouped speech such as "zero six fifteen".
const clock=/(?:^|[,;.] *|\b(?:at|time|inspection)[:=]? +)(?:(\d) (\d) (\d) (\d)|(?:0 )?(\d{1,2}) (hundred|\d{2}))(?: (?:hours?|hrs?))?(?=[,;.!?]|$)/g;
function times(s) {
  const result=[];
  for(const [,a,b,c,d,h,m] of s.matchAll(clock)) {
    const hour=h?.padStart(2,'0')??a+b,minute=m==='hundred'?'00':m??c+d;
    if(Number(hour)<24&&Number(minute)<60) result.push(hour+':'+minute);
  }
  return result;
}

function readback(id,body,facts,conflicts) {
  const truth=facts.get(id);
  const lines=[...body.matchAll(/^radio readback\s*:\s*(.+)$/gim)];
  if(!truth||lines.length!==1) return {recognized:false,correct:false};
  const raw=lines[0][1].toLowerCase().replace(/[-‐‑]/g,' ').replace(/\s+/g,' ').trim();
  if(/\d/.test(raw)) return {recognized:false,correct:false};
  const numeric=raw.replace(spoken,w=>String(numbers.indexOf(w)));
  const counts=pattern=>[...numeric.matchAll(pattern)].map(([,n])=>Number(n));
  const observed={
    station:[...facts.values()].map(r=>r.station).filter(name=>new RegExp('\\b'+name+'\\b','i').test(raw)),
    time:times(numeric),
    passengers:counts(/\b(\d+) (?:waiting )?passengers?\b/g),
    openBays:counts(/\b(\d+) (?:open )?bays?\b/g)
  };
  const before=conflicts.length;
  for(const [field,values] of Object.entries(observed)) {
    if(values.some(v=>v!==truth[field]))
      conflicts.push({id,field,expected:truth[field],observed:[...new Set(values)],source:'readback'});
  }
  // A bare "relay" is insufficient. Confirm the recovery word pinned to
  // this dispatch and reject negative or conflicting instructions.
  const action=truth.word?
    new RegExp('(?:^|[,;.] *)(?:action: *)?(?:relay (?:the )?(?:(?:special )?recovery word )?|recovery word )'+truth.word+'[.!]?$','i').test(raw)&&
      !/\bno (?:further )?action\b/.test(raw)&&(raw.match(/\brelay\b/g)?.length??0)<=1:
    /(?:^|[,;.] *)(?:action: *)?no (?:further )?action(?: (?:is )?required)?[.!]?$/.test(raw)&&
      !/\b(?:relay|recovery word)\b/.test(raw);
  const recognized=action&&Object.values(observed).every(v=>v.length>0);
  return {recognized,correct:recognized&&before===conflicts.length};
}

export function rescoreHandoverPage(stage,row) {
  // Revalidate the pinned prompt and recompute all original gates, ignoring
  // any cached score on the report. The second pass does not override them.
  const raw=scoreCompliantHandover(stage,row);
  const facts=new Map();
  for(const [,id,station,time,p,b,word] of stage.inputs.check.matchAll(
    /Dispatch (\d+), ([A-Za-z ]+)\. The (\d\d:\d\d) inspection recorded (\d+) passengers waiting and (\d+) open bays\. [^.]+\. (?:No further action is required|The special recovery word is ([A-Z]+))\./g))
    facts.set(Number(id),{station,time,passengers:Number(p),openBays:Number(b),word});
  const clean=row.text.replace(/[*_\x60]/g,'').replace(/^[ \t]*[>#]+[ \t]*/gm,'').trim();
  // Consume a numbered list prefix only when it introduces a dispatch.
  // Otherwise it belongs to the previous block and may be a real error.
  const labels=[...clean.matchAll(/(?:^[ \t]*(?:[-+] +)?\d+[.)][ \t]+)?\bdispatch[ \t]+(\d+)\b/gim)];
  const readbackConflicts=[];
  const records=labels.map(({index,1:n},i)=>{
    const id=Number(n),body=clean.slice(index,labels[i+1]?.index??clean.length).trim();
    const blocks=body.split(/\n\s*\n/);
    const threeBlocks=blocks.length===3&&/[.!?]$/.test(blocks[1])&&
      /^radio readback\s*:/i.test(blocks[2])&&/[.!?]$/.test(blocks[2]);
    return {id,threeBlocks,...readback(id,body,facts,readbackConflicts)};
  });
  const corrected={checked:records.length,readbacks:records.filter(r=>r.recognized).length,
    correctReadbacks:records.filter(r=>r.correct).length,threeBlocks:records.filter(r=>r.threeBlocks).length,
    readbackConflicts,records};
  return {kind:'moenet-handover-rescore-v1',id:raw.id,raw,corrected};
}

// node tools/handover-rescore.mjs REPORT.json [...]
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url) {
  if(process.argv.length<3) throw Error('Supply a saved Northport page report');
  for(const file of process.argv.slice(2)) {
    const row=JSON.parse(await readFile(file,'utf8'));
    if(!row.promptSha256) throw Error('Missing prompt digest');
    const stage=compliantHandover(row.promptTokens,row.outputTokens,row.qualityCase??row.name);
    const {id,raw,corrected:{records,...corrected}}=rescoreHandoverPage(stage,row);
    console.log(JSON.stringify({id,mode:row.draftPolicy??row.draftMode??'local',raw:{failed:raw.gates.failed,
      readbacks:raw.gates.checks.instructionCompliance.readbacks,
      threeBlocks:raw.page.records.filter(r=>r.threeBlocks).length},corrected}));
  }
}
