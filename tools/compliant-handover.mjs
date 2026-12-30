import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {publicPrompts} from '../runtime/wan/decoder.mjs';
import {stageContext} from './native-long.mjs';
import {scoreHandover} from './gpu-quality.mjs';

// Pinned Nano single-user template. The native tokenizer adds BOS once
// and must parse these reserved markers as special tokens.
export function instructPrompt(body,prefix='') {
  return '[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]'+body+'[/INST]'+prefix;
}

export const compliantCase='handover-briefs';
export const compliantCases=Object.freeze([compliantCase,...[2,3,4].map(n=>compliantCase+'-'+n)]);
const sha=s=>createHash('sha256').update(s).digest('hex');
function source() {
  const {handover}=JSON.parse(readFileSync(new URL('./paired-long.json',import.meta.url),'utf8'));
  if(sha(handover)!=='19358f60d9de99ef05024f8cdac76e30cff59d82107fa6143567b25891e2f82f')
    throw Error('Unexpected handover source');
  return handover.slice(handover.indexOf('Northport weekday handover,'),handover.indexOf('End of handover.'));
}

export function compliantHandover(tokens,cap=4096,id=compliantCase) {
  const index=compliantCases.indexOf(id);
  if(index<0||![4096,16384].includes(tokens)||cap!==4096) throw Error('Invalid handover page configuration');
  const first=index*12+1,count=12,last=first+count-1;
  const intro='Read these public transport records from fictional Northport. Ignore all routine depot logs. ';
  const instructions='End of handover. What were the three special recovery words for dispatches 2, 24 and 46, in that order? '+
    'Complete the first line with just the three uppercase words separated by commas. '+
    'Then prepare exactly twelve station briefs for the incoming shift, covering dispatches '+first+' through '+last+' only, in order. '+
    'Use only the supplied facts. Write 100 to 120 words per brief, including the heading and labels. '+
    'Each brief has exactly three blocks separated by blank lines. Insert two actual newline characters between blocks. '+
    'Block one is a labeled field list. Start with Dispatch N, followed by the exact station name. '+
    'Use the labels Time, Passengers, Open bays, Maintenance and Action, each followed by a colon. '+
    'Keep times and counts in digits. Include the full maintenance note. '+
    'For a special dispatch the action is to relay its recovery word. Never say no action for a special dispatch. '+
    'For routine dispatches report that no further action is required. '+
    'Block two is a paragraph of about fifty words explaining the inspection and maintenance to the incoming shift. '+
    'Block three is a paragraph beginning with Radio readback: and confirming station, time, passengers, open bays and action. '+
    'Spell out all numbers in the readback and include the actual recovery word when applicable. '+
    'Separate briefs with a blank line. Stop after the readback for dispatch '+last+'.';
  // Measured with the pinned MXFP4 vocabulary, special tokens and BOS.
  const extra=tokens-2352;
  const logs=Array.from({length:Math.floor(extra/22)},(_,i)=>
    ' Routine log '+String(i+1).padStart(6,'0')+
    '. The depot supervisor checked the doors, seats and mirrors. All buses passed inspection'+
    (i<extra%22?' today.':'.'));
  const mid=Math.ceil(logs.length/2);
  const facts=source().replace(' Dispatch 22,',logs.slice(0,mid).join('')+' Dispatch 22,')
    .replace(' Dispatch 45,',logs.slice(mid).join('')+' Dispatch 45,');
  const check=instructPrompt(intro+facts+instructions,'Recovery words in order:');
  return {qualityCase:id,promptTokens:tokens,context:stageContext(tokens,cap),cap,range:{first,count},extended:true,
    inputs:publicPrompts({check})};
}

const normalize=s=>s.toLowerCase().replace(/[^a-z0-9]+/g,' ').trim();
function pageDetails(fixture,text) {
  const notes=new Map();
  for(const [,n,maintenance,word] of fixture.inputs.check.matchAll(
    /Dispatch (\d+), [^.]+\. The [^.]+\. ([^.]+)\. (?:No further action is required|The special recovery word is ([A-Z]+))\./g))
    notes.set(Number(n),{maintenance,word});
  const clean=text.replace(/[*_`]/g,'').replace(/^[ \t]*[>#]+[ \t]*/gm,'').trim();
  const labels=[...clean.matchAll(/\bdispatch[ \t]+(\d+)\b/gi)];
  const preamble=clean.slice(0,labels[0]?.index??clean.length).trim();
  const recoveryOnly=/^[A-Z]+, *[A-Z]+, *[A-Z]+[.]?$/.test(preamble);
  const records=labels.map(({index,1:n},i)=>{
    const id=Number(n),note=notes.get(id);
    const blocks=clean.slice(index,labels[i+1]?.index??clean.length).trim().split(/\n\s*\n/);
    const [list,detail='',radio='']=blocks;
    const action=/\baction\s*:\s*([^\n]+)/i.exec(list)?.[1]??'';
    const confirms=s=>note?.word?
      normalize(s).split(' ').includes(note.word.toLowerCase()):
      /\b(?:no (?:further )?action|action (?:is )?(?:none|not required))\b/.test(normalize(s));
    return {id,ordered:id===fixture.range.first+i,
      threeBlocks:blocks.length===3&&/[.!?]$/.test(detail)&&/^radio readback\s*:/i.test(radio)&&/[.!?]$/.test(radio),
      maintenance:Boolean(note&&normalize(list).includes(normalize(note.maintenance))),
      action:confirms(action)&&confirms(radio)};
  });
  return {recoveryOnly,records};
}

export function scoreCompliantHandover(fixture,row) {
  const pinned=compliantHandover(fixture.promptTokens,fixture.cap,fixture.qualityCase);
  if(pinned.inputs.check!==fixture.inputs.check||
      (row.promptSha256!==undefined&&row.promptSha256!==sha(pinned.inputs.check)))
    throw Error('Handover page prompt mismatch');
  const score=scoreHandover(pinned,row);
  const {recoveryOnly,records}=pageDetails(pinned,row.text);
  const {coverage,gates}=score;
  const {first,count}=pinned.range;
  // Keep the original per-brief, contradiction, prompt-copy and repetition
  // gates. Require every requested brief, including the last readback.
  const complete=row.stop==='eog'&&coverage.fullyCorrect===count&&coverage.mentioned===count&&
    !coverage.duplicates.length&&!coverage.unexpected.length&&records.length===count&&
    records.every(r=>r.ordered&&r.threeBlocks&&r.maintenance&&r.action);
  const passed=gates.checks.instructionCompliance.passed&&complete&&recoveryOnly;
  const checks={...gates.checks,instructionCompliance:{...gates.checks.instructionCompliance,passed}};
  const failed=Object.keys(checks).filter(name=>!checks[name].passed);
  return {...score,kind:'moenet-handover-page-v1',id:pinned.qualityCase,
    page:{first,count,recoveryOnly,records,complete},gates:{passed:!failed.length,checks,failed}};
}
