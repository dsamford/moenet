import {createHash} from 'node:crypto';
import {compliantCases,compliantHandover,instructPrompt,scoreCompliantHandover} from './compliant-handover.mjs';
import {scoreHandover} from './gpu-quality.mjs';

export const briefFactsCases=Object.freeze(['brief-facts','brief-facts-2','brief-facts-3','brief-facts-4']);
const sha=s=>createHash('sha256').update(s).digest('hex');

// This is an extraction task. Its response and the separately rendered
// handover have different instructions, scorecards and artifact types.
export function briefFactsFixture(tokens,cap=4096,id=briefFactsCases[0]) {
  const page=briefFactsCases.indexOf(id);
  if(page<0) throw Error('Invalid extraction page');
  const stage=compliantHandover(tokens,cap,compliantCases[page]);
  const {first,count}=stage.range;
  const source=stage.inputs.check.split('[INST]')[1].split('End of handover.')[0]
    .replace(/ Routine log \d{6}\. The depot supervisor checked the doors, seats and mirrors\. All buses passed inspection(?: today)?\./g,'');
  const question='End of handover. What were the three special recovery words for dispatches 2, 24 and 46, in that order? '+
    'Complete the first line with just the three uppercase words separated by commas. '+
    'Then extract twelve records for dispatches '+first+' through '+(first+count-1)+' only, in order. '+
    'Use plain text. Each record starts with Dispatch N, followed by the exact station name. '+
    'Give these fields in order, each label followed by a colon. Time: HH:MM. Passengers: number. Open bays: number. '+
    'Maintenance: exact maintenance sentence from the record. Action: exact last sentence from the record, '+
    'either the no further action sentence or the special recovery word sentence. '+
    'Use digits for times and counts. Leave a blank line between records. No commentary or Markdown.';
  // Counted using the pinned MXFP4 tokenizer including BOS and chat controls.
  const extra=tokens-2233;
  const logs=Array.from({length:Math.floor(extra/22)},(_,i)=>
    ' Routine log '+String(i+1).padStart(6,'0')+
    '. The depot supervisor checked the doors, seats and mirrors. All buses passed inspection'+
    (i<extra%22?' today.':'.'));
  const mid=Math.ceil(logs.length/2);
  const facts=source.replace(' Dispatch 22,',logs.slice(0,mid).join('')+' Dispatch 22,')
    .replace(' Dispatch 45,',logs.slice(mid).join('')+' Dispatch 45,');
  const check=instructPrompt(facts+question,'Recovery words in order:');
  return {qualityCase:id,promptTokens:tokens,context:stage.context,cap,range:stage.range,inputs:{check}};
}

function dispatches(stage) {
  const records=/Dispatch (\d+), ([^.]+)\. The (\d\d:\d\d) inspection recorded (\d+) passengers waiting and (\d+) open bays\. ([^.]+)\. (No further action is required|The special recovery word is ([A-Z]+))\./g;
  const {first,count}=stage.range;
  return [...stage.inputs.check.matchAll(records)].slice(first-1,first+count-1)
    .map(([,id,station,time,passengers,bays,note,last,word])=>({id:Number(id),station,time,passengers,bays,note,last,word}));
}

function list(d,action=d.last) {
  return 'Dispatch '+d.id+', '+d.station+'.\nTime: '+d.time+'\nPassengers: '+d.passengers+
    '\nOpen bays: '+d.bays+'\nMaintenance: '+d.note+'.\nAction: '+action+'.';
}

function validTokens(tokens) {
  return Array.isArray(tokens)&&tokens.length>0&&tokens.length<=4096&&
    Array.from(tokens).every(t=>Number.isSafeInteger(t)&&t>=0&&t<262144);
}

// Compare the entire answer with the pinned source, including the last word
// of every action. Only spaces, record delimiters and sentence stops vary.
// A free-form claim is never silently dropped or repaired by the renderer.
function compact(s) {
  return s.trim().replace(/\s+/g,' ').replace(/^Dispatch (\d+)[,:]? /,'Dispatch $1 ')
    .replace(/\.(?= |$)/g,'');
}

export function scoreBriefFacts(fixture,row) {
  const stage=briefFactsFixture(fixture.promptTokens,fixture.cap,fixture.qualityCase);
  if(stage.inputs.check!==fixture.inputs.check||
      (row.promptSha256!==undefined&&row.promptSha256!==sha(stage.inputs.check)))
    throw Error('Extraction prompt mismatch');
  if(!validTokens(row.tokens)||(row.generatedTokens!==undefined&&row.tokens.length!==row.generatedTokens))
    throw Error('Invalid extraction tokens');
  const scored=scoreHandover({...stage,extended:true},row);
  const {recovery,coverage,gates}=scored;
  const [line,...lines]=row.text.trim().split(/\r?\n/);
  const preamble=recovery.exact&&line.replace(/\.$/,'').replace(/, */g,',')===recovery.expected.join(',');
  const blocks=lines.join('\n').trim().split(/\n[ \t]*\n+/);
  const facts=dispatches(stage);
  const invalid=facts.filter((fact,i)=>compact(blocks[i]??'')!==compact(list(fact))).map(d=>d.id);
  const complete=preamble&&row.stop==='eog'&&blocks.length===stage.range.count&&invalid.length===0&&
    coverage.fullyCorrect===stage.range.count&&coverage.mentioned===stage.range.count&&coverage.inOrder===true&&
    !coverage.duplicates.length&&!coverage.unexpected.length;
  const instructionCompliance={passed:complete,preamble,invalid,records:blocks.length,expected:stage.range.count};
  const checks={...gates.checks,instructionCompliance};
  const failed=Object.keys(checks).filter(name=>!checks[name].passed);
  return {...scored,kind:'moenet-brief-facts-v1',id:stage.qualityCase,
    page:{...stage.range,complete},gates:{passed:failed.length===0,failed,checks}};
}

const small='zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split(' ');
const tens='zero ten twenty thirty forty fifty sixty seventy eighty ninety'.split(' ');
function spoken(n) {
  return small[n]??tens[Math.floor(n/10)]+(n%10?'-'+small[n%10]:'');
}
const amount=(n,unit)=>n+' '+unit+(n==='1'?'':'s');

function brief(d) {
  const {id,station:s,time:t,passengers:p,bays:b,note,word}=d;
  const action=word?'Relay the recovery word '+word:d.last;
  const waiting=amount(p,'passenger')+' waiting';
  const open=amount(b,'open bay');
  const detail=[
    'At '+t+', the inspection at '+s+' recorded '+waiting+'. The report showed '+open+' at the station. '+
      'The handover includes this maintenance note for the incoming shift. '+note+'. '+action+'. '+
      'The passenger count and the number of open bays refer to the same inspection at '+s+'.',
    'The team taking over at '+s+' can use the figures from the '+t+' inspection. '+
      'The record shows '+waiting+' and '+open+'. The station report includes this maintenance update. '+
      note+'. '+action+'. Both figures in this handover apply to the inspection at '+s+' at '+t+'.',
    'This handover covers '+s+' at '+t+'. The inspection recorded '+waiting+' and '+open+' at the station. '+
      'The record for the incoming shift gives the following maintenance information for '+s+'. '+
      note+'. '+action+'. These details belong to the '+t+' inspection at this station.'
  ][id%3];
  const [hour,minute]=t.split(':').map(Number);
  const time=spoken(hour)+' '+(minute?spoken(minute):'hundred')+' hours';
  const radio='Radio readback: '+s+', time '+time+', '+spoken(Number(p))+' passenger'+(p==='1'?'':'s')+
    ' waiting, '+spoken(Number(b))+' open bay'+(b==='1'?'':'s')+'. Action: '+action+'.';
  return [list(d,action),detail,radio].join('\n\n');
}

// tokenize must use the pinned Nano vocabulary without BOS, EOS or special
// parsing. The rendered artifact is never a model request or a speed sample.
export async function renderBriefPage(fixture,row,tokenize) {
  if(typeof tokenize!=='function'||row.promptSha256!==sha(fixture.inputs.check)||
      row.generatedTokens!==row.tokens?.length) throw Error('Missing extraction evidence or tokenizer');
  const score=scoreBriefFacts(fixture,row);
  if(!score.gates.passed) throw Error('Extraction failed: '+score.gates.failed.join(', '));
  const page=briefFactsCases.indexOf(score.id);
  const target=compliantHandover(fixture.promptTokens,fixture.cap,compliantCases[page]);
  const input={id:score.id,promptSha256:row.promptSha256,textSha256:sha(row.text),
    tokenSha256:sha(JSON.stringify(row.tokens)),generatedTokens:row.generatedTokens};
  // Every field of each record must already appear in the accepted answer.
  // The pinned representation only supplies normalized spacing and punctuation.
  const records=dispatches(briefFactsFixture(fixture.promptTokens,fixture.cap,score.id));
  const text=score.recovery.observed.join(', ')+'\n\n'+records.map(brief).join('\n\n');
  const tokens=await tokenize(text);
  if(!validTokens(tokens)) throw Error('Invalid rendered tokenization or length');
  // Treat the template boundary as a complete answer only for the purpose
  // of grading. There was no separate inference or model stop event.
  const measured=scoreCompliantHandover(target,{text,tokens,stop:'eog'});
  if(!measured.gates.passed) throw Error('Rendered output failed: '+measured.gates.failed.join(', '));
  const quality={...measured,kind:'moenet-rendered-page-quality-v1',
    generation:{generatedByModel:false,renderedTokens:tokens.length}};
  return {kind:'moenet-rendered-briefs-v1',generatedByModel:false,input,text,tokens,
    targetPromptSha256:sha(target.inputs.check),quality};
}
