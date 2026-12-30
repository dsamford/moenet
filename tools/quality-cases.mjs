// Public synthetic questions. The control socket accepts a case ID only.
// Keep grading keys on the coordinator and never evaluate generated code.
import {isDeepStrictEqual} from 'node:util';
import {publicPrompts} from '../runtime/wan/decoder.mjs';
import {stageContext} from './native-long.mjs';
import {compliantCases,compliantHandover,scoreCompliantHandover} from './compliant-handover.mjs';
import {briefFactsCases,briefFactsFixture,scoreBriefFacts} from './brief-renderer.mjs';
import {workloadIds,workloadFixture,scoreWorkload} from './history-workloads.mjs';

export const qualitySuiteVersion=1;
const cases=[
  ['ledger','arithmetic',83,
    'Pine warehouse opened with 171 spare panels.',
    'Pine received 23 panels and shipped 38 panels.',
    'Pine discarded 30 damaged panels. There were no other changes.',
    'How many panels remain at Pine? Give only the integer in digits.', '126'],
  ['revision','revision tracking',116,
    'The first draft sets the launch site to North Dock and the start to 08:30.',
    'An approved revision moves the launch to Willow Pier. The time is unchanged.',
    'The final approved revision changes only the launch time to 09:15. A rejected proposal suggests South Pier.',
    'Give the approved launch site and time in the form Site Name, HH:MM using a 24-hour clock.', 'Willow Pier, 09:15'],
  ['python','code tracing',119,
    'The programming language is Python 3. The list xs is [2, 5, 4, 2, 7, 8].',
    'The expression is [v * v for v in xs if v % 2 == 0][1:].',
    'The name xs still refers to the original list.',
    'What does the expression evaluate to? Give only a JSON array of numbers with no code fences.', [16,4,64]],
  ['catalog','structured extraction',114,
    'Catalog card M42 lists a bronze lantern made in 1893. It is on loan.',
    'Card M24 lists a brass lantern made in 1897. It is in storage.',
    'The inventory review has returned M42 to storage. Its year is unchanged.',
    'For M42 give only a JSON object with the keys year (integer) and onLoan (boolean) for the final state.', {year:1893,onLoan:false}],
  ['unknown','abstention',101,
    'The Rowan project has a budget of 420 credits.',
    'The Elm project has 17 volunteers. The Rowan project meets on Thursdays.',
    'Two volunteers joined the Elm project on Friday.',
    'How many volunteers work on the Rowan project? Answer only with the number or UNKNOWN if the records do not establish it.', 'UNKNOWN'],
  ['meeting','scheduling',118,
    'Today Jo is available from 09:10 through 10:20.',
    'Today Ren is available from 09:45 through 10:50.',
    'Today Kai is available from 09:30 through 10:15. All times are in one time zone.',
    'At what earliest time can Jo, Ren and Kai start a 25-minute meeting today? Give only HH:MM in 24-hour time.', '09:45'],
  ['route','ordered retrieval',96,
    'The first parcel bears the code NIMBUS.',
    'The second parcel bears the code BRONZE. A sample label reads KITE.',
    'The third parcel bears the code PLUM.',
    'Return the parcel codes in the order second, third, first. Use uppercase words separated by single spaces and nothing else.', 'BRONZE PLUM NIMBUS'],
  ['order','deduction',86,
    'Four runners named Ada, Ben, Jia and Rui finished a race with no ties.',
    'Ben finished after Ada and before Jia.',
    'Rui finished before Ada.',
    'List the runners from first to last. Use only their given names separated by commas and single spaces.', 'Rui, Ada, Ben, Jia'],
  ['spanish','cross-language reading',96,
    'El tren rojo sale de Granada y termina en Sevilla.',
    'El tren azul sale de Toledo y termina en Madrid.',
    'El tren rojo se cancela. El tren azul cambia su destino a Valencia.',
    'Write the final destination of the blue train. Give only the city name as spelled in the Spanish notices.', 'Valencia'],
  ['threshold','classification',114,
    'A load is SMALL below 20 units, MEDIUM from 20 through 50 inclusive, and LARGE above 50.',
    'Cart A carries 20 units. Cart B carries 51 units.',
    'Cart C carries 19 units. Cart D carries 50 units.',
    'Classify carts A, B, C and D in order. Give only the four uppercase categories separated by single spaces.', 'MEDIUM LARGE SMALL MEDIUM'],
  ['table','data selection',115,
    'Trial rows give name, score, status. Rowan, 84, active. Alder, 99, withdrawn.',
    'Birch, 84, active. Larch, 72, active.',
    'Cedar, 80, active. Hazel, 95, withdrawn.',
    'Among active rows find the highest score. Break ties by choosing the alphabetically first name. Give just that name.', 'Birch'],
  ['units','unit conversion',89,
    'A rectangular garden is 4 metres long and 250 centimetres wide.',
    'A separate greenhouse measures 6 square metres.',
    'One metre equals 100 centimetres.',
    'What is the area of the garden alone in square metres? Give only the integer in digits.', '10']
];
export const qualityCaseIds=Object.freeze(cases.map(r=>r[0]));
function find(id) {
  const row=cases.find(r=>r[0]===id);
  if(!row) throw Error('Unknown quality case');
  return row;
}
export function validateQualityCase({qualityCase,tokens,outputTokens,extendedHandover,reference,replay}) {
  if(qualityCase===undefined) return;
  if(compliantCases.includes(qualityCase)||briefFactsCases.includes(qualityCase)||workloadIds.includes(qualityCase)) {
    if(![4096,16384].includes(tokens)||outputTokens!==4096||extendedHandover||
        reference!==undefined||replay!==undefined) throw Error('Invalid quality case configuration');
    return;
  }
  find(qualityCase);
  if(![4096,16384].includes(tokens)||!Number.isInteger(outputTokens)||outputTokens<16||outputTokens>256||
      extendedHandover||reference!==undefined||replay!==undefined) throw Error('Invalid quality case configuration');
}
export function qualityFixture(id,tokens,cap) {
  validateQualityCase({qualityCase:id,tokens,outputTokens:cap});
  if(briefFactsCases.includes(id)) return briefFactsFixture(tokens,cap,id);
  if(compliantCases.includes(id)) return compliantHandover(tokens,cap,id);
  if(workloadIds.includes(id)) return workloadFixture(id,tokens,cap);
  const [,,base,a,b,c,question]=find(id);
  // As for the standard handover, Nano tokenizes each numbered log as 22
  // tokens plus one optional word. Facts span the beginning, middle and end.
  const extra=tokens-base,n=Math.floor(extra/22),mid=Math.ceil(n/2);
  const logs=Array.from({length:n},(_,i)=>
    ' Routine log '+String(i+1).padStart(6,'0')+
    '. The depot supervisor checked the doors, seats and mirrors. All buses passed inspection'+
    (i<extra%22?' today.':'.'));
  const check='Read the three case notes. Ignore all routine depot logs. Note one. '+a+
    logs.slice(0,mid).join('')+' Note two. '+b+logs.slice(mid).join('')+' Note three. '+c+
    ' Question. '+question+' Finish the answer with the literal marker [END]. Answer:';
  return {qualityCase:id,promptTokens:tokens,context:stageContext(tokens,cap),cap,inputs:publicPrompts({check})};
}

// Compare the entire requested answer, never a substring or the best guess
// among multiple guesses. A duplicate JSON key would hide a contradiction.
function compare(value,key) {
  if(typeof key==='string') return {matched:value.toLowerCase()===key.toLowerCase(),exact:value===key};
  try {
    const got=JSON.parse(value);
    if(!Array.isArray(key)&&(value.match(/:/g)??[]).length!==Object.keys(key).length) throw Error();
    const exact=isDeepStrictEqual(key,got);
    return {matched:exact,exact};
  } catch {return {matched:false,exact:false};}
}
const words=text=>text.toLowerCase().match(/[\p{L}\p{N}]+/gu)??[];
function spans(text,n) {
  const w=words(text);
  return Array.from({length:Math.max(0,w.length-n+1)},(_,i)=>w.slice(i,i+n).join(' '));
}
// Preserve v1 raw scores, where the instructions gate requires an exact
// record. This separate format diagnostic does not depend on correct facts.
export function recordFormat({id,value,marked}) {
  if(!marked) return false;
  const time=/^(?:[01][0-9]|2[0-3]):[0-5][0-9]$/;
  switch(id) {
    case 'ledger': case 'units': return /^\d+$/.test(value);
    case 'unknown': return /^(?:UNKNOWN|\d+)$/.test(value);
    case 'revision': return /^[A-Z][a-z]+ [A-Z][a-z]+, /.test(value)&&time.test(value.split(', ')[1])&&value.split(', ').length===2;
    case 'meeting': return time.test(value);
    case 'route': return /^[A-Z]+ [A-Z]+ [A-Z]+$/.test(value);
    case 'order': return /^[A-Z][a-z]+(?:, [A-Z][a-z]+){3}$/.test(value);
    case 'table': case 'spanish': return /^[A-Z]\p{Ll}+$/u.test(value);
    case 'threshold': return /^(?:SMALL|MEDIUM|LARGE)(?: (?:SMALL|MEDIUM|LARGE)){3}$/.test(value);
    case 'python': case 'catalog': {
      try {
        const got=JSON.parse(value);
        if(id==='python') return Array.isArray(got)&&got.every(Number.isFinite);
        return got!==null&&Number.isInteger(got.year)&&typeof got.onLoan==='boolean'&&
          (value.match(/:/g)??[]).length===2;
      } catch {return false;}
    }
    default: throw Error('Unknown record format');
  }
}
export function scoreQualityCase(stage,row) {
  if(briefFactsCases.includes(stage.qualityCase)) return scoreBriefFacts(stage,row);
  if(compliantCases.includes(stage.qualityCase)) return scoreCompliantHandover(stage,row);
  if(workloadIds.includes(stage.qualityCase)) return scoreWorkload(stage,row);
  const {text}=row;
  const [id,domain,,,,,,expected]=find(stage.qualityCase);
  if(typeof text!=='string') throw Error('Missing quality output');
  const end=text.indexOf('[END]'),value=(end<0?text:text.slice(0,end)).trim();
  const {matched,exact}=compare(value,expected);
  const continuation=end>=0&&text.slice(end+5).trim().length>0;
  const source=new Set(spans(stage.inputs.check,10));
  const answer=spans(value,10),repeats=spans(value,6);
  const checks={answer:matched,instructions:exact&&end>=0,
    promptCopy:!answer.some(span=>source.has(span)),repetition:new Set(repeats).size===repeats.length};
  const failed=Object.keys(checks).filter(k=>!checks[k]);
  return {kind:'moenet-quality-case-v1',id,domain,value,expected,marked:end>=0,continuation,
    gates:{passed:!failed.length,checks,failed}};
}
