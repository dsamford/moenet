// Public synthetic tasks only. No generated code is executed.
import {isDeepStrictEqual} from 'node:util';
import {createHash} from 'node:crypto';
import {publicPrompts} from '../runtime/wan/decoder.mjs';
import {stageContext} from './native-long.mjs';
import {instructPrompt} from './compliant-handover.mjs';

const pad=n=>String(n).padStart(3,'0');
const tasks={
  'stock-json':{base:469,
    records:Array.from({length:32},(_,i)=>{
      const code='MX'+pad(101+i),units=21+(17*i)%71,zone=['east','north','west','south'][i%4];
      return {note:' Bin '+code+' in the '+zone+' zone holds '+units+' units.',expected:{code,zone,units}};
    }),
    request:'Extract every bin in the original order. Give 32 lines of JSON Lines. Each line must be one object with only the fields "code" (string), "zone" (lowercase string) and "units" (integer). No arrays, markdown, commentary or blank lines.'},
  'python-tests':{base:399,
    records:Array.from({length:24},(_,i)=>{
      const name='sensor_'+pad(11+i),limit=10+(23*i)%83;
      return {note:' Sensor '+name+' has an inclusive lower limit of '+limit+'.',expected:[name,limit]};
    }),
    request:'Generate a Python test for each sensor in order. Use exactly one line per sensor. Each line must have the form assert enabled("NAME", LIMIT) is True where NAME is the sensor name and LIMIT is its integer lower limit. Use plain Python only. No comments, blank lines or markdown.'},
  'spanish-routing':{base:320,
    records:Array.from({length:20},(_,i)=>{
      const code='R'+pad(141+i),city=['Sevilla','Madrid','Bilbao','Toledo'][i%4],final=['Valencia','Granada','Murcia','Lugo','Vigo'][i%5];
      return {note:' El tren '+code+' iba a '+city+'. '+(i%3?'Ahora termina en '+final+'.':'No hay cambios.'),expected:[code,i%3?final:city]};
    }),
    request:'Use the latest Spanish notices. Output the train code and final destination for all 20 trains in order as CSV, one row per train, with no header, spaces, blank lines or commentary.'}
};
export const workloadIds=Object.freeze(Object.keys(tasks));
function task(id) {
  if(!workloadIds.includes(id)) throw Error('Unknown WAN workload');
  return tasks[id];
}
export function workloadFixture(id,tokens,cap=4096) {
  const {base,records,request}=task(id);
  if(![4096,16384].includes(tokens)||cap!==4096) throw Error('Invalid workload size');
  const extra=tokens-base;
  const logs=Array.from({length:Math.floor(extra/22)},(_,i)=>
    ' Routine log '+String(i+1).padStart(6,'0')+
    '. The depot supervisor checked the doors, seats and mirrors. All buses passed inspection'+
    (i<extra%22?' today.':'.'));
  const n=records.length;
  const notes=records.map(({note},i)=>note+logs.slice(Math.floor(logs.length*i/n),Math.floor(logs.length*(i+1)/n)).join('')).join('');
  const check=instructPrompt('Read the following records. Ignore all routine depot logs.'+notes+' '+request,'Answer:');
  return {qualityCase:id,promptTokens:tokens,context:stageContext(tokens,cap),cap,inputs:publicPrompts({check})};
}
function parseLine(id,line) {
  if(id==='stock-json') {
    try {
      const r=JSON.parse(line);
      // All allowed string values are simple identifiers. Reject duplicate keys.
      if(typeof r.code==='string'&&typeof r.zone==='string'&&Number.isInteger(r.units)&&
        Object.keys(r).length===3&&line.split(':').length===4) return r;
    } catch {}
  } else if(id==='python-tests') {
    const m=/^assert\s+enabled\((['"])(sensor_\d+)\1,\s*([1-9]\d*)\)\s+is\s+True$/.exec(line);
    if(m) return [m[2],Number(m[3])];
  } else if(/^R\d+,[A-Za-z]+$/.test(line)) return line.split(',');
  return null;
}
export function scoreWorkload(stage,row) {
  const id=stage.qualityCase,{records}=task(id);
  const check=workloadFixture(id,stage.promptTokens,stage.cap).inputs.check;
  if(stage.inputs.check!==check||row.promptSha256!==undefined&&row.promptSha256!==createHash('sha256').update(check).digest('hex')||
    typeof row.text!=='string'||!Array.isArray(row.tokens)||!row.tokens.length||row.tokens.length>stage.cap||
    !['cap','eog'].includes(row.stop)||row.stop==='cap'&&row.tokens.length!==stage.cap) throw Error('Mismatched workload evidence');
  const lines=row.text.trim().split(/\r?\n/);
  const parsed=lines.map(line=>parseLine(id,line));
  const correct=records.filter(({expected},i)=>isDeepStrictEqual(expected,parsed[i])).length;
  const keys=parsed.filter(Boolean).map(r=>r.code??r[0]);
  const checks={
    instructionCompliance:row.stop==='eog'&&parsed.length===records.length&&parsed.every(Boolean),
    facts:correct===records.length&&parsed.length===records.length,
    noDuplicates:keys.length===new Set(keys).size,
    noLogCopy:!/\broutine log\b|the depot supervisor/i.test(row.text)
  };
  const failed=Object.keys(checks).filter(k=>!checks[k]);
  return {kind:'moenet-workload-v1',id,correct,expected:records.length,lines:lines.length,
    gates:{passed:!failed.length,checks,failed}};
}
