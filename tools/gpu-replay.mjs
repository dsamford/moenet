// Build an auditable teacher-forced input from saved GPU reports. No model access.
import {parseArgs} from 'node:util';
import {readFile,writeFile} from 'node:fs/promises';
import {makeReplay} from '../runtime/wan/gpu-experiment.mjs';

const {values:v}=parseArgs({options:{...Object.fromEntries(['history','tail','prefix','width','split-at','out'].map(k=>[k,{type:'string'}])),
  'shadow-draft':{type:'boolean'},'lab-backend':{type:'string'}}});
if(!v.history||!v.prefix||!v.out) throw Error('Expected --history REPORT --prefix COUNT --out FILE [--tail REPORT] [--split-at PREFIX_OFFSET] [--width PROPOSALS]');
const report=async file=>JSON.parse(await readFile(file,'utf8'));
const history=await report(v.history);
const tail=v.tail?await report(v.tail):history;
const integer=name=>{
  if(v[name]===undefined) return undefined;
  if(!/^\d+$/.test(v[name])) throw Error('Expected a nonnegative integer for --'+name);
  return Number(v[name]);
};
const tape=makeReplay(history,tail,integer('prefix'),integer('width'),integer('split-at'));
if(v['shadow-draft']) tape.shadowDraft=true;
if(v['lab-backend']!==undefined) {
  if(!['native-q8','ggml','vulkan'].includes(v['lab-backend'])) throw Error('Unknown replay lab backend');
  tape.labBackend=v['lab-backend'];
}
await writeFile(v.out,JSON.stringify(tape)+'\n',{flag:'wx'});
if(history.sendAhead||tail.sendAhead)
  console.log('Replaying consumed target batches only. Discarded in-flight batches are omitted.');
console.log('Pass --replay-prefix',v.out,'--output-tokens',tape.prefix.length+1,'using the same input fixture and placement.');
