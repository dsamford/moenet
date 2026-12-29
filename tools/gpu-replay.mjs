// Build an auditable teacher-forced input from saved GPU reports. No model access.
import {parseArgs} from 'node:util';
import {readFile,writeFile} from 'node:fs/promises';
import {makeReplay} from '../runtime/wan/gpu-experiment.mjs';

const {values:v}=parseArgs({options:Object.fromEntries(['history','tail','prefix','width','out'].map(k=>[k,{type:'string'}]))});
if(!v.history||!v.prefix||!v.out) throw Error('Expected --history REPORT --prefix COUNT --out FILE [--tail REPORT] [--width N]');
const report=async file=>JSON.parse(await readFile(file,'utf8'));
const history=await report(v.history);
const tape=makeReplay(history,v.tail?await report(v.tail):history,Number(v.prefix),v.width===undefined?undefined:Number(v.width));
await writeFile(v.out,JSON.stringify(tape)+'\n',{flag:'wx'});
console.log('Pass --replay-prefix',v.out,'--output-tokens',tape.prefix.length+1,'using the same input fixture and placement.');
