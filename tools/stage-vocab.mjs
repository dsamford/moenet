// Load only the GGUF vocabulary. Never create a model context or run a decoder.
import {spawnSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {open,readFile,writeFile} from 'node:fs/promises';
import {join,resolve} from 'node:path';
import {parseArgs} from 'node:util';
import {stages,stageFixture} from './native-long.mjs';
import {pinned} from '../runtime/wan/suite.mjs';

const sha=data=>createHash('sha256').update(data).digest('hex');
const {values}=parseArgs({options:{out:{type:'string'},model:{type:'string'}}});
const source=JSON.parse(await readFile(new URL('../results/paired-tokenizer.json',import.meta.url)));
if(source.controlModelSha256!==pinned||source.verifiedPrefixBytes!==19277796)
  throw Error('Unexpected vocabulary metadata');
const path=values.model??join(process.env.LOCALAPPDATA,'Moenet','models',source.model);
const handle=await open(path);
try {
  const buf=Buffer.alloc(source.verifiedPrefixBytes);
  if((await handle.stat()).size!==26760020512||(await handle.read(buf)).bytesRead!==buf.length||
     sha(buf)!==source.verifiedPrefixSha256) throw Error('Unexpected Nano vocabulary');
} finally {await handle.close();}

const dir=resolve('.cache/wan-engine');
const inputs=[],cases=[];
for(const target of stages) {
  const {inputs:{check},context,cap}=await stageFixture(target);
  inputs.push(check);
  cases.push({context,target,outputCap:cap,inputBytes:Buffer.byteLength(check),promptSha256:sha(check)});
}
const child=spawnSync(resolve('.cache/token-window/token-window.exe'),[path,'--lines'],{
  env:{...process.env,PATH:dir+';'+process.env.PATH},windowsHide:true,
  input:inputs.join('\n')+'\n',encoding:'utf8'
});
if(child.error) throw child.error;
if(child.status!==0) throw Error('Rebuild the vocabulary helper with tools/token-window.ps1. '+child.stderr.slice(-400));
const counts=child.stdout.trim().split(/\r?\n/).map(Number);
if(counts.length!==cases.length) throw Error('Missing vocabulary counts');
for(const [i,row] of cases.entries()) {
  row.promptTokens=counts[i];
  if(row.promptTokens!==row.target||row.promptTokens+row.outputCap>row.context)
    throw Error('Incompatible fixture at '+row.target+' tokens');
}
const data=JSON.stringify({kind:'moenet-stage-vocabulary-v1',contextAllocated:false,generatedTokens:0,
  modelSha256:pinned,verifiedPrefixSha256:source.verifiedPrefixSha256,
  tokenizerDllSha256:sha(await readFile(join(dir,'llama.dll'))),cases},null,2)+'\n';
if(values.out) await writeFile(values.out,data,{flag:'wx'});
console.log(data);
