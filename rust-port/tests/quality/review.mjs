// Render a review copy without transforming any generated code or evaluating it.
import {readFileSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {createHash} from 'node:crypto';
import assert from 'node:assert/strict';
import {cases,instruct,longer} from './cases.mjs';
import {reviewed} from './reviewed.mjs';

const [dir,mode]=process.argv.slice(2);
assert(dir,'Supply a results directory');
assert(!mode||mode==='--exact','Unknown review option');
assert.deepEqual(Object.keys(reviewed),cases.map(c=>c.id));
const sha=x=>createHash('sha256').update(x).digest('hex');
const read=id=>JSON.parse(readFileSync(join(dir,id+'.json'),'utf8'));
const setup=read('quality-run');
const normalChat=setup.normalChat===true;
assert(!(normalChat&&mode==='--exact'),'Exact replay is only defined for the bounded suite');
const tasks=normalChat?longer:cases;
assert.equal(setup.fixtureSha256,sha(JSON.stringify(tasks)));
assert.equal(setup.modelSha256,'ddd9c24d20d8d7b0d7c0a0f20a57f547eb09296ad45817645e0c3a2baa1d6347');
const code=text=>text.split('\n').map(line=>'    '+line).join('\n');
const context=normalChat?'Only the final answer after the generated reasoning block was retained.':'An empty reasoning block preceded the answer.';
const report=['# Nano answer transcripts','',
  'The Rust CPU target ran each prompt from reset. '+context+' These are model outputs for review. The test did not execute any generated code.',''];
let changed=0;
for(const {id,cap,body} of tasks){
  const r=read(id);
  assert.equal(r.id,id);
  assert.equal(r.cap,cap);
  assert.equal(r.prompt,instruct(body,normalChat));
  assert.deepEqual(r.input.slice(0,2),[1,36]);
  assert.deepEqual(r.input.slice(normalChat?-1:-3),normalChat?[4]:[4,34,35]);
  assert(r.input.includes(3)&&r.input.every(t=>Number.isInteger(t)&&t>=0&&t<262144));
  const generated=r.generated??r.ids.length;
  assert(Number.isInteger(generated)&&generated>0&&generated<=cap);
  if(normalChat){
    assert(!r.input.includes(34)&&!r.input.includes(35));
    assert(!r.ids.length||generated>=r.ids.length+2);
  }else assert.equal(r.ids.length,generated);
  if(r.ids.length)assert.equal(r.done,r.ids.at(-1)===2);
  assert(r.done||generated===cap);
  assert(r.ids.every((t,i)=>Number.isInteger(t)&&t<262144&&(t>=1000||(t===2&&i===r.ids.length-1))));
  if(!normalChat)assert(r.answer.trim().length>0);
  if(!r.ids.length)assert.equal(r.answer,'');
  const words=r.answer.trim()?r.answer.trim().split(/\s+/u).length:0;
  const hash=sha(JSON.stringify([r.prompt,r.input,r.ids,r.answer,r.done]));
  const exact=!normalChat&&hash===reviewed[id];
  if(!exact)changed++;
  console.log(id,hash,r.done?'EOG':'cap',words,normalChat?'normal':exact?'exact':'changed');
  report.push('## '+id,'','### Prompt','',code(body),'','### Model answer','',code(r.answer),'',
    [r.input.length+' input tokens', generated+' generated tokens', r.ids.length+' retained tokens including any EOG', words+' whitespace-delimited words', r.done?'EOG':'cap',exact?'exact replay':'requires fresh grading'].join(' · '),'');
}
writeFileSync(join(dir,'transcripts.md'),report.join('\n')+'\n',{flag:'wx'});
if(mode==='--exact')assert.equal(changed,0,'Output changed from the reviewed CPU run');
