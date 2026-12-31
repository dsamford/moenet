// Make a trusted, local qualification plan. Only checkpoint names/lengths
// are checked here. The comparator hashes every original shard before use.
import assert from 'node:assert/strict';
import {readFileSync,realpathSync,statSync,writeFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {flashFiles} from '../../../runtime/wan/flash-model.mjs';
import {gpuModel} from '../../../runtime/wan/gpu-model.mjs';

const prompt='The capital of France is Paris. The capital of Japan is Tokyo. The capital of Italy is Rome. The capital of Spain is';

export function pins(n){
  assert(n===1||n===3,'Supply one Nano GGUF or all three original Flash shards in order');
  return n===1?[gpuModel('mxfp4')]:flashFiles.slice(0,3);
}

if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const [output,device,path,...files]=process.argv.slice(2);
  const reverse=files.at(-1)==='--reverse-load';
  if(reverse)files.pop();
  assert(output&&device&&['direct','matrix','auto'].includes(path),
    'Expected NEW_CASE.json REFERENCE_DEVICE.json direct|matrix|auto PART1 [PART2 PART3] [--reverse-load]');
  const shards=pins(files.length).map(({bytes,sha256},i)=>{
    const file=realpathSync(files[i]);
    assert.equal(statSync(file).size,bytes,'Checkpoint length or order mismatch');
    return {file,sha256};
  });
  const reference=JSON.parse(readFileSync(device,'utf8').replace(/^\uFEFF/,''));
  assert.equal(createHash('sha256').update(readFileSync(reference.library)).digest('hex'),
    reference.sha256,'Reference library digest mismatch');
  const data={family:files.length===1?'nano':'flash',shards,reference,path,prompt,repeats:4};
  if(reverse)data.reverse_load=true;
  writeFileSync(output,JSON.stringify(data,null,2)+'\n',{mode:0o600,flag:'wx'});
}
