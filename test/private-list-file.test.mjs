import test from 'node:test';
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {chmodSync,mkdirSync,mkdtempSync,readFileSync,readdirSync,rmSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {fileURLToPath} from 'node:url';
import {routed} from '../runtime/wan/network.mjs';
import {readListFile,writeListFile} from '../runtime/wan/private-list-file.mjs';
import {privateSet,readPrivateDocument} from '../runtime/wan/private-experts.mjs';
import {keepSets} from '../tools/private-prices.mjs';

const sha='a'.repeat(64),key='5c'.repeat(32);
function sample(t) {
  const dir=mkdtempSync(join(tmpdir(),'moenet-prices-'));
  t.after(()=>rmSync(dir,{recursive:true,force:true}));
  return {dir,file:join(dir,"private [test] 'α.json")};
}

test('private list updates preserve unrelated temporary files and clean up failed writes',t=>{
  const {dir,file}=sample(t);
  writeFileSync(file+'.new','unrelated');
  keepSets(file,'nano',sha,key,[{layer:1,ids:[1,3]}]);
  assert.equal(readFileSync(file+'.new','utf8'),'unrelated');
  const before=readListFile(file);
  assert.throws(()=>readPrivateDocument(file,'nano'),/another model/);
  assert.throws(()=>keepSets(file,'nano',sha,key,[{layer:routed.length+1,ids:[7]}]),/invalid set/);
  assert.equal(readListFile(file),before);
  const blocked=join(dir,'blocked');
  mkdirSync(blocked);
  const entries=readdirSync(dir).sort();
  assert.throws(()=>writeListFile(blocked,'synthetic'),/Private experts/);
  assert.deepEqual(readdirSync(dir).sort(),entries);
});

test('inherited or group-readable list permissions are refused before consuming content',t=>{
  const {file}=sample(t);
  writeFileSync(file,'synthetic');
  if(process.platform!=='win32') chmodSync(file,0o640);
  for(const action of [()=>readListFile(file),()=>keepSets(file,'nano',sha,key,[{layer:1,ids:[1]}])])
    assert.throws(action,e=>/ACL|chmod 600/.test(e.message)&&!e.message.includes(file)&&!e.message.includes('synthetic'));
  assert.equal(readFileSync(file,'utf8'),'synthetic');
});

test('the private list CLI creates and extends the same protected list without printing its key or IDs',t=>{
  const {dir,file}=sample(t),input=join(dir,'source.txt');
  const tool=fileURLToPath(new URL('../tools/private-experts.mjs',import.meta.url));
  let secret;
  for(const [index,ids] of [[0,[1,11,52]],[1,[19,41,64]]]) {
    writeFileSync(input,'model '+sha+'\n'+routed[index]+' hip/0000:01:00.0 '+ids.join(',')+'\n');
    const output=execFileSync(process.execPath,[tool,input,'--model','nano','--site','lab','--owner','Vulkan0',
      '--card','hip/0000:01:00.0=Vulkan1','--out',file],{encoding:'utf8',windowsHide:true});
    const {value,sets}=readPrivateDocument(file,'nano',sha);
    secret??=value.key;
    assert.equal(value.key,secret);
    assert.equal(sets.size,index+1);
    assert.equal(JSON.parse(output)[0].set,privateSet(secret,sha,index+1,ids));
    assert.ok(!output.includes(secret)&&!output.includes('"ids"'));
  }
});
