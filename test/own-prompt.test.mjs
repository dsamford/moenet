import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,rm,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {maxContext} from '../runtime/wan/network.mjs';
import {chatPieces,chatTemplates,exactText,loadPrompt,parseIds,promptHash,rebuildForPrompts,reserveFor,tokenize} from '../runtime/wan/own-prompt.mjs';
import {stages} from '../tools/native-long.mjs';

test('token ids come from a JSON array or a plain list and are never repaired',()=>{
  for(const text of ['[1,2,262143]','1 2 262143\n','1, 2,\r\n262143','1\n2\n262143']) assert.deepEqual(parseIds(text),[1,2,262143]);
  for(const text of ['','[]','[1,2','[1,"2"]','[1.5]','[-1]','262144','1,,2','1,2,','1 -2','0x10','{"ids":[1]}','[[1]]']) assert.throws(()=>parseIds(text),/Expected token ids/,text);
});

test('a text is used exactly or refused',()=>{
  const text=' tabs\tand \r\n line\rbreaks\n\n [INST] </s> é e\u0301 \u{1f600} ';
  assert.equal(exactText(Buffer.from(text)),text);
  assert.throws(()=>exactText(Buffer.from('\ufeffhello')),/byte order mark/);
  assert.throws(()=>exactText(Buffer.from('hello','utf16le').subarray(0,3).fill(0xff)),/not UTF-8/);
  const pieces=chatPieces(text,'low');
  assert.deepEqual(pieces.map(([kind])=>kind),['control','control','text','control','control','text','control']);
  assert.deepEqual([pieces[2][1],pieces[5][1]],['{"reasoning_effort": "low"}',text]);
  assert.equal(chatPieces('x')[2][1],'{"reasoning_effort": "high"}');
  assert.throws(()=>chatPieces('x','medium'),/--reasoning low, high, max/);
});

test('a prompt file needs the known chat format, ids do not',async t=>{
  const dir=await mkdtemp(join(tmpdir(),'moenet-own-'));
  t.after(()=>rm(dir,{recursive:true,force:true}));
  const textFile=join(dir,'p.txt'),idsFile=join(dir,'p.json');
  await writeFile(textFile,'hello\r\n');
  await writeFile(idsFile,'[1,5,4]');
  const seen=[],run=template=>async(model,pieces)=>{seen.push([model,pieces]);return {ids:[1,36,4],template};};
  const p=await loadPrompt({textFile},'m',run(chatTemplates[1]));
  assert.deepEqual(p,{ids:[1,36,4],sha256:promptHash([1,36,4]),source:'text',reasoning:'high'});
  assert.deepEqual(seen[0][1][5],['text','hello\r\n']);
  await assert.rejects(loadPrompt({textFile},'m',run('0'.repeat(64))),/unknown chat format/);
  assert.deepEqual((await loadPrompt({idsFile},'m',async(_m,pieces)=>({ids:pieces.map(x=>x[1])}))).ids,[1,5,4]);
  await assert.rejects(loadPrompt({idsFile},'m',run(chatTemplates[1])),/changed the token ids/);
  await assert.rejects(loadPrompt({idsFile,textFile},'m'),/Choose/);
  await assert.rejects(loadPrompt({},'m'),/Choose/);
  await assert.rejects(loadPrompt({idsFile,reasoning:'low'},'m'),/--reasoning/);
});

test('a decoder without the tokenizer says what to rebuild',async()=>{
  // Node refuses the option, as an older moenet-decode does.
  await assert.rejects(tokenize('m',[['id',1]],{exe:process.execPath}),e=>e.message===rebuildForPrompts);
});

test('a session takes the smallest size that holds the prompt and keeps it',()=>{
  const pick=(n,cap,more)=>reserveFor(n,cap,stages,more);
  assert.deepEqual([[1,4096],[4096,4096],[4097,16],[30000,2000],[600000,4096],[1000001,4096],[1048560,16]].map(([n,cap])=>pick(n,cap)),
    [4096,4096,8192,32768,1000000,maxContext-4096,1048560]);
  assert.equal(pick(5,256,{asked:32768}),32768);
  assert.equal(pick(5,256,{session:16384}),16384);
  assert.equal(pick(5,256,{session:16384,asked:16384}),16384);
  assert.throws(()=>pick(5,256,{session:16384,asked:8192}),/Release it to change/);
  assert.throws(()=>pick(16385,256,{session:16384}),/resident session allows 16384. Release it/);
  assert.throws(()=>pick(16385,256,{asked:16384}),/--tokens allows 16384/);
  assert.throws(()=>pick(1048570,16),/do not fit/);
});
