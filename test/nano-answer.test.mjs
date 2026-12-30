import test from 'node:test';
import assert from 'node:assert/strict';
import {nanoAnswer} from '../tools/nano-answer.mjs';

const decode=ids=>ids.map(t=>({1000:'a',1001:'b',1002:'[/THINK]'})[t]).join('');
const row=(tokens,extra={})=>({tokens,generatedTokens:tokens.length,stop:'eog',instructionTemplateVersion:1,
  text:decode(tokens.filter(id=>id>=1000)),...extra});

test('Nano answer projection recognizes only an actual closing control and preserves evidence',()=>{
  for(const [format,ids,skip] of [['plain',[1002,1001,2],0],['paired',[34,1000,35,1001,2],3],['close-only',[1000,35,1001,2],2]]){
    const r=row(ids),before=structuredClone(r);
    assert.deepEqual(nanoAnswer(r,decode),{format,skippedTokens:skip,tokens:ids.slice(skip),text:decode(ids.slice(skip,-1))});
    assert.deepEqual(r,before);
  }
});
test('Nano answer projection rejects invalid, ambiguous and truncated transcripts',()=>{
  for(const ids of [[2],[34,1000,2],[1000,35,2],[1000,34,35,1001,2],[35,35,1001,2],
    [1000,2,1001,2],[1000,35,37,1001,2],[1000],[300000,2]])
    assert.throws(()=>nanoAnswer(row(ids),decode));
  for(const patch of [{instructionTemplateVersion:undefined},{generatedTokens:9},{stop:'cap'},{text:'changed'}])
    assert.throws(()=>nanoAnswer(row([1000,35,1001,2],patch),decode));
});
