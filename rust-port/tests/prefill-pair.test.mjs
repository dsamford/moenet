import test from 'node:test';
import assert from 'node:assert/strict';
import {pair} from './native/prefill-pair.mjs';

test('prefill pairs require the same executable, checkpoint plan, and exact result',()=>{
  const signature={family:'nano',tokens:Array(512).fill(1),runner:'a',digest:'b',input:{sha256:'c'}};
  const a={signature,tile:16,cpu:[100,100],elapsed:[6,4],dispatches:20,deviceBytes:512};
  const b={...a,tile:512,elapsed:[2,2],dispatches:4};
  assert.deepEqual(pair(a,b).observedRatio,[3,2]);
  assert.equal(pair(a,b).releaseEvidence,false);
  assert.throws(()=>pair(b,a));
  assert.throws(()=>pair(a,{...b,tile:1024}));
  for(const field of ['runner','digest','input','tokens','family'])
    assert.throws(()=>pair(a,{...b,signature:{...signature,[field]:'changed'}}));
});
