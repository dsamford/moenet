import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {test} from 'node:test';
import {compareGraph} from './draft-ggml.mjs';
import {compareWide,wideFixture,wideInput} from './draft-wide.mjs';

for(const family of ['nano','flash']){
  for(const regular of [true,false]){
    const suite=regular?'regular':'wide';
    const reference=JSON.parse(readFileSync(new URL(`./draft-${suite}.json`,import.meta.url)))[family];
    test(`${family} ${suite} adapter input and pinned output shapes`,()=>{
      const width=family==='nano'?3072:5632;
      const input=wideInput(family,regular);
      assert.equal(createHash('sha256').update(input).digest('hex'),reference.input);
      const rounds=wideFixture(family,regular);
      assert.deepEqual(rounds.map(r=>r.tokens.length),regular?[2,1,6,2]:[8,16]);
      let offset=0,position=0,steps=0;
      const word=()=>{offset+=4;return input.readInt32LE(offset-4);};
      assert.equal(word(),rounds.length);
      for(const [i,r] of rounds.entries()){
        position+=r.tokens.length;
        steps+=1+r.depth;
        assert.equal(reference.rounds[i].position,position);
        assert.equal(reference.rounds[i].tokens.length,r.depth);
        assert.equal(reference.rounds[i].gaps.length,r.depth);
        assert.equal(r.states.length,width*r.tokens.length);
        assert.equal(word(),r.tokens.length);
        assert.equal(word(),r.depth);
        assert.equal(word(),r.pending);
        for(const token of r.tokens) assert.equal(word(),token);
        for(const x of r.states){
          assert.equal(input.readFloatLE(offset),x);
          offset+=4;
        }
      }
      assert.equal(offset,input.length);
      assert.equal(reference.steps.length,steps);
      if(regular) assert(compareGraph(family,reference.rounds).exact);
      else assert.equal(reference.steps.flatMap(Object.keys).length,family==='nano'?98:94);
    });

    test(`${family} ${suite} exact proposal hashes cannot replace commit captures`,()=>{
      const result={rounds:reference.rounds};
      assert.throws(()=>compareWide(family,result,fileURLToPath(new URL('.',import.meta.url)),regular),
        /unexpected capture/);
    });
  }
}
