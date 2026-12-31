import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import {syncBuiltinESMExports} from 'node:module';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {indexName,indexText,layerIndex} from '../runtime/wan/layer-files.mjs';
import {sharedLayouts} from '../runtime/wan/model-share.mjs';

// Discovery only stats model weights. Report their lengths without allocating
// multi-gigabyte fixtures on Windows. The index is read from disk as usual.
async function folder(t) {
  const root=await fs.mkdtemp(join(tmpdir(),'moenet-share-nano-'));
  const files=new Map(),lstat=fs.lstat;
  const stub=t.mock.method(fs,'lstat',async (path,opts)=>files.has(path)?
    {isFile:()=>true,size:BigInt(files.get(path))}:lstat(path,opts));
  syncBuiltinESMExports();
  t.after(async()=>{
    stub.mock.restore();
    syncBuiltinESMExports();
    await fs.rm(root,{recursive:true,force:true,maxRetries:3});
  });
  return {
    add:({file,bytes})=>files.set(join(root,file),bytes),
    index:text=>fs.writeFile(join(root,indexName),text),
    offers:async()=>(await sharedLayouts(root)).shared.map(({layout,have})=>[layout.id,have.map(i=>layout.files[i].part)])
  };
}

test('a partial Nano folder shares only the profile pinned by layers.json',async t=>{
  const {add,index,offers}=await folder(t);
  add(layerIndex('mxfp4').layers[3]);
  for(const id of ['mxfp4','mxfp4-q8']) {
    await index(indexText(id));
    assert.deepEqual(await offers(),[[id,[4]]]);
  }
  await index(JSON.stringify({profile:'mxfp4'}));
  await assert.rejects(offers(),/Unknown layers.json/);
});

test('unindexed Nano caches require a distinct profile before sharing identical-sized layers',async t=>{
  const {add,offers}=await folder(t);
  const q8=layerIndex('mxfp4-q8');
  add(q8.layers[0]);
  await assert.rejects(offers(),/Ambiguous Nano profiles.*layers.json/);
  add(q8.tail);
  assert.deepEqual(await offers(),[['mxfp4-q8',[1,'tail']]]);
  add(layerIndex('mxfp4').tail);
  await assert.rejects(offers(),/Ambiguous Nano profiles/);
});

test('unindexed Nano folders can share a distinct layer or identify MXFP4 by its spine',async t=>{
  const {add,offers}=await folder(t);
  add(layerIndex('iq2').layers[0]);
  assert.deepEqual(await offers(),[['iq2',[1]]]);
  const plain=layerIndex('mxfp4');
  add(plain.layers[0]);
  add({file:plain.spine,bytes:plain.spineBytes});
  assert.deepEqual(await offers(),[['mxfp4',['spine',1]]]);
});
