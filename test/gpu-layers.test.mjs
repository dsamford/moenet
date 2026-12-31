// One GGUF per routed layer: contents, exact splitting, every consecutive
// split, placement, transfer, hello and sessions. No model or GPU is needed.
import test from 'node:test';
import {placeholder} from './gpu-placeholder.mjs';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {once} from 'node:events';
import {copyFile,link,mkdir,mkdtemp,open,readFile,readdir,rename,rm,truncate,unlink,writeFile} from 'node:fs/promises';
import {createConnection,createServer} from 'node:net';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {PassThrough} from 'node:stream';
import {setTimeout as pause} from 'node:timers/promises';
import {boxOwners,gpuHello,validateGroups,verifyGpuHello} from '../runtime/wan/chain-protocol.mjs';
import {gpuModel,gpuProfiles} from '../runtime/wan/gpu-model.mjs';
import {connectGpuSite,startGpuListener} from '../runtime/wan/gpu-site.mjs';
import {heldLayers,receiveLayerFiles,sendLayerFiles} from '../runtime/wan/gpu-transfer.mjs';
import {evenCounts,heldRange,layerBlocks,layerFile,layerIndex,layerLayout,parseLayers} from '../runtime/wan/layer-files.mjs';
import {profiles,routed,segmentRowBytes} from '../runtime/wan/network.mjs';
import {limit,send} from '../runtime/wan/peer.mjs';
import {parseHeader} from '../runtime/wan/split.mjs';
import {reader,workerArguments} from '../runtime/wan/transport.mjs';
import {fetchLayers,layersMain,splitLayers,verifyLayers} from '../tools/gpu-layers.mjs';
import {chooseGpuLayout,gpuPlan,gpuStageCosts,siteConfig} from '../tools/gpu-plan.mjs';
import {control,joinServer,startServer} from '../tools/gpu-registration.mjs';
import {privateSet} from '../runtime/wan/private-experts.mjs';

process.env.MOENET_GPU_TIMING='0';
const sha=x=>createHash('sha256').update(x).digest('hex');
const sum=xs=>xs.reduce((a,b)=>a+b,0);
const example=async site=>JSON.parse(await readFile(new URL('../examples/gpu-'+site+'.json',import.meta.url),'utf8'));
const windows=await example('windows'),linux=await example('linux');
const ids=(n,first=0)=>Array.from({length:n},(_,i)=>'Vulkan'+(first+i));
// All ways to give 28 layers to n cards in order.
function* splits(n,total=28) {
  if(n===1) return yield [total];
  for(let c=1;c<=total-n+1;c++) for(const rest of splits(n-1,total-c)) yield [c,...rest];
}
const site=(name,local,remote,layerCounts,options={},cap=16)=>siteConfig({...(name==='windows'?windows:linux),profile:'mxfp4-q8',layerFiles:true,
  windowsWorkers:ids(local-1,1),linuxDevices:ids(remote),layerCounts},16384,cap,options);

async function folder(t) {
  const dir=await mkdtemp(join(tmpdir(),'moenet-layers-'));
  t.after(()=>rm(dir,{recursive:true,force:true}));
  return dir;
}

test('the 28 files cover blocks 3 to 37 once, and each cut is a file boundary',()=>{
  const parts=routed.map((_,i)=>layerBlocks(i));
  assert.deepEqual(parts.flat(),Array.from({length:35},(_,i)=>i+3));
  assert.deepEqual(parts.filter(b=>b.length>1),[[5,6],[10,11],[15,16],[20,21],[25,26],[30,31],[34,35]]);
  for(const [i,blocks] of parts.entries()) assert.equal(blocks[0],routed[i]);
  for(const profile of gpuProfiles) {
    const {layers,...index}=layerIndex(profile),model=gpuModel(profile);
    assert.equal(new Set(layers.map(l=>l.sha256)).size,28);
    assert.deepEqual(layers.map(l=>l.file),routed.map((_,i)=>layerFile(i)));
    assert.equal(index.modelSha256,model.sha256);
    assert.equal(Boolean(index.tail),profile!=='iq2');
    // The same tensors as the four files, and one more copy of the metadata per
    // extra file. The metadata differs only by the length of the tensor list.
    const extra=sum(layers.map(l=>l.bytes))-sum(model.files.slice(1).map(f=>f[0]));
    assert.ok(extra>24*19.1e6&&extra<24*19.3e6,profile+' '+extra);
  }
  for(const bad of [-1,28,1.5]) assert.throws(()=>layerBlocks(bad));
  assert.deepEqual(parseLayers('8-28'),Array.from({length:21},(_,i)=>i+7));
  assert.deepEqual(parseLayers('5'),[4]);
  for(const bad of ['0-3','4-2','1-29','x','','1-2-3']) assert.throws(()=>parseLayers(bad));
  assert.equal(heldRange([5,26,27],true),26);
  assert.equal(heldRange([0,1,5],false),2);
  assert.equal(heldRange([],true),28);
  for(const bad of [[1,1],[2,1],[28],null]) assert.throws(()=>heldRange(bad,true));
});

test('every split over 1 to 4 cards per box is accepted by layout, planner, protocol and worker launch',()=>{
  let seen=0;
  for(const cards of [2,3,4,5]) {
    const whole=gpuPlan(16384,1,'mxfp4-q8',[14,14],16,8,'fixed',false,[],undefined,{localCards:1}).sites;
    const total=key=>whole.windows[key]+whole.linux[key];
    for(const [n,counts] of [...splits(cards)].entries()) {
      // Every box boundary for few cards, a rotating one for the 17,550 five-card splits.
      const cuts=Array.from({length:cards-1},(_,i)=>i+1).filter(l=>l<=4&&cards-l<=4);
      for(const local of cards<5?cuts:[cuts[n%cuts.length]]) {
        const remote=cards-local,layout=layerLayout(counts);
        assert.deepEqual(layout.flatMap(p=>p.blocks),routed);
        const plan=gpuPlan(16384,remote,'mxfp4-q8',counts,16,8,'fixed',false,[],undefined,{localCards:local});
        assert.deepEqual(plan.layerCounts,counts);
        assert.equal(plan.sites.windows.gpus.length,local);
        // Weights apart from one copy of the metadata per card, and all state.
        const weights=plan.sites.windows.weightFileBytes+plan.sites.linux.weightFileBytes;
        assert.equal((weights-total('weightFileBytes'))%(cards-1||1),0);
        for(const key of ['targetStateBytes','headStateBytes'])
          assert.equal(plan.sites.windows[key]+plan.sites.linux[key],total(key));
        seen++;
      }
      if(cards===5&&n%50) continue;
      const local=Math.min(4,1+n%(cards-1)),{owners}=site('windows',local,cards-local,counts);
      validateGroups(owners,'mxfp4-q8');
      assert.deepEqual(owners.map(o=>o.box),counts.map((_,i)=>Number(i>=local)));
      for(const o of owners) {
        const files=o.segments.map(layerFile);
        assert.deepEqual(workerArguments(o,files[0],2,{layerFiles:files}),
          [files[0],o.device,'2',o.blocks.join(','),...files.slice(1)]);
      }
    }
  }
  assert.equal(seen,27+351*2+2925*3+17550);
});

test('one through 27 cards per box work when every active GPU has at least one layer',()=>{
  for(let local=1;local<routed.length;local++) for(let remote=1;local+remote<=routed.length;remote++) {
    const counts=evenCounts(local+remote),{owners}=site('linux',local,remote,counts);
    validateGroups(owners,'mxfp4-q8');
    assert.equal(sum(counts),28);
    assert.equal(boxOwners(owners,1).length,remote);
  }
  for(const [local,remote] of [[28,1],[1,28],[1,0]]) assert.throws(()=>site('linux',local,remote,evenCounts(local+remote)));
  for(const bad of [[28],[0,28],[14,13],[14,15],[13.5,14.5],['14',14],[14,,14]]) assert.throws(()=>layerLayout(bad));
  // The older sessions keep their own limits.
  assert.throws(()=>siteConfig({...linux,profile:'mxfp4',linuxDevices:ids(3)},16384),/one or two/);
  assert.throws(()=>siteConfig({...linux,profile:'mxfp4',windowsWorkers:['Vulkan1']},16384),/layerFiles/);
});

test('the planner finds the same split as an exhaustive search',()=>{
  let state=7;
  const random=n=>(state=(state*1103515245+12345)%2**31)%n;
  const budget=(counts,local,draftMode)=>{
    const {windows:w,linux:l}=gpuPlan(16384,counts.length-local,'mxfp4-q8',counts,256,16,draftMode,false,[],undefined,{localCards:local}).sites;
    return [...w.gpus,...l.gpus].map(g=>g.estimatedVramBytes);
  };
  let fits=0,none=0;
  for(const [cards,local,draftMode='adaptive'] of [[2,1],[3,1],[3,2],[4,1],[4,2],[4,3],[2,1,'fixed'],[3,1,'ahead'],[3,2,'ahead']]) {
    const all=[...splits(cards)];
    const need=all.map(c=>budget(c,local,draftMode));
    // The search and the final plan count memory alike: a split still fits
    // with exactly the memory it needs, and not with one byte less.
    const k=all.findIndex(c=>c.every(n=>n===Math.floor(28/cards)||n===28-(cards-1)*Math.floor(28/cards)));
    const exact=less=>chooseGpuLayout({tokens:16384,outputCap:256,rows:16,draftMode,profile:'mxfp4-q8',layers:{localCards:local,localTo:sum(all[k].slice(0,local)),remoteFrom:sum(all[k].slice(0,local))},
      devices:need[k].map((n,i)=>({id:'Vulkan'+(i<local?i:i-local),freeBytes:n-(i===0?less:0)}))});
    assert.deepEqual(exact(0).devices.map(d=>d.spareBytes),Array(cards).fill(0),draftMode);
    assert.throws(()=>exact(1),/short by/);
    for(let round=0;round<12;round++) {
      const timed=round%3>0,localTo=round%4===3?20:28,remoteFrom=round%4===2?6:0;
      const devices=Array.from({length:cards},(_,i)=>({id:'Vulkan'+(i<local?i:i-local),
        freeBytes:(round%5===4?6:14)*2**30+random(22)*2**30+random(1e9),...(timed&&(i>=local||round%3===2)&&{layerMs:(1+random(8))/4})}));
      let best;
      for(const [k,counts] of all.entries()) {
        const boundary=sum(counts.slice(0,local));
        if(boundary>localTo||boundary<remoteFrom||need[k].some((n,i)=>n>devices[i].freeBytes)) continue;
        const costs=gpuStageCosts(devices,counts,true,local),max=Math.max(...costs);
        const score=[max,Number(sum(costs).toFixed(6)),max-Math.min(...costs),-Math.min(...need[k].map((n,i)=>devices[i].freeBytes-n))];
        const order=best&&score.findIndex((v,i)=>v!==best.score[i]);
        if(!best||(order>=0&&score[order]<best.score[order])) best={score,counts};
      }
      const choose=()=>chooseGpuLayout({tokens:16384,outputCap:256,rows:16,draftMode,profile:'mxfp4-q8',devices,layers:{localCards:local,localTo,remoteFrom}});
      if(!best) {none++;assert.throws(choose,/Insufficient GPU memory.*short by/);continue;}
      fits++;
      assert.deepEqual(choose().layerCounts,best.counts,JSON.stringify({cards,local,draftMode,round,devices}));
    }
  }
  assert.ok(fits>30&&none>3,fits+' '+none);
});

test('placement stays within the files of both sites and is quick for 8 + 8 cards',()=>{
  const devices=(local,remote)=>[...ids(local),...ids(remote)].map(id=>({id,freeBytes:64*2**30}));
  const choose=(local,remote,options={})=>chooseGpuLayout({profile:'mxfp4-q8',tokens:16384,devices:devices(local,remote),layers:{localCards:local,...options}});
  assert.deepEqual(choose(1,2).layerCounts,[9,9,10]);
  assert.equal(sum(choose(1,3,{remoteFrom:20}).layerCounts.slice(1)),8);
  assert.equal(choose(1,3,{localTo:3}).layerCounts[0],3);
  assert.throws(()=>choose(1,2,{localTo:5,remoteFrom:6}),/No layer split/);
  const start=performance.now(),plan=choose(8,8);
  assert.equal(Math.max(...plan.layerCounts),2);
  assert.ok(performance.now()-start<5000);
});

// Tiny segment files with the real block layout. Offsets, order and metadata
// follow the same rules as the real ones.
const u32=n=>{const b=Buffer.alloc(4);b.writeUInt32LE(n);return b;};
const u64=n=>{const b=Buffer.alloc(8);b.writeBigUInt64LE(BigInt(n));return b;};
const str=s=>Buffer.concat([u64(Buffer.byteLength(s)),Buffer.from(s)]);
function gguf(rows) {
  const info=[Buffer.from('GGUF'),u32(3),u64(rows.length),u64(3),str('general.architecture'),u32(8),str('nemochonk'),
    str('split.tensors.count'),u32(5),u32(rows.length),str('tokenizer.ggml.tokens'),u32(9),u32(8),u64(2),str('a'),str('b')];
  let at=0;
  for(const {name,data} of rows) {info.push(str(name),u32(3),...[data.length/4,1,1].map(u64),u32(0),u64(at));at+=Math.ceil(data.length/32)*32;}
  const head=Buffer.concat(info),pad=b=>Buffer.concat([b,Buffer.alloc((32-b.length%32)%32)]);
  return Buffer.concat([pad(head),...rows.map(r=>pad(r.data))]);
}
const tensors=b=>[...(routed.includes(b)?['ffn_up_exps','ffn_down_exps']:[]),'hc_mix','attn_norm'].map((n,i)=>
  ({name:'blk.'+b+'.'+n+'.weight',data:Buffer.alloc(36+4*i,b*5+i)}));
const segments=[[3,11],[12,19],[20,28],[29,37]].map(([a,b])=>gguf(Array.from({length:b-a+1},(_,i)=>tensors(a+i)).flat()));
const sources=segments.map(b=>[b.length,sha(b)]);

async function fixture(t) {
  const root=await folder(t),from=join(root,'from'),dir=join(root,'to');
  await mkdir(from);
  for(const [i,b] of segments.entries()) await writeFile(join(from,'segment-'+i+'.gguf'),b);
  const pins=await splitLayers({profile:'iq2',from,pins:'print',sources});
  const index={layers:pins.map(([bytes,sha256],i)=>({file:layerFile(i),bytes,sha256,blocks:layerBlocks(i)}))};
  return {root,from,dir,pins,index,split:o=>splitLayers({profile:'iq2',from,dir,pins,sources,...o})};
}

test('splitting copies metadata and tensors exactly, reports the space and resumes',async t=>{
  const {from,dir,pins,split}=await fixture(t),lines=[];
  const {written}=await split({log:l=>lines.push(l)});
  assert.deepEqual(written,routed.map((_,i)=>layerFile(i)));
  assert.match(lines[0],new RegExp('Disk space needed: .*\\('+sum(pins.map(p=>p[0]))+' bytes\\)'));
  for(const [i,[bytes,hash]] of pins.entries()) {
    const data=await readFile(join(dir,layerFile(i)));
    assert.deepEqual(data,gguf(layerBlocks(i).flatMap(tensors)));
    assert.deepEqual([data.length,sha(data)],[bytes,hash]);
    const handle=await open(join(dir,layerFile(i)));
    assert.deepEqual(parseHeader(handle.fd,bytes).tensors.map(x=>x.name),layerBlocks(i).flatMap(tensors).map(x=>x.name));
    await handle.close();
  }
  // A crash leaves a partial file at most. A rerun writes only what is missing
  // and needs only the source files of those layers.
  await unlink(join(dir,layerFile(9)));
  const left=layerFile(9)+'.0123456789abcdef.partial',download=layerFile(9)+'.partial';
  await writeFile(join(dir,left),'cut');
  await writeFile(join(dir,download),'download');
  await unlink(join(from,'segment-3.gguf'));
  assert.deepEqual((await split()).written,[layerFile(9)]);
  assert.deepEqual((await readdir(dir)).filter(f=>f.includes('partial')),[download]);
  assert.deepEqual((await split()).written,[]);
  for(const [i,b] of segments.slice(0,3).entries()) assert.deepEqual(await readFile(join(from,'segment-'+i+'.gguf')),b);
});

test('planted errors in sources and layer files are found',async t=>{
  const {from,dir,pins,index,split}=await fixture(t);
  const source=join(from,'segment-1.gguf'),changed=Buffer.from(segments[1]);
  changed[changed.length-40]^=1;
  await writeFile(source,changed);
  await assert.rejects(split(),/checksum mismatch.*segment-1/);
  assert.deepEqual((await readdir(dir)).filter(f=>f.includes('partial')),[]);
  await writeFile(source,segments[1]);
  await assert.rejects(split({pins:pins.with(8,[pins[8][0],pins[0][1]])}),/Unexpected contents for layer-09/);
  assert.ok(!(await readdir(dir)).includes('layer-09.gguf'));
  await split();
  const verify=parts=>verifyLayers({profile:'iq2',dir,index,parts});
  assert.equal(await verify(),28);
  const at=i=>join(dir,layerFile(i)),hold=join(dir,'hold');
  // Two files of equal length swapped, one present twice, one missing, one
  // changed bit, one cut short, and an index of another profile.
  await rename(at(0),hold);await rename(at(1),at(0));await rename(hold,at(1));
  await assert.rejects(verify(),/checksum mismatch.*layer-01/);
  await assert.rejects(split(),/checksum mismatch.*layer-01/);
  await rename(at(0),hold);await rename(at(1),at(0));await rename(hold,at(1));
  await rename(at(4),hold);
  await assert.rejects(verify(),/Missing layer-05/);
  await copyFile(at(9),at(4));
  await assert.rejects(verify(),/mismatch.*layer-05/);
  await rename(hold,at(4));
  const good=await readFile(at(27)),bad=Buffer.from(good);
  bad[bad.length-64]^=4;
  await writeFile(at(27),bad);
  await assert.rejects(verify([27]),/checksum/);
  assert.equal(await verify([26]),1);
  await truncate(at(27),good.length-1);
  await assert.rejects(verify(),/byte count/);
  await assert.rejects(split(),/Unexpected existing file/);
  await writeFile(at(27),good);
  await writeFile(join(dir,'layers.json'),'{}');
  await assert.rejects(verify(),/Wrong layers.json/);
  await assert.rejects(layersMain(['split','--profile','iq2']),/Usage/);
});

test('an optional download resumes, uses only pinned names and rejects other bytes',async t=>{
  const {root,dir,index,split}=await fixture(t),to=join(root,'fetched'),asked=[];
  await split();
  let damage=false;
  const request=async(url,{headers})=>{
    asked.push(url.pathname+(headers.range??''));
    let data=await readFile(join(dir,url.pathname.split('/').at(-1)));
    const from=Number(/bytes=(\d+)-/.exec(headers.range??'')?.[1]??0);
    if(damage) {data=Buffer.from(data);data[data.length-50]^=1;}
    return new Response(data.subarray(from),{status:from?206:200,headers:from?{'content-range':'bytes '+from+'-'+(data.length-1)+'/'+data.length}:{}});
  };
  const get=(parts,url='https://example.test/set')=>fetchLayers({profile:'iq2',dir:to,url,parts,index,request});
  assert.equal(await get([3,4]),2);
  assert.deepEqual(asked,['/set/layer-04.gguf','/set/layer-05.gguf']);
  const data=await readFile(join(dir,layerFile(5)));
  await writeFile(join(to,layerFile(5)+'.partial'),data.subarray(0,50));
  assert.equal(await get([3,4,5]),1);
  assert.equal(asked.at(-1),'/set/layer-06.ggufbytes=50-');
  assert.deepEqual(await readFile(join(to,layerFile(5))),data);
  damage=true;
  await assert.rejects(get([6]),/checksum/);
  assert.ok(!(await readdir(to)).some(f=>f.startsWith('layer-07')));
  // Never truncate or append to a different file via a linked partial.
  const keep=join(root,'keep'),partial=join(to,layerFile(6)+'.partial');
  await writeFile(keep,'untouched');
  await link(keep,partial);
  const calls=asked.length;
  await assert.rejects(get([6]),/Unsafe transfer file/);
  assert.equal(asked.length,calls);
  assert.equal(await readFile(keep,'utf8'),'untouched');
  for(const url of ['http://example.test/','https://user:pw@example.test/']) await assert.rejects(get([6],url),/https/);
});

function pipePair() {
  const up=new PassThrough(),down=new PassThrough();
  const end=(input,output)=>({read:reader(input,true),socket:{write:(b,done)=>output.write(b,done),destroy(){output.end();}}});
  return [end(down,up),end(up,down)];
}

test('the coordinator sends single layer files and nothing that the worker already has',async t=>{
  const {root,dir,index,split}=await fixture(t),to=join(root,'worker'),license='MISTRAL-LICENSE.md',text='Synthetic license fixture';
  await split();
  // Real sockets and files. The license is a fixture, like the tensors.
  async function run(parts,options={},wrap=read=>read) {
    const server=createServer().listen(0,host);
    await once(server,'listening');
    const client=createConnection({host,port:server.address().port}),[peer]=await once(server,'connection');
    for(const s of [client,peer]) s.on('error',()=>{});
    const stop=e=>{client.destroy();peer.destroy();throw e;};
    const common={profile:'iq2',index,licenseSha:sha(text)};
    const [a,b]=await Promise.allSettled([
      sendLayerFiles(client,reader(client,true),dir,{...common,parts}).catch(stop),
      receiveLayerFiles(peer,wrap(reader(peer,true)),to,{...common,...options}).catch(stop)]);
    client.destroy();peer.destroy();
    await new Promise(done=>server.close(done));
    if(b.status==='rejected') throw b.reason;
    if(a.status==='rejected') throw a.reason;
    assert.deepEqual(a.value,b.value);
    return b.value;
  }
  await assert.rejects(sendLayerFiles(null,null,dir,{profile:'iq2',parts:[1],index}),/license/);
  await writeFile(join(dir,license),text);
  const size=parts=>sum(parts.map(i=>index.layers[i].bytes));
  await assert.rejects(run([20,21],{tail:true}),/Unexpected tail transfer/);
  await assert.rejects(run([20,21],{assigned:[21]}),/assigned layers/);
  await assert.rejects(run([21],{assigned:[20,21]}),/assigned layers/);
  assert.deepEqual(await run([20,21]),{parts:[20,21],transferredBytes:size([20,21]),reusedBytes:0});
  assert.deepEqual((await readdir(to)).sort(),[license,'layer-21.gguf','layer-22.gguf','layers.json'].sort());
  const indexFile=join(to,'layers.json'),goodIndex=await readFile(indexFile);
  await writeFile(indexFile,'wrong profile');
  await assert.rejects(run([19]),/Existing layer index/);
  assert.ok(!(await readdir(to)).includes('layer-20.gguf'));
  await writeFile(indexFile,goodIndex);
  assert.equal((await run([21],{assigned:[20,21],held:[20]})).transferredBytes,0);
  // Two layers more: only those two are sent.
  assert.deepEqual(await run([18,19,20,21]),{parts:[18,19,20,21],transferredBytes:size([18,19]),reusedBytes:size([20,21])});
  for(const i of [18,19,20,21]) assert.deepEqual(await readFile(join(to,layerFile(i))),await readFile(join(dir,layerFile(i))));
  await assert.rejects(run([1],{profile:'mxfp4'}),/other layer files/);
  // A layer changed on the way, or replaced by another layer on the coordinator.
  await assert.rejects(run([5],{},read=>async(n,...rest)=>{
    const data=await read(n,...rest);
    if(n===index.layers[5].bytes+32) data[n-50]^=1;
    return data;
  }),/Corrupt chunk/);
  assert.ok(!(await readdir(to)).includes(layerFile(5)));
  const own=await readFile(join(dir,layerFile(0)));
  await writeFile(join(dir,layerFile(0)),await readFile(join(dir,layerFile(1))));
  await assert.rejects(run([0]));
  assert.ok(!(await readdir(to)).includes(layerFile(0)));
  await writeFile(join(dir,layerFile(0)),own);
  for(const bad of [[],[2,1],[1,1],[28],['1']])
    await assert.rejects(sendLayerFiles(null,null,dir,{profile:'iq2',parts:bad,index}),/selection/);
  await assert.rejects(sendLayerFiles(null,null,dir,{profile:'iq2',parts:[1],tail:true,index}),/selection/);
});

test('held files are found by exact name and size',async t=>{
  const dir=await folder(t),{layers}=layerIndex('mxfp4');
  assert.deepEqual(await heldLayers(dir,'mxfp4'),[]);
  for(const i of [0,26,27]) await placeholder(join(dir,layerFile(i)),layers[i].bytes);
  await writeFile(join(dir,layerFile(5)+'.partial'),'x');
  assert.deepEqual(await heldLayers(dir,'mxfp4'),[0,26,27]);
  await truncate(join(dir,layerFile(26)),5);
  await assert.rejects(heldLayers(dir,'mxfp4'),/Wrong size for layer-27/);
});

test('the hello binds the layer index, the cuts and the boxes, and older sessions keep their bytes',async()=>{
  const index=layerIndex('mxfp4-q8'),counts=[5,9,6,8];
  const make=(name,c=counts,local=1)=>site(name,local,4-local,c).owners;
  const hello=gpuHello(index,make('windows'));
  assert.equal(String(hello.subarray(0,4)),'MNG2');
  verifyGpuHello(hello,index,make('linux'));
  for(const other of [make('linux',[6,8,6,8]),make('linux',counts,2)]) assert.throws(()=>verifyGpuHello(hello,index,other),/mismatch/);
  assert.throws(()=>verifyGpuHello(hello,layerIndex('mxfp4'),make('linux')),/mismatch/);
  const owners=make('linux');
  for(const [i,change] of [[1,{box:0}],[2,{box:2}],[3,{device:'Vulkan0'}],[0,{box:undefined}],[2,{segments:owners[1].segments}],
    [2,{blocks:owners[2].blocks.slice(1)}],[1,{layerCounts:[5,8,7,8]}]])
    assert.throws(()=>validateGroups(owners.with(i,{...owners[i],...change}),'mxfp4-q8'));
  // Recorded with the release before layer files, with a zero nonce.
  const expected={iq2:'29a4786ebdae8944eae36bfab62d4d267cf4a4293a926988222d19fc06c60b68',
    mxfp4:'5a45bfde301e55b3e985221777719e08dda7892f0b6c29a455b46622d0fe1f26',
    head:'2a9c4f05a2f550d984d94f5c6e221916aa9daf08dca2edd77b8f0b67e757de6c'};
  const pair=await example('windows-2gpu');
  for(const [name,profile,extra,cap,options] of [['iq2','iq2',{},16,{rows:8,draftMode:'fixed'}],['mxfp4','mxfp4',{},16,{rows:8,draftMode:'fixed'}],
    ['head','mxfp4',{layerCounts:[9,9,10]},4096,{rows:16,depth:12,returnHead:true}]]) {
    const m=gpuModel(profile),banks=m.files.slice(1).map(([bytes,sha256])=>({bytes,sha256}));
    const b=gpuHello({version:4,modelSha256:m.sha256,spineSha256:m.files[0][1],banks},siteConfig({...pair,profile,...extra},16384,cap,options).owners);
    assert.equal(sha(b.fill(0,8,24)),expected[name],name);
  }
});

test('worker launch refuses swapped, repeated, missing or foreign layer files and too long commands',()=>{
  const {owners}=site('linux',1,3,[5,9,6,8]),owner=owners[2],files=owner.segments.map(layerFile);
  const args=(o,f)=>workerArguments(o,f[0],2,{layerFiles:f});
  args(owner,files);
  assert.throws(()=>args(owner,files.slice(1)),/one distinct GGUF per routed layer/);
  assert.throws(()=>args(owner,[...files.slice(1),files[1]]),/one distinct GGUF per routed layer/);
  assert.throws(()=>args({...owner,segments:owner.segments.toReversed()},files),/one distinct GGUF/);
  assert.throws(()=>workerArguments(owner,files[0],2,{}),/do not match/);
  assert.throws(()=>args({...owner,box:undefined},files),/do not match/);
  const deep=n=>evenCounts(2)&&site('linux',1,1,[1,27]).owners[1].segments.map(i=>'C:\\'+'d'.repeat(n)+layerFile(i));
  const long=site('linux',1,1,[1,27]).owners[1];
  args(long,deep(240));
  assert.throws(()=>args(long,deep(1300)),/too long/);
});

for(const [local,counts] of [[1,[12,16]],[1,[5,9,6,8]],[2,[3,4,10,11]],[1,[1,1,1,1,1,1,1,1,20]],[8,[1,1,1,1,1,1,1,1,20]],
  [1,Array(28).fill(1)],[14,Array(28).fill(1)]])
  test('a session with '+local+' + '+(counts.length-local)+' cards and layers '+counts.join('/')+' visits every layer in order',async t=>{
  const dir=await folder(t),index=layerIndex('mxfp4-q8'),remote=counts.length-local;
  for(const {file,bytes} of index.layers) await placeholder(join(dir,file),bytes);
  const win=site('windows',local,remote,counts,{rows:8,draftMode:'fixed'}),lin=site('linux',local,remote,counts,{rows:8,draftMode:'fixed'});
  const checked=[],visits=new Map();
  for(const s of [win,lin]) s.verifyShard=async(part,path,{sha256})=>{
    assert.equal(path,join(dir,layerFile(part)));
    assert.equal(sha256,index.layers[part].sha256);
    checked.push(part);
    return true;
  };
  const open=(owner,file,threads,options)=>{
    assert.deepEqual(workerArguments(owner,file,threads,options).slice(4),owner.segments.slice(1).map(i=>join(dir,layerFile(i))));
    return {ready(){},close(){},async compute(frame){
      const seq=frame.readUInt32LE(4);
      assert.equal(frame.readUInt32LE(8),owner.blocks[0]);
      visits.set(seq,[...(visits.get(seq)??[]),...owner.blocks]);
      return frame;
    }};
  };
  const [a,b]=pipePair();
  const listener=await startGpuListener(index,lin,dir,open,b);
  t.after(()=>listener.close());
  const route=await connectGpuSite(index,win,dir,open,a,3);
  t.after(()=>route.close());
  assert.deepEqual(checked.sort((x,y)=>x-y),routed.map((_,i)=>i));
  route.begin(profiles.loopback);
  for(const [seq,pos,rows] of [[1,0,8],[2,8,4],[3,9,4]]) {
    const frame=Buffer.alloc(16+rows*segmentRowBytes);
    frame.write('MSG1');frame.writeUInt32LE(seq,4);frame.writeUInt32LE(3,8);frame.writeUInt32LE(pos*65536+rows,12);
    assert.deepEqual((await route.compute(frame)).subarray(0,16),frame.subarray(0,16));
    assert.deepEqual(visits.get(seq),routed);
  }
  // A wrong file stops the site before any worker starts.
  lin.verifyShard=async part=>part!==27;
  await assert.rejects(startGpuListener(index,lin,dir,()=>assert.fail('launched'),b),/Wrong layer file layer-28/);
  await unlink(join(dir,layerFile(26)));
  lin.verifyShard=async()=>true;
  await assert.rejects(startGpuListener(index,lin,dir,()=>assert.fail('launched'),b),/ENOENT/);
});

// Live TLS and approval, with fakes for the GPUs and the bytes of the files.
const host='127.0.0.1',deadline=15000;
async function freePort() {
  const s=createServer();
  s.listen(0,host);
  await once(s,'listening');
  const {port}=s.address();
  await new Promise(done=>s.close(done));
  return port;
}
async function files(dir,profile,parts) {
  await mkdir(dir,{recursive:true});
  for(const i of parts) await placeholder(join(dir,layerFile(i)),layerIndex(profile).layers[i].bytes);
}
const all=routed.map((_,i)=>i),profile='mxfp4-q8',deny=name=>async()=>assert.fail('unexpected '+name);
const measure=free=>async cfg=>(cfg.site==='windows'?[cfg.windowsDevice,...(cfg.windowsWorkers??[])]:cfg.linuxDevices).map(id=>({id,freeBytes:free}));

async function lab(t,{devices='Vulkan0,Vulkan1,Vulkan2',held=all,server:options={},segmentSet=false}={}) {
  const root=await folder(t),port=await freePort(),source=join(root,'coordinator'),state=join(root,'server'),sent=[],runs=[];
  await files(source,profile,held);
  if(segmentSet) await writeFile(join(source,'manifest.json'),'{}');
  const cache=async cfg=>({held:await heldLayers(cfg.dir,cfg.profile),verifyMs:1,reusedBytes:0,fullCache:false,async recheck(){}});
  const start=more=>startServer({state,bind:host,port,profile,'model-dir':source,...options,...more},{log(){},probe:measure(32*2**30),prepareLayers:cache,prepare:deny('prepare'),
    sendFiles:async(_s,_r,_d,_v,_p,o)=>{sent.push(['segments',o]);return {transferredBytes:0,reusedBytes:0};},
    async sendLayer(socket,read,dir,o) {sent.push(['layers',o.parts,o.tail]);await send(socket,Buffer.from([o.parts.length,...o.parts]));return {transferredBytes:o.parts.length,reusedBytes:0};},
    async run(args,c) {runs.push(['coordinator',c.layerFiles,c.windowsWorkers,c.layerCounts]);}});
  let server=await start();
  t.after(()=>server.close());
  const restart=async more=>{await server.close();server=await start(more);};
  const hooks={log(){},probe:measure(32*2**30),prepareLayers:cache,prepare:deny('prepare'),
    receiveFiles:async()=>({transferredBytes:0,reusedBytes:0}),
    async receiveLayer(socket,read,dir) {
      const [n]=await read(1),parts=n?[...await read(n)]:[];
      await files(dir,profile,parts);
      return {parts,transferredBytes:n,reusedBytes:0};
    },
    async run(args,c) {runs.push(['worker',c.layerFiles,c.windowsWorkers,c.layerCounts]);}};
  const join1=(name,extra={},h={})=>joinServer({state:join(root,name),profile,...extra},{...hooks,...h});
  const status=async()=>(await control(state,{command:'list'})).workers;
  async function enroll(name,extra={},h) {
    const job=join1(name,{join:host,port,pin:server.pin,hostname:name,'linux-devices':devices,'sync-only':true,...extra},h);
    job.catch(()=>{});
    for(let i=0;i<300;i++) {
      const item=(await control(state,{command:'list'})).pending[0];
      if(item) {await control(state,{command:'approve',id:item.id});await limit(job,deadline);return item.id;}
      await pause(20);
    }
    await job;
  }
  return {root,state,sent,runs,source,enroll,join:join1,status,restart};
}

test('a new worker with three cards gets exactly its assigned layers, then only what it lacks',async t=>{
  const l=await lab(t),id=await l.enroll('box');
  const [,parts,tail]=l.sent[0];
  assert.equal(l.sent[0][0],'layers');
  assert.equal(tail,true);
  assert.equal(parts.at(-1),27);
  assert.ok(parts.length>14&&parts.length<28);
  const dir=join(l.root,'box','chain4-'+profile);
  assert.deepEqual(await heldLayers(dir,profile),parts);
  // An explicit range replaces the plan.
  await limit(l.join('box',{'sync-only':true,layers:'4-28'}),deadline);
  assert.deepEqual(l.sent[1][1],all.slice(3));
  await limit(l.join('box',{'sync-only':true,'full-cache':true}),deadline);
  assert.deepEqual(l.sent[2][1],all);
  await assert.rejects(l.join('box',{'sync-only':true,layers:'20-4'}),/--layers/);
  // A run on verified files places any split over all four cards.
  const job=limit(l.join('box',{'cache-only':true,'allow-inference':true}),deadline);
  for(let i=0;(await l.status())[0].status!=='ready';i++) {assert.ok(i<300);await pause(20);}
  await control(l.state,{command:'run',id,tokens:16384,out:join(l.root,'r.json')});
  await job;
  for(let i=0;l.runs.length<2;i++) {assert.ok(i<300);await pause(20);}
  assert.deepEqual(l.runs[0].slice(1),l.runs[1].slice(1));
  assert.equal(l.runs[0][1],true);
  assert.equal(l.runs[0][3].length,4);
  assert.equal(sum(l.runs[0][3]),28);
});

for(const exact of [false,true]) test(exact?'Nano registration negotiates an exact ID list on a mixed host':
  'Nano registration negotiates local splits for legacy HIP and mixed CUDA to SYCL pairs',async t=>{
  const prior=process.env.MOENET_EXPERT_OVERLAP;
  t.after(()=>{
    if(prior===undefined) delete process.env.MOENET_EXPERT_OVERLAP;
    else process.env.MOENET_EXPERT_OVERLAP=prior;
  });
  // A measured workload with half of every row's selections on each
  // side of the cut. The local coordinator also has a Vulkan0.
  const root=await folder(t),file=join(root,'calibration.json'),modelSha256=gpuModel(profile).sha256;
  const count=32,phase='verify',rows=1;
  const bins=(...ids)=>Array.from({length:512},(_,id)=>ids.includes(id)?count:0);
  const hits=bins(0,1,2,3,4,256,257,258,259,260);
  await writeFile(join(root,'sample.json'),JSON.stringify({
    kind:'moenet-expert-stats-v1',model:'mistral-5-nano-mxfp4',modelSha256,runId:'a'.repeat(32),
    complete:true,droppedBatches:0,device:0,backend:'hip',arch:'gfx1201',path:'matrix',overlap:true,pairs:false,
    batches:[{count,phase,rows,rolledBackRows:0}],
    blocks:routed.map(block=>({block,count,phase,rows,selections:10*count,distinctExpertSum:10*count,
      activationCounts:hits,batchPresence:hits,batchMinCounts:bins(0),rowMaxCounts:bins(260),batchMaxCounts:bins(260),
      helperRows:0,helperSelections:0,helperBatches:0}))
  }));
  const card=(site,id)=>({site,id,memoryGBps:100,computeTops:50});
  const from='Vulkan0',to='Vulkan1';
  const forced={from,to,layer:14,ids:[3,8,42,511]};
  await writeFile(file,JSON.stringify({nano:{inexact:true,modelSha256,profiles:['sample.json'],
    ...(exact&&{exact:{fixed:[{site:'remote',...forced}]}}),
    cards:[card('coordinator',from),card('remote',from),card('remote',to)],
    links:[{site:'remote',from,to,bandwidthGBps:32,latencyUs:5,split:true}]}}));
  const l=await lab(t,{devices:from+','+to,server:{'resident-experts':file}});
  const id=await l.enroll('pair',{layers:'1-28'});
  for(const [capable,overlap,mixed] of exact?[[true,true,true]]:[
    [true,true,false],[false,true,false],[true,false,false],
    [true,true,true],[false,true,true],[true,false,true]
  ]) {
    process.env.MOENET_EXPERT_OVERLAP=overlap?'1':'0';
    let received;
    const job=l.join('pair',{'allow-inference':true,'cache-only':true,backend:'native'},{
      resolveLocal:async cfg=>cfg.linuxDevices.map((id,index)=>({id,path:'matrix',
        experts:'int8',driver:'test',pci:'0000:0'+(index+1)+':00.0',
        sha256:{worker:'b'.repeat(64),library:'c'.repeat(64)},
        ...(mixed?{index:0,backend:index?'sycl':'cuda',arch:index?'B60':'sm_120',
          ...((capable||!index)&&{expertPoolV1:true}),...(exact&&{expertAdmissionV2:true})}:
          {index,backend:'hip',arch:'gfx1201',...(capable&&{nanoExpertSplit:true})})})),
      testLocal:async workers=>workers,time:async()=>({ms8:1,ms16:1.5}),marks:async()=>undefined,
      async run(_args,channel) {received=channel;}
    });
    job.catch(()=>{});
    for(let i=0;(await l.status())[0].status!=='ready';i++) {
      assert.ok(i<300,'worker failed to reach ready');
      await Promise.race([pause(20),job.then(()=>assert.fail('worker ended before placement'))]);
    }
    await control(l.state,{command:'run',id,tokens:16384,out:join(l.root,'run.json')});
    await limit(job,deadline);
    assert.equal(sum(received.layerCounts),28);
    const layer=received.layerCounts[0]+received.layerCounts[1];
    assert.deepEqual(received.nanoSplit,exact?{version:2,modelSha256,moves:[{...forced,inexact:true}]}:capable&&overlap?
      {version:1,modelSha256,moves:[{from,to,layer,firstExpert:256,...(mixed&&{inexact:true})}]}:undefined);
    for(let i=0;(await l.status())[0].status!=='offline';i++) {assert.ok(i<300);await pause(20);}
  }
  assert.equal(l.sent.length,1,'reconnecting should reuse the cached files');
});

// The route names the worker by its code, so the coordinator starts again after enrollment.
test('Nano registration passes digests of private sets on, and never runs without them',async t=>{
  const before=['MOENET_EXPERT_OVERLAP'].map(k=>[k,process.env[k]]);
  t.after(()=>before.forEach(([k,v])=>{if(v===undefined) delete process.env[k];else process.env[k]=v;}));
  const l=await lab(t,{devices:'Vulkan0,Vulkan1'}),id=await l.enroll('pair',{layers:'1-28'}),file=join(l.root,'route.json');
  const modelSha256=gpuModel(profile).sha256,ids=[3,8,42,511],set=privateSet('5c'.repeat(32),modelSha256,14,ids);
  const move={from:'Vulkan0',to:'Vulkan1',layer:14,experts:4,set};
  await writeFile(file,JSON.stringify({version:1,modelSha256,inexact:true,layers:[['coordinator/Vulkan0',10],[id+'/Vulkan0',9],[id+'/Vulkan1',9]],moves:[{site:id,...move}]}));
  await assert.rejects(startServer({state:join(l.root,'x'),bind:host,port:await freePort(),profile,'model-dir':l.source,'private-experts':join(l.root,'none')},{log(){}}),/Cannot read --private-experts/);
  await l.restart({'private-experts':file});
  let received;
  const worker=(change={})=>l.join('pair',{'allow-inference':true,'cache-only':true,backend:'native'},{
    resolveLocal:async cfg=>cfg.linuxDevices.map((id,index)=>({id,path:'matrix',experts:'int8',driver:'test',pci:'0000:0'+(index+1)+':00.0',
      sha256:{worker:'b'.repeat(64),library:'c'.repeat(64)},index:0,backend:index?'sycl':'cuda',arch:index?'B60':'sm_120',expertPoolV1:true,expertAdmissionV2:true,...change})),
    testLocal:async workers=>workers,time:async()=>({ms8:1,ms16:1.5}),marks:async()=>undefined,async run(_args,channel) {received=channel;}});
  // Without the pools it could only run some other placement.
  process.env.MOENET_EXPERT_OVERLAP='0';
  await assert.rejects(limit(worker(),deadline),/needs a worker that knows private sets/);
  process.env.MOENET_EXPERT_OVERLAP='1';
  await assert.rejects(limit(worker({expertAdmissionV2:false}),deadline),/needs a worker that knows private sets/);
  const job=worker();
  job.catch(()=>{});
  for(let i=0;(await l.status())[0].status!=='ready';i++) {
    assert.ok(i<300,'worker failed to reach ready');
    await Promise.race([pause(20),job.then(()=>assert.fail('worker ended before placement'))]);
  }
  await assert.rejects(control(l.state,{command:'run',without:[id],tokens:16384,out:join(l.root,'n.json')}),/route is for machine/);
  await control(l.state,{command:'run',id,tokens:16384,out:join(l.root,'run.json')});
  await limit(job,deadline);
  assert.deepEqual(received.layerCounts,[10,9,9]);
  assert.deepEqual(received.nanoSplit,{version:3,modelSha256,moves:[{...move,inexact:true}]});
});

for(const count of [1,2]) test('automatic private Nano placement over '+(count+1)+' registered sites',async t=>{
  const before=process.env.MOENET_EXPERT_OVERLAP;
  t.after(()=>{if(before===undefined) delete process.env.MOENET_EXPERT_OVERLAP;else process.env.MOENET_EXPERT_OVERLAP=before;});
  process.env.MOENET_EXPERT_OVERLAP='1';
  const l=await lab(t,{devices:'Vulkan0,Vulkan1'}),peers=[];
  for(let i=0;i<count;i++) peers.push({id:await l.enroll('box'+i,{layers:'1-28'}),name:'box'+i});
  await l.restart({'private-placement':'exact','layer-ms':'Vulkan0=1:1'});
  const jobs=peers.map(p=>l.join(p.name,{'allow-inference':true,'cache-only':true,backend:'native'},{
    resolveLocal:async cfg=>cfg.linuxDevices.map((id,index)=>({id,path:'matrix',experts:'int8',driver:'test',pci:'0000:0'+(index+1)+':00.0',
      sha256:{worker:'b'.repeat(64),library:'c'.repeat(64)},index,backend:'hip',arch:'gfx1201',expertPoolV1:true,expertAdmissionV2:true})),
    testLocal:async workers=>workers,time:async()=>({ms8:1,ms16:1}),marks:async()=>undefined,
    privateSource:{MOENET_EXPERT_PRIVATE_PRICES:'local',MOENET_EXPERT_PRIVATE:'only-here'},
    privatePricer({id,manifestSha256},{model}) {
      assert.equal(id,p.id);
      assert.equal(model,'nano');
      p.asks=0;
      return {answer(q) {
        p.asks++;
        assert.equal(q.modelSha256,manifestSha256);
        assert.ok(!p.started);
        return {version:1,modelSha256:manifestSha256,shapes:[{phase:'verify',rows:5,share:1},{phase:'prefill',rows:16,share:1}],
          whole:q.cards.map(card=>({card,us:Array.from({length:28},()=>[1000,1000])})),
          splits:q.splits.map(s=>s.from==='Vulkan0'&&s.helpers.length===1&&s.helpers[0][1]===64?
            {sets:[s.layer.toString(16).padStart(64,'0')],us:[[100,80,50],[150,100,90]]}:null)};
      },keep(moves,file) {assert.equal(file,'only-here');p.kept=moves;}};
    },
    async run(_args,channel) {p.started=true;p.received=channel.nanoSplit;}
  }));
  for(const j of jobs) j.catch(()=>{});
  for(let i=0;!(await l.status()).every(p=>p.status==='ready');i++) {
    assert.ok(i<300,'worker failed to reach ready');
    await Promise.race([pause(20),...jobs]);
  }
  const ids=peers.map(p=>p.id);
  await control(l.state,{command:'run',...(count===1?{id:ids[0]}:{with:ids}),tokens:16384,out:join(l.root,'run.json')});
  await limit(Promise.all(jobs),deadline);
  assert.ok(peers.some(p=>p.received));
  for(const p of peers) {
    assert.ok(p.started&&p.asks>0);
    if(p.received) {
      assert.equal(p.received.version,3);
      assert.deepEqual(p.kept,p.received.moves.map(m=>({...m,site:p.id})));
      assert.ok(p.kept.every(m=>m.set&&m.experts===64&&!m.ids));
    }
  }
});

test('a box with seven worker cards registers, is placed and starts without a transfer',async t=>{
  const seven=[3,6,2,1,0,4,5].map(n=>'Vulkan'+n),l=await lab(t,{devices:seven.join()});
  const dir=join(l.root,'own');
  await files(dir,profile,all);
  const id=await l.enroll('box',{'model-dir':dir,layers:'1-28'});
  assert.deepEqual(l.sent.map(([,parts])=>parts),[all]);
  const costs=[1.1,1.1,.9,2.6,5.2,1.1,1.1],job=limit(l.join('box',{'cache-only':true,'allow-inference':true,'model-dir':dir,
    'layer-ms':seven.map((d,i)=>d+'='+costs[i]+':'+costs[i]).join()}),deadline);
  for(let i=0;(await l.status())[0].status!=='ready';i++) {assert.ok(i<300);await pause(20);}
  await control(l.state,{command:'run',id,tokens:16384,outputTokens:4096,rows:16,pipeline:12,out:join(l.root,'r.json')});
  await job;
  for(let i=0;l.runs.length<2;i++) {assert.ok(i<300);await pause(20);}
  assert.deepEqual(l.runs[0].slice(1),l.runs[1].slice(1));
  const counts=l.runs[0][3];
  assert.equal(counts.length,8);
  assert.equal(sum(counts),28);
  assert.equal(counts[5],1);
});

test('several coordinator cards take part, and missing files limit the split',async t=>{
  const l=await lab(t,{devices:'Vulkan0',held:all.slice(0,20),server:{'windows-device':'Vulkan1,Vulkan0'}});
  await assert.rejects(l.enroll('box'),/closed|EOF|ECONNRESET|coordinator|frame/i);
  assert.match((await l.status())[0].last,/lacks layer-21/);
  assert.deepEqual(l.sent,[]);
  // The files can also come from somewhere else.
  await files(join(l.root,'box','chain4-'+profile),profile,all.slice(16));
  const {id}=(await l.status())[0];
  const job=limit(l.join('box',{'cache-only':true,'allow-inference':true}),deadline);
  for(let i=0;(await l.status())[0].status!=='ready';i++) {assert.ok(i<300);await pause(20);}
  await control(l.state,{command:'run',id,tokens:16384,out:join(l.root,'r.json')});
  await job;
  for(let i=0;l.runs.length<2;i++) {assert.ok(i<300);await pause(20);}
  const [,,extra,counts]=l.runs[0],first=counts[0]+counts[1];
  assert.deepEqual(extra,['Vulkan0']);
  assert.equal(counts.length,3);
  assert.ok(first>=16&&first<=20);
});

test('the four-file session is kept or refused, never replaced silently',async t=>{
  // Both sites have only segment files: no offer and the older transfer.
  const old=await lab(t,{held:[],devices:'Vulkan0,Vulkan1'});
  await old.enroll('box');
  assert.deepEqual(old.sent[0],['segments',{profile,linuxCount:2}]);
  // The coordinator has both sets, the worker only segments.
  const both=await lab(t,{segmentSet:true,devices:'Vulkan0'}),dir=join(both.root,'segments');
  await mkdir(dir);
  await writeFile(join(dir,'manifest.json'),'{}');
  await both.enroll('box',{'model-dir':dir});
  assert.equal(both.sent[0][0],'segments');
  // Only layer files here: a worker with segments gets the reason.
  const next=await lab(t,{devices:'Vulkan0'}),only=join(next.root,'segments');
  await mkdir(only);
  await writeFile(join(only,'manifest.json'),'{}');
  await assert.rejects(next.enroll('box',{'model-dir':only}),/four segment files/);
  assert.deepEqual(next.sent,[]);
  // Three cards cannot use the segment files at all.
  const three=await lab(t,{held:[]});
  await assert.rejects(three.enroll('box'),/one file per layer/);
  assert.deepEqual(three.sent,[]);
});

test('a resident session moves the split between requests by any number of layers',async t=>{
  const root=await folder(t),port=await freePort(),dir=join(root,'all'),state=join(root,'server'),client=join(root,'worker');
  await files(dir,profile,all);
  const free=[30,.1,17,.7].map(n=>n*1e9),loads=[[],[]];
  const prepareLayers=async cfg=>({held:await heldLayers(cfg.dir,cfg.profile),verifyMs:1,reusedBytes:0,fullCache:false,async recheck(){}});
  const cards=async cfg=>(cfg.site==='windows'?[cfg.windowsDevice]:cfg.linuxDevices).map(id=>({id,freeBytes:cfg.site==='windows'?free.length>1?free.shift():free[0]:32e9,totalBytes:32e9}));
  const server=await startServer({state,bind:host,port,profile,'model-dir':dir},{log(){},prepareLayers,prepare:deny('prepare'),probe:async cfg=>cfg.site==='windows'&&enrolled?cards(cfg):[{id:'Vulkan0',freeBytes:32e9,totalBytes:32e9}],
    async sendLayer(socket) {await send(socket,Buffer.from('ok'));return {transferredBytes:0,reusedBytes:0};},
    async run(args,c) {
      loads[0].push(c.layerCounts);
      for(let task=args;task;) {
        await send(c.socket,Buffer.from('ok'));
        assert.equal(String(await c.read(2)),'ok');
        task=await c.nextRequest(task.out);
        if(!task) break;
        await send(c.socket,Buffer.from('re'));
        if(await c.rebalance()) return {reload:true,next:task};
      }
    }});
  t.after(()=>server.close());
  let enrolled=false;
  const hooks={log(){},prepareLayers,prepare:deny('prepare'),probe:cards,
    async receiveLayer(socket,read) {await read(2);return {parts:all,transferredBytes:0,reusedBytes:0};},
    async run(args,c) {
      loads[1].push(c.layerCounts);
      for(;;) {
        const msg=await c.read(2,true);
        if(!msg) return;
        if(String(msg)==='re') {if(await c.rebalance()) return {reload:true};}
        else await send(c.socket,Buffer.from('ok'));
      }
    }};
  const signup=joinServer({state:client,profile,join:host,port,pin:server.pin,hostname:'moves','model-dir':dir,'linux-devices':'Vulkan0,Vulkan1,Vulkan2','sync-only':true,layers:'1-28'},hooks);
  signup.catch(()=>{});
  const list=async()=>control(state,{command:'list'});
  const until=async check=>{for(let i=0;i<400;i++) {const l=await list();if(check(l)) return l;await pause(20);}assert.fail(JSON.stringify(await list()));};
  const {id}=(await until(l=>l.pending.length)).pending[0];
  await control(state,{command:'approve',id});
  await limit(signup,deadline);
  await until(l=>l.workers[0].status==='offline');
  enrolled=true;
  const job=joinServer({state:client,profile,'model-dir':dir,resident:true,'allow-inference':true,'cache-only':true},hooks);
  job.catch(()=>{});
  await until(l=>l.workers[0].status==='ready');
  const used=[];
  for(let i=0;i<3;i++) {
    await control(state,{command:'run',id,tokens:16384,outputTokens:256,out:join(root,i+'.json')});
    used.push((await until(l=>l.workers[0].requests===i+1&&l.workers[0].status==='resident')).workers[0].layerCounts);
  }
  await control(state,{command:'release',id});
  await limit(job,deadline);
  assert.deepEqual(loads[0],loads[1]);
  assert.ok(loads[0].length>1,JSON.stringify([used,loads]));
  for(const counts of used) {assert.equal(counts.length,4);assert.equal(sum(counts),28);}
  assert.ok(used[1][0]<used[0][0]&&used[1][0]<7,JSON.stringify(used));
});

test('one slow worker card does not take layers from an untimed coordinator',()=>{
  const worker=(backend,arch)=>({backend,arch,path:'matrix',experts:'int8'}),G=1e9;
  const r=['hip','gfx1201',33.4,1.18],cards=[['cuda','sm_120a',29],r,r,['cuda','sm_89',24.8,.78],['sycl','intel_gpu_bmg_g31',29,2.6],['sycl','intel_gpu_bmg_g21',14.4,5.14],r,r];
  const choose=(layerMs,list=cards)=>chooseGpuLayout({tokens:16384,outputCap:4096,rows:16,draftMode:'fixed-4',profile:'mxfp4',returnHead:true,layers:{localCards:1},
    devices:list.map(([backend,arch,free,ms],i)=>({id:'Vulkan'+i,freeBytes:free*G,worker:worker(backend,arch),...((i?ms:layerMs)&&{layerMs:i?ms:layerMs})}))});
  const untimed=choose(),measured=choose(.65);
  assert.deepEqual([untimed.layerCounts.length,untimed.layerCounts.reduce((a,b)=>a+b)],[8,28]);
  assert.ok(untimed.layerCounts[0]>=3,String(untimed.layerCounts));
  assert.ok(measured.layerCounts[0]>untimed.layerCounts[0]);
  // The slowest card gets one layer and sets the pace.
  assert.equal(measured.layerCounts[5],1);
  assert.equal(measured.bottleneckMs,5.14);
  // With one or two worker cards the median is the mean, as before.
  assert.deepEqual(gpuStageCosts([{},{layerMs:1},{layerMs:4}],[2,1,1],true),[5,1,4]);
});
