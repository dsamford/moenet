import test from 'node:test';
import assert from 'node:assert/strict';
import {execFile} from 'node:child_process';
import {mkdtemp,readFile,rm,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {promisify} from 'node:util';
import {planFlashDistributed} from '../runtime/wan/flash-placement.mjs';
import {chooseChain} from '../tools/gpu-chain-plan.mjs';
import {flashCodec} from '../runtime/wan/flash-codec.mjs';

const GiB=2**30,entry=fileURLToPath(new URL('../tools/flash-trial.mjs',import.meta.url));
const read=async file=>JSON.parse(await readFile(file,'utf8'));
const example=()=>read(new URL('../examples/flash-mi50.json',import.meta.url));
const run=async(...args)=>JSON.parse((await promisify(execFile)(process.execPath,[entry,...args],{windowsHide:true})).stdout);

test('Flash uses Nano chain timing with its own payloads and one round trip per selected host',()=>{
  const sites=['win','near','far'].map(id=>({id,devices:[{id:'Vulkan0',layerMs:1,freeBytes:300*GiB}]}));
  const links={near:{rttMs:1,upMbps:500,downMbps:200},far:{rttMs:200,upMbps:500,downMbps:200}};
  const trial={relay:true,links,pipeline:12,rows:8,formats:{wan:'int8',lan:'float32'}};
  const picked=()=>planFlashDistributed({sites},trial).siteRanges.map(x=>x.site);
  assert.deepEqual(picked(),['win','near']);
  links.near.upMbps=0.1;
  assert.deepEqual(picked(),['win','far']);
  links.near.upMbps=500;
  const plan=planFlashDistributed({sites,include:['near','far']},trial);
  const bytes=tail=>flashCodec.wireSize(4,tail,'int8');
  const ms=201+8/1000*(2*bytes(false)/500+(bytes(false)+bytes(true))/200);
  assert.deepEqual(plan.networkEstimate.hops,['relay']);
  assert.ok(Math.abs(plan.networkEstimate.linkMs-ms)<1e-8);
  assert.ok(Math.abs(plan.networkEstimate.roundMs-ms-36)<1e-8);
  for(const links of [{unknown:{}},{near:{rttMs:-1}},{near:{upMbps:0}},{far:{class:'invalid'}},{near:{address:'private'}}])
    assert.throws(()=>planFlashDistributed({sites},{...trial,links}),/link estimate/);
});

test('Flash admission fits a 5090, a single 16 GiB MI50 and the ten-card lab with 1M context and MTP',async()=>{
  const input=await example();
  for(const sites of [input.sites,[input.sites[0],input.sites[2],input.sites[1]]]) {
    const plan=planFlashDistributed({...input,sites,balancePeers:true});
    assert.ok(plan.fits&&plan.mtp&&!plan.executionEnabled);
    assert.equal(plan.context,1048576);
    assert.deepEqual(plan.siteRanges.map(s=>s.site),sites.map(s=>s.id));
    assert.equal(plan.siteRanges.find(s=>s.site==='p620').gpus,1);
    const mi50=plan.devices.find(d=>d.site==='p620');
    assert.equal(mi50.worker.arch,'gfx906');
    assert.equal(mi50.tail,sites.at(-1).id==='p620');
    assert.ok(mi50.estimatedVramBytes<=15*GiB);
    let end=0;
    for(const d of plan.devices) {
      assert.equal(d.firstLayer,end+1);
      assert.ok(d.spareBytes>=0&&d.lastLayer>=d.firstLayer);
      end=d.lastLayer;
    }
    assert.equal(end,36);
    for(const m of plan.expertMoves) assert.ok(m.from.startsWith('lab/')&&m.to.startsWith('lab/'));
  }
});

test('required remote sites survive speed ranking, stale plans and budget changes only when they fit',async()=>{
  const {sites}=await example();
  for(const site of sites) for(const d of site.devices) d.layerMs=site.id==='p620'?100:1;
  const prior=planFlashDistributed({sites});
  assert.ok(prior.fits&&prior.omitted.some(d=>d.id==='p620/Vulkan0'&&d.reason==='no-gain'));
  const include=['p620'];
  const plan=planFlashDistributed({sites,include,previous:prior});
  assert.ok(plan.fits&&plan.devices.some(d=>d.site==='p620'));
  sites[1].devices[0].vramLimitBytes=GiB;
  const failed=planFlashDistributed({sites,include,previous:plan});
  assert.equal(failed.fits,false);
  assert.ok(failed.closest.devices.some(d=>d.site==='p620'&&d.spareBytes<0));
  for(const include of [['offline'],['coordinator'],'p620',[null]])
    assert.throws(()=>planFlashDistributed({sites,include}),/not ready|machine IDs/);
  assert.throws(()=>planFlashDistributed({devices:sites.flatMap(s=>s.devices),include}),/named site/);
});

test('same-architecture HIP peers redistribute only within one site and cannot skip an explicitly required site',()=>{
  const site=(id,...sizes)=>({id,devices:sizes.map((size,i)=>({
    id:'Vulkan'+i,freeBytes:size*GiB,worker:{backend:'hip',arch:'gfx1201',expertIpc:true}
  }))});
  const input={context:1048576,sites:[site('coordinator',23),site('lab',1,101,106,1),site('other',26),site('tiny',1)]};
  input.sites[0].devices[0].worker={backend:'cuda',arch:'sm_120'};
  const plan=planFlashDistributed({...input,include:['lab','other']});
  assert.ok(plan.fits&&plan.expertMoves.length>0);
  assert.deepEqual(plan.siteRanges.map(s=>s.site),['coordinator','lab','other']);
  assert.equal(plan.siteRanges[1].gpus,2);
  for(const move of plan.expertMoves) assert.ok(move.from.startsWith('lab/')&&move.to.startsWith('lab/'));
  assert.equal(planFlashDistributed({...input,include:['tiny']}).fits,false);
});

test('Nano loaded-order repricing cannot override a requested machine or reuse it twice',()=>{
  const machine=id=>({id,cards:[{id:'Vulkan0',freeBytes:30*GiB}],held:Array.from({length:28},(_,i)=>i)});
  const options={profile:'mxfp4-q8',tokens:16384,coordinator:machine('coordinator'),machines:[machine('lab'),machine('p620')],include:['p620']};
  for(const order of [['lab'],['p620','p620'],['p620','offline']])
    assert.throws(()=>chooseChain({...options,order}),/selected machines/);
});

test('Flash assembly shares the relay format policy, admits required sites and uses only matching Flash timings',async t=>{
  const dir=await mkdtemp(join(tmpdir(),'flash-sites-'));
  t.after(()=>rm(dir,{recursive:true,force:true}));
  const save=async(file,value)=>{await writeFile(file,JSON.stringify(value));return file;};
  const {sites}=await example(),files=[];
  for(const site of sites) {
    for(const [i,d] of site.devices.entries()) {
      d.pci='0000:0'+i+':00.0';
      d.layerMs=999; // untyped, potentially from a Nano run
      d.flashLayerMs=site.id==='p620'?{8:88,16:99}:{8:1};
    }
    files.push(await save(join(dir,site.id+'.json'),site));
  }
  const settings={epoch:1,context:32768,manifestSha256:'b'.repeat(64)};
  const config=await save(join(dir,'config.json'),settings),out=join(dir,'route.json');
  const assemble=(...args)=>run('assemble',config,...files,'--out',out,...args);
  await assert.rejects(assemble('--with','unknown','--relay'),/not ready/);
  await assert.rejects(assemble('--with','p620,','--relay'),/machine IDs/);
  await assert.rejects(assemble('--wan-format','int8'),/two sites or --relay/);
  await assert.rejects(run('run',out,config,'--out',out,'--relay'),/assemble SETTINGS/);
  await assert.rejects(run('plan',out,'--with','p620'),/assemble SETTINGS/);
  const {sites:chosen,fingerprint}=await assemble('--relay','--with','p620');
  assert.deepEqual(chosen,['coordinator','p620','lab']);
  // Address sharing needs local consent. A routed file alone cannot grant it.
  await assert.rejects(run('plan',out,'--peer-links'),/on flash run/);
  const c=await save(join(dir,'windows.json'),{site:'coordinator',coordinator:true,approvedFingerprint:fingerprint});
  const w=await save(join(dir,'p620-local.json'),{site:'p620',coordinator:false,approvedFingerprint:fingerprint});
  await assert.rejects(run('run',out,c,'--out',out,'--peer-links'),/on --server/);
  await assert.rejects(run('run',out,w,'--out',out,'--peer-address','localhost:5555'),/need --peer-links/);
  const {snapshot,options}=await read(out);
  assert.deepEqual(snapshot.include,['p620']);
  assert.equal(snapshot.sites[1].devices[0].layerMs,88);
  assert.equal(options.relay,true);
  assert.deepEqual(options.formats,{wan:'float32',lan:'float32'});
  const plan=await run('plan',out);
  assert.equal(plan.fingerprint,fingerprint);
  assert.equal(plan.policy,'all-layer-ms');
  await rm(out);
  await save(config,{...settings,include:['lab'],relay:true,rows:16});
  await assemble('--with','p620','--wan-format','bf16','--lan-format','int8');
  const second=await read(out);
  assert.deepEqual(second.options.formats,{wan:'bf16',lan:'int8'});
  assert.deepEqual(second.snapshot.include,['lab','p620']);
  assert.equal(second.snapshot.sites[0].devices[0].layerMs,undefined);
  assert.equal(second.snapshot.sites[1].devices[0].layerMs,99);
  sites[1].devices[0].flashLayerMs={16:-1};
  await save(files[1],sites[1]);
  await assert.rejects(assemble(),/flashLayerMs/);
});
