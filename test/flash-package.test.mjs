import {test} from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {execFile} from 'node:child_process';
import {link,mkdir,mkdtemp,readFile,rename,rm,symlink,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {dirname,join,posix} from 'node:path';
import {promisify} from 'node:util';
import {smokeChecks,verifyBundle} from '../tools/verify-flash.mjs';
import {wanted as macIncludes} from '../tools/package-macos.mjs';

const source='abc12345'.repeat(5),windows=process.platform==='win32';
const supported=process.arch==='x64'&&(windows||process.platform==='linux');
const options={skip:!supported&&'The Flash trial targets Windows and Linux x64'};
const sha=data=>createHash('sha256').update(data).digest('hex');
const decoder='MOENET_FLASH_RESIDENT flashLocalWarmupVersion';
const llama='moenet_flash_width moenet_flash_end_request';
const nativeQ8='moenet_flash_draft_width moenet_draft_open moenet_draft_counts moenet_draft_take moenet_draft_close';
const nanoSplitFiles=['runtime/wan/nano-split.mjs','runtime/wan/nano-split-layout.mjs','runtime/wan/expert-pool.mjs',
  'runtime/wan/flash-pools.mjs', 'runtime/wan/resident-exact.mjs', 'tools/resident-exact.mjs',
  'tools/expert-place.mjs', 'docs/expert-pools.md',
  'runtime/wan/private-experts.mjs','runtime/wan/flash-private-plan.mjs','runtime/wan/nano-private-plan.mjs','tools/private-experts.mjs',
  'runtime/wan/private-prices.mjs','runtime/wan/private-search.mjs','tools/private-prices.mjs','docs/private-experts.md',
  'runtime/wan/private-list-file.mjs','runtime/wan/private-quotes.mjs','runtime/wan/nano-private-search.mjs',
  'tools/private-nano.mjs','runtime/wan/placement-topology.mjs'];
const residentFiles=['docs/resident-experts.md','tools/nano-profile.json','tools/resident-planner.mjs',
  'tools/resident-demand.mjs','runtime/wan/resident-experts.mjs',...nanoSplitFiles];
const residentImports=['tools/expert-inspect.mjs','tools/expert-profile.mjs','tools/expert-pairs.mjs','tools/expert-stability.mjs'];

async function fixture(t) {
  const root=await mkdtemp(join(tmpdir(),'moenet-flash-bundle-'));
  t.after(()=>rm(root,{recursive:true,force:true}));
  const bundle={kind:'moenet-flash-trial-v1',platform:process.platform,arch:'x64',source,sha256:{}};
  const write=async(name,data)=>{
    const file=join(root,name);
    await mkdir(dirname(file),{recursive:true});
    await writeFile(file,data);
  };
  const save=()=>write('bundle.json',JSON.stringify(bundle));
  const verify=()=>verifyBundle(root,source);
  const files=[windows?'moenet.cmd':'moenet','tools/gpu-cli.mjs','LICENSE','THIRD_PARTY_NOTICES.md','package.json','docs/mistral-5-flash.md','docs/flash-packages.md',
    'docs/flash-compression.md','tools/flash-compression.mjs','docs/expert-coordinator.md',
    ...residentFiles,
    'examples/flash-mi50.json','docs/mi50.md','docs/gpu-telemetry.md','tools/flash-qualify.mjs',
    'notices/LICENSE-node','notices/LICENSE-shaderc','notices/LICENSE-llama.cpp','notices/LICENSE-jsonhpp',
    'examples/flash-lab.json','tools/flash-plan.mjs','tools/flash-trial.mjs','tools/flash-split.mjs',
    'tools/watch-flash.mjs','tools/verify-flash.mjs','runtime/wan/plan.mjs','runtime/helper.mjs'];
  if(windows) files.push('bin/node.exe','bin/moenet-segment-native.exe','bin/moenet-native-check.exe',
    'bin/moenet-vulkan-info.exe','bin/moenet-decode.exe','bin/moenet_cpu.dll','bin/moenet_cuda.dll',
    'bin/ggml.dll','bin/ggml-base.dll','bin/ggml-cpu.dll','bin/ggml-vulkan.dll','bin/llama.dll');
  else files.push('notices/LICENSE-hip','bin/node','bin/moenet-segment-native','bin/moenet-native-check',
    'bin/moenet-vulkan-info','bin/libmoenet_cpu.so','bin/libmoenet_cuda.so','bin/libmoenet_sycl.so','bin/libmoenet_hip.so');
  const contents={
    'bin/moenet-segment-native':'MOENET_HANDOFF_IN MOENET_HANDOFF_OUT',
    'bin/moenet-decode.exe':decoder,'bin/llama.dll':llama,
    'bin/libmoenet_cuda.so':'sm_86 sm_89','bin/libmoenet_hip.so':'gfx906 gfx1201',
    'package.json':'{"type":"module"}',
    'tools/verify-flash.mjs':await readFile(new URL('../tools/verify-flash.mjs',import.meta.url)),
    'tools/flash-plan.mjs':"import '../runtime/wan/plan.mjs';",
    'runtime/wan/plan.mjs':"await import('../helper.mjs');"
  };
  for(const name of files) {
    const data=contents[name]??'fixture';
    bundle.sha256[name]=sha(data);
    await write(name,data);
  }
  await save();
  return {root,bundle,write,save,verify};
}

test('Flash verifier checks the extracted package and ignores private site files outside code directories',options,async t=>{
  const {root,bundle,write}=await fixture(t);
  await write('private/site.json','private');
  await write('report.json','private');
  const args=['tools/verify-flash.mjs','--source',source];
  const {stdout}=await promisify(execFile)(process.execPath,args,{cwd:root});
  assert.deepEqual(JSON.parse(stdout),{source,platform:process.platform,arch:'x64',files:Object.keys(bundle.sha256).length});
});

test('Flash Linux workers must include both hand-off endpoints even with matching hashes',
  {skip:!supported||windows},async t=>{
    const {bundle,write,save,verify}=await fixture(t);
    const file='bin/moenet-segment-native';
    for(const one of ['MOENET_HANDOFF_IN','MOENET_HANDOFF_OUT']) {
      await write(file,one);
      bundle.sha256[file]=sha(one);
      await save();
      await assert.rejects(verify(),/Wrong Flash build/);
    }
  });

test('Flash Linux bundles require both HIP and both CUDA targets even with matching file hashes',
  {skip:!supported||windows},async t=>{
    for(const [backend,one] of [['hip','gfx906'],['hip','gfx1201'],['cuda','sm_86'],['cuda','sm_89']]) {
      const {bundle,write,save,verify}=await fixture(t);
      const file='bin/libmoenet_'+backend+'.so';
      await write(file,one);
      bundle.sha256[file]=sha(one);
      await save();
      await assert.rejects(verify(),/Wrong Flash build/);
    }
  });

test('the library for NVIDIA cards before Ampere is optional, and must be the right one',options,async t=>{
  const {bundle,save,verify,write}=await fixture(t);
  const file=windows?'bin/moenet_cuda_legacy.dll':'bin/libmoenet_cuda_legacy.so',{files}=await verify();
  await write(file,'sm_61');
  await assert.rejects(verify(),/Unexpected package entry/);
  for(const data of ['sm_61','sm_89']) {
    await write(file,data);
    bundle.sha256[file]=sha(data);
    await save();
    if(data==='sm_61') assert.equal((await verify()).files,files+1);
    else await assert.rejects(verify(),/Wrong Flash build/);
  }
});

test('Flash CUDA coordinator is optional, Windows-only, complete and isolated from the default decoder',options,async t=>{
  const {bundle,save,verify,write}=await fixture(t);
  const add=async(name,data)=>{
    bundle.sha256[name]=sha(data);
    await write(name,data);
    await save();
  };
  const path='bin/cuda/';
  const files={'moenet-decode.exe':decoder,'llama.dll':llama,'ggml.dll':'core','ggml-base.dll':'base',
    'ggml-cpu.dll':'cpu','ggml-cuda.dll':nativeQ8};
  const {files:count}=await verify();
  await add(path+'moenet-decode.exe',decoder);
  if(!windows) return assert.rejects(verify(),/Unexpected manifest entry/);
  await assert.rejects(verify(),/invalid SHA-256 for bin\/cuda/);
  for(const [name,data] of Object.entries(files)) await add(path+name,data);
  assert.equal((await verify()).files,count+6);
  for(const dir of ['bin/',path]) for(const omitted of decoder.split(' ')) {
    await add(dir+'moenet-decode.exe',decoder.replace(omitted,''));
    await assert.rejects(verify(),/Wrong Flash build/);
    await add(dir+'moenet-decode.exe',decoder);
  }
  for(const omitted of ['moenet_flash_draft_width','moenet_draft_take']) {
    await add(path+'ggml-cuda.dll',nativeQ8.replace(omitted,''));
    await assert.rejects(verify(),/Wrong Flash build/);
  }
  await add(path+'ggml-cuda.dll',nativeQ8);
  await write(path+'cudart64_13.dll','unexpected');
  await assert.rejects(verify(),/Unexpected package entry/);
});

test('Flash verifier requires the pinned host and source before any smoke test',options,async t=>{
  const {root,bundle,save,verify}=await fixture(t);
  await assert.rejects(verifyBundle(root,source.slice(0,12)),/FULL_GIT_SHA/);
  await assert.rejects(promisify(execFile)(process.execPath,['tools/verify-flash.mjs','--smoke','--source','0'.repeat(40)],{cwd:root}),
    /revision mismatch/);
  for(const [field,bad] of [['platform',windows?'linux':'win32'],['arch','arm64'],['kind','other']]) {
    const before=bundle[field];
    bundle[field]=bad;
    await save();
    await assert.rejects(verify(),/type, platform or architecture/);
    bundle[field]=before;
  }
});

test('Flash verifier checks hashes and imported modules, and rejects paths outside the inventory',options,async t=>{
  const {bundle,save,verify,write}=await fixture(t);
  await write('runtime/helper.mjs','changed');
  await assert.rejects(verify(),/SHA-256 mismatch for runtime\/helper/);
  await write('runtime/helper.mjs','fixture');
  bundle.sha256['../outside']=sha('fixture');
  await save();
  await assert.rejects(verify(),/Unexpected manifest entry/);
  delete bundle.sha256['../outside'];
  delete bundle.sha256['runtime/helper.mjs'];
  await save();
  await assert.rejects(verify(),/invalid SHA-256 for runtime\/helper/);
});

test('Flash requires the public Nano geometry and rejects unrelated profiles even with matching hashes',options,async t=>{
  const {bundle,save,verify,write}=await fixture(t);
  const geometry='tools/nano-profile.json',privateFile='tools/activation-profile.json';
  delete bundle.sha256[geometry];
  await save();
  await assert.rejects(verify(),/invalid SHA-256 for tools\/nano-profile/);
  bundle.sha256[geometry]=sha('fixture');
  await write(privateFile,'{}');
  bundle.sha256[privateFile]=sha('{}');
  await save();
  await assert.rejects(verify(),/Unexpected manifest entry tools\/activation-profile/);
});

test('resident placement modules and public geometry ship in source, binary and Mac packages',async()=>{
  const script=name=>readFile(new URL('../tools/'+name,import.meta.url),'utf8');
  const binaries=await script('package-binaries.py'),source=await script('package-release.mjs');
  const required=binaries.match(/^REQUIRED = \{([^}]*)\}/m)[1];
  for(const file of [...residentFiles,...residentImports]) {
    assert.ok(required.includes('"'+file+'"'),file);
    assert.ok(source.includes("'"+file+"'"),file);
    assert.ok(macIncludes(file),file);
  }
});

test('Flash requires the shared Nano assignment and layout modules even without a split in use',options,async t=>{
  const {bundle,save,verify}=await fixture(t);
  for(const file of nanoSplitFiles) {
    const hash=bundle.sha256[file];
    delete bundle.sha256[file];
    await save();
    await assert.rejects(verify(),e=>e.message.endsWith('invalid SHA-256 for '+file));
    bundle.sha256[file]=hash;
  }
});

test('Flash verifier rejects injected executables, hard links and linked directories',options,async t=>{
  const {root,verify,write}=await fixture(t);
  for(const name of ['bin/extra.dll','tools/extra.mjs','runtime/wan/extra.mjs']) {
    await write(name,'unexpected');
    await assert.rejects(verify(),/Unexpected package entry/);
    await rm(join(root,name));
  }
  await link(join(root,'LICENSE'),join(root,'other'));
  await assert.rejects(verify(),/regular file/);
  await rm(join(root,'other'));
  await rename(join(root,'runtime'),join(root,'redirected'));
  await symlink(join(root,'redirected'),join(root,'runtime'),windows?'junction':'dir');
  await assert.rejects(verify(),/regular directory/);
});

test('the listed files and their imports are enough to start the Flash command',options,async t=>{
  const repo=new URL('../',import.meta.url),root=await mkdtemp(join(tmpdir(),'moenet-flash-files-'));
  t.after(()=>rm(root,{recursive:true,force:true}));
  const script=await readFile(new URL('tools/package-flash.py',repo),'utf8');
  const todo=[...script.match(/^SOURCES = \{([^}]*)\}/m)[1].matchAll(/"([^"]+)"/g)].map(m=>m[1]),done=new Set();
  const {bundle}=await fixture(t);
  const docs=names=>names.filter(name=>name.startsWith('docs/')).sort();
  assert.deepEqual(docs(todo),docs(Object.keys(bundle.sha256)),'packager and verified docs must agree');
  assert.deepEqual(todo.filter(s=>s.startsWith('tools/')&&s.endsWith('.json')),['tools/nano-profile.json']);
  for(const name of todo) {
    if(done.has(name)) continue;
    done.add(name);
    const data=await readFile(new URL(name,repo));
    await mkdir(dirname(join(root,name)),{recursive:true});
    await writeFile(join(root,name),data);
    if(name.endsWith('.mjs')) for(const [,to] of data.toString().matchAll(/(?:\bfrom\s*|\bimport\s*\(?\s*)['"](\.[^'"]+\.mjs)['"]/g))
      todo.push(posix.join(posix.dirname(name),to));
  }
  for(const file of ['docs/gpu-telemetry.md','docs/flash-compression.md','tools/flash-compression.mjs','tools/gpu-report.mjs','runtime/wan/flash-report.mjs','runtime/wan/flash-edge-report.mjs','docs/expert-coordinator.md','tools/expert-report.mjs','tools/expert-totals.mjs'])
    assert.ok(done.has(file),'missing report dependency '+file);
  for(const file of [...residentFiles,...residentImports]) assert.ok(done.has(file),'missing placement dependency '+file);
  const {stdout}=await promisify(execFile)(process.execPath,['tools/flash-trial.mjs','--help'],{cwd:root});
  assert.match(stdout,/flash-trial.mjs probe/);
  const cli=await promisify(execFile)(process.execPath,['tools/gpu-cli.mjs','flash','--help'],{cwd:root});
  assert.match(cli.stdout,/flash-trial.mjs probe/);
  assert.match(cli.stdout,/--relay/);
  const qualify=await promisify(execFile)(process.execPath,['tools/gpu-cli.mjs','flash','qualify','--help'],{cwd:root});
  assert.match(qualify.stdout,/--pci/);
});

test('Flash smoke checks are limited to offline CPU, placement and CLI help',()=>{
  const calls=[];
  const outputs=['Flash logit router v1, synthetic layers\r\nPASSED: 0 of 146 checks failed\r\n',
    JSON.stringify({model:'mistral-5-flash-mxfp4',executionEnabled:false,context:1048576,mtp:true,fits:true,
      layerCounts:[1,5,5,5,5,5,5,5]}),'node tools/flash-trial.mjs probe LOCAL.json','node tools/flash-trial.mjs probe LOCAL.json'];
  const result=smokeChecks((...args)=>{calls.push(args);return outputs.shift();});
  assert.deepEqual(calls,[
    ['moenet-native-check','--backend','cpu','--flash','--small','--no-speed','--threads','2'],
    ['node','tools/flash-plan.mjs','examples/flash-lab.json'],
    ['node','tools/flash-trial.mjs','--help'],['node','tools/gpu-cli.mjs','flash','--help']
  ]);
  assert.deepEqual(result,{cpuChecks:146,plannedContext:1048576,trialHelp:true});
  assert.throws(()=>smokeChecks(()=>'PASSED: 0 of 146 checks failed'),/CPU smoke check failed/);
});
