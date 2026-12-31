// Verify an extracted Flash bundle before using a model or joining a route.
// First compare the ARCHIVE digest with the trusted digest supplied separately.
// The embedded manifest alone cannot authenticate the distribution.
import {createHash} from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {createReadStream,realpathSync} from 'node:fs';
import {lstat,readFile,readdir} from 'node:fs/promises';
import {dirname,join,posix} from 'node:path';
import {pathToFileURL} from 'node:url';
import {parseArgs} from 'node:util';

const usage='node tools/verify-flash.mjs --source FULL_GIT_SHA [--smoke]';
const host=['node','moenet-native-check','moenet-segment-native','moenet-vulkan-info'];
const coordinator=['moenet-decode.exe','llama.dll','ggml.dll','ggml-base.dll','ggml-cpu.dll','ggml-cuda.dll'];
const requiredMarkers=new Map([
  ['moenet-segment-native',['MOENET_HANDOFF_IN','MOENET_HANDOFF_OUT']],
  ['libmoenet_cuda.so',['sm_86','sm_89']],
  ['libmoenet_cuda_legacy.so',['sm_61']],
  ['moenet_cuda_legacy.dll',['sm_61']],
  ['libmoenet_hip.so',['gfx906','gfx1201']],
  ['moenet-decode.exe',['MOENET_FLASH_RESIDENT','flashLocalWarmupVersion']],
  ['llama.dll',['moenet_flash_width','moenet_flash_end_request']],
  ['ggml-cuda.dll',['moenet_flash_draft_width','moenet_draft_open','moenet_draft_counts','moenet_draft_take','moenet_draft_close']]
]);
const native={
  win32:[...host.map(n=>n+'.exe'),'moenet_cpu.dll','moenet_cuda.dll','moenet-decode.exe','llama.dll',
    'ggml-base.dll','ggml-cpu.dll','ggml.dll','ggml-vulkan.dll'],
  linux:[...host,'libmoenet_cpu.so','libmoenet_cuda.so','libmoenet_hip.so','libmoenet_sycl.so']
};
// Not in every package: NVIDIA cards before Ampere.
const legacy={win32:'bin/moenet_cuda_legacy.dll',linux:'bin/libmoenet_cuda_legacy.so'};
const common=['LICENSE','THIRD_PARTY_NOTICES.md','package.json','docs/mistral-5-flash.md','docs/flash-packages.md',
  'docs/flash-compression.md','tools/flash-compression.mjs','docs/expert-coordinator.md',
  'docs/resident-experts.md','tools/nano-profile.json','tools/resident-planner.mjs',
  'tools/resident-demand.mjs','runtime/wan/resident-experts.mjs',
  'runtime/wan/nano-split.mjs','runtime/wan/nano-split-layout.mjs','runtime/wan/expert-pool.mjs',
  'runtime/wan/flash-pools.mjs', 'runtime/wan/resident-exact.mjs', 'tools/resident-exact.mjs',
  'tools/expert-place.mjs', 'docs/expert-pools.md',
  'runtime/wan/private-experts.mjs','runtime/wan/flash-private-plan.mjs','runtime/wan/nano-private-plan.mjs','tools/private-experts.mjs',
  'runtime/wan/private-prices.mjs','runtime/wan/private-search.mjs','tools/private-prices.mjs','docs/private-experts.md',
  'runtime/wan/private-list-file.mjs','runtime/wan/private-quotes.mjs','runtime/wan/nano-private-search.mjs',
  'tools/private-nano.mjs','runtime/wan/placement-topology.mjs',
  'examples/flash-mi50.json','docs/mi50.md','docs/gpu-telemetry.md','tools/flash-qualify.mjs',
  'tools/gpu-cli.mjs','examples/flash-lab.json','tools/flash-plan.mjs','tools/flash-trial.mjs','tools/flash-split.mjs',
  'tools/watch-flash.mjs','tools/verify-flash.mjs','notices/LICENSE-llama.cpp','notices/LICENSE-jsonhpp',
  'notices/LICENSE-shaderc','notices/LICENSE-node'];

async function regular(path) {
  const stat=await lstat(path);
  if(!stat.isFile()||stat.nlink!==1) throw Error('Expected a regular file with no links at '+path);
}

// Restrict reads to the packager's known files and local module closure.
// Unlisted files in executable directories could affect code or DLL loading.
export async function verifyBundle(root,source) {
  if(typeof source!=='string'||!/^[0-9a-f]{40}$/.test(source)) throw Error(usage);
  if(!Object.hasOwn(native,process.platform)||process.arch!=='x64') throw Error('Expected Windows or Linux x64');
  if(!(await lstat(root)).isDirectory()) throw Error('Expected a regular package directory');
  const manifest=join(root,'bundle.json');
  await regular(manifest);
  const m=JSON.parse(await readFile(manifest,'utf8'));
  if(m?.kind!=='moenet-flash-trial-v1'||m.platform!==process.platform||m.arch!==process.arch)
    throw Error('Wrong Flash bundle type, platform or architecture');
  if(m.source!==source) throw Error('Flash source revision mismatch');
  if(!m.sha256||typeof m.sha256!=='object'||Array.isArray(m.sha256)) throw Error('Missing Flash file inventory');
  const expected=new Set([...common,m.platform==='win32'?'moenet.cmd':'moenet',...native[m.platform].map(name=>'bin/'+name)]);
  if(Object.hasOwn(m.sha256,legacy[m.platform])) expected.add(legacy[m.platform]);
  if(m.platform==='linux') expected.add('notices/LICENSE-hip');
  else if(Object.keys(m.sha256).some(name=>name.startsWith('bin/cuda/')))
    for(const name of coordinator) expected.add('bin/cuda/'+name);
  // Check each parent before looking beneath it, including Windows junctions.
  const checked=new Set();
  for(const name of expected) {
    if(!Object.hasOwn(m.sha256,name)||typeof m.sha256[name]!=='string'||!/^[0-9a-f]{64}$/.test(m.sha256[name]))
      throw Error('Missing or invalid SHA-256 for '+name);
    let dir='';
    for(const part of name.split('/').slice(0,-1)) {
      dir=dir?dir+'/'+part:part;
      if(checked.has(dir)) continue;
      if(!(await lstat(join(root,dir))).isDirectory()) throw Error('Expected a regular directory at '+dir);
      checked.add(dir);
    }
    const path=join(root,name);
    await regular(path);
    const digest=createHash('sha256');
    const markers=requiredMarkers.get(posix.basename(name));
    if(markers) {
      const data=await readFile(path);
      digest.update(data);
      if(markers.some(marker=>!data.includes(marker))) throw Error('Wrong Flash build: '+name);
    } else for await(const chunk of createReadStream(path)) digest.update(chunk);
    if(digest.digest('hex')!==m.sha256[name]) throw Error('SHA-256 mismatch for '+name);
    if(name.endsWith('.mjs')) {
      const code=await readFile(path,'utf8');
      // Match the import closure in tools/package-flash.py, including dynamic imports.
      const imports=/(?:\bfrom\s*|\bimport\s*\(?\s*)['"](\.[^'"]+\.mjs)['"]/g;
      for(const [,relative] of code.matchAll(imports)) {
        const target=posix.join(posix.dirname(name),relative);
        if(!/^(runtime|tools)\/(?:[\w.-]+\/)*[\w.-]+\.mjs$/.test(target))
          throw Error('Unexpected module in '+name);
        expected.add(target);
      }
    }
  }
  for(const name of Object.keys(m.sha256)) if(!expected.has(name)) throw Error('Unexpected manifest entry '+name);
  for(const dir of checked) if(/^(bin|tools|runtime)(\/|$)/.test(dir))
    for(const file of await readdir(join(root,dir))) {
      const name=dir+'/'+file;
      if(!expected.has(name)&&!checked.has(name)) throw Error('Unexpected package entry '+name);
    }
  return {source,platform:m.platform,arch:m.arch,files:expected.size};
}

function smoke(root) {
  const env={...process.env};
  for(const name of Object.keys(env))
    if(/^(MNB_|MOENET_|GGML_|NODE_OPTIONS$|NODE_PATH$)/i.test(name)) delete env[name];
  const run=(program,...args)=>execFileSync(join(root,'bin',program+(process.platform==='win32'?'.exe':'')),args,
    {cwd:root,env,windowsHide:true,timeout:600000,encoding:'utf8',stdio:['ignore','pipe','pipe']});
  return smokeChecks(run);
}

export function smokeChecks(run) {
  const cpu=run('moenet-native-check','--backend','cpu','--flash','--small','--no-speed','--threads','2');
  const passed=/^PASSED: 0 of ([1-9]\d*) checks failed$/m.exec(cpu);
  if(!passed||!cpu.includes('Flash logit router v1, synthetic layers')) throw Error('Flash CPU smoke check failed');
  const plan=JSON.parse(run('node','tools/flash-plan.mjs','examples/flash-lab.json'));
  if(plan.model!=='mistral-5-flash-mxfp4'||plan.executionEnabled!==false||!plan.fits||!plan.mtp||
     plan.context!==1048576||plan.layerCounts?.reduce((a,b)=>a+b,0)!==36)
    throw Error('Unexpected Flash 1M placement plan');
  if(!run('node','tools/flash-trial.mjs','--help').includes('flash-trial.mjs probe'))
    throw Error('Missing trial CLI');
  if(!run('node','tools/gpu-cli.mjs','flash','--help').includes('flash-trial.mjs probe'))
    throw Error('Missing Moenet Flash command');
  return {cpuChecks:Number(passed[1]),plannedContext:plan.context,trialHelp:true};
}

if(process.argv[1]&&import.meta.url===pathToFileURL(realpathSync(process.argv[1])).href) {
  try {
    const {values}=parseArgs({options:{source:{type:'string'},smoke:{type:'boolean'},help:{type:'boolean'}}});
    if(values.help) console.log(usage);
    else {
      // Retain the invoked path so that a linked tools/ directory fails inspection.
      const root=join(dirname(process.argv[1]),'..');
      const result=await verifyBundle(root,values.source);
      if(values.smoke) result.smoke=smoke(root);
      console.log(JSON.stringify(result));
    }
  } catch(error) {
    console.error(error.message);
    process.exitCode=1;
  }
}
