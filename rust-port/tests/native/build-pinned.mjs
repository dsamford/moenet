// Node 22+. Export only the reviewed device and worker sources, including host headers.
// Never run git checkout, touch a deployed library or mix artifacts from different builds.
import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {mkdirSync,readFileSync,writeFileSync,openSync,closeSync} from 'node:fs';
import {join,resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import assert from 'node:assert/strict';
const rev='e6b5e0e78fbadefd2c0c0663e3e8bea7d0288e88';
const root=fileURLToPath(new URL('../../../',import.meta.url));
const [name,backend,target]=process.argv.slice(2);
assert(Number(process.versions.node.split('.')[0])>=22);
assert(/^[a-zA-Z0-9_-]{1,64}$/.test(name??'') && process.argv.length===5,
  'Usage: node rust-port/tests/native/build-pinned.mjs RUN cuda|hip|sycl|metal TARGET');
const win=process.platform==='win32';
const rules={
  cuda:[['win32','linux'],/^(80|86|89|90|100|120a)$/],
  hip:[['linux'],/^gfx(1201|950|906)$/],
  sycl:[['linux','win32'],/^intel_gpu_bmg_g(21|31)$/],
  metal:[['darwin'],/^arm64$/],
};
assert(Object.hasOwn(rules,backend) && rules[backend][0].includes(process.platform)
    && rules[backend][1].test(target),'Unsupported native target');
assert(backend!=='metal'||process.arch==='arm64','Use an arm64 terminal on Apple silicon');
const dir=resolve(root,'.cache',name), log=resolve(root,'results','local',name);
for(const path of [dir,log]) {mkdirSync(resolve(path,'..'),{recursive:true});mkdirSync(path);}
const src=join(dir,'runtime','backend'),out=join(dir,backend);
const fd=openSync(join(log,'native-build.log'),'wx');
function run(exe,args,vars={}){
  execFileSync(exe,args,{cwd:root,env:{...process.env,...vars},windowsHide:true,stdio:['ignore',fd,fd]});
}
const library=win?'moenet_'+backend+'.dll':'libmoenet_'+backend+(backend==='metal'?'.dylib':'.so');
try{
  run('git',['archive','--format=tar','--output='+join(dir,'src.tar'),rev,'runtime/backend','runtime/wan']);
  run('tar',['-xf',join(dir,'src.tar'),'-C',dir]);
  if(win){
    const opts=backend==='cuda'?['-Arch',target,'-Threads','2']:['-Targets','spir64,'+target];
    run('powershell.exe',['-NoProfile','-ExecutionPolicy','Bypass','-File',join(src,backend,'build.ps1'),'-Out',out,...opts]);
    if(backend==='cuda') run(join(process.env.CUDA_PATH,'bin','cuobjdump.exe'),['-lelf',join(out,library)]);
    else run('powershell.exe',['-NoProfile','-ExecutionPolicy','Bypass','-File',join(src,'cuda','build.ps1'),'-OnlyHost','-Out',out]);
  }else{
    const vars={hip:{TARGETS:target},sycl:{MNB_SYCL_TARGETS:'spir64,'+target},
      cuda:{MNB_CUDA_ARCH:target,MNB_CUDA_THREADS:'2'},metal:{}};
    run('bash',[join(src,backend,'build.sh'),out],vars[backend]);
    run('bash',[join(src,'build.sh'),out]);
  }
  const digest=name=>createHash('sha256').update(readFileSync(join(out,name))).digest('hex');
  const sha256=digest(library);
  const programs=Object.fromEntries(['moenet-segment-native','moenet-native-check'].map(base=>{
    const name=base+(win?'.exe':'');
    return [name,digest(name)];
  }));
  writeFileSync(join(log,'native.json'),JSON.stringify({rev,backend,target,library,sha256,programs},null,2)+'\n',{flag:'wx'});
  console.log(backend,target,sha256);
} finally {closeSync(fd);}
