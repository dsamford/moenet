// Packs a worker for other Macs with Apple Silicon: node tools/package-macos.mjs [OUT.tar.gz]
// Run it on a Mac, after NODE=1 runtime/backend/build-macos.sh and with a clean checkout.
// The package holds committed files, the programs of that build and the official Node.js.
import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {chmod,copyFile,mkdir,mkdtemp,readFile,rename,rm,writeFile} from 'node:fs/promises';
import {dirname,join,resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {installRoot} from '../runtime/wan/gpu-bin.mjs';

export const programs=['moenet-segment-native','moenet-native-check','libmoenet_cpu.dylib','libmoenet_metal.dylib'];
// Neither tests nor the source of the kernels. Everything else is small.
export const wanted=p=>/^(?:tools\/[a-z0-9_-]+\.mjs|tools\/[a-z0-9_-]+\.json|runtime\/(?:wan\/)?[a-z0-9_-]+\.mjs|docs\/[A-Za-z0-9._-]+\.md|examples\/[a-z0-9_-]+\.json|LICENSE|THIRD_PARTY_NOTICES\.md|package\.json)$/.test(p)&&
  !p.endsWith('.test.mjs');

export async function packageMac(out,{root=installRoot,bin=join(root,'.cache','macos-native'),node=join(root,'.cache','node'),
  platform=process.platform+' '+process.arch,git=(...args)=>execFileSync('git',args,{cwd:root,encoding:'utf8',maxBuffer:2**26})}={}) {
  if(platform!=='darwin arm64') throw Error('Run this on a Mac with Apple Silicon');
  if(git('status','--porcelain','--untracked-files=no').trim()) throw Error('Commit or undo local changes first');
  const commit=git('rev-parse','HEAD').trim(),version=JSON.parse(await readFile(join(root,'package.json'),'utf8')).version;
  const name='moenet-'+version+'-macos-arm64',target=resolve(out??join(root,'dist',name+'.tar.gz'));
  await mkdir(dirname(target),{recursive:true});
  const temp=await mkdtemp(join(dirname(target),'.package-'));
  try {
    const dir=join(temp,name),sha256={};
    const add=async(from,to,mode=0o644)=>{
      await mkdir(dirname(join(dir,to)),{recursive:true});
      await copyFile(from,join(dir,to));
      await chmod(join(dir,to),mode);
      sha256[to]=createHash('sha256').update(await readFile(join(dir,to))).digest('hex');
    };
    for(const p of git('ls-tree','-r','--name-only','HEAD').split('\n').filter(wanted)) await add(join(root,p),p);
    await add(join(root,'packaging','moenet'),'moenet',0o755);
    for(const p of programs) await add(join(bin,p),'bin/'+p,0o755);
    await add(join(node,'bin','node'),'bin/node',0o755);
    await add(join(node,'LICENSE'),'notices/LICENSE-node');
    await writeFile(join(dir,'bundle.json'),JSON.stringify({version,platform:'darwin',arch:'arm64',commit,
      sha256:Object.fromEntries(Object.entries(sha256).sort(([a],[b])=>a<b?-1:1))},null,2)+'\n');
    // Without the attributes and resource forks of this Mac.
    execFileSync('tar',['-czf',join(temp,'out.tar.gz'),'-C',temp,name],{env:{...process.env,COPYFILE_DISABLE:'1'}});
    await rename(join(temp,'out.tar.gz'),target);
    return {file:target,files:Object.keys(sha256).length,
      sha256:createHash('sha256').update(await readFile(target)).digest('hex')};
  } finally {await rm(temp,{recursive:true,force:true});}
}

if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url) {
  if(process.argv.length>3) throw Error('node tools/package-macos.mjs [OUT.tar.gz]');
  const {file,sha256}=await packageMac(process.argv[2]);
  console.log(sha256+'  '+file);
}
