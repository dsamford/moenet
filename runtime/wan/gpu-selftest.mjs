// Before a card's first session its kernels are compared with the CPU reference on
// generated models, first a small one and then one of full size. A pass is kept for exactly this card, driver and set of
// files on this machine. A failure is never kept, and the card is refused.
import {readFile,rename,writeFile} from 'node:fs/promises';
import {randomBytes} from 'node:crypto';
import {release} from 'node:os';
import {isDeepStrictEqual} from 'node:util';
import {hasPassed,knownCard,supportNote} from './gpu-cards.mjs';
import {nvidiaName} from './gpu-memory.mjs';
import {checkProgram,isNative,runCheck,testFiles} from './gpu-native.mjs';
import {blockFiles,blockLimit,blockTest,testBlock} from './gpu-blocktest.mjs';
import {coordinatorEnvironment} from './gpu-env.mjs';

export const testLimitMs=1800000;
export const testAdvice='Stop the worker and start it again to test the card before it connects, which can take several minutes';
const clean=s=>s.replace(/[^\x20-\x7e]/g,' ').trim().slice(0,300);

// Linux names the version of NVIDIA's module. Other drivers come with the kernel.
export async function systemDriver({name,driverVersion},{platform=process.platform,read=path=>readFile(path,'utf8'),system=release}={}) {
  if(nvidiaName(name)) {
    if(driverVersion) return driverVersion;
    if(platform==='linux') try {return 'module '+(await read('/sys/module/nvidia/version')).trim();} catch { /* hidden */ }
  }
  return platform+' '+system();
}

// The test compares single operations, blocks and a rollback. The small model finds
// most errors in seconds. Only the full size runs every part of the kernels, such as
// the search in long contexts, so only that counts.
export async function selfTest({id,name,backend,path,index},{platform=process.platform,limitMs=testLimitMs,log=()=>{},now=()=>performance.now(),
  flash=false,threads,validate,...options}={}) {
  const end=now()+limitMs;
  let checks=0;
  for(const size of ['small','full']) {
    const args=['--backend',backend,'--path',path,'--device',String(index),...(flash?['--flash']:[]),
      ...(threads?['--threads',String(threads)]:[]),...(size==='small'?['--small']:[]),'--no-speed'];
    let output='',error;
    try {output=await runCheck(args,{...options,platform,timeout:Math.max(1,Math.floor(end-now()))});}
    catch(e) {error=e;output=String(e.stdout??'');}
    options.signal?.throwIfAborted();
    const lines=output.split(/\r?\n/).filter(l=>l.trim()),last=clean(lines.at(-1)??'');
    const passed=/^PASSED: 0 of ([1-9]\d*) checks failed$/.exec(last);
    if(error||!passed) {
      const wrong=lines.slice(0,-1).filter(l=>/\bFAIL/.test(l)).slice(0,3).map(clean);
      const why=error?.killed?'no result after '+limitMs/1000+' s':[...wrong,last].filter(Boolean).join(' | ')||
        clean(String(error?.code??error?.message??'no output'));
      throw Error('Self-test failed on '+id+' ('+name+', '+backend+') with the '+(size==='small'?'small model':'model of full size')+
        ', so this card is not used. '+why+'. Repeat it with '+checkProgram(platform)+' '+args.join(' '));
    }
    validate?.(lines);
    checks+=Number(passed[1]);
    if(size==='small') log('The small model passed on '+id+', '+passed[1]+' checks. Now the full size, which takes a few minutes on a slow processor.');
  }
  return checks;
}

// One entry per slot, path and mapping policy. A card can alternate between
// coordinator and worker without the two qualification passes evicting each other.
async function keepPass(file,passes,entry) {
  const {pci,path,disableHostVisibleVidmem}=entry.identity;
  const kept=[...passes.filter(p=>p?.identity&&(p.identity.pci!==pci||p.identity.path!==path||
    p.identity.disableHostVisibleVidmem!==disableHostVisibleVidmem)),{...entry,at:new Date().toISOString()}];
  const temp=file+'.'+randomBytes(8).toString('hex')+'.tmp';
  await writeFile(temp,JSON.stringify({passed:kept},null,2)+'\n',{mode:0o600,flag:'wx'});
  await rename(temp,file);
  return kept;
}

async function readPasses(file) {
  try {
    const list=JSON.parse(await readFile(file,'utf8')).passed;
    return Array.isArray(list)?list:[];
  } catch {return [];} // Missing or damaged. Test again.
}

// Returns the workers with `tested`: 'known' for a combination that the release
// itself was tested with, 'here' for one that passed on this machine. With
// `mayTest` false, as during a connection, an untested card is only named.
export async function testCards(workers,file,{platform=process.platform,test=selfTest,files=testFiles,driver=systemDriver,mayTest=true,trustKnown=true,limitMs=testLimitMs,log=console.log}={}) {
  const result=[];
  let passes,hashes;
  for(const w of workers) {
    if(!isNative(w)) {result.push(w);continue;}
    const note=supportNote(w,platform);
    if(note) log(w.id+' ('+w.name+'): '+note);
    if(trustKnown&&hasPassed(w,w)) {result.push({...w,tested:'known'});continue;}
    hashes??=await files();
    const identity={pci:w.pci,pciId:w.pciId??null,backend:w.backend,arch:w.arch,path:w.path,driver:w.driver,system:await driver(w),
      ...w.sha256,...hashes};
    passes??=await readPasses(file);
    if(!passes.some(p=>p?.size==='full'&&isDeepStrictEqual(p.identity,identity))) {
      const card=w.id+' ('+w.name+', '+w.backend+' '+w.arch+')';
      if(!mayTest) throw Error(card+' has not passed the self-test with this driver and library on this machine. '+testAdvice);
      log('Testing '+card+' against the CPU reference, first with a small model and then at full size. This runs once for each card, driver and '+
        'library, usually takes a few minutes and stops after '+Math.round(limitMs/60000)+' minutes.');
      const checks=await test(w,{limitMs,log});
      log('Self-test passed on '+w.id+', '+checks+' checks');
      passes=await keepPass(file,passes,{identity,size:'full',checks});
    }
    result.push({...w,tested:'here'});
  }
  return result;
}

// Keep this private identity through the last device probe before launch.
export function vulkanBinding({id,name,deviceId,pciId,driverVersion,vulkanDriver}) {
  return {pci:deviceId||id,name,pciId:pciId??null,driverVersion:driverVersion??null,vulkanDriver:vulkanDriver??null};
}

// The same rule for cards that run llama.cpp's Vulkan backend, as a worker or for
// the decoder. This test needs a verified model file, so it comes after the transfer.
// Returns 'known' or 'here' for each device ID.
export async function testVulkan(cards,{dir,profile,file,part,layered,verify,coordinator},{test=blockTest,files=blockFiles,find=testBlock,driver=systemDriver,log=console.log,platform=process.platform,source=process.env}={}) {
  const result={};
  if(!cards.length) return result;
  const block=await find(dir,profile,{part,layered}),hashes=block&&await files();
  let passes,verified=false;
  for(const card of cards) {
    const {id,name}=card,known=knownCard(card)?.vulkan===true;
    if(!hashes) {
      if(!known) throw Error(id+' ('+name+') has never run a session with Vulkan, and '+(block?
        'this installation lacks the CPU reference to test it':'the profile '+profile+' has no CPU reference to test it')+
        '. Use --profile mxfp4 with an installation that has the native files');
      log(id+' ('+name+') runs Vulkan without a self-test, because there is no CPU reference here. This model ran complete sessions before.');
      result[id]='known';
      continue;
    }
    const identity={...vulkanBinding(card),path:'vulkan',system:await driver(card),profile,...hashes};
    const policy=id===coordinator?coordinatorEnvironment(card,source,platform):{};
    if(policy.GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM) identity.disableHostVisibleVidmem=true;
    passes??=await readPasses(file);
    if(!passes.some(p=>isDeepStrictEqual(p?.identity,identity)&&Number.isFinite(p.error)&&p.error>=0&&p.error<=blockLimit)) {
      if(!verified) {
        if(await verify(block.file,block.bytes,block.sha256)!==true) throw Error('Unverified Vulkan self-test block');
        verified=true;
      }
      log('Testing '+id+' ('+name+', Vulkan) with one model block against the CPU reference. This runs once for each card, driver and program, '+
        'and usually takes less than a minute.');
      let error;
      try {error=await test(card,block,{disableHostVisibleVidmem:identity.disableHostVisibleVidmem});}
      catch(e) {throw Error('Self-test failed on '+id+' ('+name+', Vulkan), so this card is not used. '+clean(e.message));}
      log('Self-test passed on '+id+'. Largest difference '+(100*error).toFixed(2)+'%');
      passes=await keepPass(file,passes,{identity,error});
    }
    result[id]='here';
  }
  return result;
}
