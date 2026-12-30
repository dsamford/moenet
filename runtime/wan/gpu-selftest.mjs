// Before a card's first session its kernels are compared with the CPU reference on
// a small generated model. A pass is kept for exactly this card, driver and set of
// files on this machine. A failure is never kept, and the card is refused.
import {readFile,rename,writeFile} from 'node:fs/promises';
import {randomBytes} from 'node:crypto';
import {release} from 'node:os';
import {isDeepStrictEqual} from 'node:util';
import {hasPassed,knownCard} from './gpu-cards.mjs';
import {checkProgram,isNative,runCheck,testFiles} from './gpu-native.mjs';
import {blockFiles,blockTest,testBlock} from './gpu-blocktest.mjs';

export const testLimitMs=600000;
const clean=s=>s.replace(/[^\x20-\x7e]/g,' ').trim().slice(0,300);

// Linux names the version of NVIDIA's module. Other drivers come with the kernel.
export async function systemDriver({name,driverVersion},{platform=process.platform,read=path=>readFile(path,'utf8'),system=release}={}) {
  if(/NVIDIA/i.test(name)) {
    if(driverVersion) return driverVersion;
    if(platform==='linux') try {return 'module '+(await read('/sys/module/nvidia/version')).trim();} catch { /* hidden */ }
  }
  return platform+' '+system();
}

// The test compares single operations, blocks and a rollback. It needs less than 1 GB.
export async function selfTest({id,name,backend,path,index},{platform=process.platform,limitMs=testLimitMs,...options}={}) {
  const args=['--backend',backend,'--path',path,'--device',String(index),'--small','--no-speed'];
  let output='',error;
  try {output=await runCheck(args,{...options,platform,timeout:limitMs});}
  catch(e) {error=e;output=String(e.stdout??'');}
  const lines=output.split(/\r?\n/).filter(l=>l.trim()),last=clean(lines.at(-1)??'');
  const passed=/^PASSED: 0 of ([1-9]\d*) checks failed$/.exec(last);
  if(!error&&passed) return Number(passed[1]);
  const wrong=lines.slice(0,-1).filter(l=>/\bFAIL/.test(l)).slice(0,3).map(clean);
  const why=error?.killed?'no result after '+limitMs/1000+' s':[...wrong,last].filter(Boolean).join(' | ')||
    clean(String(error?.code??error?.message??'no output'));
  throw Error('Self-test failed on '+id+' ('+name+', '+backend+'), so this card is not used. '+why+
    '. Repeat it with '+checkProgram(platform)+' '+args.join(' '));
}

// One entry for each slot and path. An older one no longer applies.
async function keepPass(file,passes,entry) {
  const {pci,path}=entry.identity;
  const kept=[...passes.filter(p=>p?.identity&&(p.identity.pci!==pci||p.identity.path!==path)),{...entry,at:new Date().toISOString()}];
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
// itself was tested with, 'here' for one that passed on this machine.
export async function testCards(workers,file,{test=selfTest,files=testFiles,driver=systemDriver,limit=()=>testLimitMs,log=console.log}={}) {
  const result=[];
  let passes,hashes;
  for(const w of workers) {
    if(!isNative(w)) {result.push(w);continue;}
    if(hasPassed(w,w)) {result.push({...w,tested:'known'});continue;}
    hashes??=await files();
    const identity={pci:w.pci,pciId:w.pciId??null,backend:w.backend,arch:w.arch,path:w.path,driver:w.driver,system:await driver(w),
      ...w.sha256,...hashes};
    passes??=await readPasses(file);
    if(!passes.some(p=>isDeepStrictEqual(p?.identity,identity))) {
      const limitMs=limit();
      log('Testing '+w.id+' ('+w.name+', '+w.backend+' '+w.arch+') against the CPU reference. This runs once for each card, driver and '+
        'library, usually takes less than a minute and stops after '+Math.round(limitMs/1000)+' s.');
      const checks=await test(w,{limitMs});
      log('Self-test passed on '+w.id+', '+checks+' checks');
      passes=await keepPass(file,passes,{identity,checks});
    }
    result.push({...w,tested:'here'});
  }
  return result;
}

// The same rule for cards that run llama.cpp's Vulkan backend, as a worker or for
// the decoder. This test needs a verified model file, so it comes after the transfer.
// Returns 'known' or 'here' for each device ID.
export async function testVulkan(cards,{dir,profile,file},{test=blockTest,files=blockFiles,find=testBlock,driver=systemDriver,log=console.log}={}) {
  const result={};
  if(!cards.length) return result;
  const block=await find(dir,profile),hashes=block&&await files();
  let passes;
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
    const identity={pci:card.deviceId??id,path:'vulkan',name,pciId:card.pciId??null,vulkanDriver:card.vulkanDriver??null,
      system:await driver(card),profile,...hashes};
    passes??=await readPasses(file);
    if(!passes.some(p=>isDeepStrictEqual(p?.identity,identity))) {
      log('Testing '+id+' ('+name+', Vulkan) with one model block against the CPU reference. This runs once for each card, driver and program, '+
        'and usually takes less than a minute.');
      let error;
      try {error=await test(card,block);}
      catch(e) {throw Error('Self-test failed on '+id+' ('+name+', Vulkan), so this card is not used. '+clean(e.message));}
      log('Self-test passed on '+id+'. Largest difference '+(100*error).toFixed(2)+'%');
      passes=await keepPass(file,passes,{identity,error});
    }
    result[id]='here';
  }
  return result;
}
