// Before a card's first session its kernels are compared with the CPU reference on
// generated models, first a small one and then one of full size. A pass is kept for exactly this card, driver and set of
// files on this machine. A failure is never kept, and the card is refused.
import {readFile,rename,writeFile} from 'node:fs/promises';
import {randomBytes} from 'node:crypto';
import {release} from 'node:os';
import {isDeepStrictEqual} from 'node:util';
import {hasPassed} from './gpu-cards.mjs';
import {checkProgram,isNative,runCheck,testFiles} from './gpu-native.mjs';

export const testLimitMs=1800000;
export const testAdvice='Stop the worker and start it again to test the card before it connects, which can take several minutes';
const clean=s=>s.replace(/[^\x20-\x7e]/g,' ').trim().slice(0,300);

// Linux names the version of NVIDIA's module. Other drivers come with the kernel.
export async function systemDriver({name,driverVersion},{platform=process.platform,read=path=>readFile(path,'utf8'),system=release}={}) {
  if(/NVIDIA/i.test(name)) {
    if(driverVersion) return driverVersion;
    if(platform==='linux') try {return 'module '+(await read('/sys/module/nvidia/version')).trim();} catch { /* hidden */ }
  }
  return platform+' '+system();
}

// The test compares single operations, blocks and a rollback. The small model finds
// most errors in seconds. Only the full size runs every part of the kernels, such as
// the search in long contexts, so only that counts.
export async function selfTest({id,name,backend,path,index},{platform=process.platform,limitMs=testLimitMs,log=()=>{},now=()=>performance.now(),...options}={}) {
  const end=now()+limitMs;
  let checks=0;
  for(const size of ['small','full']) {
    const args=['--backend',backend,'--path',path,'--device',String(index),...(size==='small'?['--small']:[]),'--no-speed'];
    let output='',error;
    try {output=await runCheck(args,{...options,platform,timeout:Math.max(1,Math.floor(end-now()))});}
    catch(e) {error=e;output=String(e.stdout??'');}
    const lines=output.split(/\r?\n/).filter(l=>l.trim()),last=clean(lines.at(-1)??'');
    const passed=/^PASSED: 0 of ([1-9]\d*) checks failed$/.exec(last);
    if(error||!passed) {
      const wrong=lines.slice(0,-1).filter(l=>/\bFAIL/.test(l)).slice(0,3).map(clean);
      const why=error?.killed?'no result after '+limitMs/1000+' s':[...wrong,last].filter(Boolean).join(' | ')||
        clean(String(error?.code??error?.message??'no output'));
      throw Error('Self-test failed on '+id+' ('+name+', '+backend+') with the '+(size==='small'?'small model':'model of full size')+
        ', so this card is not used. '+why+'. Repeat it with '+checkProgram(platform)+' '+args.join(' '));
    }
    checks+=Number(passed[1]);
    if(size==='small') log('The small model passed on '+id+', '+passed[1]+' checks. Now the full size, which takes a few minutes on a slow processor.');
  }
  return checks;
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
export async function testCards(workers,file,{test=selfTest,files=testFiles,driver=systemDriver,mayTest=true,limitMs=testLimitMs,log=console.log}={}) {
  const result=[];
  let passes,hashes;
  for(const w of workers) {
    if(!isNative(w)) {result.push(w);continue;}
    if(hasPassed(w,w)) {result.push({...w,tested:'known'});continue;}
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
      // One entry for each slot and path. An older one no longer applies.
      passes=passes.filter(p=>p?.identity&&(p.identity.pci!==w.pci||p.identity.path!==w.path));
      passes.push({identity,size:'full',checks,at:new Date().toISOString()});
      const temp=file+'.'+randomBytes(8).toString('hex')+'.tmp';
      await writeFile(temp,JSON.stringify({passed:passes},null,2)+'\n',{mode:0o600,flag:'wx'});
      await rename(temp,file);
    }
    result.push({...w,tested:'here'});
  }
  return result;
}
