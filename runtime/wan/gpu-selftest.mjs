// Before a card's first session its kernels are compared with the CPU reference on
// a small generated model. A pass is kept for exactly this card, driver and set of
// files on this machine. A failure is never kept, and the card is refused.
import {execFile} from 'node:child_process';
import {existsSync} from 'node:fs';
import {readFile,rename,writeFile} from 'node:fs/promises';
import {randomBytes} from 'node:crypto';
import {release} from 'node:os';
import {join} from 'node:path';
import {isDeepStrictEqual,promisify} from 'node:util';
import {gpuBin} from './gpu-bin.mjs';
import {hasPassed} from './gpu-cards.mjs';
import {nativeEnvironment} from './gpu-env.mjs';
import {checkProgram,isNative,testFiles} from './gpu-native.mjs';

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
export async function selfTest({id,name,backend,path,index},{bin=gpuBin(),platform=process.platform,run=promisify(execFile),limitMs=testLimitMs}={}) {
  const args=['--backend',backend,'--path',path,'--device',String(index),'--small','--no-speed'];
  let output='',error,timer;
  // A driver that hangs can also keep a killed process from ending. Never wait for that.
  const late=new Promise((_,reject)=>{timer=setTimeout(()=>reject(Object.assign(Error('no result after '+limitMs/1000+' s'),{late:true})),limitMs+2000);});
  try {
    ({stdout:output}=await Promise.race([late,run(join(bin,checkProgram(platform)),args,
      {windowsHide:true,timeout:limitMs,killSignal:'SIGKILL',maxBuffer:16*2**20,env:nativeEnvironment()})]));
  } catch(e) {error=e;output=String(e.stdout??'');}
  finally {clearTimeout(timer);}
  const lines=output.split(/\r?\n/).filter(l=>l.trim()),last=clean(lines.at(-1)??'');
  const passed=/^PASSED: 0 of ([1-9]\d*) checks failed$/.exec(last);
  if(!error&&passed) return Number(passed[1]);
  const wrong=lines.slice(0,-1).filter(l=>/\bFAIL/.test(l)).slice(0,3).map(clean);
  const why=error?.late||error?.killed?'no result after '+limitMs/1000+' s':[...wrong,last].filter(Boolean).join(' | ')||
    clean(String(error?.code??error?.message??'no output'));
  throw Error('Self-test failed on '+id+' ('+name+', '+backend+'), so this card is not used. '+why+
    '. Repeat it with '+checkProgram(platform)+' '+args.join(' '));
}

async function readPasses(file) {
  try {
    const list=JSON.parse(await readFile(file,'utf8')).passed;
    return Array.isArray(list)?list:[];
  } catch {return [];} // Missing or damaged. Test again.
}

// Returns the workers with `tested`: 'known' for a combination that the release
// itself was tested with, 'here' for one that passed on this machine.
export async function testCards(workers,file,{test=selfTest,files=testFiles,driver=systemDriver,log=console.log}={}) {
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
      log('Testing '+w.id+' ('+w.name+', '+w.backend+' '+w.arch+') against the CPU reference. This runs once for each card, driver and '+
        'library, usually takes less than a minute and stops after '+testLimitMs/60000+' minutes.');
      const checks=await test(w);
      log('Self-test passed on '+w.id+', '+checks+' checks');
      // One entry for each slot and path. An older one no longer applies.
      passes=passes.filter(p=>p?.identity&&(p.identity.pci!==w.pci||p.identity.path!==w.path));
      passes.push({identity,checks,at:new Date().toISOString()});
      const temp=file+'.'+randomBytes(8).toString('hex')+'.tmp';
      await writeFile(temp,JSON.stringify({passed:passes},null,2)+'\n',{mode:0o600,flag:'wx'});
      await rename(temp,file);
    }
    result.push({...w,tested:'here'});
  }
  return result;
}
