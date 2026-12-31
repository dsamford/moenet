// Keep inventory and route assembly free of model allocations. Before an
// enrolled site with Vega 20, Pascal or Metal cards dials out, qualify just its approved cards locally.
// A Nano pass alone cannot certify Flash's shapes or logit router.
import {readFile} from 'node:fs/promises';
import {join} from 'node:path';
import {isDeepStrictEqual} from 'node:util';
import {checkNative} from './gpu-cards.mjs';
import {pciAddress} from './gpu-memory.mjs';
import {nativeFiles,testFiles} from './gpu-native.mjs';
import {selfTest,systemDriver,testCards,testLimitMs,vulkanBinding} from './gpu-selftest.mjs';

// Never timed or tested by us, so the owner's machine has to prove them.
const kinds={
  gfx906:{platform:'linux',backend:'hip',system:'Linux HIP',paths:['dot'],driver:/^HIP \d+/,arch:a=>a==='gfx906'},
  sm_61:{platform:'linux',backend:'cuda',system:'Linux CUDA',paths:['dot'],driver:/^CUDA \d+/,arch:a=>a==='sm_61'},
  Metal:{platform:'darwin',backend:'metal',system:'macOS',paths:['matrix','simd','baseline'],driver:/^macOS \d+/,arch:()=>true}
};
const kindOf=w=>w?.backend==='metal'?'Metal':['gfx906','sm_61'].includes(w?.arch)?w.arch:undefined;

async function driver(w) {
  const system=await systemDriver(w);
  let amdgpu=null;
  if(w.backend==='hip') try {amdgpu=(await readFile('/sys/module/amdgpu/version','utf8')).trim();}
  catch(e) {if(e.code!=='ENOENT') throw e;} // In-tree driver follows the Linux kernel.
  return {system,amdgpu,vulkan:w.vulkan,index:w.index};
}

function selected(config,workers,gpus,platform,kind) {
  const k=kinds[kind];
  if(platform!==k.platform) throw Error('Flash '+kind+' requires '+k.system);
  return workers.map(w=>{
    const matches=gpus.filter(g=>g.id===w.id),[gpu]=matches;
    if(matches.length!==1||!k.arch(checkNative(gpu,w).arch)||w.backend!==k.backend||!w.pci||pciAddress(gpu.deviceId)!==w.pci||
       (w.backend==='metal'?(w.index!==0||w.id!=='Vulkan0'||w.pci!=='metal:0'):w.pci.startsWith('metal:'))||
       !Number.isSafeInteger(w.index)||w.index<0||w.index>=65535||!k.paths.includes(w.path)||w.experts!=='int8'||
       !k.driver.test(w.driver)||workers.some(o=>o!==w&&(o.index===w.index||o.pci===w.pci))||
       (config.devices!==undefined&&(!Array.isArray(config.devices)||!config.devices.includes(w.id))))
      throw Error('Unapproved or changed Flash '+kind+' device '+w.id+' (expected '+k.backend+' '+k.paths.join(', ')+', int8 inputs)');
    return {...w,name:gpu.name,pciId:gpu.pciId,vulkan:vulkanBinding(gpu)};
  });
}

async function qualify(cards,kind,config,file,signal,{platform,run,log,mayTest}) {
  const {bin,threads=2}=config;
  if(!Number.isSafeInteger(threads)||threads<1||threads>64) throw Error('Invalid Flash self-test thread limit');
  signal?.throwIfAborted();
  const sha256=await nativeFiles(cards[0]?.library??kinds[kind].backend,{bin,platform});
  const test=async w=>{
    let checks=0;
    for(const flash of [false,true]) {
      const label=(flash?'Flash':'Nano')+' on '+w.id;
      log('Testing generated '+label+' ('+w.backend+' '+w.arch+' '+w.path+').');
      checks+=await selfTest(w,{bin,platform,run,signal,log,flash,threads,validate(lines) {
        // Nano-only HIP builds can pass the small test on this exact chip.
        // Stop before the expensive full test if the worker ABI lacks Flash.
        const features=lines.map(l=>/^features (0x[0-9a-f]+),/i.exec(l)).filter(Boolean);
        if(features.length!==1||!(BigInt(features[0][1])&0x400n))
          throw Error('Missing Flash logit router v1 (0x400). Rebuild the checker, CPU reference and '+w.backend+' library from the same Flash revision');
        const used=lines.filter(l=>l.includes(' (used): '));
        if(used.length!==1||!used[0].startsWith(w.backend+' device '+w.index+' (used): ')||
           !used[0].includes(', '+w.arch+', driver '+w.driver+', ')||!lines.includes('path '+w.path)||
           lines.includes('Flash logit router v1, synthetic layers')!==flash)
          throw Error('Self-test did not confirm '+label+' with the expected device, driver, path and router');
      }});
    }
    return checks;
  };
  // Standalone load and private-chain launches have no enrollment state.
  // Run both tests locally each time without creating a cache there.
  if(!file) {
    await testFiles({bin,platform});
    for(const w of cards) await test(w);
    return;
  }
  await testCards(cards.map(w=>({...w,sha256})),file,{
    files:async()=>({...await testFiles({bin,platform}),suite:'nano-flash-v2'}),
    trustKnown:false,driver,test,log,mayTest,limitMs:2*testLimitMs
  });
  signal?.throwIfAborted();
}

export async function qualifyFlashSite({config,plan,state,signal,probe,log=console.error},{platform=process.platform,run}={}) {
  const local=plan.devices.filter(d=>d.site===config.site&&kindOf(d.worker));
  if(!local.length) return;
  const kind=kindOf(local[0].worker),devices=local.map(d=>d.deviceId);
  signal?.throwIfAborted();
  if(config.devices!==undefined&&(!Array.isArray(config.devices)||devices.some(id=>!config.devices.includes(id))))
    throw Error('Unapproved Flash '+kind+' device in route');
  const {workers,gpus}=await probe({...config,devices},false,signal);
  if(workers.length!==local.length||local.some((d,i)=>d.worker.backend!==kinds[kind].backend||kindOf(workers[i])!==kind||
      (d.worker.arch!==undefined&&workers[i].arch!==d.worker.arch)||
      workers[i].id!==d.deviceId||workers[i].pci!==pciAddress(d.pci)))
    throw Error('Flash '+kind+' probe differs from the approved route');
  const cards=selected(config,workers,gpus,platform,kind);
  const file=join(state,'flash-self-test.local.json');
  await qualify(cards,kind,config,file,signal,{platform,run,log,mayTest:true});
  return {cards,file};
}

// Re-probe and re-hash at launch. Never start a new test on a live link
// when the device, driver, executable, library or cached result has changed.
export async function checkFlashQualification({config,workers,gpus,signal,qualification},
  {platform=process.platform,run,log=console.error}={}) {
  const targets=workers.filter(kindOf);
  if(!targets.length&&!qualification) return;
  // All cards here must be of one kind. A machine that mixes them is refused below.
  const kind=kindOf(targets[0]??qualification.cards?.[0])??'gfx906',cards=selected(config,targets,gpus,platform,kind);
  if(qualification&&(!qualification.file||!isDeepStrictEqual(qualification.cards,cards)))
    throw Error('Flash '+kind+' assignment changed after its self-test');
  await qualify(cards,kind,config,qualification?.file,signal,{platform,run,log,mayTest:false});
}
