// Offline operator check before sharing an inventory or enrolling a new site.
// Require one explicitly named idle card and its independently checked PCI ID.
import {lstat,mkdir,readFile} from 'node:fs/promises';
import {isAbsolute,resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {parseArgs} from 'node:util';
import {flashProbe} from '../runtime/wan/flash-runtime.mjs';
import {qualifyFlashSite} from '../runtime/wan/flash-qualification.mjs';
import {pciAddress} from '../runtime/wan/gpu-memory.mjs';
import {lockWorker} from '../runtime/wan/worker-lock.mjs';

const usage='node tools/flash-qualify.mjs LOCAL.json --state PRIVATE_DIR --pci 0000:BUS:DEVICE.FUNCTION (Linux gfx906 or Tesla P40) or --pci metal:0 (macOS)';

export async function flashQualify(args,{platform=process.platform,probe=flashProbe,run,signal,log=console.error}={}) {
  const {positionals,values}=parseArgs({args,allowPositionals:true,options:{
    state:{type:'string'},pci:{type:'string'},help:{type:'boolean'}
  }});
  if(values.help) return usage;
  const pci=pciAddress(values.pci);
  if(!pci||!values.state||positionals.length!==1) throw Error(usage);
  if(platform!==(pci.startsWith('metal:')?'darwin':'linux')) throw Error('Flash qualification requires Linux HIP with gfx906, Linux CUDA with a Tesla P40, or macOS with Metal and --pci metal:0');
  const config=JSON.parse((await readFile(positionals[0],'utf8')).replace(/^\uFEFF/,''));
  if(config?.coordinator!==false||!config.site||typeof config.bin!=='string'||!isAbsolute(config.bin)||
     !Array.isArray(config.devices)||config.devices.length!==1||!/^Vulkan(0|[1-9]\d*)$/.test(config.devices[0]))
    throw Error('Set a worker site, coordinator false, an absolute bin and exactly one idle Vulkan device in devices');
  const state=resolve(values.state);
  await mkdir(state,{recursive:true,mode:0o700});
  const dir=await lstat(state);
  if(!dir.isDirectory()||(process.getuid&&(dir.uid!==process.getuid()||(dir.mode&0o077))))
    throw Error('Use a private, user-owned state directory (0700)');
  const unlock=await lockWorker(state,'Flash self-test',{log});
  try {
    const [deviceId]=config.devices,worker=platform==='darwin'?{backend:'metal'}:
      (await probe(config,false,signal)).workers[0]?.arch==='sm_61'?{arch:'sm_61',backend:'cuda'}:{arch:'gfx906',backend:'hip'};
    const plan={devices:[{site:config.site,deviceId,pci,worker}]};
    const {cards:[card]}=await qualifyFlashSite({config,plan,state,probe,signal,log},{platform,run});
    return JSON.stringify({passed:true,deviceId,backend:card.backend,arch:card.arch,path:card.path,profiles:['nano','flash'],synthetic:true});
  } finally {await unlock();}
}

export async function qualifyCommand(args) {
  const stop=new AbortController();
  const interrupt=()=>stop.abort();
  const signals=['SIGINT','SIGTERM'];
  for(const event of signals) process.once(event,interrupt);
  try {console.log(await flashQualify(args,{signal:stop.signal}));}
  finally {for(const event of signals) process.off(event,interrupt);}
}

if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url) {
  qualifyCommand(process.argv.slice(2))
    .catch(error=>{console.error(error.message);process.exitCode=1;});
}
