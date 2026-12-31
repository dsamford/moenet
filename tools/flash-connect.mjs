// Automatic Flash uses the same registration and local control port as Nano.
import {mkdir,writeFile} from 'node:fs/promises';
import {resolve,join} from 'node:path';
import {parseArgs} from 'node:util';
import {setTimeout as pause} from 'node:timers/promises';
import {randomUUID} from 'node:crypto';
import {gpuBin} from '../runtime/wan/gpu-bin.mjs';
import {connectFlash,control,defaultState,joinServer} from './gpu-registration.mjs';

const usage=[
  'flash connect --site NAME --model-dir DIR [--state DIR] [--join HOST --port N --pin SHA256 --hostname NAME]',
  '  [--devices Vulkan0,Vulkan1 | --exclude-devices Vulkan2] [--peer-links] [--fetch-layers]',
  '  [--vram-limit LIMITS] [--threads N] [--max-context N] [--once] [--no-report]',
  'flash auto LOCAL.json --settings POLICY.json --out REPORT.json [--state DIR] [--wait]',
  'The Flash policy defaults to automatic pipeline depth. Set pipeline to a frame count for a fixed limit.',
  'Only the coordinator starts requests. Workers keep their own paths, trust and GPU limits.',
].join('\n');
const str={type:'string'},flag={type:'boolean'};
function devices(value) {
  if(value===undefined) return;
  const ids=value.split(',');
  if(!ids.every(d=>/^Vulkan(0|[1-9]\d*)$/.test(d))||new Set(ids).size!==ids.length)
    throw Error('Expected distinct Vulkan device IDs');
  return ids;
}

export async function flashConnectCommand([operation,...args],{joinWorker=joinServer,connect=connectFlash,request=control}={}) {
  const auto=operation==='auto';
  const {values:v,positionals:files}=parseArgs({args,allowPositionals:true,options:{help:flag,state:str,
    ...auto?{settings:str,out:str,wait:flag}:{site:str,'model-dir':str,devices:str,'exclude-devices':str,
      'vram-limit':str,threads:str,'max-context':str,'peer-links':flag,'fetch-layers':flag,
      join:str,pin:str,hostname:str,port:str,once:flag,'no-report':flag}}});
  if(v.help) return console.log(usage);
  const state=resolve(v.state??defaultState);
  if(auto) {
    if(files.length!==1||!v.settings||!v.out) throw Error(usage);
    let run=await request(state,{command:'flash-auto',settings:resolve(files[0]),trial:resolve(v.settings),
      out:resolve(v.out),track:true,cwd:process.cwd()});
    if(!run?.id) throw Error('The server did not confirm automatic Flash placement. Check its version.');
    if(v.wait) {
      let phase;
      while(run.status==='running') {
        if(phase!==run.phase) console.error('Flash '+(phase=run.phase));
        await pause(1000);
        run=await request(state,{command:'flash-status',id:run.id});
      }
      if(run.status!=='completed') throw Error('Flash request '+run.id+' '+run.status+' during '+run.phase+'. Check the local server log.');
    }
    console.log(JSON.stringify(run));
    return;
  }
  if(operation!=='connect'||files.length||!v['model-dir']||!v.site||!/^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$/.test(v.site)||
      (v.devices!==undefined&&v['exclude-devices']!==undefined)||
      (!v.join&&[v.port,v.hostname,v.pin].some(x=>x!==undefined))||(v.join&&!/^[a-fA-F0-9]{64}$/.test(v.pin??'')))
    throw Error(usage);
  const config={site:v.site,coordinator:false,modelDir:resolve(v['model-dir']),bin:gpuBin(),
    devices:devices(v.devices),excludeDevices:devices(v['exclude-devices']),vramLimit:v['vram-limit'],
    threads:Number(v.threads??2),maxContext:Number(v['max-context']??32768),
    peerLinks:!!v['peer-links'],fetchLayers:!!v['fetch-layers']};
  if(!Number.isSafeInteger(config.threads)||config.threads<1||config.threads>64||
     !Number.isSafeInteger(config.maxContext)||config.maxContext<1||config.maxContext>1048576) throw Error(usage);
  if(v.join) await joinWorker({state,profile:'mxfp4',join:v.join,pin:v.pin,port:v.port,
    hostname:v.hostname??v.site,'enroll-only':true});
  const stop=new AbortController(),interrupt=()=>stop.abort(),signals=['SIGINT','SIGTERM'];
  for(const s of signals) process.once(s,interrupt);
  async function onResult(r) {
    const dir=join(state,'flash-reports');
    await mkdir(dir,{recursive:true,mode:0o700});
    const file=join(dir,Date.now()+'-'+randomUUID()+'.json');
    await writeFile(file,JSON.stringify(r,null,2)+'\n',{flag:'wx',mode:0o600});
    console.log(JSON.stringify({fingerprint:r.fingerprint,report:file}));
  }
  try {
    const result=await connect({state,config,signal:stop.signal,keep:!v.once,reports:!v['no-report'],onResult});
    if(v.once) await onResult(result);
  } finally {for(const s of signals) process.off(s,interrupt);}
}
