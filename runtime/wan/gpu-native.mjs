// The operator's choice of segment worker for each local GPU. A site decides
// only for its own cards. The network protocol keeps the Vulkan device names,
// so the peer can use another worker or an older release.
import {execFile} from 'node:child_process';
import {createHash} from 'node:crypto';
import {createReadStream,existsSync} from 'node:fs';
import {readFile} from 'node:fs/promises';
import {join} from 'node:path';
import {promisify} from 'node:util';
import {gpuBin,bundleFile} from './gpu-bin.mjs';
import {nativeEnvironment} from './gpu-env.mjs';
import {checkNative,knownCard} from './gpu-cards.mjs';
import {pciAddress} from './gpu-memory.mjs';
import {nativeExperts} from './gpu-model.mjs';

export const nativeWorker=(platform=process.platform)=>'moenet-segment-native'+(platform==='win32'?'.exe':'');
export const libraryName=(backend,platform)=>platform==='win32'?'moenet_'+backend+'.dll':'libmoenet_'+backend+(platform==='darwin'?'.dylib':'.so');
export const backends=['hip','cuda','sycl','metal'];
// NVIDIA cards before Ampere have a library of their own, built with the last toolkit for them. The worker lists its cards
// under "cuda" and names the library, which matters only for the file check here. Peers see an ordinary CUDA worker.
const extraLibraries={cuda:['cuda_legacy']};
const int8Paths=['matrix','dot','simd','baseline'];
// Expert input formats. Only NVFP4 has a kernel path of its own. Its name in the
// device's own list is the test for the hardware, never a product name.
const nvfp4Path='fp4';

function perDevice(value,choices,devices,option) {
  if(choices.includes(value)) return Object.fromEntries(devices.map(d=>[d,value]));
  const result={};
  for(const item of String(value).split(',')) {
    const [id,choice,...extra]=item.split('=');
    if(!devices.includes(id)||!choices.includes(choice)||extra.length||Object.hasOwn(result,id))
      throw Error('Expected '+option+' '+choices.join(' or ')+', or one per local GPU such as '+
        option+' '+devices.map(d=>d+'='+choices[1]).join(','));
    result[id]=choice;
  }
  return result;
}

// What the options of a start say about this machine's workers. macOS has no Vulkan worker.
export function chosenWorkers({backend,experts},platform=process.platform) {
  if(platform==='darwin') {
    if(String(backend??'').includes('vulkan')) throw Error('A Mac runs only native Metal workers. Leave out --backend');
    backend??='native';
  }
  return {...(backend!==undefined&&{backend}),...(experts!==undefined&&{experts})};
}

// Resolve --backend and --experts to one entry per local GPU, in device order.
// Cards that a list omits keep the default worker.
export function workerChoice({backend,experts},devices) {
  const chosen=backend===undefined?{}:perDevice(backend,['vulkan','native'],devices,'--backend');
  if(experts!==undefined&&!Object.values(chosen).includes('native')) throw Error('--experts requires --backend native');
  const formats=experts===undefined?{}:perDevice(experts,['int8','nvfp4'],devices,'--experts');
  if(String(experts).includes('=')) for(const id of Object.keys(formats))
    if(chosen[id]!=='native') throw Error('--experts requires --backend native on '+id);
  return devices.map(id=>chosen[id]==='native'?{id,backend:'native',experts:formats[id]??'int8'}:{id,backend:'vulkan'});
}

// The native GGUF reader has no IQ2 decoder. Reject unsupported combinations
// before probing a card or transferring weights, including the implicit IQ2 default.
function checkedWorkers(workers,profile) {
  if(workers.some(isNative)&&!nativeExperts(profile))
    throw Error('Native workers require --profile mxfp4 or --profile mxfp4-q8 on both sites. '+(process.platform==='darwin'?'A Mac cannot run iq2.':'Use --backend vulkan for iq2.'));
  return workers;
}

export const coordinatorDevices=({windowsDevice,windowsWorkers=[]})=>[windowsDevice,...windowsWorkers];

export function siteChoice(config) {
  const devices=config.site==='windows'?coordinatorDevices(config):config.linuxDevices;
  return checkedWorkers(workerChoice(config,devices),config.profile);
}

// List native devices without loading a model. `source` is the environment to list them in.
export async function nativeInventory(bin=gpuBin(),signal,source=process.env) {
  signal?.throwIfAborted();
  const exe=join(bin,nativeWorker());
  if(!existsSync(exe)) throw Error('This installation has no native GPU worker. '+(process.platform==='darwin'?'Run runtime/backend/build-macos.sh':'Use --backend vulkan'));
  const {stdout}=await promisify(execFile)(exe,['--devices'],{windowsHide:true,timeout:60000,env:nativeEnvironment(undefined,source),signal});
  const info=JSON.parse(stdout);
  if(info?.kind!=='moenet-native-info-v1'||!Array.isArray(info.backends)) throw Error('Invalid native GPU inventory');
  for(const b of info.backends) if(b?.backend==='metal') for(const d of b.devices??[]) d.deviceId='metal:'+d.index;
  return info;
}

async function sha256(path) {
  const hash=createHash('sha256');
  for await(const b of createReadStream(path)) hash.update(b);
  return hash.digest('hex');
}

// Identify the exact files. A packaged release must match its own manifest.
export async function fileHashes(names,{bin=gpuBin(),bundle=bundleFile}) {
  const packaged=existsSync(bundle);
  const pinned=packaged?JSON.parse(await readFile(bundle,'utf8'))?.sha256:undefined;
  if(packaged&&(!pinned||typeof pinned!=='object'||Array.isArray(pinned))) throw Error('Missing native file manifest');
  const result={};
  for(const [key,name] of Object.entries(names)) {
    const path=join(bin,name);
    if(!existsSync(path)) throw Error('Missing native GPU file '+name);
    result[key]=await sha256(path);
    if(pinned&&pinned['bin/'+name]!==result[key]) throw Error('File checksum mismatch bin/'+name);
  }
  return result;
}

export const nativeFiles=(backend,{platform=process.platform,...where}={})=>
  fileHashes({worker:nativeWorker(platform),library:libraryName(backend,platform)},where);

// The self-test program and the CPU reference that it compares a card with.
export const checkProgram=(platform=process.platform)=>'moenet-native-check'+(platform==='win32'?'.exe':'');
export const testFiles=({platform=process.platform,...where}={})=>
  fileHashes({check:checkProgram(platform),reference:libraryName('cpu',platform)},where);

// What a backend needs that is easily missing. Intel's licence sets terms for
// passing its runtime on, so releases do not contain it.
const runtimes={cuda:'NVIDIA driver 580 or newer (for cards before the GTX 16 and RTX 20 series exactly the 580 branch) with its CUDA library, libcuda.so.1 on Linux',
  sycl:'the packages intel-oneapi-compiler-dpcpp-cpp-runtime-2026.2 (tested with 2026.2.2-5), libhwloc15, '+
  'a Level Zero loader from 1.20.2 and the Intel GPU driver, see docs/native-sycl.md',
  metal:'a Mac with Apple Silicon and macOS 14 or newer, see docs/macos-worker.md'};

function candidates(inventory) {
  const found=[],problems=[];
  for(const record of inventory.backends) {
    const {backend,error,devices}=record??{};
    if(!backends.includes(backend)) continue; // The CPU reference is never a live worker.
    if(error||!Array.isArray(devices)) {
      problems.push(backend+': '+(error||'no device list')+(runtimes[backend]?'. It needs '+runtimes[backend]:''));
      continue;
    }
    if(!devices.length) problems.push(backend+': no supported device'+(runtimes[backend]?'. It needs '+runtimes[backend]:''));
    for(const d of devices) {
      // Inspect the selected device below. An unusable entry elsewhere in
      // this host's inventory must not disable a healthy, independent GPU.
      const pci=pciAddress(d?.deviceId);
      if(pci) found.push({...d,backend,pci});
      else problems.push(backend+': device '+(d?.index??'?')+' has no PCI address');
    }
  }
  return {found,problems};
}

// Vulkan and native ordinals are unrelated. Join them by PCI address only, so
// two cards of one model cannot be exchanged.
export function matchNative(choice,vulkan,inventory) {
  const {found,problems}=candidates(inventory);
  return choice.map(entry=>{
    if(entry.backend!=='native') return entry;
    const {id,experts}=entry,matches=vulkan.filter(g=>g.id===id);
    if(matches.length!==1) throw Error('Vulkan does not list '+id);
    const [{name,deviceId}]=matches,pci=pciAddress(deviceId);
    if(!pci) throw Error('Vulkan reports no PCI address for '+id+', so its native device is unknown. Use --backend vulkan');
    const native=found.filter(d=>d.pci===pci);
    if(!native.length) {
      // For a known card, name only its own backend.
      const card=knownCard(matches[0]),why=card?problems.filter(p=>p.startsWith(card.backend+':')):problems;
      throw Error(id+' ('+name+') is visible to Vulkan but not to a native backend'+
        (why.length?' ('+why.join(', ')+')':'')+'. Check its GPU runtime');
    }
    if(native.length>1) throw Error('More than one native device matches '+id);
    const [{backend,library,paths,arch,driver,index}]=native;
    if((library!==undefined&&!extraLibraries[backend]?.includes(library))||!Number.isSafeInteger(index)||index<0||index>=65535||!Array.isArray(paths)||
       (backend==='metal'?(pci!=='metal:'+index||id!=='Vulkan'+index):pci.startsWith('metal:'))||
       !paths.every(p=>typeof p==='string')||found.some(d=>d!==native[0]&&d.backend===backend&&d.index===index))
      throw Error('Invalid native GPU inventory for '+id);
    const path=experts==='nvfp4'?paths.find(p=>p===nvfp4Path):paths.find(p=>int8Paths.includes(p));
    if(!path) throw Error(experts==='nvfp4'?
      'NVFP4 expert inputs need a Blackwell GPU with FP4 matrix units. '+id+' ('+name+', '+arch+') has none. Use --experts int8':
      'No int8 kernel path for '+id);
    // A worker reads only the entry of its own card. The others name a missing device.
    if(!/^Vulkan(0|[1-9]\d*)$/.test(id)||Number(id.slice(6))>=65535) throw Error('Invalid Vulkan device ordinal');
    const ordinal=Number(id.slice(6)),slots=Array(ordinal+1).fill(65535);
    slots[ordinal]=index;
    return {id,backend,...(library&&{library}),path,experts,arch,driver,index,pci,slots:slots.join(','),
      ...(backend==='hip'&&native[0].nanoExpertSplit===true&&{nanoExpertSplit:true}),
      ...(backend!=='metal'&&experts==='int8'&&native[0].expertPoolV1===true&&
        {expertPoolV1:true,expertAdmissionV2:native[0].expertAdmissionV2===true})};
  });
}

// Everything a launch and a report need, for every local GPU of a site.
// Sites without a native card run no extra program.
export async function resolveWorkers(config,vulkan,{inventory=nativeInventory,files=nativeFiles}={}) {
  const choice=siteChoice(config);
  if(choice.every(w=>w.backend==='vulkan')) return choice;
  const listed=await vulkan(),workers=matchNative(choice,listed,await inventory()),hashes={};
  for(const w of workers) if(isNative(w)) {
    const gpu=listed.find(g=>g.id===w.id);
    checkNative(gpu,w);
    // For the self-test on this site. workerSummary keeps them out of messages.
    Object.assign(w,{name:gpu.name,pciId:gpu.pciId,driverVersion:gpu.driverVersion});
  }
  const file=w=>w.library??w.backend;
  for(const w of workers) if(isNative(w)) hashes[file(w)]??=await files(file(w));
  return workers.map(w=>isNative(w)?{...w,sha256:hashes[file(w)]}:w);
}

// Runs the check program with a time limit.
export async function runCheck(args,{bin=gpuBin(),platform=process.platform,run=promisify(execFile),timeout=600000,signal}={}) {
  signal?.throwIfAborted();
  let timer;
  // A driver that hangs can also keep a killed process from ending. Never wait for that.
  const late=new Promise((_,reject)=>{timer=setTimeout(()=>reject(Object.assign(Error('no result after '+timeout/1000+' s'),{killed:true})),timeout+2000);});
  try {
    const {stdout}=await Promise.race([late,run(join(bin,checkProgram(platform)),args,
      {windowsHide:true,timeout,killSignal:'SIGKILL',maxBuffer:16*2**20,env:nativeEnvironment(),signal})]);
    signal?.throwIfAborted();
    return stdout;
  } finally {clearTimeout(timer);}
}

// The launch, placement probe and its cache must agree on the kernel policy.
function kernelOptions(backend,source=process.env) {
  return backend==='metal'&&source.MOENET_GPU_FIXED_PATH!=='1'?'kernels=measure':'';
}

// Time one card with the self-test's generated blocks. They take less than 2 GB.
export async function layerTime({backend,path,index},options) {
  const kernels=kernelOptions(backend);
  const stdout=await runCheck(['--backend',backend,'--path',path,'--device',String(index),'--layer-time',
    ...(kernels?['--options',kernels]:[])],options);
  const {kind,ms8,ms16}=JSON.parse(stdout||'{}');
  if(kind!=='moenet-layer-time-v1'||![ms8,ms16].every(x=>Number.isFinite(x)&&x>0)) throw Error('Invalid layer time');
  return {ms8,ms16};
}

// Compare complete native sites in the same units, even when every GPU
// on a host is identical. Vulkan does not support the native checker.
const validTime=t=>[t?.ms8,t?.ms16].every(x=>Number.isFinite(x)&&x>0&&x<=600000);
export async function measuredLayers(workers,saved={},time=layerTime) {
  if(!workers.length||!workers.every(isNative)) return undefined;
  const times={},parts=[];
  for(const w of workers) {
    const kernels=kernelOptions(w.backend);
    const key=[w.sha256.library,w.arch,w.driver,...(w.driverVersion?[w.driverVersion]:[]),w.path,...(kernels?[kernels]:[]),w.pci].join(' ');
    const cached=saved?.[key];
    const value=validTime(cached)?cached:await time(w);
    if(!validTime(value)) throw Error('Invalid layer time for '+w.id);
    const {ms8,ms16}=times[key]=value;
    parts.push(w.id+'='+ms8+':'+ms16);
  }
  return {times,value:parts.join(',')};
}

export const isNative=worker=>worker?.backend==='native'||backends.includes(worker?.backend);

// The public part, sent to the coordinator and written into reports.
export function workerSummary({id,backend,path,experts,arch,driver,sha256,tested,expertPoolV1}) {
  return backend==='vulkan'?{id,backend,...(tested&&{tested})}:{id,backend,path,experts,arch,driver,sha256,...(tested&&{tested}),
    ...(expertPoolV1===true&&experts==='int8'&&backend!=='metal'&&{expertPoolV1:true})};
}

const testedWords={known:'known card',here:'self-tested here'};
export function workerLabel({id,backend,path,experts,arch,sha256,tested}) {
  return id+' '+(backend==='vulkan'?'Vulkan worker':
    'native '+backend+' worker ('+arch+', path '+path+', '+experts+' expert inputs, library SHA-256 '+sha256.library+')')+(tested?', '+testedWords[tested]:'');
}

// Older workers announce nothing. Accept only the known fields of newer ones.
export function peerWorkers(value,devices,profile) {
  if(value===undefined) return devices.map(id=>({id,backend:'unreported'}));
  const word=s=>typeof s==='string'&&/^[\x20-\x7e]{1,64}$/.test(s);
  const hash=s=>typeof s==='string'&&/^[a-f0-9]{64}$/.test(s);
  if(!Array.isArray(value)||value.length!==devices.length) throw Error('Invalid GPU worker list');
  const workers=value.map((w,i)=>{
    if(w?.id!==devices[i]) throw Error('Wrong GPU worker order');
    const tested=typeof w.tested==='string'&&Object.hasOwn(testedWords,w.tested)?w.tested:undefined;
    if(w.backend==='vulkan') return workerSummary({...w,tested});
    if(!backends.includes(w.backend)||!word(w.path)||!['int8','nvfp4'].includes(w.experts)||!word(w.arch)||
       (w.backend==='metal'&&(w.experts!=='int8'||!['baseline','simd','matrix'].includes(w.path)))||
       (w.driver!==''&&!word(w.driver))||!hash(w.sha256?.worker)||!hash(w.sha256?.library)) throw Error('Invalid native GPU worker');
    return workerSummary({...w,sha256:{worker:w.sha256.worker,library:w.sha256.library},
      tested});
  });
  return checkedWorkers(workers,profile);
}

// The launcher sets every variable, so the worker never chooses on its own. The one exception: on Macs it times the paths
// after loading if they passed the bitwise agreement check.
// MOENET_GPU_FIXED_PATH=1 keeps the named path for every batch.
export function nativeVariables({backend,path,slots},source=process.env) {
  const kernels=kernelOptions(backend,source);
  return {MNB_BACKEND:backend,MNB_PATH:path,MNB_DEVICE:slots,
    ...(kernels&&{MNB_OPTIONS:kernels})};
}

// The worker names what it opened before it loads weights.
export function confirmNative(line,device,{backend,path,index}) {
  if(!line?.startsWith('MOENET_GPU_DEVICE '+device+' ')||!line.endsWith(' (native '+backend+' '+index+', path '+path+')'))
    throw Error('The worker did not confirm native '+backend+' device '+index+' with path '+path+(line?'. It reported: '+line:''));
}
