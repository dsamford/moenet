// `moenet model`: describe a fine-tune of a pinned Nano model in one small file,
// and approve such a description on this machine. An approval names the SHA-256
// of the whole description, so any later change makes it another model.
import {createHash,randomBytes} from 'node:crypto';
import {existsSync} from 'node:fs';
import {link,mkdir,open,readdir,rename,stat,unlink,writeFile} from 'node:fs/promises';
import {basename,dirname,join,resolve} from 'node:path';
import {createInterface} from 'node:readline/promises';
import {parseArgs} from 'node:util';
import {pathToFileURL} from 'node:url';
import {customModels,forgetCustomModels,gpuModel} from '../runtime/wan/gpu-model.mjs';
import {approveModel,customBases,customEntries,customFiles,manifestName,manifestText,maxManifest,parseManifest} from '../runtime/wan/custom-model.mjs';
import {ggufPrints} from '../runtime/wan/gguf-prints.mjs';
import {checkGguf,checkValues,readGguf} from '../runtime/wan/gguf-check.mjs';
import {layerFile,licenseName} from '../runtime/wan/layer-files.mjs';
import {parseHeader} from '../runtime/wan/split.mjs';
import {licenseHash} from '../runtime/wan/gpu-transfer.mjs';
import {copyLayer,layerRows,room} from './gpu-layers.mjs';

export const modelHelp=[
  '  model make DIR --name NAME --made TEXT --calibrated TEXT [--base mxfp4|mxfp4-q8] [--from MODEL.gguf]',
  '              describes a fine-tune of Nano in moenet-model.json. DIR holds spine.gguf, layer-01.gguf to layer-28.gguf, tail.gguf, the license and optionally mtp.gguf.',
  '              --from first splits one MXFP4 GGUF into those files. The two texts say how the weights were made and how they were calibrated. Everyone reads them before approval.',
  '  model approve DIR|FILE   shows a description and allows that model on this machine after you type the start of its digest. Each owner does this once.',
  '  model show DIR|FILE | model check DIR (reads every file) | model list | model remove DIGEST',
  '  Then use --profile DIGEST on both sites, and fetch --model DIGEST. The first 8 or more characters are enough. model accepts --state DIR.'
].join('\n');

const gb=n=>(n/1e9).toFixed(1)+' GB';
const approvals=state=>join(state,'models');
export const modelLabel=({name,base,id})=>'custom model '+name+' (fine-tune of '+base+', SHA-256 '+id+')';

async function small(path) {
  const handle=await open(path,'r');
  try {
    const {size}=await handle.stat();
    if(size>maxManifest) throw Error('Not a model manifest: '+path);
    const data=Buffer.alloc(size);
    for(let i=0;i<size;) {
      const {bytesRead}=await handle.read(data,i,size-i,i);
      if(!bytesRead) throw Error('Truncated '+path);
      i+=bytesRead;
    }
    return data;
  } finally {await handle.close();}
}
const manifestPath=async path=>(await stat(path)).isDirectory()?join(path,manifestName):path;
const describedBy=async path=>small(await manifestPath(resolve(path)));

// What this machine's operator approved. A record that no longer has the digest
// in its name was changed behind Moenet's back.
export async function loadApproved(state) {
  const dir=approvals(state),texts=[];
  if(existsSync(dir)) for(const name of (await readdir(dir)).sort()) {
    if(!/^[a-f0-9]{64}\.json$/.test(name)) continue;
    const raw=await small(join(dir,name));
    if(createHash('sha256').update(raw).digest('hex')!==name.slice(0,64)) throw Error('The approval '+name+' in '+dir+' was changed. Delete it and approve the model again');
    texts.push(raw);
  }
  return texts.map(approveModel);
}

export function describeModel(model) {
  const indent=text=>text.split('\n').map(line=>'    '+line).join('\n');
  const own=customEntries(model).reduce((n,e)=>n+e.bytes,0);
  return ['Custom model '+model.name,'  Fine-tune of '+model.base+', same architecture, tokenizer, tensor shapes and number formats',
    '  '+gb(own)+' in '+customEntries(model).length+' files. MTP draft head: '+(model.ownHead?'its own':'that of '+model.base),
    '  License: that of '+model.base+', '+licenseName,
    '  The maker says the following. Nobody else can verify it.','  How the weights were made',indent(model.made),'  How they were calibrated',indent(model.calibrated),
    '  SHA-256 '+model.id].join('\n');
}

async function eachFile(dir,entries,job,log) {
  for(const entry of entries) {
    const handle=await open(join(dir,entry.file),'r').catch(cause=>{throw Error('Missing '+entry.file+' in '+dir,{cause});});
    try {await job(entry,handle,(await handle.stat()).size);}
    finally {await handle.close();}
    log('OK '+entry.file);
  }
}
async function hashOf(handle,size) {
  const hash=createHash('sha256'),buffer=Buffer.allocUnsafe(8*1024**2);
  for(let at=0;at<size;) {
    const {bytesRead}=await handle.read(buffer,0,Math.min(buffer.length,size-at),at);
    if(!bytesRead) throw Error('File became shorter');
    hash.update(buffer.subarray(0,bytesRead));
    at+=bytesRead;
  }
  return hash.digest('hex');
}
async function checkLicense(dir) {
  if(!existsSync(join(dir,licenseName))||createHash('sha256').update(await small(join(dir,licenseName))).digest('hex')!==licenseHash)
    throw Error('A fine-tune carries the license of its base. Put the unchanged '+licenseName+' into '+dir);
}

// One complete GGUF into the files that sessions use. Tensors are copied
// unchanged, and nothing that exists is replaced.
export async function splitCustom(from,dir,log=()=>{}) {
  await mkdir(dir,{recursive:true});
  const source=await open(from,'r');
  try {
    const {size}=await source.stat();
    await readGguf(source,size); // The strict reader first.
    const src=parseHeader(source.fd,size);
    const plans=Array.from({length:28},(_,i)=>[layerFile(i),layerRows(src,i)]),inside=new Set(plans.flatMap(([,rows])=>rows));
    plans.unshift([customFiles.spine,src.tensors.filter(t=>!inside.has(t))]);
    plans.push([customFiles.tail,src.tensors.filter(t=>/^(?:blk\.(?:38|39)\.|(?:hc_head_read|output_norm)\.weight$)/.test(t.name))]);
    for(const [name] of plans) if(existsSync(join(dir,name))) throw Error(name+' is already in '+dir+'. Use an empty folder with --from');
    await room(dir,plans.reduce((n,[,rows])=>n+src.base+rows.reduce((m,t)=>m+t.span,0),0),log);
    for(const [name,rows] of plans) {
      const temp=join(dir,name+'.'+randomBytes(8).toString('hex')+'.partial'),handle=await open(temp,'wx');
      try {
        try {await copyLayer(source,src,rows,handle);await handle.sync();}
        finally {await handle.close();}
        await link(temp,join(dir,name));
      } finally {await unlink(temp);}
      log('Wrote '+name);
    }
  } finally {await source.close();}
  const license=join(dirname(from),licenseName);
  if(!existsSync(join(dir,licenseName))&&existsSync(license)) await writeFile(join(dir,licenseName),await small(license),{flag:'wx'});
}

export async function makeModel({dir,name,made,calibrated,base},log=()=>{}) {
  const entry=(file,print)=>({file,print});
  if(base!==undefined&&!customBases.includes(base)) throw Error('Expected --base '+customBases.join(' or '));
  await checkLicense(dir);
  if(!base) {
    const handle=await open(join(dir,customFiles.spine),'r').catch(cause=>{throw Error('Missing '+customFiles.spine+' in '+dir,{cause});});
    try {
      const {directory}=await readGguf(handle,(await handle.stat()).size);
      base=customBases.find(id=>ggufPrints[id].spine.directory===directory);
    } finally {await handle.close();}
    if(!base) throw Error('spine.gguf has other tensors, shapes or types than every supported base ('+customBases.join(', ')+')');
    log('Base '+base);
  }
  const p=ggufPrints[base],found={},manifest={kind:'moenet-model-v1',name,base,baseSha256:gpuModel(base).sha256,made,calibrated};
  // Refuse a missing text before reading fifty gigabytes.
  const blank=({payload})=>({bytes:payload+1,sha256:'0'.repeat(64)});
  manifestText({...manifest,spine:blank(p.spine),tail:blank(p.tail),layers:p.layers.map(blank)});
  const ownHead=existsSync(join(dir,customFiles.mtp));
  await eachFile(dir,[entry(customFiles.spine,p.spine),...(ownHead?[entry(customFiles.mtp,p.mtp)]:[]),...p.layers.map((l,i)=>entry(layerFile(i),l)),entry(customFiles.tail,p.tail)],
    async({file,print},handle,size)=>{
      await checkValues(handle,await checkGguf(handle,size,print,file),file);
      found[file]={bytes:size,sha256:await hashOf(handle,size)};
    },log);
  const text=manifestText({...manifest,spine:found[customFiles.spine],...(ownHead&&{mtp:found[customFiles.mtp]}),tail:found[customFiles.tail],layers:p.layers.map((_,i)=>found[layerFile(i)])});
  const path=join(dir,manifestName);
  if(!existsSync(path)) await writeFile(path,text,{flag:'wx'});
  else if((await small(path)).toString('utf8')!==text) throw Error('Another '+manifestName+' is already in '+dir+'. Move it away first');
  return parseManifest(text);
}

export async function checkModel(dir,log=()=>{}) {
  const model=parseManifest(await describedBy(dir)),missing=[];
  await checkLicense(dir);
  const here=customEntries(model).filter(e=>existsSync(join(dir,e.file))||void missing.push(e.file));
  await eachFile(dir,here,async({file,bytes,sha256,print},handle,size)=>{
    if(size!==bytes||await hashOf(handle,size)!==sha256) throw Error('Wrong checksum for '+file);
    await checkValues(handle,await checkGguf(handle,size,print,file),file);
  },log);
  return {model,missing};
}

export async function approve({path,state,digest,ask},log=console.log) {
  const raw=await describedBy(path),model=parseManifest(raw);
  log(describeModel(model));
  if(digest!==undefined) {
    if(String(digest).toLowerCase()!==model.id) throw Error('--digest needs the whole SHA-256 of this model');
  } else {
    log('Compare this SHA-256 with its maker over a channel that you trust.');
    if((await ask('To allow this model on this machine, type its first 8 characters: ')).trim().toLowerCase()!==model.id.slice(0,8)) throw Error('Not approved');
  }
  const dir=approvals(state),file=join(dir,model.id+'.json'),temp=file+'.'+randomBytes(8).toString('hex')+'.tmp';
  await mkdir(dir,{recursive:true,mode:0o700});
  // The bytes that were shown, not whatever the folder holds by now.
  await writeFile(temp,raw,{mode:0o600,flag:'wx'});
  await rename(temp,file);
  log('Approved. Use --profile '+model.id);
  return model;
}

async function prompt(question) {
  if(!process.stdin.isTTY) throw Error('Approval needs a terminal, or --digest with the whole SHA-256');
  const lines=createInterface({input:process.stdin,output:process.stdout});
  try {return await lines.question(question);}
  finally {lines.close();}
}

export async function modelMain([command,...args],log=console.log) {
  if(!command||command==='--help'||args.includes('--help')) return log('Usage\n'+modelHelp);
  const allowed={make:['name','made','calibrated','base','from'],approve:['digest','state'],list:['state'],remove:['state'],show:[],check:[],print:[]};
  if(!Object.hasOwn(allowed,command)) throw Error('Usage\n'+modelHelp);
  const {values:v,positionals}=parseArgs({args,allowPositionals:true,options:Object.fromEntries(allowed[command].map(k=>[k,{type:'string'}]))});
  if(command==='print') {
    for(const path of positionals) {
      const handle=await open(path,'r');
      try {
        const {metadata,directory,payload}=await readGguf(handle,(await handle.stat()).size);
        log(basename(path)+' '+metadata+' '+directory+' '+payload);
      } finally {await handle.close();}
    }
    return;
  }
  if(positionals.length!==Number(command!=='list')) throw Error('Usage\n'+modelHelp);
  const target=positionals[0];
  if(command==='make') {
    const dir=resolve(target);
    if(!v.name||!v.made||!v.calibrated) throw Error('model make needs --name, --made and --calibrated');
    if(v.from) await splitCustom(resolve(v.from),dir,log);
    log(describeModel(await makeModel({dir,name:v.name,made:v.made,calibrated:v.calibrated,base:v.base},log)));
    return log('Wrote '+join(dir,manifestName)+'. Give this small file and the SHA-256 to the other owners. Each runs model approve once, you too');
  }
  if(command==='show') return log(describeModel(parseManifest(await describedBy(target))));
  if(command==='check') {
    const {model,missing}=await checkModel(resolve(target),log);
    return log('Every file that is here belongs to '+model.name+(missing.length?'. Missing: '+missing.join(', '):''));
  }
  // Loaded here because the registration itself reads the approvals.
  const {defaultState,privateDir}=await import('./gpu-registration.mjs');
  const state=resolve(v.state??defaultState);
  await privateDir(state);
  if(command==='approve') return void await approve({path:target,state,digest:v.digest,ask:prompt},log);
  await loadApproved(state);
  if(command==='list') return log(customModels().map(m=>m.id+'  '+m.name+', fine-tune of '+m.base).join('\n')||'No approved custom models');
  const found=customModels().filter(m=>/^[a-f0-9]{8,64}$/i.test(target)&&m.id.startsWith(target.toLowerCase()));
  if(found.length!==1) throw Error('Name one approved model by its digest. model list shows them');
  await unlink(join(approvals(state),found[0].id+'.json'));
  forgetCustomModels();
  log('Removed the approval of '+found[0].name+'. A server or worker that runs now keeps it until it stops. Model files stay');
}

if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href)
  modelMain(process.argv.slice(2)).catch(e=>{console.error(e.message);process.exitCode=1;});
