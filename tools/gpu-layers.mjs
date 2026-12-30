// Split the four segment files of a profile into one file per routed layer,
// verify such a set, or fetch parts of it from an address that you choose.
// Tensor bytes and metadata are copied unchanged. Every result must match the
// hash pinned in the source, so all platforms produce the same files.
import {createHash,randomBytes} from 'node:crypto';
import {copyFile,link,lstat,mkdir,open,readFile,readdir,statfs,unlink} from 'node:fs/promises';
import {constants,existsSync} from 'node:fs';
import {join,resolve} from 'node:path';
import {parseArgs} from 'node:util';
import {pathToFileURL} from 'node:url';
import {gpuModel} from '../runtime/wan/gpu-model.mjs';
import {routed} from '../runtime/wan/network.mjs';
import {checkFile,outputHeader,parseHeader,writeAll} from '../runtime/wan/split.mjs';
import {prepareGpuTail,publishSmall,transferDirectory,transferFile} from '../runtime/wan/gpu-transfer.mjs';
import {indexFile,indexText,layerBlocks,layerFile,layerIndex,licenseName,parseLayers,segmentOf} from '../runtime/wan/layer-files.mjs';

const chunkBytes=8*1024**2;
const gib=n=>(n/2**30).toFixed(1)+' GiB';
const everyLayer=routed.map((_,i)=>i);
const exact=(path,bytes,sha256)=>checkFile(path,bytes,sha256,Buffer.allocUnsafe(chunkBytes));

async function present(path,bytes,sha256) {
  if(!existsSync(path)) return false;
  const st=await lstat(path);
  if(!st.isFile()||st.size!==bytes) throw Error('Unexpected existing file '+path+'. Move it away first');
  await exact(path,bytes,sha256);
  return true;
}

export async function room(dir,needed,log) {
  const fs=await statfs(dir),free=fs.bsize*fs.bavail;
  log('Disk space needed: '+gib(needed)+' ('+needed+' bytes), free: '+gib(free));
  if(free<needed) throw Error('Insufficient disk space: '+(needed-free)+' bytes short');
}

// Order inside a file follows the source. Reads one tensor span at a time.
export function layerRows(src,part) {
  const blocks=new Set(layerBlocks(part));
  const rows=src.tensors.filter(t=>blocks.has(Number(/^blk\.(\d+)\./.exec(t.name)?.[1])));
  for(const b of blocks) {
    const names=rows.filter(t=>t.name.startsWith('blk.'+b+'.')).map(t=>t.name);
    const experts=names.filter(n=>/\.ffn_(up|down)_exps\.weight$/.test(n)).length;
    if(!names.length||experts!==(routed.includes(b)?2:0)) throw Error('Incomplete block '+b+' in the source file');
  }
  return rows;
}

export async function copyLayer(source,src,rows,handle) {
  const hash=createHash('sha256'),head=outputHeader(src,rows),buffer=Buffer.allocUnsafe(chunkBytes);
  let bytes=head.length;
  hash.update(head);
  if(handle) await writeAll(handle,head);
  for(const row of rows) for(let i=0;i<row.span;) {
    const {bytesRead}=await source.read(buffer,0,Math.min(chunkBytes,row.span-i),src.base+row.offset+i);
    if(!bytesRead) throw Error('Truncated source at '+row.name);
    const chunk=buffer.subarray(0,bytesRead);
    hash.update(chunk);
    if(handle) await writeAll(handle,chunk);
    i+=bytesRead;
    bytes+=bytesRead;
  }
  return [bytes,hash.digest('hex')];
}

// Publish under the final name only after the stored bytes match the pin.
export async function publish(path,bytes,sha256,fill) {
  const temp=path+'.'+randomBytes(8).toString('hex')+'.partial';
  const handle=await open(temp,'wx',0o600);
  try {
    try {await fill(handle);await handle.sync();}
    finally {await handle.close();}
    await exact(temp,bytes,sha256);
    await link(temp,path);
  } finally {await unlink(temp);}
}

// A rerun checks the finished files and continues with the missing ones. The
// source files stay untouched.
export async function splitLayers({profile,from,dir=from,pins,sources,log=()=>{}}) {
  const model=gpuModel(profile);
  sources??=model.files.slice(1);
  const print=pins==='print';
  pins=print?undefined:pins??layerIndex(profile).layers.map(l=>[l.bytes,l.sha256]);
  if(!print) {
    await mkdir(dir,{recursive:true});
    // Leftovers of an interrupted run. Only this command uses these names.
    for(const f of await readdir(dir)) if(/^layer-\d\d\.gguf\.[0-9a-f]{16}\.partial$/.test(f)) {
      await unlink(join(dir,f));
      log('Removed '+f);
    }
  }
  const missing=[];
  for(const part of everyLayer) if(print||!await present(join(dir,layerFile(part)),...pins[part])) missing.push(part);
  if(!print) await room(dir,missing.reduce((n,p)=>n+pins[p][0],0),log);
  const found=[];
  for(const segment of new Set(missing.map(segmentOf))) {
    const name='segment-'+segment+'.gguf',path=join(from,name);
    log('Checking '+name);
    await exact(path,...sources[segment]);
    const source=await open(path,'r');
    try {
      const src=parseHeader(source.fd,sources[segment][0]);
      const parts=everyLayer.filter(p=>segmentOf(p)===segment),plans=parts.map(p=>layerRows(src,p));
      if(new Set(plans.flat()).size!==src.tensors.length||plans.flat().length!==src.tensors.length)
        throw Error('The layers of '+name+' do not cover its tensors exactly once');
      for(const [i,part] of parts.entries()) {
        if(!missing.includes(part)) continue;
        const file=layerFile(part);
        if(print) {found.push(await copyLayer(source,src,plans[i]));log(file+' '+found.at(-1).join(' '));continue;}
        const [bytes,sha256]=pins[part];
        await publish(join(dir,file),bytes,sha256,async handle=>{
          const [n,digest]=await copyLayer(source,src,plans[i],handle);
          if(n!==bytes||digest!==sha256) throw Error('Unexpected contents for '+file);
        });
        log('Wrote '+file+' (blocks '+layerBlocks(part).join(', ')+')');
      }
    } finally {await source.close();}
  }
  return print?found:{written:missing.map(layerFile)};
}

// The rest of a complete set: spine, tail, license and the index.
async function complete(profile,from,dir,log) {
  const index=layerIndex(profile);
  const copy=async(name)=>{
    if(from===dir||existsSync(join(dir,name))||!existsSync(join(from,name))) return;
    try {await link(join(from,name),join(dir,name));}
    catch {
      const temp=join(dir,name+'.'+randomBytes(8).toString('hex')+'.copy');
      await copyFile(join(from,name),temp,constants.COPYFILE_EXCL);
      try {await link(temp,join(dir,name));}
      finally {await unlink(temp);}
    }
    log('Added '+name);
  };
  for(const name of [index.license,index.spine,index.tail?.file].filter(Boolean)) await copy(name);
  if(index.tail&&existsSync(join(dir,index.spine))) await prepareGpuTail(dir,profile);
  await writeIndex(profile,dir);
}

export async function writeIndex(profile,dir) {
  const name=indexFile(profile),path=join(dir,name),text=indexText(profile);
  if(!existsSync(path)) await publishSmall(path,text);
  else if(await readFile(path,'utf8')!==text) throw Error('Wrong '+name+' in '+dir+'. Remove it or use another folder');
}

export async function verifyLayers({profile,dir,parts=everyLayer,index=layerIndex(profile),log=()=>{}}) {
  const path=join(dir,indexFile(profile));
  if(existsSync(path)&&await readFile(path,'utf8')!==indexText(profile)) throw Error('Wrong '+indexFile(profile));
  const files=[...parts.map(p=>index.layers[p]),...(index.tail&&existsSync(join(dir,index.tail.file))?[index.tail]:[])];
  for(const {file,bytes,sha256} of files) {
    if(!existsSync(join(dir,file))) throw Error('Missing '+file);
    await exact(join(dir,file),bytes,sha256);
    log('OK '+file);
  }
  return files.length;
}

// Optional. The address only supplies bytes, never names or hashes.
export async function fetchLayers({profile,dir,url,parts=everyLayer,index=layerIndex(profile),log=()=>{},request=fetch}) {
  const base=new URL(url.endsWith('/')?url:url+'/');
  if(base.protocol!=='https:'||base.username||base.password) throw Error('Expected an https address without credentials');
  dir=await transferDirectory(dir,true);
  const missing=[];
  for(const f of [...parts.map(p=>index.layers[p]),...(index.tail?[index.tail]:[])])
    if(!await present(join(dir,f.file),f.bytes,f.sha256)) missing.push(f);
  const partial=async f=>(await lstat(join(dir,f.file+'.partial')).catch(()=>({size:0}))).size;
  let needed=0;
  for(const f of missing) needed+=f.bytes-Math.min(f.bytes,await partial(f));
  await room(dir,needed,log);
  for(const {file,bytes,sha256} of missing) {
    const temp=join(dir,file+'.partial'),{handle,size}=await transferFile(temp,true);
    try {
      let at=size;
      if(at>bytes) {await handle.truncate(0);at=0;}
      if(at<bytes) {
        const reply=await request(new URL(file,base),{headers:at?{range:'bytes='+at+'-'}:{}});
        if(at&&reply.status===200) {await handle.truncate(0);at=0;}
        else if(reply.status!==(at?206:200)||(at&&!reply.headers.get('content-range')?.startsWith('bytes '+at+'-')))
          throw Error('Download of '+file+' failed with status '+reply.status);
        for await(const chunk of reply.body) {
          if(at+chunk.length>bytes) throw Error('Too many bytes for '+file);
          await writeAll(handle,chunk,at);
          at+=chunk.length;
        }
      }
      if(at!==bytes) throw Error('Incomplete download of '+file+'. Run the command again to continue');
      await handle.sync();
    } finally {await handle.close();}
    try {await exact(temp,bytes,sha256);}
    catch(e) {await unlink(temp);throw e;}
    await link(temp,join(dir,file));
    await unlink(temp);
    log('Fetched '+file);
  }
  if(index===layerIndex(profile)) await writeIndex(profile,dir);
  return missing.length;
}

export const layerHelp=[
  '  layers split --profile iq2|mxfp4|mxfp4-q8 --from DIR [--dir DIR]   writes layer-01.gguf to layer-28.gguf from the four segment files',
  '  layers verify --profile NAME --dir DIR [--layers 8-28]             checks the files against the pinned hashes',
  '  layers fetch --profile NAME --dir DIR --url https://... [--layers 8-28]   optional download, always checked against the pinned hashes'
].join('\n');

export async function layersMain([command,...args],log=console.log) {
  if(command==='--help'||args.includes('--help')) return log('Usage\n'+layerHelp);
  const {values:v}=parseArgs({args,options:Object.fromEntries(['profile','from','dir','layers','url'].map(k=>[k,{type:'string'}])
    .concat([['print',{type:'boolean'}]]))});
  if(!['split','verify','fetch'].includes(command)||!v.profile) throw Error('Usage\n'+layerHelp);
  const {profile}=v,parts=v.layers===undefined?undefined:parseLayers(v.layers);
  const dir=v.dir===undefined?undefined:resolve(v.dir);
  if(command==='split') {
    if(!v.from||parts||v.url) throw Error('Usage\n'+layerHelp);
    const from=resolve(v.from),to=dir??from;
    if(v.print) return log(JSON.stringify(await splitLayers({profile,from,pins:'print',log:console.error})));
    const {written}=await splitLayers({profile,from,dir:to,log});
    await complete(profile,from,to,log);
    return log('Complete. '+written.length+' new files in '+to);
  }
  if(!dir||v.from||(command==='fetch')!==(v.url!==undefined)) throw Error('Usage\n'+layerHelp);
  if(command==='verify') return log('Verified '+await verifyLayers({profile,dir,parts,log})+' files');
  log('Fetched '+await fetchLayers({profile,dir,url:v.url,parts,log})+' files');
}

if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href)
  layersMain(process.argv.slice(2)).catch(e=>{console.error(e.message);process.exitCode=1;});
