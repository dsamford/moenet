// Only local release pins enter this helper. Read all existing assignments
// before any downloads so a conflict never silently replaces user data.
import {randomUUID} from 'node:crypto';
import {link,lstat,mkdir,open,statfs,unlink} from 'node:fs/promises';
import {join} from 'node:path';
import {checkFile,writeAll} from './split.mjs';

async function cached(file,pin,buffer,signal) {
  let st;
  try {st=await lstat(file);}
  catch(e) {if(e.code==='ENOENT') return false;throw e;}
  if(!st.isFile()) throw Error('Expected a regular cache file for '+pin.file);
  await checkFile(file,pin.bytes,pin.sha256,buffer,signal);
  return true;
}

// Commit by hard link only after rereading the complete file. If another
// worker wins, verify its file too. A cancelled or failed write removes only
// the temporary sibling that this invocation created.
async function publish(dir,pin,produce,buffer,signal) {
  signal?.throwIfAborted();
  const dest=join(dir,pin.file),tmp=dest+'.partial-'+randomUUID();
  const fd=await open(tmp,'wx',0o600);
  try {
    let written=0;
    try {
      await produce(pin,async b=>{
        signal?.throwIfAborted();
        written+=b.length;
        if(written>pin.bytes) throw Error('Flash file exceeds pinned size');
        await writeAll(fd,b);
      });
      await fd.sync();
    } finally {await fd.close();}
    await checkFile(tmp,pin.bytes,pin.sha256,buffer,signal);
    signal?.throwIfAborted();
    try {await link(tmp,dest);}
    catch(e) {
      if(e.code!=='EEXIST'||!await cached(dest,pin,buffer,signal)) throw e;
    }
  } finally {await unlink(tmp);}
}

export async function populateFlashCache(dir,pins,produce,signal) {
  signal?.throwIfAborted();
  if(typeof dir!=='string'||!dir) throw Error('A local Flash cache directory is required');
  await mkdir(dir,{recursive:true,mode:0o700});
  if(!(await lstat(dir)).isDirectory()) throw Error('Expected a local Flash cache directory');
  const buffer=Buffer.allocUnsafe(4*1024**2),missing=[];
  let needed=0;
  for(const pin of pins) {
    if(!/^(?:flash-layout\.json|MISTRAL-LICENSE\.md|flash-layer-\d\d\.gguf)$/.test(pin.file))
      throw Error('Invalid Flash cache filename');
    if(!await cached(join(dir,pin.file),pin,buffer,signal)) {
      missing.push(pin);
      needed+=pin.bytes;
    }
  }
  if(needed) {
    const fs=await statfs(dir);
    if(fs.bavail*fs.bsize<needed+64*1024**2) throw Error('Insufficient space for assigned Flash files');
    for(const pin of missing) await publish(dir,pin,produce,buffer,signal);
  }
  signal?.throwIfAborted();
  return missing;
}
