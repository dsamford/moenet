import {after} from 'node:test';
import fs from 'node:fs/promises';
import {syncBuiltinESMExports} from 'node:module';

// On NTFS truncate() can allocate the full 51.5 GB per pretend cache.
// Use real empty files for all existence and unlink checks. Override only
// their advertised sizes in these mocked GPU sessions, never real GGUF I/O.
const pretend=new Map();
const actual={stat:fs.stat,lstat:fs.lstat};
for(const [name,fn] of Object.entries(actual)) fs[name]=async (path,...args)=>{
  const info=await fn(path,...args);
  if(info.size===0&&info.isFile()&&pretend.has(path)) info.size=pretend.get(path);
  return info;
};
syncBuiltinESMExports();
after(()=>{Object.assign(fs,actual);syncBuiltinESMExports();});
export async function placeholder(path,bytes) {
  await fs.writeFile(path,'');
  pretend.set(path,bytes);
}
