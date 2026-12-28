// Read only the safetensors headers of the four already-provisioned Nano files.
import { openSync, closeSync, fstatSync, readSync } from 'node:fs';
import { join } from 'node:path';
const dir = process.argv[2];
if (!dir) throw new Error('Supply a local directory containing the four Nano safetensors files.');
const totals={routed:0,mtp:0,vision:0,remainingText:0};
function read(fd, start, size) {
  const buf=Buffer.alloc(size);
  let done=0;
  while(done<size) {
    const n=readSync(fd,buf,done,size-done,start+done);
    if(!n) throw new Error('Short read');
    done+=n;
  }
  return buf;
}
for(let i=1;i<=4;i++) {
  const fd=openSync(join(dir,'consolidated-0000'+i+'-of-00004.safetensors'),'r');
  try {
    const length=Number(read(fd,0,8).readBigUInt64LE());
    const payload=fstatSync(fd).size-length-8;
    if(length<2 || length>100000000 || payload<0) throw new Error('Unexpected header size');
    const header=JSON.parse(read(fd,8,length).toString('utf8'));
    let cursor=0;
    const rows=Object.entries(header).filter(([k])=>k!=='__metadata__');
    rows.sort((a,b)=>a[1].data_offsets[0]-b[1].data_offsets[0]);
    for(const [name,v] of rows){
      const [lo,hi]=v.data_offsets;
      if(lo!==cursor || !Number.isSafeInteger(hi) || hi<lo || hi>payload) throw new Error('Unexpected offsets');
      const key=/^layers\.\d+\.experts\./.test(name) ? 'routed'
        : /^mtp/.test(name) ? 'mtp'
        : /^(vision_encoder|vision_language_adapter|patch_merger|pre_mm_projector_norm)/.test(name) ? 'vision'
        : 'remainingText';
      totals[key]+=hi-lo;
      cursor=hi;
    }
    if(cursor!==payload) throw new Error('Unaccounted payload');
  } finally { closeSync(fd); }
}
console.log(JSON.stringify({...totals,totalBytes:Object.values(totals).reduce((a,b)=>a+b,0)},null,2));
