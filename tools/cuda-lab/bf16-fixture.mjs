// Local kernel fixture only. Widen the public Q8_0 embeddings, retaining
// their quantization error. These are NOT the calibrated mxfp4-q8 weights.
import {createHash} from 'node:crypto';
import {mkdir,open,readFile,statfs,writeFile} from 'node:fs/promises';
import {isAbsolute,join,relative,resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {parseArgs} from 'node:util';
import {gpuModel} from '../../runtime/wan/gpu-model.mjs';
import {checkFile,outputHeader,parseHeader,writeAll} from '../../runtime/wan/split.mjs';

const kind='moenet-local-bf16-from-q8-v1',src=gpuModel('mxfp4'),wide=gpuModel('mxfp4-q8');
const files=['spine.gguf','mtp.gguf'],sizes=[wide.files[0][0],wide.head.bytes];
const blockCount=65536;

// Each Q8_0 block is a binary16 scale and 32 signed bytes. Cache the
// rounded BF16 row for each scale. The product fits FP32 exactly.
const tables=[];
function table(scale) {
  const e=(scale>>10)&31,m=scale&1023;
  if(e===31) throw Error('Non-finite Q8_0 embedding scale');
  const d=(scale&32768?-1:1)*(e?1024+m:m)*2**((e||1)-25);
  const row=new Uint16Array(256),f=new Float32Array(1),u=new Uint32Array(f.buffer);
  for(let i=0;i<256;i++) {
    f[0]=d*(i<128?i:i-256);
    row[i]=(u[0]+0x7fff+((u[0]>>>16)&1))>>>16;
  }
  return row;
}
export function expandQ8(input,output) {
  if(input.length%34||output.length!==input.length/34*64||output.byteOffset%2||
    new Uint8Array(new Uint16Array([1]).buffer)[0]!==1) throw Error('Invalid little-endian Q8_0 fixture block');
  const out=new Uint16Array(output.buffer,output.byteOffset,output.length/2);
  for(let i=0,j=0;i<input.length;i+=34) {
    const scale=input[i]|(input[i+1]<<8),values=tables[scale]??=table(scale);
    for(let k=i+2;k<i+34;k++) out[j++]=values[input[k]];
  }
}

async function convert(path,target,index,buffer) {
  const source=await open(path,'r');
  try {
    const {size}=await source.stat(),header=parseHeader(source.fd,size,{mtp:index===1});
    const t=header.tensors.find(x=>x.name==='token_embd.weight');
    if(!t||header.data.readUInt32LE(t.end-12)!==8||t.dims[0]!==3072||t.dims[1]!==262144||
      t.span!==3072*262144/32*34) throw Error('Expected the Nano Q8_0 token embedding');
    const rows=header.tensors.map(r=>r===t?{...t,span:t.span/34*64}:r);
    const meta=outputHeader(header,rows);
    meta.writeUInt32LE(30,t.end-12); // GGML_TYPE_BF16, same header and rank
    const out=await open(target,'wx',0o600),hash=createHash('sha256');
    const write=async chunk=>{hash.update(chunk);await writeAll(out,chunk);};
    try {
      await write(meta);
      const expanded=Buffer.allocUnsafe(64*blockCount);
      for(const tensor of header.tensors) for(let pos=0;pos<tensor.span;) {
        const n=Math.min(tensor.span-pos,buffer.length);
        for(let i=0;i<n;) {
          const {bytesRead}=await source.read(buffer,i,n-i,header.base+tensor.offset+pos+i);
          if(!bytesRead) throw Error('Truncated fixture source');
          i+=bytesRead;
        }
        const chunk=buffer.subarray(0,n);
        if(tensor===t) {
          const result=expanded.subarray(0,n/34*64);
          expandQ8(chunk,result);
          await write(result);
        } else await write(chunk);
        pos+=n;
      }
      await out.sync();
    } finally {await out.close();}
    const sha256=hash.digest('hex');
    await checkFile(target,sizes[index],sha256,buffer);
    return sha256;
  } finally {await source.close();}
}

export async function fixturePins(dir) {
  const manifest=JSON.parse(await readFile(join(dir,'fixture.json'),'utf8'));
  if(manifest.kind!==kind||manifest.profile!=='synthetic-bf16-from-mxfp4'||
     manifest.sourceSpine!==src.files[0][1]||manifest.sourceHead!==src.head.sha256||
     !Array.isArray(manifest.hashes)||manifest.hashes.length!==2||
     !manifest.hashes.every(h=>typeof h==='string'&&/^[0-9a-f]{64}$/.test(h)))
    throw Error('Expected a local synthetic BF16 fixture manifest');
  return files.map((file,i)=>[join(dir,file),sizes[i],manifest.hashes[i]]);
}

async function main() {
  const {values:{root,out}}=parseArgs({options:{root:{type:'string'},out:{type:'string'}}});
  if(!root||!out) throw Error('Usage: node tools/cuda-lab/bf16-fixture.mjs --root MODELS --out NEW_DIR');
  const base=resolve('.cache'),dir=resolve(out);
  const sub=relative(base,dir);
  if(!sub||sub.startsWith('..')||isAbsolute(sub)) throw Error('Use a new output directory inside .cache');
  const {bsize,bavail}=await statfs(base);
  if(bsize*bavail<sizes[0]+sizes[1]+64*2**20) throw Error('Need at least 7.5 GB free for the local BF16 fixture');
  const sources=[join(root,'phase0/chain4-mxfp4/spine.gguf'),join(root,src.head.file)],buffer=Buffer.allocUnsafe(blockCount*34);
  await checkFile(sources[0],...src.files[0],buffer);
  await checkFile(sources[1],src.head.bytes,src.head.sha256,buffer);
  await mkdir(dir,{mode:0o700});
  const hashes=[];
  for(const [i,file] of files.entries()) hashes.push(await convert(sources[i],join(dir,file),i,buffer));
  const manifest={kind,profile:'synthetic-bf16-from-mxfp4',sourceSpine:src.files[0][1],sourceHead:src.head.sha256,hashes};
  await writeFile(join(dir,'fixture.json'),JSON.stringify(manifest)+'\n',{flag:'wx',mode:0o600});
  console.log(JSON.stringify(manifest));
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href) await main();
