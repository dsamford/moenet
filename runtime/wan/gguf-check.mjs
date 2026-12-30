// A strict look at a GGUF file from someone else, before native code opens it.
// It reads only the header, never allocates by a number found in the file, and
// compares the result with fingerprints of the pinned files.
import {createHash} from 'node:crypto';

export const maxHeader=64*1024*1024,maxKeys=1024,maxTensors=4096,maxName=128,maxFree=64*1024;
const elementBytes=[1,1,2,2,4,4,4,1,0,0,8,8,8];
// Tensor types of the pinned MXFP4 files as [values, bytes] per block.
export const tensorTypes=Object.freeze({0:[1,4],8:[32,34],30:[1,2],39:[32,17]});
// Words about a model. Everything else decides how it is computed or read.
const bound=new Set(['general.architecture','general.type','general.alignment','general.file_type','general.quantization_version']);
const free=key=>key.startsWith('general.')&&!bound.has(key);

export async function readGguf(handle,size) {
  let data=Buffer.alloc(0),pos=0;
  const bad=what=>Error('Invalid GGUF header: '+what);
  async function take(n) {
    const start=pos;
    if(!Number.isSafeInteger(n)||n<0||n>maxHeader||pos+n>Math.min(size,maxHeader)) throw bad('it claims more bytes than allowed');
    pos+=n;
    if(pos>data.length) {
      const next=Buffer.alloc(Math.min(size,maxHeader,Math.max(pos,2*data.length,65536)));
      data.copy(next);
      for(let i=data.length;i<next.length;) {
        const {bytesRead}=await handle.read(next,i,next.length-i,i);
        if(!bytesRead) throw bad('truncated file');
        i+=bytesRead;
      }
      data=next;
    }
    return start;
  }
  // Awaiting only when the buffer has to grow keeps hundreds of thousands of
  // tokenizer strings fast.
  const have=n=>n>=0&&pos+n<=data.length;
  async function u32() {const i=have(4)?(pos+=4)-4:await take(4);return data.readUInt32LE(i);}
  async function u64(most,what) {
    const i=have(8)?(pos+=8)-8:await take(8),n=data.readBigUInt64LE(i);
    if(n>BigInt(most)) throw bad('impossible '+what);
    return Number(n);
  }
  async function text(most,what) {
    const n=await u64(most,what),i=await take(n);
    return data.toString('latin1',i,i+n);
  }
  await take(4);
  if(data.toString('latin1',0,4)!=='GGUF'||await u32()!==3) throw bad('expected GGUF version 3');
  const count=await u64(maxTensors,'number of tensors'),keys=await u64(maxKeys,'number of keys');
  if(!count) throw bad('no tensors');
  const seen=new Set(),facts=[];
  let alignment=32,freeBytes=0;
  for(let k=0;k<keys;k++) {
    const start=pos,key=await text(maxName,'key length'),type=await u32();
    if(!/^[a-z0-9_.]+$/.test(key)||seen.has(key)) throw bad('unusable or repeated key');
    seen.add(key);
    if(key==='general.alignment'&&type!==4) throw bad('alignment type');
    if(key.startsWith('split.')) throw bad('one of several parts');
    let plain=type===8;
    if(type===8) await take(await u64(maxHeader,'text length'));
    else if(type===9) {
      const of=await u32(),n=await u64(maxHeader,'array length');
      plain=of===8;
      if(of===8) for(let i=0;i<n;i++) {
        const length=await u64(maxHeader,'text length');
        if(have(length)) pos+=length;
        else await take(length);
      }
      else if(elementBytes[of]) await take(n*elementBytes[of]);
      else throw bad('unknown array type');
    } else if(elementBytes[type]) {
      const i=await take(elementBytes[type]);
      if(key==='general.alignment') alignment=data.readUInt32LE(i);
    } else throw bad('unknown value type');
    if(free(key)) {
      freeBytes+=pos-start;
      if(!plain||freeBytes>maxFree) throw bad('description is not plain text or too long');
    } else facts.push(createHash('sha256').update(data.subarray(start,pos)).digest('hex'));
  }
  if(!(alignment>=8&&alignment<=65536)||(alignment&(alignment-1))) throw bad('alignment');
  const first=pos,names=new Set(),tensors=[];
  let cursor=0;
  for(let t=0;t<count;t++) {
    const name=await text(maxName,'tensor name length'),nd=await u32();
    if(!/^[a-z0-9_.]+$/i.test(name)||names.has(name)||nd<1||nd>4) throw bad('unusable or repeated tensor');
    names.add(name);
    let values=1;
    const dims=[];
    for(let d=0;d<nd;d++) {
      const n=await u64(2**40,'tensor shape');
      values*=n;
      dims.push(n);
      if(!n||values>2**40) throw bad('impossible shape of '+name);
    }
    const type=await u32(),offset=await u64(size,'tensor offset'),layout=tensorTypes[type];
    if(!layout||dims[0]%layout[0]) throw bad('unsupported type or shape of '+name);
    const bytes=values/layout[0]*layout[1];
    // Every tensor starts where the one before ends: no gaps, no overlaps.
    if(offset!==cursor) throw bad('gap or overlap at '+name);
    cursor+=Math.ceil(bytes/alignment)*alignment;
    tensors.push({name,type,dims,offset,bytes});
  }
  const directory=createHash('sha256').update(String(alignment)+'\n').update(data.subarray(first,pos)).digest('hex');
  const base=Math.ceil(pos/alignment)*alignment;
  if(base+cursor!==size) throw bad('the tensors do not fill the file exactly');
  // Readers look keys up by name, so their order means nothing.
  const metadata=createHash('sha256').update(facts.sort().join('')).digest('hex');
  return {metadata,directory,payload:cursor,base,tensors};
}

// The same metadata, tokenizer, tensor names, order, shapes and types as the
// pinned file with this role.
export async function checkGguf(handle,size,expected,file='file') {
  const found=await readGguf(handle,size);
  if(found.metadata!==expected.metadata) throw Error(file+' has another architecture, tokenizer or chat template than its base');
  if(found.directory!==expected.directory||found.payload!==expected.payload) throw Error(file+' has other tensors, shapes or types than its base');
  return found;
}

// Values that no working model has. This reads the whole file, so only the
// maker and `model check` do it. A session finds them as nonfinite results.
export async function checkValues(handle,{base,tensors},file='file') {
  const buffer=Buffer.allocUnsafe(34*17*8192); // Whole blocks of every type.
  for(const {name,type,offset,bytes} of tensors) {
    let empty=0;
    for(let at=0;at<bytes;) {
      const want=Math.min(buffer.length,bytes-at);
      for(let i=0;i<want;) {
        const {bytesRead}=await handle.read(buffer,i,want-i,base+offset+at+i);
        if(!bytesRead) throw Error('Truncated '+file);
        i+=bytesRead;
      }
      if(!finite(buffer,want,type)) throw Error(file+' has a scale or value that is not a number in '+name);
      if(type===8) empty+=emptyBlocks(buffer,want);
      at+=want;
    }
    // Unused rows are too small for the 16 bits of a scale. The published files
    // have up to 7.5% of those in one tensor.
    if(empty>bytes/34/2) throw Error(file+' has zero scales in more than half of '+name);
  }
}
// A zero scale erases the codes behind it.
function emptyBlocks(b,n) {
  let count=0;
  for(let i=0;i<n;i+=34) if(!b[i]&&!(b[i+1]&0x7f)) for(let k=2;k<34;k++) if(b[i+k]) {count++;break;}
  return count;
}
function finite(b,n,type) {
  if(type===0) {for(let i=3;i<n;i+=4) if((b[i]&0x7f)===0x7f&&b[i-1]&0x80) return false;}
  else if(type===30) {for(let i=1;i<n;i+=2) if((b[i]&0x7f)===0x7f&&b[i-1]&0x80) return false;}
  else if(type===39) {for(let i=0;i<n;i+=17) if(b[i]===0xff) return false;}
  else for(let i=1;i<n;i+=34) if((b[i]&0x7c)===0x7c) return false;
  return true;
}
