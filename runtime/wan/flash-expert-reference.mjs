// Explicit CPU reference only. The production selector never uses this
// module. Matches the blockwise MXFP4 × INT8 arithmetic in tensors.hpp.
import {flashGeometry as g} from './flash-model.mjs';
import {expertMatrixBytes} from './flash-expert-pins.mjs';

const f=Math.fround;
const code=Int8Array.of(0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12);
const scale=Float32Array.from({length:256},(_,e)=>2**(e-128));
function project(matrix,input,width) {
  if(!(matrix instanceof Uint8Array)||matrix.length!==expertMatrixBytes) throw Error('Wrong Flash expert matrix size');
  const stride=input.length,blocks=stride/32;
  const codes=new Int8Array(stride),steps=new Float32Array(blocks);
  for(let b=0;b<blocks;b++) {
    const end=(b+1)*32;
    let max=0;
    for(let k=b*32;k<end;k++) max=Math.max(max,Math.abs(input[k]));
    const d=f(max/127);
    if(d<2**-126) continue;
    steps[b]=d;
    const inv=f(1/d);
    for(let k=b*32;k<end;k++) {
      const v=f(input[k]*inv),x=Math.floor(v);
      codes[k]=v-x===0.5?x+(x&1):Math.round(v);
    }
  }
  // Each GGUF block stores the exponent, then 16 packed bytes. Low
  // nibbles multiply the first half of the input and high the second.
  const result=new Float32Array(width);
  for(let i=0,p=0;i<width;i++) {
    let value=0;
    for(let b=0;b<blocks;b++,p+=17) {
      if(steps[b]===0) continue;
      let sum=0;
      for(let j=0;j<16;j++) {
        const w=matrix[p+1+j],k=b*32+j;
        sum+=code[w&15]*codes[k]+code[w>>4]*codes[k+16];
      }
      value+=sum*(scale[matrix[p]]*steps[b]);
    }
    result[i]=value;
  }
  if(!result.every(Number.isFinite)) throw Error('Nonfinite Flash projection');
  return result;
}

export function referenceFlashExpert({up,down},latent) {
  if(!(latent instanceof Float32Array)||latent.length!==g.latent||!latent.every(Number.isFinite))
    throw Error('Wrong Flash reference input');
  const hidden=project(up,latent,g.expertWidth);
  for(let i=0;i<hidden.length;i++) {
    const y=f(Math.max(0,16*Math.tanh(hidden[i]/16)));
    hidden[i]=y*y;
  }
  return project(down,hidden,g.latent);
}

// Keep just one pair in host memory, reusing it across rows routed to
// the same expert. Do not commit a partially evaluated batch on failure.
export function referenceFlashEvaluator(bank) {
  return async({layer,device,ids,row,latent},{signal}={})=>{
    if(!bank.ranges.some(r=>r.layer===layer&&r.device===device))
      throw Error('Wrong Flash reference bank');
    const out=new Float32Array(ids.length*g.latent);
    for(const id of new Set(ids)) {
      signal?.throwIfAborted();
      const weights=await bank.read(id,signal);
      for(let i=0;i<ids.length;i++) if(ids[i]===id) {
        const x=latent.subarray(row[i]*g.latent,(row[i]+1)*g.latent);
        out.set(referenceFlashExpert(weights,x),i*g.latent);
      }
    }
    return out;
  };
}
