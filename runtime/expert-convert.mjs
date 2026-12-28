// Exact, on-load repacking of MXFP4 expert matrices. Weights are never changed
// without calibration, so nothing here rounds or flushes small values: a
// matrix the target format cannot hold exactly raises InexactError, or stays
// MXFP4 when the caller explicitly asks for that fallback.
//
// MXFP4 value = m/2 * 2^(scale-127) = m * 2^(scale-128), m in {0,1,2,3,4,6,8,12}.
import { decodeMXFP4 } from './weights.mjs';

export class InexactError extends Error {}

const mags=[0,1,2,3,4,6,8,12];
const shiftable=(m,k)=>mags.includes(m*2**k);
const magMask=new Uint8Array(256);   // packed byte -> set of nonzero magnitudes used
for(let b=0;b<256;b++) magMask[b]=(1<<(b&7)|1<<(b>>>4&7))&0xfe;

// Per magnitude set: lowest set bit position, largest magnitude, and how far
// all its members move up or down by powers of two while staying E2M1 codes.
const low=new Uint8Array(256),top=new Uint8Array(256),up=new Uint8Array(256),down=new Uint8Array(256);
for(let s=2;s<256;s+=2) {
  const ms=mags.filter((m,i)=>m&&s>>>i&1);
  low[s]=Math.min(...ms.map(m=>Math.log2(m&-m)));
  top[s]=Math.max(...ms);
  while(ms.every(m=>shiftable(m,up[s]+1))) up[s]++;
  while(ms.every(m=>shiftable(m,-down[s]-1))) down[s]++;
}
// How far a group's scale may rise / fall with all of its codes still exact.
export const groupRise=down,groupFall=up;
const signed=n=>n&8?-mags[n&7]:mags[n&7];
const pair=new DataView(new ArrayBuffer(2));
// byte -> two int8 values (native-endian uint16), for a shift of -3..7
const int8Pairs=Array.from({length:11},(_,i)=>Uint16Array.from({length:256},(_,b)=>{
  const a=signed(b&15)*2**(i-3),c=signed(b>>>4)*2**(i-3);
  pair.setInt8(0,a);pair.setInt8(1,c);
  return new Uint16Array(pair.buffer)[0];
}));
// byte -> byte with both codes moved by a power of two, for a shift of -3..3
const recode=Array.from({length:7},(_,i)=>Uint8Array.from({length:256},(_,b)=>{
  const f=n=>{const j=mags.indexOf(mags[n&7]*2**(i-3));return (n&8)|(j<0?0:j);};
  return f(b&15)|f(b>>>4)<<4;
}));

function check({weight,scale},rows) {
  if(!(weight instanceof Uint8Array)||!(scale instanceof Uint8Array)||!scale.length||
     weight.length!==scale.length*16||!Number.isInteger(rows)||rows<1||scale.length%rows)
    throw Error('Bad MXFP4 matrix');
  if(scale.includes(255)) throw Error('Invalid E8M0 scale');
  // Reject the same out-of-range source values as decodeMXFP4, without
  // allocating a decoded copy. Only the top two exponents can overflow.
  for(let i=0;i<scale.length;i++) if(scale[i]>=253&&
      top[magnitudes(weight,i*16,16)]*2**(scale[i]-128)>=2**128)
    throw Error('Nonfinite MXFP4 tensor');
}
const magnitudes=(weight,at,n)=>{let s=0;for(let i=at;i<at+n;i++) s|=magMask[weight[i]];return s;};

// int8 (-127..127) with one power-of-two float32 step per row.
export function toInt8(matrix,rows) {
  check(matrix,rows);
  const {weight,scale}=matrix,blocks=scale.length/rows;
  const out=new Uint16Array(weight.length),steps=new Float32Array(rows),sets=new Uint8Array(blocks);
  const badRowIds=[];
  for(let r=0;r<rows;r++) {
    let step=Infinity,peak=0;
    for(let b=0,i=r*blocks;b<blocks;b++,i++) {
      const s=sets[b]=magnitudes(weight,i*16,16);
      if(!s) continue;
      step=Math.min(step,scale[i]+low[s]);
      peak=Math.max(peak,top[s]*2**scale[i]);
    }
    steps[r]=step===Infinity?1:2**(step-128);
    if(step===Infinity) continue;
    if(peak>127*2**step) {badRowIds.push(r);continue;}
    for(let b=0,i=r*blocks;b<blocks;b++,i++) {
      if(!sets[b]) continue;
      const table=int8Pairs[scale[i]-step+3];
      for(let j=i*16;j<i*16+16;j++) out[j]=table[weight[j]];
    }
  }
  const badRows=badRowIds.length;
  if(badRows) throw Object.assign(new InexactError(`int8 cannot hold ${badRows} of ${rows} rows exactly`),{badRows,badRowIds});
  return {format:'int8',weight:new Int8Array(out.buffer),scale:steps};
}

const e4m3Power=e=>e>=-6?(e+7)<<3:1<<(e+9);   // exact for 2^-9 .. 2^8
export function decodeE4M3(b) {
  if((b&127)===127) throw Error('E4M3 NaN');
  const e=b>>>3&15,m=b&7;
  return (b&128?-1:1)*(e?(1+m/8)*2**(e-7):m*2**-9);
}

// For every group of 16: the power-of-two scales (biased exponents) that keep
// all codes exact. A tensor fits iff one E4M3 window [t-9, t+8] meets them all.
export function nvfp4Plan({weight,scale}) {
  const n=scale.length*2,sets=new Uint8Array(n);
  let least=Infinity,most=-Infinity,needLow=Infinity,needHigh=-Infinity;
  for(let g=0;g<n;g++) {
    const s=sets[g]=magnitudes(weight,g*8,8),e=scale[g>>>1];
    if(!s) continue;
    least=Math.min(least,e);most=Math.max(most,e);
    needLow=Math.min(needLow,e+down[s]);needHigh=Math.max(needHigh,e-up[s]);
  }
  const empty=most===-Infinity,keep=most-least<=17;
  // Keep the tensor scale normal, even for matrices made up entirely of
  // tiny values. E4M3 still covers exponent zero with a biased t of one.
  const t=empty?127:Math.max(1,(keep?most:needHigh)-8);
  return {sets,t,empty,keep,span:empty?0:most-least,need:empty?0:needHigh-needLow,exact:empty||needHigh-needLow<=17};
}

// NVFP4: value = code * E4M3 scale (per 16) * float32 tensor scale. Codes keep
// the MXFP4 packing (low nibble first) and usually the very same bytes.
export function toNVFP4(matrix,rows) {
  check(matrix,rows);
  const {weight,scale}=matrix,plan=nvfp4Plan(matrix),{t,sets}=plan;
  if(!plan.exact) throw Object.assign(
    new InexactError(`NVFP4 needs a scale range of 2^${plan.need}; E4M3 has 2^17`),{need:plan.need});
  if(t<1||t>254) throw new InexactError('NVFP4 tensor scale leaves the normal float32 range');
  const codes=plan.keep?Uint8Array.from(weight):new Uint8Array(weight.length);
  const scales=new Uint8Array(sets.length).fill(e4m3Power(0));
  let recoded=0;
  for(let g=0;g<sets.length;g++) {
    const s=sets[g],e=scale[g>>>1];
    if(!s) {if(!plan.keep) codes.set(weight.subarray(g*8,g*8+8),g*8);continue;}
    const q=Math.max(e-up[s],t-9,Math.min(e+down[s],t+8,e));
    scales[g]=e4m3Power(q-t);
    if(plan.keep) continue;
    const table=recode[e-q+3];
    if(e!==q) recoded++;
    for(let i=g*8;i<g*8+8;i++) codes[i]=table[weight[i]];
  }
  return {format:'nvfp4',weight:codes,scale:scales,tensorScale:2**(t-127),recoded};
}

export const converters={int8:toInt8,nvfp4:toNVFP4};

// expert: result of the store's load(). Result matrices each name their format;
// with fallback:'mxfp4' an inexact matrix is returned untouched and says so.
export function convertExpert(expert,target,{fallback}={}) {
  if(target!=='mxfp4'&&!Object.hasOwn(converters,target)) throw Error('Unknown target format '+target);
  if(fallback!==undefined&&fallback!=='mxfp4') throw Error('The only exact fallback is mxfp4');
  const convert=(m,rows)=>{
    if(target==='mxfp4') return {format:'mxfp4',...m};
    try {return {...converters[target](m,rows),...(m.calibration&&{calibration:m.calibration})};}
    catch(e) {
      if(!(e instanceof InexactError)||!fallback) throw e;
      return {format:'mxfp4',...m,reason:e.message};
    }
  };
  return {layer:expert.layer,id:expert.id,w1:convert(expert.w1,4096),w2:convert(expert.w2,768)};
}

// Reference decoder for every format, used to prove equality with the source.
export function decodeMatrix({format,weight,scale,tensorScale}) {
  if(format==='mxfp4') return decodeMXFP4(weight,scale);
  if(format==='int8') {
    const n=weight.length/scale.length,out=new Float32Array(weight.length);
    for(let r=0,i=0;r<scale.length;r++) for(const end=i+n;i<end;i++) out[i]=weight[i]*scale[r];
    return out;
  }
  if(format!=='nvfp4') throw Error('Unknown matrix format');
  const out=new Float32Array(weight.length*2);
  for(let g=0;g<scale.length;g++) {
    const s=decodeE4M3(scale[g])*tensorScale/2;
    for(let i=g*8;i<g*8+8;i++) {out[2*i]=signed(weight[i]&15)*s;out[2*i+1]=signed(weight[i]>>>4)*s;}
  }
  return out;
}
