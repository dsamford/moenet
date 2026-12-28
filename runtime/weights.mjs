// Mistral 5 Nano routing-site reference. Source tensor names follow the original
// consolidated safetensors, not a runtime's fused/transposed weight layouts.
import { open, readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { createHash } from 'node:crypto';
import { nano } from '../tools/nano.mjs';

export const defaultLayer = 5;
export const fixtureDir = '.cache/nano-experts';
const {width, latent, expertHidden: hidden, experts, topK} = nano;
export const spine = {
  router_biases: ['F32',experts],
  'gate.weight': ['BF16',experts,width],
  'routed_expert_down_proj.weight': ['BF16',latent,width],
  'routed_expert_norm.weight': ['BF16',latent],
  'routed_expert_up_proj.weight': ['BF16',width,latent],
  'shortcut_moe_pre_norm.weight': ['BF16',width],
  'ffn_norm.weight': ['BF16',width],
  'shared_experts.w1.weight': ['BF16',hidden,width],
  'shared_experts.w2.weight': ['BF16',width,hidden],
};

export function expertSpec(id) {
  if (!Number.isInteger(id) || id < 0 || id >= experts) throw Error('Invalid Nano expert');
  return {
    [`experts.${id}.w1.weight`]: ['U8',hidden,latent/2],
    [`experts.${id}.w1.weight_scale`]: ['U8',hidden,latent/32],
    [`experts.${id}.w2.weight`]: ['U8',latent,hidden/2],
    [`experts.${id}.w2.weight_scale`]: ['U8',latent,hidden/32],
  };
}

function bytes([dtype,...shape]) {
  return shape.reduce((a,b)=>a*b, {U8:1,BF16:2,F32:4}[dtype]);
}

export function checkedRange(tensor, spec, length) {
  const [dtype,...shape] = spec;
  const [lo,hi] = tensor?.data_offsets ?? [];
  if (dtype !== tensor?.dtype || JSON.stringify(tensor.shape) !== JSON.stringify(shape) ||
      !Number.isSafeInteger(lo) || !Number.isSafeInteger(hi) || lo<0 ||
      hi>length || hi-lo !== bytes(spec)) {
    throw Error('Unexpected Nano tensor type, shape or range');
  }
  return [lo,hi];
}

// E2M1 low nibble first, one E8M0 exponent byte per 32 consecutive values.
// The reference calculations use widened accumulators and FP32 tensor boundaries.
const fp4 = [0,.5,1,1.5,2,3,4,6,-0,-.5,-1,-1.5,-2,-3,-4,-6];
export function decodeMXFP4(packed, scales) {
  if (!(packed instanceof Uint8Array) || !(scales instanceof Uint8Array) ||
      !packed.length || packed.length !== scales.length*16) throw Error('Bad MXFP4 block length');
  const out = new Float32Array(packed.length*2);
  for (let i=0;i<scales.length;i++) {
    const scale = 2 ** (scales[i]-127);
    if (scales[i]===255) throw Error('Invalid E8M0 scale');
    for (let j=i*16;j<i*16+16;j++) {
      out[2*j] = fp4[packed[j]&15]*scale;
      out[2*j+1] = fp4[packed[j]>>>4]*scale;
    }
  }
  if (!out.every(Number.isFinite)) throw Error('Nonfinite MXFP4 tensor');
  return out;
}

function floats(buffer,dtype) {
  const data = new Float32Array(buffer.length/(dtype==='BF16'?2:4));
  if (dtype==='BF16') {
    const bits = new Uint32Array(data.buffer);
    for (let i=0;i<data.length;i++) bits[i] = buffer.readUInt16LE(i*2) << 16;
  } else {
    for (let i=0;i<data.length;i++) data[i] = buffer.readFloatLE(i*4);
  }
  if (!data.every(Number.isFinite)) throw Error('Nonfinite spine tensor');
  return data;
}

export async function loadSpine(read) {
  const tensors = {};
  for (const [name,spec] of Object.entries(spine)) {
    tensors[name] = floats(await read(name,spec),spec[0]);
  }
  return tensors;
}

export function synthetic3072(seed=3789) {
  // Public deterministic stand-in for a wide-residual read. No text or user data.
  let state=seed;
  return Float32Array.from({length:width},()=>{
    state = (Math.imul(state,1664525)+1013904223)>>>0;
    return state / 2147483648 - 1;
  });
}

function rms(x, scale) {
  if (!(x instanceof Float32Array) || x.length!==scale.length || !x.every(Number.isFinite))
    throw Error('Invalid RMSNorm input');
  let sum=0;
  for (const v of x) sum+=v*v;
  const r=1/Math.sqrt(sum/x.length+1e-5);
  return x.map((v,i)=>v*r*scale[i]);
}

function linear(w,x) {
  const out = new Float32Array(w.length/x.length);
  let k=0;
  for (let r=0;r<out.length;r++) {
    let sum=0;
    for (let c=0;c<x.length;c++) sum+=x[c]*w[k++];
    out[r]=sum;
  }
  return out;
}

// Bias affects membership only. The selected *unbiased* sigmoid scores are
// normalized, then multiplied by Nano's routed scale (moe.py sigmoid_bias_routing).
export function selectExperts(logits,bias) {
  if (logits.length!==experts || bias.length!==experts ||
      !logits.every(Number.isFinite) || !bias.every(Number.isFinite)) throw Error('Bad Nano gate');
  const scores=Float32Array.from(logits,v=>1/(1+Math.exp(-v)));
  const keys=scores.map((v,i)=>v+bias[i]);
  const ids=Array.from(keys.keys()).sort((a,b)=>keys[b]-keys[a] || a-b).slice(0,topK);
  const sum=ids.reduce((s,i)=>s+scores[i],0);
  if (!(sum>0)) throw Error('Empty Nano gate');
  return {ids, weights: ids.map(i=>scores[i]/sum*3.16)};
}

export function routeNano(tensors,shortcut=synthetic3072()) {
  const x=rms(shortcut,tensors['shortcut_moe_pre_norm.weight']);
  const logits=linear(tensors['gate.weight'],x);
  const input=linear(tensors['routed_expert_down_proj.weight'],x);
  return {input,...selectExperts(logits,tensors.router_biases)};
}

export const digest = data => createHash('sha256').update(data).digest('hex');

// Digest of the sorted [tensor name, SHA-256] pairs extracted at the pinned
// revision. This pins our reproducible experiment, not publisher attestation.
export function verifyFixture(manifest) {
  if (manifest?.revision!==nano.revision || manifest?.layer!==defaultLayer ||
      manifest.checkpoint!==nano.checkpoint || !Array.isArray(manifest.ids) ||
      manifest.ids.length!==topK || new Set(manifest.ids).size!==topK)
    throw Error('Wrong model revision, layer or fixture');
  manifest.ids.forEach(expertSpec);
  const root=digest(JSON.stringify(Object.entries(manifest.sha256 ?? {}).sort()));
  if (root!=='6c179f1b3b5e6cc216472bef2599d93f43d27645b293583c2642e10a85f646fc')
    throw Error('Unrecognized Nano fixture checksum set');
}

// Read only the requested tensors. A local full checkpoint must already have
// been verified against the model revision by its owner before provisioning.
async function localReader(dir,layer,index) {
  const headers=new Map();
  return async (name,spec)=>{
    const key='layers.'+layer+'.'+name;
    const file=index.weight_map?.[key];
    if (!/^consolidated-0000[1-4]-of-00004\.safetensors$/.test(file)) throw Error('Missing tensor '+key);
    const handle=await open(join(dir,file),'r');
    async function read(at,n) {
      const buf=Buffer.alloc(n);
      for(let i=0;i<n;) {
        const {bytesRead}=await handle.read(buf,i,n-i,at+i);
        if (!bytesRead) throw Error('Truncated tensor '+key);
        i+=bytesRead;
      }
      return buf;
    }
    try {
      if (!headers.has(file)) {
        const n=Number((await read(0,8)).readBigUInt64LE());
        if (n<2 || n>100000000) throw Error('Invalid safetensors header length');
        const tensors=JSON.parse(await read(8,n));
        headers.set(file,{tensors,base:8+n,length:(await handle.stat()).size-8-n});
      }
      const {tensors,base,length}=headers.get(file);
      const [lo,hi]=checkedRange(tensors[key],spec,length);
      return await read(base+lo,hi-lo);
    } finally {await handle.close();}
  };
}

export async function openNanoExperts(dir=fixtureDir,layer=defaultLayer) {
  if (!Number.isInteger(layer) || layer<0 || layer>=72) throw Error('Bad Nano layer');
  let manifest;
  try {
    manifest=JSON.parse(await readFile(join(dir,'fixture.json'),'utf8'));
  } catch(e) { if (e.code!=='ENOENT') throw e; }
  let read,ids;
  if (manifest) {
    verifyFixture(manifest);
    if (manifest.layer!==layer) throw Error('Wrong fixture layer');
    ids=manifest.ids;
    read=async (name,spec)=>{
      const file=join(dir,name+'.bin');
      const data=await readFile(file);
      if(data.length!==bytes(spec) || digest(data)!==manifest.sha256?.[name])
        throw Error('Bad tensor length or checksum: '+name);
      return data;
    };
  } else {
    const index=JSON.parse(await readFile(join(dir,'consolidated.safetensors.index.json'),'utf8'));
    read=await localReader(dir,layer,index);
    ids=Array.from({length:experts},(_,i)=>i);
  }
  const tensors=await loadSpine(read);
  if (manifest && routeNano(tensors).ids.some((id,i)=>id!==ids[i]))
    throw Error('Mismatched fixture router output');
  return {
    layer,ids:Object.freeze(ids),source:manifest?'range-fixture':'local-checkpoint',
    async load(id) {
      const specs=expertSpec(id);
      if (!ids.includes(id)) throw Error('Expert absent from fixture: '+id);
      const loadMatrix=async w=>{
        const k=`experts.${id}.${w}.weight`;
        return decodeMXFP4(await read(k,specs[k]),await read(k+'_scale',specs[k+'_scale']));
      };
      return {id,layer,w1:await loadMatrix('w1'),w2:await loadMatrix('w2')};
    },
    // Both 3072-element inputs are *pre* RMSNorm, from different residual reads.
    async route(shortcut) {
      const route=routeNano(tensors,shortcut);
      if (route.ids.some(id=>!ids.includes(id))) throw Error('Route outside pinned fixture. Use full local weights.');
      return route;
    },
    async finish(sum) {
      const x=rms(sum,tensors['routed_expert_norm.weight']);
      return linear(tensors['routed_expert_up_proj.weight'],x);
    },
    async shared(ffnInput=synthetic3072(653)) {
      const x=rms(ffnInput,tensors['ffn_norm.weight']);
      const h=linear(tensors['shared_experts.w1.weight'],x);
      for (let i=0;i<h.length;i++) h[i]=Math.max(0,16*Math.tanh(h[i]/16))**2;
      return linear(tensors['shared_experts.w2.weight'],h);
    }
  };
}
