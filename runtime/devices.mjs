// Out-of-process, persistent expert adapters. A HIP device and a CUDA device
// never share driver handles, streams, or a collective communicator.
import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { spawn, execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { endianness } from 'node:os';
import { nano } from '../tools/nano.mjs';

const exe = process.platform === 'win32' ? '.exe' : '';
const vendors = new Map([[0x1002, 'amd'], [0x10de, 'nvidia']]);
export const cpu = Object.freeze({vendor:'cpu', backend:'cpu', index:0, name:'FP32 reference'});
export async function discover() {
  const devices = [], failures = [];
  for (const backend of ['hip','cuda','d3d11']) {
    const path = fileURLToPath(new URL('./'+(backend === 'd3d11' ? backend : 'native')+
      '/build/nano-'+backend+exe,import.meta.url));
    if (!existsSync(path)) continue;
    try {
      const {stdout} = await promisify(execFile)(path,['--list'],{windowsHide:true,timeout:15000});
      const adapters = JSON.parse(stdout);
      for (const a of adapters) {
        const vendor = vendors.get(a.vendorId);
        if (!vendor || !Number.isInteger(a.index) || a.index < 0) continue;
        if ((backend==='cuda' && vendor!=='nvidia') || (backend==='hip' && vendor!=='amd'))
          throw Error('Driver vendor does not match worker');
        devices.push({...a, vendor, backend, path});
      }
    } catch (err) {
      failures.push({backend,error:err.message.slice(0,360)});
    }
  }
  return {devices,failures};
}

export function selectDevices(devices,mode='auto',api='auto') {
  const find = v => devices.find(d=>d.vendor===v && (api==='auto' || d.backend===api));
  const a = find('amd'), n = find('nvidia');
  // Same-vendor transport test. This intentionally uses two APIs, and can
  // address one physical board twice. Never count it as AMD/NVIDIA evidence.
  const diagnostic = ['cuda','d3d11'].map(b=>devices.find(d=>d.vendor==='nvidia' && d.backend===b));
  if(mode.startsWith('cross-api') && api!=='auto') throw Error('Cross-API control needs both APIs');
  const plans = {
    cpu:[cpu], nvidia:[n], amd:[a], mixed:[a,n], 'mixed-reverse':[n,a],
    'cross-api':diagnostic, 'cross-api-reverse':diagnostic.slice().reverse(),
    auto:[a,n].filter(Boolean)
  };
  const selected = Object.hasOwn(plans,mode) && plans[mode];
  if (!selected || !selected.length || selected.some(d=>!d))
    throw Error('No eligible devices for '+mode+' ('+api+'). Build the workers or choose an explicit available control.');
  return selected;
}

function u32(n) {
  const b=Buffer.alloc(4);
  b.writeUInt32LE(n);
  return b;
}
function view(x){ return Buffer.from(x.buffer,x.byteOffset,x.byteLength); }

export function startWorker(device, timeoutMs=30000) {
  if (endianness()!=='LE') throw Error('Worker frames require a little-endian host');
  const child=spawn(device.path,['--adapter',String(device.index)],{windowsHide:true,stdio:'pipe'});
  const source=child.stdout[Symbol.asyncIterator]();
  let remainder=Buffer.alloc(0), error='', finished=false, active=false;
  const exited=new Promise(resolve=>child.once('close',resolve));
  child.stderr.on('data',b=>{error=(error+b).slice(-1024);});
  child.on('error',e=>{error=e.message;});
  child.stdin.on('error',e=>{if (!error) error=e.message;});
  const send=b=>new Promise((resolve,reject)=>child.stdin.write(b,e=>e?reject(e):resolve()));
  async function receive(n) {
    while(remainder.length<n) {
      const {value,done}=await source.next();
      if(done) throw Error('Worker exited before completing its response');
      remainder=Buffer.concat([remainder,value]);
    }
    const part=remainder.subarray(0,n);
    remainder=remainder.subarray(n);
    return part;
  }
  async function exchange(fn) {
    if (finished || active) throw Error('Worker is closed or busy');
    active=true;
    let timer;
    try {
      return await Promise.race([fn(),new Promise((_,reject)=>{
        timer=setTimeout(()=>reject(Error('Worker exceeded its deadline')),timeoutMs);
      })]);
    } catch (cause) {
      finished=true;
      child.kill();
      throw Error(device.backend+' worker failed: '+cause.message+' '+error.trim(),{cause});
    } finally {clearTimeout(timer); active=false;}
  }
  return {
    load(experts) {
      return exchange(async ()=>{
        if (!experts.length || experts.length>16) throw Error('Invalid resident set');
        await send(u32(experts.length));
        for(const {w1,w2} of experts) {
          for(const w of [w1,w2]) {
            if (!(w instanceof Float32Array) || w.length!==nano.latent*nano.expertHidden) throw Error('Weight layout mismatch');
            await send(view(w));
          }
        }
        if ((await receive(4)).readUInt32LE()!==1) throw Error('Missing worker ready signal');
      });
    },
    run(slot,x) {
      return exchange(async ()=>{
        if (!(x instanceof Float32Array) || x.length!==nano.latent) throw Error('Input layout mismatch');
        await send(Buffer.concat([u32(slot),view(x)]));
        const reply=await receive(8+nano.latent*4);
        const values=new Float32Array(nano.latent);
        view(values).set(reply.subarray(8));
        return {values,deviceMs:reply.readDoubleLE(0)};
      });
    },
    async close() {
      finished=true;
      child.stdin.end();
      const timer=setTimeout(()=>child.kill(),2000);
      try{ await exited; } finally {clearTimeout(timer);}
    }
  };
}
