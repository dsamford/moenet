// End-to-end, text-only control for a local Nano GGUF via llama.cpp b13735.
// This benchmark does not download weights or accept arbitrary private prompts.
import { spawn, spawnSync, execFileSync } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { open, mkdir, writeFile, lstat } from 'node:fs/promises';
import { createServer } from 'node:net';
import { basename, dirname, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { setTimeout as delay } from 'node:timers/promises';
import { parseArgs } from 'node:util';

const binary = fileURLToPath(new URL('../.cache/llama/llama-server' +
  (process.platform === 'win32' ? '.exe' : ''), import.meta.url));
const publicPrompt = 'Write a short paragraph explaining how clouds form. Use simple English.';
const longPrompt = 'Write a 300-word science lesson on cloud formation, from evaporation to rainfall. Use simple English.';
const loopback = '127.0.0.1';
const log5 = ['--verbosity', '5', '--log-colors', 'off'];
const help = `Nano GGUF text benchmark, Node.js 22 and llama-server b13735
  node runtime/text.mjs --list-devices [--server PATH]
  node runtime/text.mjs --model PATH [--mode auto|nvidia|cpu|amd|mixed]
    [--server PATH] [--gpu-layers all|N] [--cpu-moe N] [--ctx 1024]
    [--devices Vulkan0,Vulkan1 --split 39,2] [--threads N]
    [--predict 32] [--runs 1] [--reasoning-budget N] [--prompt-tokens 512] [--lesson] [--timeout-ms 900000] [--show-text] [--out FILE.json]
Auto prefers an enabled AMD/NVIDIA pair, otherwise a single eligible GPU.
Explicit mixed mode requires device order and proportions. CPU requires --mode cpu.
Fixed public prompt. Timeout applies separately to startup and each run.`;

function range(value, min, max, key) {
  if (!/^\d+$/.test(value) || Number(value) < min || Number(value) > max)
    throw new Error('Invalid --' + key + ', expected ' + min + '..' + max);
  return Number(value);
}

export function options(args) {
  const strings = ['model','server','mode','devices','split','gpu-layers','cpu-moe',
    'ctx','predict','runs','timeout-ms','threads','out','reasoning-budget','prompt-tokens'];
  const specs = Object.fromEntries(strings.map(k=>[k,{type:'string'}]));
  for (const key of ['show-text','help','list-devices','lesson']) specs[key]={type:'boolean'};
  const {values:v} = parseArgs({args,options:specs});
  const server = resolve(v.server ?? binary);
  if (v.help || v['list-devices']) return {help:v.help, list:v['list-devices'], server};
  if (!v.model) throw new Error('Missing --model PATH. See --help.');
  const mode = v.mode ?? 'auto';
  if (!['nvidia','amd','cpu','mixed','auto'].includes(mode)) throw new Error('Unknown --mode');
  if(mode==='auto' && v.devices) throw new Error('Use an explicit mode with --devices');
  if (mode==='cpu' && (v.devices || v.split || v['cpu-moe'] || v['gpu-layers']))
    throw new Error('CPU control cannot specify GPU options');
  if (mode==='mixed' && !(v.devices && v.split)) throw new Error('Mixed mode requires --devices and --split');
  if (mode!=='mixed' && v.split) throw new Error('Only mixed mode accepts --split');
  const layers = v['gpu-layers'] ?? 'all';
  const ctx = range(v.ctx??1024,256,8192,'ctx');
  const predict = range(v.predict??32,1,ctx-128,'predict');
  const promptTokens = v['prompt-tokens']===undefined?null:range(v['prompt-tokens'],128,ctx-predict,'prompt-tokens');
  if (v.out && !/\.json$/i.test(v.out)) throw new Error('--out requires a new .json file');
  return {
    server, mode, model:resolve(v.model), ctx,
    devices:v.devices?.split(','), split:v.split?.split(',').map(x=>range(x,1,100000,'split')),
    layers:mode==='cpu' ? 0 : layers==='all' ? 'all' : range(layers,1,999,'gpu-layers'),
    cpuMoe:range(v['cpu-moe']??0,0,40,'cpu-moe'),
    reasoningBudget:v['reasoning-budget']===undefined?null:range(v['reasoning-budget'],0,ctx-128,'reasoning-budget'),
    predict,promptTokens,lesson:!!v.lesson,runs:range(v.runs??1,1,100,'runs'),
    threads:v.threads && range(v.threads,1,512,'threads'),
    timeout:range(v['timeout-ms']??900000,1000,3600000,'timeout-ms'), show:!!v['show-text'],
    out:v.out && resolve(v.out)
  };
}

function environment(cpu=false) {
  const env={...process.env};
  // Do not inherit overrides for model selection, listening addresses or prompt logging.
  for(const key of Object.keys(env)) {
    if (/^(LLAMA_|MOENET_|HF_TOKEN$|GGML_SCHED_DEBUG|GGML_RPC_|MTMD_BACKEND_DEVICE)/i.test(key)) delete env[key];
  }
  if(cpu) env.GGML_VK_VISIBLE_DEVICES='';
  return env;
}

export function parseDevices(output) {
  const devices=[];
  for(const line of output.split(/\r?\n/)) {
    const m=line.match(/^\s*(Vulkan\d+):\s+(.+?)\s*\((\d+) MiB,\s*(\d+) MiB free\)/i);
    if(!m) continue;
    devices.push({id:m[1],name:m[2],totalMiB:+m[3],freeMiB:+m[4],
      vendor:/nvidia|geforce/i.test(m[2])?'nvidia':/radeon|\bamd\b/i.test(m[2])?'amd':'other'});
  }
  return devices;
}

export function list(server) {
  return parseDevices(execFileSync(server,['--list-devices'],{encoding:'utf8',timeout:30000,
    env:environment(),stdio:['ignore','pipe','pipe'],windowsHide:true}));
}

export function selectDevices(o, devices) {
  if(o.mode==='cpu') return [];
  if(o.mode==='auto') {
    const pair=['amd','nvidia'].map(v=>devices.find(d=>d.vendor===v)).filter(Boolean);
    if(!pair.length) throw new Error('No supported active GPU. Select --mode cpu for a CPU control.');
    return pair;
  }
  const selection = o.devices?.map(id=>devices.find(d=>d.id===id)) ??
    [devices.find(d=>d.vendor===o.mode)];
  if(selection.some(d=>!d)) throw new Error('Requested device missing. Check --list-devices.');
  if(o.mode==='mixed') {
    const types=selection.map(d=>d.vendor).sort().join(',');
    if(types!=='amd,nvidia' || o.split.length!==2)
      throw new Error('Mixed mode requires one AMD and one NVIDIA device and two split weights');
  } else if(selection.length!==1 || selection[0].vendor!==o.mode) {
    throw new Error('Requested GPU does not match the selected vendor');
  }
  return selection;
}

export function serverArgs(o, selected, port) {
  const args=['--model',o.model,'--alias','moenet-nano','--offline','--no-mmproj',
    '--host',loopback,'--port',String(port),'--no-ui','--no-slots','--parallel','1',
    '--no-cache-prompt','--cache-ram','0','--prompt-hints','off','--no-warmup',
    '--no-repack','--load-mode','mmap','--ubatch-size','64','--batch-size','128','--perf',
    '--ctx-size',String(o.ctx),'--fit','off','--device',selected.map(d=>d.id).join(',') || 'none',
    '--n-gpu-layers',String(o.layers),'--split-mode',o.mode==='mixed'?'layer':'none',...log5];
  if(o.mode==='cpu') args.push('--no-kv-offload','--no-op-offload');
  if(o.reasoningBudget!==null) args.push('--reasoning-budget',String(o.reasoningBudget));
  if(o.split) args.push('--tensor-split',o.split.join(','));
  if(o.cpuMoe) args.push('--n-cpu-moe',String(o.cpuMoe));
  if(o.threads) args.push('--threads',String(o.threads));
  return args;
}

// Keep only recognized placement data. Verbose server logs may include prompt text.
export function logEvidence() {
  const verified=[];
  const overrides=new Map();
  const layers=new Map();
  const graph=new Set();
  const scheduledPairs=new Set();
  let arch=false, width, blocks, generation=false, hint='';
  return {
    line(line) {
      const assigned=line.match(/tensor (blk\.\d+\.ffn_(?:up|down)_exps\.weight) .*buffer type overridden to (Vulkan\d+)/);
      if(assigned) overrides.set(assigned[1],assigned[2]);
      const audit=line.match(/moenet_verify (\d+) (\d+) (\d+) ([.\deE+-]+)/);
      if(generation && audit) verified.push({block:+audit[1],rows:+audit[2],bad:+audit[3],maxAbs:+audit[4]});
      const m=line.match(/load_tensors: layer\s+(\d+) assigned to device (\w+)/);
      if(m && +m[1]<40) layers.set(+m[1],m[2]);
      if(/(?:general\.architecture|arch\s*=).*nemochonk\b/i.test(line)) arch=true;
      const shape=line.match(/\bnemochonk\.(embedding_length|block_count)\b[^=]*=\s*(\d+)\b/i);
      if(shape?.[1]==='embedding_length') width=+shape[2];
      if(shape?.[1]==='block_count') blocks=+shape[2];
      if(/out of (?:device )?memory|failed to allocate|ERROR_OUT_OF_DEVICE_MEMORY/i.test(line)) hint='insufficient memory';
      if(/unknown model architecture/i.test(line)) hint='unsupported model architecture';
      if(/invalid argument|unknown argument/i.test(line)) hint='check llama-server version and flags';
      const split=line.match(/## SPLIT #(\d+): (\w+) #/);
      if(generation && split) {
        if(split[1]==='0') graph.clear();
        if(split[2].startsWith('Vulkan')) {
          for(const other of graph) {
            if(other!==split[2]) scheduledPairs.add([other,split[2]].sort().join(','));
          }
          graph.add(split[2]);
        }
      }
    },
    get hint(){return hint;},
    begin(){graph.clear(); scheduledPairs.clear(); verified.length=0; generation=true;},
    report(selected,reference=[]) {
      const counts={};
      for(const device of layers.values()) counts[device]=(counts[device]??0)+1;
      if(!arch || width!==3072 || blocks!==40)
        throw new Error('Expected NemoChonk Nano architecture, 40 blocks and embedding width 3072');
      if(layers.size!==40) throw new Error('Incomplete Nano decoder layer placement evidence');
      const expected=selected.map(d=>d.id);
      const assigned = [...layers.keys()].sort((a,b)=>a-b).map(i=>layers.get(i)).filter(id=>id!=='CPU');
      const order=assigned.filter((id,i)=>id!==assigned[i-1]);
      if(order.join(',')!==expected.join(',')) throw new Error('GPU layer placement did not match requested devices or order');
      const graphSeen=scheduledPairs.has([...expected].sort().join(','));
      if(expected.length===2 && !graphSeen) throw new Error('Missing mixed graph scheduler evidence for this request');
      for(const {device,blocks} of reference) for(const block of blocks) for(const name of ['up','down']) {
        const tensor='blk.'+block+'.ffn_'+name+'_exps.weight';
        if(overrides.get(tensor)!==device) throw Error('Unverified reference tensor placement for '+tensor);
      }
      return {trunkLayerCounts:counts, gpuOrder:order, mixedGraphScheduled:graphSeen,
        ...(reference.length?{referenceTensors:Object.fromEntries(overrides)}:{}),
        ...(verified.length?{verified:verified.slice()}:{}),
        evidence:'llama.cpp layer placement and scheduler logs, no per-kernel timing or exact parity proof'};
    }
  };
}

function readLogs(stream, evidence) {
  let partial='';
  stream.setEncoding('utf8');
  stream.on('data',data=>{
    const lines=(partial+data).split(/\r?\n/);
    partial=lines.pop().slice(-4096);
    for(const line of lines) evidence.line(line);
  });
}

export async function readStream(body, start, show=false, now=()=>performance.now()) {
  let partial='', result='', firstMs=null, firstTextMs=null, previous=0, maxGapMs=0;
  let usage, timings, finished=false, chunks=0, stop=null;
  const decoder=new TextDecoder();
  for await (const data of body) {
    const lines=(partial+decoder.decode(data,{stream:true})).split(/\r?\n/);
    partial=lines.pop();
    if(partial.length>1024*1024) throw new Error('Oversized streaming event');
    for(const line of lines) {
      if(!line.startsWith('data:')) continue;
      const payload=line.slice(5).trim();
      if(payload==='[DONE]'){finished=true;continue;}
      let event;
      try { event=JSON.parse(payload); } catch { throw new Error('Invalid JSON in server stream'); }
      if(event.error) throw new Error('Model stream reported an error');
      usage=event.usage??usage;
      timings=event.timings??timings;
      const choice=event.choices?.[0];
      stop=choice?.finish_reason??stop;
      const delta=choice?.delta;
      if(!delta?.content && !delta?.reasoning_content && !delta?.reasoning) continue;
      const ms=now()-start;
      if(chunks++) maxGapMs=Math.max(maxGapMs,ms-previous);
      previous=ms;
      firstMs??=ms;
      if(delta.content) {
        firstTextMs??=ms;
        if(show) result+=delta.content;
      }
    }
  }
  const wallMs=now()-start;
  const generated=usage?.completion_tokens??timings?.predicted_n;
  if(!finished || !chunks || !Number.isInteger(generated) || generated<=0)
    throw new Error('Incomplete generation or missing generated-token accounting');
  return {promptTokens:usage?.prompt_tokens??timings?.prompt_n??null, generatedTokens:generated,
    finishReason:stop, wallMs, firstGeneratedChunkMs:firstMs, firstVisibleTextMs:firstTextMs,
    chunks, maxChunkGapMs:chunks>1?maxGapMs:null, prefillMs:timings?.prompt_ms??null,
    serverDecodeMs:timings?.predicted_ms??null, serverPrefillTPS:timings?.prompt_per_second??null,
    serverDecodeTPS:timings?.predicted_per_second??null, totalGeneratedTPS:1000*generated/wallMs,
    ...(show?{text:result}:{})};
}

// Only compare warm server calls with one another. These percentiles describe
// the observed sample, not population tail guarantees or per-token latency.
export function summarizeWarm(runs) {
  const warm=runs.filter(row=>row.phase==='warm-server');
  if(!warm.length) return null;
  function stats(key) {
    const points=warm.map(row=>row[key]).filter(Number.isFinite).sort((a,b)=>a-b);
    if(!points.length) return null;
    const q=f=>points[Math.ceil(points.length*f)-1];
    return {n:points.length,p50:q(.5),p95:q(.95),p99:q(.99)};
  }
  const tokens=warm.reduce((n,r)=>n+r.generatedTokens,0);
  const elapsed=warm.reduce((n,r)=>n+r.wallMs,0);
  return {n:warm.length,generatedTokens:tokens,totalGeneratedTPS:1000*tokens/elapsed,
    firstGeneratedChunkMs:stats('firstGeneratedChunkMs'),firstVisibleTextMs:stats('firstVisibleTextMs'),
    maxChunkGapMs:stats('maxChunkGapMs'),wallMs:stats('wallMs')};
}

async function reservePort() {
  const s=createServer();
  return new Promise((resolvePort,reject)=>{
    s.on('error',reject);
    s.listen(0,loopback,()=>{
      const port=s.address().port;
      s.close(()=>resolvePort(port));
    });
  });
}

// Size the public workload using the same template and tokenizer as generation.
// This calibration happens outside request timing. The server usage is authoritative.
export async function sizedPrompt(target, post, lesson=false) {
  const task=lesson?longPrompt:publicPrompt;
  if (!target) return task;
  const background=Array.from({length:Math.ceil(target/12)},(_,i)=>
    'Observation '+(i+1)+': Air rose over the hill. Cooling air formed tiny water droplets near the ridge.').join('\n');
  const {tokens}=await post('/tokenize',{content:background,add_special:false,parse_special:false});
  const n=Math.min(target-60,tokens.length);
  const {content}=await post('/detokenize',{tokens:tokens.slice(0,n)});
  let pad=0;
  const seen=[];
  for(let attempt=0;attempt<6;attempt++) {
    if(pad<0 || pad>target) break;
    // A repeated standalone word avoids trimming individual tokens mid-word
    // and oscillating between lengths after BPE re-tokenization.
    const prompt=content+'\nWeather labels:'+' rain'.repeat(pad)+'\n\n'+task;
    const formatted=await post('/apply-template',{messages:[{role:'user',content:prompt}],reasoning_effort:'low'});
    const encoded=await post('/tokenize',{content:formatted.prompt,add_special:true,parse_special:true});
    if(encoded.tokens.length===target) return prompt;
    seen.push(encoded.tokens.length);
    pad+=target-encoded.tokens.length;
  }
  throw Error('Unable to construct requested prompt length. Counts: '+seen.join(','));
}

export async function benchmark(o,hooks={}) {
  const file=await open(o.model,'r');
  let bytes;
  try {
    const header=Buffer.alloc(4);
    await file.read(header,0,4,0);
    if(header.toString()!=='GGUF') throw new Error('Expected a GGUF model file');
    bytes=(await file.stat()).size;
  } finally { await file.close(); }
  const version=spawnSync(o.server,['--version'],{encoding:'utf8',timeout:10000,
    env:environment(true),stdio:['ignore','pipe','pipe'],windowsHide:true});
  if(version.status!==0) throw new Error('Cannot run llama-server --version. Check --server and installation.');
  const engine=(version.stdout+version.stderr).match(/version: [^\r\n]+/)?.[0]??'llama.cpp';
  const selected=selectDevices(o,o.mode==='cpu'?[]:list(o.server));
  const requestedMode=o.mode;
  if(o.mode==='auto') {
    const mixed=selected.length===2;
    o={...o,mode:mixed?'mixed':selected[0].vendor,
      split:mixed?selected.map(device=>Math.max(1,device.totalMiB)):undefined};
  }
  const port=await reservePort(), base='http://'+loopback+':'+port;
  const key=randomUUID();
  const headers={authorization:'Bearer '+key,'content-type':'application/json'};
  const reference=hooks.reference??[];
  const env=environment(o.mode==='cpu' && !reference.length);
  if(hooks.passive) {
    env.OMP_WAIT_POLICY='PASSIVE';
    env.KMP_BLOCKTIME='0';
  }
  if (hooks.bridge) {
    env.MOENET_PORT=String(hooks.bridge.port);
    env.MOENET_KEY=hooks.bridge.key;
    env.MOENET_MASK=hooks.bridge.mask;
    if(hooks.verify) env.MOENET_VERIFY='1';
  }
  env.LLAMA_API_KEY=key;
  if(o.mode==='mixed') env.GGML_SCHED_DEBUG='1';
  const evidence=logEvidence();
  const start=performance.now();
  const args=serverArgs(o,selected,port);
  if(reference.length) {
    if(o.mode!=='cpu'||reference.some(r=>!/^Vulkan\d+$/.test(r.device) ||
       !r.blocks.length || r.blocks.some(n=>!Number.isInteger(n)||n<0||n>=40)))
      throw Error('Invalid expert-only reference override');
    args[args.indexOf('--device')+1]=reference.map(r=>r.device).join(',');
    const patterns=reference.map(r=>'^blk[.]('+r.blocks.join('|')+')[.]ffn_(up|down)_exps[.]weight$='+r.device);
    args.push('--override-tensor',patterns.join(','));
  }
  const child=spawn(o.server,args,{env,stdio:['ignore','pipe','pipe'],windowsHide:true});
  readLogs(child.stdout,evidence);
  readLogs(child.stderr,evidence);
  const stop=new AbortController();
  const closed=new Promise(resolveClose=>{
    child.once('error',e=>stop.abort(new Error('Cannot start llama-server: '+e.code)));
    child.once('close',code=>{
      stop.abort(new Error('llama-server exited ('+code+') '+evidence.hint));
      resolveClose();
    });
  });
  const cancel=()=>stop.abort(new Error('Benchmark cancelled'));
  process.once('SIGINT',cancel);
  process.once('SIGTERM',cancel);
  try {
    const loading=AbortSignal.any([stop.signal,AbortSignal.timeout(o.timeout)]);
    while(true) {
      loading.throwIfAborted();
      try {
        const response=await fetch(base+'/health',{headers,signal:loading,redirect:'error'});
        await response.body?.cancel();
        if(response.ok) break;
        if(response.status!==503) throw new Error('Unexpected health endpoint status '+response.status);
      } catch(error) {
        loading.throwIfAborted();
        if(!['ECONNREFUSED','ECONNRESET'].includes(error.cause?.code)) throw error;
      }
      await delay(200,undefined,{signal:loading});
    }
    const loadMs=performance.now()-start;
    const prompt=await sizedPrompt(o.promptTokens,async (path,body)=>{
      const r=await fetch(base+path,{method:'POST',headers,signal:loading,redirect:'error',
        body:JSON.stringify(body)});
      if (!r.ok) throw Error('Template calibration failed at '+path+': '+r.status);
      return r.json();
    },o.lesson);
    const runs=[];
    for(let i=0;i<o.runs;i++) {
      const signal=AbortSignal.any([stop.signal,AbortSignal.timeout(o.timeout)]);
      evidence.begin();
      hooks.begin?.(i);
      const begin=performance.now();
      const response=await fetch(base+'/v1/chat/completions',{method:'POST',headers,signal,redirect:'error',
        body:JSON.stringify({model:'moenet-nano', messages:[{role:'user',content:prompt}],
          temperature:0,seed:42,reasoning_effort:'low',max_tokens:o.predict,cache_prompt:false,
          stream:true,stream_options:{include_usage:true}})});
      if(!response.ok) throw new Error('Chat completion failed: HTTP '+response.status);
      const row=await readStream(response.body,begin,o.show);
      runs.push({index:i+1,phase:i?'warm-server':'cold-server',...row,
        startupInclusiveFirstChunkMs:i?null:loadMs+row.firstGeneratedChunkMs,
        placement:evidence.report(selected,reference),...hooks.end?.(i,row)});
    }
    return {kind:'nano-gguf-text',model:basename(o.model),bytes,requestedMode,mode:o.mode,devices:selected,
      precision:'GGUF artifact, separate from native MXFP4',ctx:o.ctx,maxNewTokens:o.predict,
      layers:o.layers,cpuMoe:o.cpuMoe,split:o.split,threads:o.threads??'auto',loadMs,
      prompt:'clouds'+(o.lesson?'-lesson':'')+(o.promptTokens?'-sized':'')+'-v1',targetPromptTokens:o.promptTokens,
      promptLengthMatched:o.promptTokens?runs.every(r=>r.promptTokens===o.promptTokens):null,
      reasoningEffort:'low',reasoningBudget:o.reasoningBudget,cachedPrompt:false,mtp:false,
      engine,
      batchSize:128,microBatchSize:64,loadMode:'mmap',repack:false,warm:summarizeWarm(runs),runs};
  } catch(error) {
    if(stop.signal.aborted) throw stop.signal.reason;
    throw error;
  } finally {
    if(child.exitCode===null && child.pid) {
      child.kill('SIGTERM');
      const kill=setTimeout(()=>child.kill('SIGKILL'),2500);
      await closed;
      clearTimeout(kill);
    }
    process.off('SIGINT',cancel);
    process.off('SIGTERM',cancel);
  }
}

if(process.argv[1] && import.meta.url===pathToFileURL(process.argv[1]).href) {
  try {
    const o=options(process.argv.slice(2));
    if(o.help) console.log(help);
    else {
      if(o.out) {
        const exists=await lstat(o.out).catch(e=>{if(e.code!=='ENOENT') throw e;});
        if(exists) throw new Error('Output path exists. Use a new --out filename.');
        await mkdir(dirname(o.out),{recursive:true});
      }
      const report=JSON.stringify(o.list?list(o.server):await benchmark(o),null,2);
      if(o.out) {
        await writeFile(o.out,report+'\n',{flag:'wx'});
      }
      console.log(report);
    }
  } catch(error) {
    console.error(JSON.stringify({error:error.message}));
    process.exitCode=1;
  }
}
