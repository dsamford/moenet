// Stock, unsplit MXFP4 local quality control. Supply public evaluation prompts only.
// node tools/local-original.mjs --plan prompts.json --out results/local/original
// prompts.json is an array of {name, prompt, promptTokens, outputTokens}.
import {spawn} from 'node:child_process';
import {createHash,randomBytes} from 'node:crypto';
import {createReadStream} from 'node:fs';
import {mkdir,readFile,writeFile,stat} from 'node:fs/promises';
import {request} from 'node:http';
import {createServer} from 'node:net';
import {resolve,join} from 'node:path';
import {pathToFileURL,fileURLToPath} from 'node:url';
import {parseArgs} from 'node:util';
import {setTimeout as delay} from 'node:timers/promises';
import {gpuModel} from '../runtime/wan/gpu-model.mjs';
import {list,serverArgs} from '../runtime/text.mjs';

const host='127.0.0.1', model=gpuModel('mxfp4');
const sha=s=>createHash('sha256').update(s).digest('hex');
const validIds=arr=>Array.isArray(arr)&&arr.every(id=>Number.isInteger(id)&&id>=0&&id<262144);
const check=(ok,msg)=>{if(!ok)throw Error(msg);};
export function validatePlan(plan) {
  check(Array.isArray(plan)&&plan.length>0,'Expected nonempty prompt plan');
  const names=new Set();
  for (const row of plan) {
    const {name,prompt,promptTokens,outputTokens}=row;
    check(typeof name==='string'&&name.toLowerCase()!=='model-check'&&/^[a-z0-9][a-z0-9_-]{0,80}$/i.test(name)&&!names.has(name.toLowerCase()),'Invalid or duplicate case name');
    names.add(name.toLowerCase());
    check(typeof prompt==='string'&&prompt.length>0&&!prompt.includes('\0'),'Missing prompt');
    check(Number.isSafeInteger(promptTokens)&&promptTokens>=1&&Number.isSafeInteger(outputTokens)&&outputTokens>0&&outputTokens<=4096&&promptTokens+outputTokens<=32768,'Invalid token budget');
  }
  return Math.max(512,2**Math.ceil(Math.log2(Math.max(...plan.map(p=>p.promptTokens+p.outputTokens)))));
}
export function tokenizeOptions(prompt) {
  return {content:prompt,add_special:true,parse_special:prompt.startsWith('[MODEL_SETTINGS]')};
}
export function completionOptions(row,ids) {
  check(validIds(ids)&&ids.length===row.promptTokens,'Unexpected local prompt token IDs or length for '+row.name);
  return {prompt:ids,n_predict:row.outputTokens,return_tokens:true,cache_prompt:false,
    stream:false,temperature:0,samplers:['temperature'],repeat_penalty:1,presence_penalty:0,
    frequency_penalty:0,ignore_eos:false};
}
export function report(row,ids,response) {
  const {tokens,content,tokens_evaluated,tokens_predicted,stop_type,generation_settings:g,timings}=response;
  completionOptions(row,ids);
  check(!response.truncated&&tokens_evaluated===ids.length,'Context truncated or token count changed');
  check(g?.temperature===0&&g.repeat_penalty===1&&!g.ignore_eos,'Expected greedy settings and EOG');
  check(validIds(tokens)&&tokens.length===tokens_predicted&&tokens.length>0&&tokens.length<=row.outputTokens&&typeof content==='string','Incomplete completion');
  check(stop_type==='eos'||(stop_type==='limit'&&tokens.length===row.outputTokens),'Unexpected termination');
  return {kind:'moenet-local-original-v1',name:row.name,modelSha256:model.sha256,
    promptSha256:sha(row.prompt),promptTokens:ids.length,promptIds:ids,promptIdsSha256:sha(JSON.stringify(ids)),
    addSpecial:true,parseSpecial:tokenizeOptions(row.prompt).parse_special,outputTokens:row.outputTokens,
    generatedTokens:tokens.length,tokens,text:content,stopType:stop_type,stop:stop_type==='eos'?'eog':'cap',naturalEnd:stop_type==='eos',
    capped:stop_type==='limit',generationSettings:g,timings};
}
async function reservePort() {
  const s=createServer();
  return await new Promise((ok,no)=>{
    s.once('error',no).listen(0,host,()=>{
      const port=s.address().port;
      s.close(()=>ok(port));
    });
  });
}
function post(port,key,route,body) {
  return new Promise((ok,no)=>{
    const req=request({host,port,path:route,method:'POST',agent:false,
      headers:{'Content-Type':'application/json',Authorization:'Bearer '+key}},res=>{
      let data='';
      res.setEncoding('utf8');
      res.on('error',no).on('data',s=>{data+=s;}).on('end',()=>{
        try{
          const json=JSON.parse(data);
          if(res.statusCode!==200) throw Object.assign(Error(json.error?.message||'Unexpected status '+res.statusCode),{status:res.statusCode});
          ok(json);
        }catch(err){no(err);}
      });
    });
    req.on('error',no).setTimeout(7200000,()=>req.destroy(Error('Local inference timeout')));
    req.end(JSON.stringify(body));
  });
}
// Optional, trusted local receipt only. It detects a changed file, not a malicious
// editor capable of replacing the receipt. Omit --reuse-model-check to rehash.
export async function modelStamp(file) {
  const s=await stat(file,{bigint:true});
  check(s.isFile()&&s.size===BigInt(model.bytes),'Expected original MXFP4 GGUF size');
  return Object.fromEntries(['dev','ino','size','birthtimeNs','mtimeNs','ctimeNs'].map(k=>[k,String(s[k])]));
}
export function verifyReceipt(receipt,stamp) {
  check(receipt?.kind==='moenet-local-check-v1'&&receipt.sha256===model.sha256&&
    Object.entries(stamp).every(([k,v])=>receipt.stamp?.[k]===v)&&stamp.ino!=='0',
    'Changed model or stale model check. Omit --reuse-model-check to rehash.');
}
async function verifyModel(file,receiptPath,out) {
  const stamp=await modelStamp(file);
  let receipt;
  if(receiptPath) {
    receipt=JSON.parse(await readFile(receiptPath,'utf8'));
    verifyReceipt(receipt,stamp);
    console.log('Using local MXFP4 SHA-256 check from',receipt.verified);
  } else {
    console.log('Verifying original MXFP4 SHA-256');
    const digest=createHash('sha256');
    for await(const buf of createReadStream(file,{highWaterMark:4*1024*1024})) digest.update(buf);
    check(digest.digest('hex')===model.sha256,'Original MXFP4 SHA-256 mismatch');
    check(JSON.stringify(stamp)===JSON.stringify(await modelStamp(file)),'Model changed during hash');
    receipt={kind:'moenet-local-check-v1',sha256:model.sha256,verified:new Date().toISOString(),stamp};
  }
  await writeFile(join(out,'model-check.json'),JSON.stringify(receipt)+'\n',{flag:'wx'});
}
async function main() {
  const {values:v}=parseArgs({options:Object.fromEntries(['model','server','plan','out','cpu-moe','threads','device','reuse-model-check','load-mode','batch'].map(k=>[k,{type:'string'}]))});
  check(v.plan&&v.out,'Required --plan JSON --out NEW_DIRECTORY');
  const plan=JSON.parse((await readFile(v.plan,'utf8')).replace(/^\uFEFF/,''));
  const ctx=validatePlan(plan),out=resolve(v.out);
  const file=resolve(v.model??join(process.env.LOCALAPPDATA??'.','Moenet/models/mxfp4/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf'));
  const server=resolve(v.server??fileURLToPath(new URL('../.cache/llama/llama-server'+(process.platform==='win32'?'.exe':''),import.meta.url)));
  const cpuMoe=Number(v['cpu-moe']??27),threads=Number(v.threads??12);
  check(Number.isInteger(cpuMoe)&&cpuMoe>=0&&cpuMoe<=40&&Number.isInteger(threads)&&threads>=1&&threads<=256,'Check CPU overrides');
  const loadMode=v['load-mode']??'mmap',batch=Number(v.batch??64);
  check(['mmap','none'].includes(loadMode)&&[16,32,64,128,256,512].includes(batch),'Expected --load-mode none|mmap and --batch 16,32,64,128,256,512');
  const device=list(server).find(d=>d.id===(v.device??'Vulkan0'));
  check(device,'No matching local Vulkan device');
  await mkdir(out);
  await verifyModel(file,v['reuse-model-check'],out);
  const key=randomBytes(32).toString('hex'),port=await reservePort();
  const args=serverArgs({model:file,mode:device.vendor,layers:'all',ctx,threads,cpuMoe,reasoningBudget:null},[device],port);
  args[args.indexOf('--verbosity')+1]='3';
  args[args.indexOf('--load-mode')+1]=loadMode;
  args[args.indexOf('--ubatch-size')+1]=String(batch);
  args[args.indexOf('--batch-size')+1]=String(Math.max(128,batch));
  const env={...process.env};
  for(const k of Object.keys(env))if(/^(LLAMA_|GGML_|MOENET_|HF_TOKEN$)/i.test(k))delete env[k];
  env.GGML_VK_ENABLE_MEMORY_PRIORITY='1';
  env.LLAMA_API_KEY=key;
  const proc=spawn(server,args,{windowsHide:true,env,stdio:['ignore','pipe','pipe']});
  console.log('Local inference PID',proc.pid);
  let failure;
  const done=new Promise(ok=>{
    proc.once('error',e=>{failure=e;});
    proc.once('close',code=>{failure??=Error('Local llama-server stopped with code '+code);ok();});
  });
  for(const stream of [proc.stderr,proc.stdout]) {
    let partial='';
    stream.setEncoding('utf8');
    stream.on('data',s=>{
      const lines=(partial+s).split(/\r?\n/);
      partial=lines.pop();
      for(const line of lines) if(/build:|progress =|n_gen =|prompt eval time|eval time|buffer size|offloaded |load failed|failed to|error:|listening on|CUDA error|out of memory/i.test(line)&&!line.includes(key))console.error(line);
    });
  }
  try {
    console.log('Loading standalone GGUF',device.name,{ctx,cpuMoe,threads,loadMode,batch});
    const deadline=Date.now()+600000;
    while(true) {
      if(failure)throw failure;
      try {await post(port,key,'/tokenize',tokenizeOptions('check'));break;}
      catch(e){if((e.code!=='ECONNREFUSED'&&e.status!==503&&e.code!=='ECONNRESET')||Date.now()>deadline)throw e;}
      await delay(500);
    }
    for(const row of plan) {
      if(failure)throw failure;
      const {tokens:ids}=await post(port,key,'/tokenize',tokenizeOptions(row.prompt));
      const body=completionOptions(row,ids);
      console.log(new Date().toISOString(),'Start',row.name,ids.length,sha(row.prompt));
      const answer=report(row,ids,await post(port,key,'/completion',body));
      const output={...answer,device,ctx,cpuMoe,threads,loadMode,batch,modelCheck:v['reuse-model-check']?'reused':'fresh'};
      await writeFile(join(out,row.name+'.json'),JSON.stringify(output)+'\n',{flag:'wx'});
      await writeFile(join(out,row.name+'.txt'),answer.text,{flag:'wx'});
      console.log(new Date().toISOString(),'Done',row.name,answer.generatedTokens,answer.stopType,answer.timings);
    }
  } finally {
    if(proc.exitCode===null&&proc.signalCode===null)proc.kill();
    await done;
  }
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href)main().catch(e=>{console.error(e.message);process.exitCode=1;});
