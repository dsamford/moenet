// Source checkout only. The full target stays on this Windows CPU and no
// worker is started. The sidecar selects the same reference arithmetic as
// native-parity, but k=0 makes every decision with the target alone.
import {createHash} from 'node:crypto';
import {lstat,stat,writeFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import {parseArgs} from 'node:util';
import {mtp,openDecoder} from '../runtime/wan/decoder.mjs';
import {gpuModel} from '../runtime/wan/gpu-model.mjs';
import {digest} from '../runtime/wan/layout.mjs';
import {profiles} from '../runtime/wan/network.mjs';
import {controlIdentity,longIdentity,stageFixture,validateControl} from './native-long.mjs';

const usage='node tools/mxfp4-reference.mjs --model FULL-MXFP4.gguf --head MTP.gguf --out NEW.json [--tokens 16384] [--threads 1|2]';

async function checkFile(file,expected) {
  const info=await stat(file);
  if(!info.isFile()||info.size!==expected.bytes||await digest(file)!==expected.sha256)
    throw Error('Wrong MXFP4 artifact '+file);
}

export async function collectReference(decoder,fixture,identity) {
  const {threads,engine}=identity;
  const {context,promptTokens:stage,inputs,cap}=fixture;
  const expected=controlIdentity(threads,context,engine,fixture,gpuModel('mxfp4').sha256);
  const row=await decoder.run('check',cap,0,profiles.loopback);
  const {k,promptTokens,tokens,text,logitHashes,stop,drafted,accepted,trimmed,prefixes}=row;
  const {cacheBytes,headCacheBytes,cpuProfile}=decoder;
  const local={k,promptTokens,tokens,text,logitHashes,stop,drafted,accepted,trimmed,prefixes,
    cacheBytes,headCacheBytes,cpuProfile};
  const report={kind:'moenet-cpu-reference-v1',device:'CPU',context,threads,stage,inputs,cap,identity,local};
  validateControl(report,expected);
  return report;
}

export async function main(args) {
  const {values:v}=parseArgs({args,options:{
    model:{type:'string'},head:{type:'string'},out:{type:'string'},tokens:{type:'string',default:'16384'},
    threads:{type:'string',default:'1'},help:{type:'boolean'}
  }});
  if(v.help) return console.log(usage);
  if(!v.model||!v.head||!v.out?.endsWith('.json')||!/^[12]$/.test(v.threads)||!/^\d+$/.test(v.tokens))
    throw Error(usage);
  const fixture=await stageFixture(Number(v.tokens));
  const threads=Number(v.threads),model=gpuModel('mxfp4');
  if(process.platform!=='win32'||process.arch!=='x64') throw Error('Use the Windows x64 source build');
  const existing=await lstat(v.out).catch(e=>{if(e.code!=='ENOENT') throw e;});
  if(existing) throw Error('Choose a new CPU reference output path');
  const identity=await longIdentity(threads,fixture.context,fixture,model.sha256);
  console.error('Verifying the full MXFP4 target and prediction head');
  await checkFile(v.model,model);
  await checkFile(v.head,mtp);
  const decoder=await openDecoder(v.model,threads,null,v.head,fixture.inputs,fixture.context,
    {demand:true,longCheck:true,prefixCheck:fixture.promptTokens});
  let report;
  try {report=await collectReference(decoder,fixture,identity);}
  finally {await decoder.close();}
  const data=JSON.stringify(report,null,2)+'\n';
  await writeFile(v.out,data,{flag:'wx'});
  console.log(JSON.stringify({file:v.out,referenceSha256:createHash('sha256').update(data).digest('hex'),
    modelSha256:model.sha256,headSha256:mtp.sha256,promptTokens:report.stage,
    checkpoints:report.local.prefixes.length,generated:report.local.tokens.length},null,2));
}

if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url)
  main(process.argv.slice(2)).catch(e=>{console.error(e.message);process.exitCode=1;});
