import {experiment} from '../runtime/wan/gpu-experiment.mjs';
import {parseArgs} from 'node:util';
import {spawnSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {createReadStream,existsSync} from 'node:fs';
import {readFile} from 'node:fs/promises';
import {join,resolve} from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';
import {deviceMemory} from '../runtime/wan/gpu-memory.mjs';
import {gpuInventory} from '../runtime/wan/gpu-list.mjs';
import {stayAwake} from '../runtime/wan/awake.mjs';
import {nativeInventory,nativeWorker} from '../runtime/wan/gpu-native.mjs';
import {gpuBin,installRoot,bundleFile} from '../runtime/wan/gpu-bin.mjs';
import {startServer,joinServer,shareFolder,watchElastic,control,defaultState,defaultPort} from './gpu-registration.mjs';
import {setupMain} from './gpu-setup.mjs';
import {defaultGpuPipeline} from '../runtime/wan/lanes.mjs';
import {runSite} from './gpu-sites.mjs';
import {layerHelp,layersMain} from './gpu-layers.mjs';
import {followFetch} from './gpu-share.mjs';
import {reportFiles,reportMain} from './gpu-report.mjs';
import {expertsMain} from './expert-report.mjs';
import {defaultGpuPolicy,gpuDraftSelection} from './gpu-plan.mjs';

const help=[
  'Moenet GPU trial. Use moenet.cmd on Windows or ./moenet on Linux.',
  '  experts [RUN_REPORT.json] [--state DIR] [--json] shows private expert totals for the coordinator request.',
  '  --server --bind IP [--port N] [--profile iq2|mxfp4|mxfp4-q8] [--model-dir DIR] [--head FILE] [--coordinator-device Vulkan0]',
  '  flash connect --site NAME --model-dir DIR [--peer-links] | flash auto LOCAL.json --settings POLICY.json --out REPORT.json [--wait]',
  '  flash --help | flash run ROUTE.json LOCAL.json --out NEW_REPORT.json [--state DIR] [--wait | --once] [--peer-links]',
  '  --join HOST --pin SHA256 --enroll-only [--port N] [--hostname NAME] [--state DIR] installs credentials without model sync.',
  '  --join HOST --pin SHA256 [--port N] [--profile iq2|mxfp4|mxfp4-q8] [--hostname NAME] [--worker-devices Vulkan0,Vulkan1]',
  '              [--model-dir DIR] [--sync-only | --allow-inference]',
  '  --worker [--profile iq2|mxfp4|mxfp4-q8] [--model-dir DIR] [--sync-only | --allow-inference [--cache-only [--resident]]]',
  '  --worker --profile mxfp4 --sync-only --full-cache keeps every layer on the worker. With the four segment files it needs two GPUs.',
  '  --cache-only requires a verified existing cache on both sites. No model transfer or automatic fallback.',
  '  --resident checks both sites between runs and reloads if the layer split needs to change. Use release CODE or wait 5 minutes idle.',
  '  Fully native sites automatically time each GPU at 8 and 16 rows and cache the results in --state.',
  '  --server and fixed --worker can override ms per layer for all local GPUs, e.g. --layer-ms Vulkan0=1.38:1.8 for 8:16 rows.',
  '  --server --resident-experts FILE reads private Nano/Flash hardware and profile settings at startup for automatic placement.',
  '  --server --private-experts FILE uses a finished Nano layout whose expert numbers stay on the machine that owns them. See docs/private-experts.md.',
  '  --server --private-placement exact|inexact plans Nano from owner-approved private prices. Only inexact allows mixed native kernels.',
  '  --server, --join, --worker accept --vram-limit Vulkan0=23GB,Vulkan1=24GiB',
  '  --server, --join, --worker accept --backend vulkan|native and --experts int8|nvfp4, or a list such as Vulkan0=native,Vulkan1=vulkan.',
  '  Each site chooses for its own GPUs at every start. Vulkan is the default and required for iq2. A Mac is a worker only and always uses Metal.',
  '  Native workers require --profile mxfp4 or mxfp4-q8 on both sites and use int8 unless --experts nvfp4 selects a compatible Blackwell GPU.',
  '  Local caps persist per --state. Use --vram-limit auto to return to current free memory.',
  '  Both sites default to iq2. Specify the same --profile mxfp4 or mxfp4-q8 on both ends for every MXFP4 session.',
  '  Reconnect with --worker to reuse credentials. MXFP4 uses a separate model directory.',
  '  watch | list | approve CODE | deny CODE | release CODE | revoke CODE | stop',
  '  --worker --profile mxfp4 --auto-gpus --cache-only --resident --allow-inference --tail',
  '  --auto-gpus lets an enrolled Linux host change the GPU list between requests. Omit it to keep the enrolled list.',
  '  run CODE --tokens 16384 [--output-tokens 2-4096] [--extended-handover] --out FILE [--reference FILE] [--pipeline N|auto] [--rows 8|16|auto] [--draft adaptive|fixed|fixed-3..7|cost|marginal|history|extend|ahead[-F-N] | --replay-prefix FILE] [--return full|head] [--warm-up | --no-warm-up]',
  '  run without CODE plans over all ready machines: which take part, in which order, and the layers of each. --with CODE forces one in, --without CODE leaves one out, both repeatable.',
  '  --peer-links on --server and on two workers lets those two exchange data directly. A worker that can be reached names --peer-address HOST:PORT, and --peer-listen IP:PORT if it differs. Off by default.',
  '  Every machine beside the coordinator needs layer files and this release for a session of three or more. A machine that would only slow the output stays unused, and the reason is shown.',
  '  run CODE --prompt-file FILE [--reasoning low|high|max] --out FILE [--answer FILE] sends your own UTF-8 text as one user message in the chat format. --reasoning defaults to high.',
  '  run CODE --prompt-ids FILE --out FILE [--answer FILE] uses token ids exactly as given, for example a whole conversation.',
  '  Both generate until the model ends or --output-tokens (4096 by default). --tokens reserves a session size for longer prompts later. --answer NAME.json also saves the token ids.',
  '  Default --pipeline '+defaultGpuPipeline+' uses the largest supported window. Upgraded registered sites allow up to 128 frames and 1024 joined rows.',
  '  Direct execute allows up to 16 frames. Older registrations allow 8 or 16. Warm-up and --rows auto remain enabled by default.',
  '  Drafting defaults to --draft '+defaultGpuPolicy+' in a seven-slot session, or fixed (3) with older registered workers. Release to change the rollback window.',
  '  Registered runs accept --draft fixed-3 through fixed-7, cost, marginal, history or extend on a seven-slot session.',
  '  --draft ahead sends batches before earlier replies are back (pattern 1 guess, then 2 per batch). ahead-1-4 or ahead-3-3 choose another pattern. Both sites need support.',
  '  --draft extend adds up to three previously verified tokens to the same batch as four MTP proposals.',
  '  MXFP4 worker --tail with --sync-only downloads just the tail. Use --tail with --cache-only --resident to allow --return head.',
  '  After each request both registered sites save the same run report (timings only, no text) in reports below --state.',
  '  report [FILE] prints one, by default the newest. report --compare [FILE_A FILE_B] compares two. Add --json for data, --state DIR for another identity.',
  '  --server accepts --bind-internal IP and --bind-external IP instead of --bind. A connection over the internal address counts as local network, over the external one as internet.',
  '  --join and --worker accept them for their own side of the connection. Plain --bind decides automatically: private addresses at both ends and at most 5 ms.',
  '  --server, --join, --worker accept --local-peer and --internet-peer CODE|ADDRESS|SUBNET, repeatable and before every other rule. The coordinator\'s code is its pin.',
  '  Each saves its list in --state. Use auto to empty it. A peer option or bound address on one site beats the automatic result of the other. If two settings disagree, the link counts as internet. TLS and approval never change.',
  '  --server and run accept --wan-format and --lan-format float32|bf16|int8 for the values sent over internet and local network links. bf16 and int8 round. The default is int8 over the internet and float32 locally, for iq2 and for older workers.',
  '  Use PREFILL:DECODE to change at the first generated batch, e.g. --wan-format int8:bf16.',
  '  --server, --join, --worker accept --no-report. Then neither site sends timings.',
  '  Direct sites must agree on --rows and --draft. Use --rows 8 --draft fixed with an older direct worker.',
  layerHelp,
  '  --worker, --join accept --layers FIRST-LAST to keep that range here instead of the planned one. --full-cache keeps all 28.',
  '  --windows-device and --linux-devices are older names of --coordinator-device and --worker-devices. They say nothing about the operating system.',
  '  fetch CODE --model flash|iq2|mxfp4|mxfp4-q8 [--parts all | spine,mtp,1-12,tail] --model-dir DIR [--max-mbps N] [--layout-sha256 HEX]',
  '              gets model files from an enrolled worker that shares them. Each file is checked against the pinned SHA-256. Repeat the command to continue, --cancel to stop.',
  '  --worker --share-model DIR [--max-mbps N] [--layout-sha256 HEX] lets this worker\'s coordinator read the known model files in DIR until you stop it. Runs beside --worker for inference.',
  '  Before its first session a native card runs a short self-test, unless this release was tested with the same card, driver version and library. The result is kept in --state.',
  '  --coordinator-device Vulkan0,Vulkan1 uses more coordinator GPUs. The first one also runs the decoder. Needs layer files on both sites.',
  '  inventory | verify | setup --help',
  '  describe | check | execute  --config FILE --tokens N [--output-tokens N] [--pipeline 1-16|auto] [--rows 8|16|auto] [--draft fixed-4|adaptive|fixed|ahead]',
  '  Windows execute also requires --out FILE and accepts --reference FILE and --warm-up | --no-warm-up',
  '  Registration defaults to TCP '+defaultPort+' and state directory '+defaultState+'.',
  '  Use --state DIR for separate identities. Confirm worker codes over a trusted channel.',
  '  Approval authorizes transfer of the assigned model layers. Use --sync-only to skip worker GPU timing and inference.'
].join('\n');

async function verify() {
  const info=JSON.parse(await readFile(bundleFile,'utf8'));
  if(info.platform!==process.platform||info.arch!==process.arch) throw Error('Wrong platform bundle');
  const files=Object.entries(info.sha256);
  if(!files.length) throw Error('Empty bundle manifest');
  for(const [name,expected] of files) {
    if(!/^[a-zA-Z0-9._/-]+$/.test(name)||name.includes('..')||name.startsWith('/')) throw Error('Bad manifest path');
    const hash=createHash('sha256');
    for await(const b of createReadStream(join(installRoot,name))) hash.update(b);
    if(hash.digest('hex')!==expected) throw Error('File checksum mismatch '+name);
  }
  console.log('Verified '+files.length+' files in '+(info.version??info.source)+' '+info.platform+' '+info.arch);
}

const roleNames={'coordinator-device':'windows-device','worker-devices':'linux-devices'};

async function main([command,...args]) {
  if(['--watch','--list','--approve','--deny','--revoke','--stop'].includes(command)) command=command.slice(2);
  if(!command||command==='--help'||command==='help') return console.log(help);
  if(command==='--server'&&process.platform==='darwin') throw Error('A Mac can only be a worker, not the coordinator');
  stayAwake(command,args);
  if(command==='flash') return (await import('./flash-trial.mjs')).flashTrial(args);
  if(command==='verify') return verify();
  if(command==='setup') return setupMain(args);
  if(command==='layers') return layersMain(args);
  if(command==='inventory') {
    if(process.platform==='darwin') return console.log(JSON.stringify(await gpuInventory()));
    const bin=join(gpuBin(),'moenet-vulkan-info'+(process.platform==='win32'?'.exe':''));
    const result=spawnSync(bin,[],{windowsHide:true,stdio:['ignore','pipe','inherit'],encoding:'utf8',timeout:60000});
    if(result.error) throw result.error;
    if(result.stdout?.trim()) {
      const info=await deviceMemory(JSON.parse(result.stdout));
      if(existsSync(join(gpuBin(),nativeWorker()))) info.native=await nativeInventory().catch(e=>({error:e.message}));
      console.log(JSON.stringify(info));
    }
    process.exitCode=result.status??1;
    return;
  }
  const commands={
    report:['state','compare','json'],
    experts:['state','json'],
    '--server':['resident-experts','private-experts','private-placement','peer-links','layer-ms','wan-format','lan-format','bind-internal','bind-external','local-peer','internet-peer','no-report','backend','experts','bind','port','profile','vram-limit','model-dir','head','windows-device','state'],
    '--join':['enroll-only','peer-links','peer-address','peer-listen','bind-internal','bind-external','local-peer','internet-peer','no-report','backend','experts','port','hostname','pin','linux-devices','profile','vram-limit','model-dir','state','layers','sync-only','allow-inference'],
    '--worker':['share-model','max-mbps','layout-sha256','peer-links','peer-address','peer-listen','auto-gpus','layers','bind-internal','bind-external','local-peer','internet-peer','no-report','backend','experts','tail','full-cache','resident','cache-only','layer-ms','profile','vram-limit','model-dir','state','sync-only','allow-inference'],
    run:['prompt-ids','prompt-file','reasoning','answer','wan-format','lan-format','return','tokens','output-tokens','extended-handover','replay-prefix','out','reference','pipeline','rows','draft','warm-up','no-warm-up','with','without','state'],watch:['state'],list:['state'],stop:['state'],
    fetch:['model','parts','model-dir','max-mbps','layout-sha256','cancel','state'],release:['state'],approve:['state'],deny:['state'],revoke:['state'],
    check:['config','tokens','output-tokens','pipeline','rows','draft'],describe:['config','tokens','output-tokens','pipeline','rows','draft'],execute:['config','tokens','output-tokens','out','reference','pipeline','rows','draft','warm-up','no-warm-up']
  };
  if(!Object.hasOwn(commands,command)) throw Error('Unknown command. Run --help');
  const files=command==='report',positional=files||['experts','--join','fetch','release','approve','deny','revoke','run'].includes(command);
  const options=Object.fromEntries(commands[command].map(k=>[k,{type:['enroll-only','auto-gpus','peer-links','extended-handover','tail','full-cache','sync-only','allow-inference','warm-up','no-warm-up','cache-only','resident','no-report','compare','json','cancel'].includes(k)?'boolean':'string',multiple:['local-peer','internet-peer','with','without'].includes(k)}]));
  // The older names stand for the two roles, not for an operating system.
  for(const [alias,key] of Object.entries(roleNames)) if(options[key]) options[alias]=options[key];
  const {values:v,positionals}=parseArgs({args,options,allowPositionals:positional});
  for(const [alias,key] of Object.entries(roleNames)) if(v[alias]!==undefined) {
    if(v[key]!==undefined) throw Error('--'+alias+' is another name for --'+key+'. Use one of them');
    v[key]=v[alias];
    delete v[alias];
  }
  if(command==='experts') {
    if(positionals.length>1) throw Error('Specify one coordinator run report');
    const file=positionals.length?resolve(positionals[0]):(await reportFiles(join(resolve(v.state??defaultState),'reports'))).at(-1);
    return console.log(await expertsMain({file,json:v.json}));
  }
  if(files) return console.log(await reportMain({files:positionals.map(f=>resolve(f)),dir:join(resolve(v.state??defaultState),'reports'),json:v.json,compare:v.compare}));
  // A run without a code chooses among all ready machines.
  if(positionals.length!==Number(positional)&&!(command==='run'&&!positionals.length)) throw Error('Expected a single '+(command==='--join'?'hostname':'worker code'));
  if(v['warm-up']&&v['no-warm-up']) throw Error('Choose one warm-up setting');
  if(command!=='run'&&v.draft!==undefined) gpuDraftSelection(v.draft);
  if(command==='--server') {
    const server=await startServer(v);
    for(const sig of ['SIGINT','SIGTERM']) process.once(sig,()=>void server.close());
    return;
  }
  if(command==='--worker'&&v['share-model']!==undefined) {
    const extra=Object.keys(v).filter(k=>!['share-model','max-mbps','layout-sha256','state','bind-internal','bind-external'].includes(k));
    if(extra.length) throw Error('--share-model is a separate program. Start it without --'+extra.join(', --')+', beside the worker for inference');
    return shareFolder(v);
  }
  if(command==='--worker'&&(v['max-mbps']!==undefined||v['layout-sha256']!==undefined)) throw Error('--max-mbps and --layout-sha256 need --share-model');
  if(command==='--worker'&&v['auto-gpus']) return watchElastic(v);
  if(command==='--join'||command==='--worker') return joinServer({...v,join:positionals[0]});
  if(['describe','check','execute'].includes(command)) return runSite({...v,[command]:true});
  const state=resolve(v.state??defaultState);
  if(command==='watch') {
    let prev='';
    for(;;) {
      const status=await control(state,{command:'list'});
      const text=JSON.stringify(status,null,2);
      if(text!==prev) console.log(new Date().toISOString(),text);
      prev=text;
      await delay(1500);
    }
  }
  const id=positionals[0]?.toLowerCase();
  if(command==='fetch') {
    if(!v.cancel&&(!v.model||!v['model-dir'])) throw Error('fetch needs --model and --model-dir');
    console.log(await control(state,{command,id,model:v.model,parts:v.parts,dir:v['model-dir']&&resolve(v['model-dir']),pin:v['layout-sha256'],maxMbps:v['max-mbps'],cancel:v.cancel}));
    if(!v.cancel) await followFetch(()=>control(state,{command:'list'}));
    return;
  }
  const result=await control(state,{command,id,with:v.with?.map(x=>x.toLowerCase()),without:v.without?.map(x=>x.toLowerCase()),tokens:v.tokens&&Number(v.tokens),pipeline:v.pipeline,rows:v.rows,warmup:v['no-warm-up']?false:v['warm-up'],
    returnMode:v.return,wanFormat:v['wan-format'],lanFormat:v['lan-format'],...experiment(v.draft,v['replay-prefix']&&resolve(v['replay-prefix'])),extendedHandover:v['extended-handover'],outputTokens:v['output-tokens']===undefined?undefined:Number(v['output-tokens']),
    promptIds:v['prompt-ids']&&resolve(v['prompt-ids']),promptFile:v['prompt-file']&&resolve(v['prompt-file']),reasoning:v.reasoning,answer:v.answer&&resolve(v.answer),
    out:v.out&&resolve(v.out),reference:v.reference&&resolve(v.reference)});
  console.log(typeof result==='string'?result:JSON.stringify(result,null,2));
}

main(process.argv.slice(2)).catch(e=>{
  console.error('Moenet error. '+e.message);
  process.exitCode=1;
});
