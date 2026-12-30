// The operator supplies a shared, trusted route input and one private config
// per site. A PR notification alone never starts a GPU process or listener.
import {readFile,writeFile,open} from 'node:fs/promises';
import {parse,resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {setTimeout as pause} from 'node:timers/promises';
import {parseArgs} from 'node:util';
import {flashFilesForSite,auditFlashSplit,flashLayout,flashProbe,flashRoute,flashShort,runFlashSite,verifyFlashSite} from '../runtime/wan/flash-runtime.mjs';
import {control,defaultState,joinFlash} from './gpu-registration.mjs';
import {savedFlashLimits} from '../runtime/wan/flash-budget.mjs';
import {linkFormat} from '../runtime/wan/link-format.mjs';
import {flashPins} from '../runtime/wan/flash-expert-pins.mjs';

const usage='node tools/flash-trial.mjs probe LOCAL.json --out SNAPSHOT.json [--state DIR] | layout SPLIT_DIRECTORY | audit SPLIT_DIRECTORY [--hash-threads N] | assemble SETTINGS.json COORDINATOR.json WORKER.json ... --out ROUTE.json [--relay] [--with SITE[,SITE...]] [--wan-format int8] [--lan-format float32] | plan ROUTE.json | verify ROUTE.json LOCAL.json | load ROUTE.json LOCAL.json --out NEW_REPORT.json | run ROUTE.json LOCAL.json --out NEW_REPORT.json [--state DIR] [--wait | --once]\n'+
  'node tools/flash-trial.mjs qualify LOCAL.json --state DIR --pci PCI_ADDRESS (offline Linux gfx906)\n'+
  'Assemble in route order. --relay uses outbound worker connections. Sites are chosen automatically. --with requires the named sites to own layers.\n'+
  'For a direct hop enable --peer-links on --server and on both adjacent flash run workers. Workers may also set --peer-address HOST:PORT [--peer-listen IP:PORT]. Setup failure keeps the relay.\n'+
  'The coordinator matches ready workers by site. To disambiguate, set "workers": {"p620":"ENROLLMENT_ID","lab":"ENROLLMENT_ID"} in its private LOCAL.json.';
const load=async path=>JSON.parse((await readFile(path,'utf8')).replace(/^\uFEFF/,''));
const save=(file,value)=>writeFile(file,JSON.stringify(value,null,2)+'\n',{flag:'wx',mode:0o600});

// A Nano timing is for different kernels and a different block size. Accept
// only explicitly identified Flash samples, per GPU and prefill batch size.
function flashTimes(value) {
  if(!value||typeof value!=='object'||Array.isArray(value)||!Object.keys(value).length||
     Object.entries(value).some(([rows,ms])=>!['8','16'].includes(rows)||!Number.isFinite(ms)||ms<=0||ms>600000))
    throw Error('Expected flashLayerMs per device in milliseconds per layer for 8 or 16 rows');
  return value;
}

// report.json, report-2.json and so on. Never replaces an existing file.
export async function writeNext(out,n,text) {
  const {dir,name,ext}=parse(resolve(out));
  for(;;n++) {
    try {return await writeFile(resolve(dir,name+'-'+n+ext),text,{flag:'wx',mode:0o600});}
    catch(e) {if(e.code!=='EEXIST') throw e;}
  }
}
export async function flashTrial(args) {
  if(args[0]==='qualify') return (await import('./flash-qualify.mjs')).qualifyCommand(args.slice(1));
  const {values,positionals}=parseArgs({args,allowPositionals:true,options:{wait:{type:'boolean'},once:{type:'boolean'},'hash-threads':{type:'string'},out:{type:'string'},state:{type:'string'},'wan-format':{type:'string'},'lan-format':{type:'string'},relay:{type:'boolean'},with:{type:'string',multiple:true},help:{type:'boolean'},
    'peer-links':{type:'boolean'},'peer-address':{type:'string'},'peer-listen':{type:'string'}}});
  const [mode,path,settings]=positionals;
  const direct=values['peer-links']||values['peer-address']!==undefined||values['peer-listen']!==undefined;
  if(direct&&!values.help&&mode!=='run') throw Error('Use --peer-links on flash run for an enrolled worker');
  const formats=values['wan-format']!==undefined||values['lan-format']!==undefined;
  if(values.help) console.log(usage);
  else if(((formats||values.relay||values.with)&&mode!=='assemble')||(values.state!==undefined&&!['probe','run'].includes(mode))||((values.wait||values.once)&&mode!=='run')||(values['hash-threads']!==undefined&&mode!=='audit')) throw Error(usage);
  else if(mode==='layout'&&positionals.length===2&&!values.out) {
    const {manifestSha256,manifest:m}=await flashLayout(path);
    console.log(JSON.stringify({manifestSha256,revision:m.revision,routedGroups:m.layers.length,
      blocks:m.layers.map(l=>l.routed),outputBytes:m.outputBytes,mtpSha256:m.mtp.sha256,payloadsVerified:false}));
  } else if(mode==='audit'&&positionals.length===2&&!values.out)
    console.log(JSON.stringify(await auditFlashSplit(path,values['hash-threads']===undefined?undefined:Number(values['hash-threads']))));
  else if(mode==='probe'&&positionals.length===2&&values.out) {
    const local=await load(path);
    if(typeof local.coordinator!=='boolean'||!local.site) throw Error('Specify site and coordinator for probe');
    const {snapshot}=await flashProbe(local,local.coordinator);
    if(local.flashLayerMs!==undefined) {
      if(!local.flashLayerMs||typeof local.flashLayerMs!=='object'||Array.isArray(local.flashLayerMs))
        throw Error('Expected flashLayerMs keyed by GPU ID');
      for(const [id,value] of Object.entries(local.flashLayerMs)) {
        const card=snapshot.devices.find(d=>d.id===id);
        if(!card) throw Error('Unknown flashLayerMs GPU '+id);
        card.flashLayerMs=flashTimes(value);
      }
    }
    if(values.state!==undefined) {
      const caps=await savedFlashLimits(resolve(values.state));
      for(const d of snapshot.devices) if(Object.hasOwn(caps,d.id)) {
        const bytes=caps[d.id];
        if(!Number.isSafeInteger(bytes)||bytes<=0) throw Error('Invalid saved VRAM limit');
        d.vramLimitBytes=Math.min(d.vramLimitBytes??Infinity,bytes);
      }
    }
    if(local.modelDir) snapshot.manifestSha256=(await flashLayout(local.modelDir)).manifestSha256;
    await save(values.out,snapshot);
  } else if(mode==='assemble'&&positionals.length>=4&&values.out) {
    const {context,epoch,manifestSha256,rows=8,pipeline=5,format,include=[],relay=false,links}=await load(path);
    if(!Array.isArray(include)||typeof relay!=='boolean') throw Error('Expected include as a list of site IDs and relay as a boolean');
    const required=[...new Set([...include,...(values.with??[]).flatMap(list=>list.split(',').map(id=>id.trim()))])];
    const relayed=values.relay||relay;
    if(links!==undefined&&!relayed) throw Error('Flash link estimates require --relay');
    // Whitelist probe fields. Never copy local paths, prompts or TLS material.
    const sites=[];
    for(const file of positionals.slice(2)) {
      const {id,devices,manifestSha256:localHash}=await load(file);
      if(localHash!==undefined&&localHash!==manifestSha256)
        throw Error('Site probe has a different Flash split. Compare flash-layout.json before assembling.');
      if(!Array.isArray(devices)) throw Error('Expected a site probe');
      sites.push({id,devices:devices.map(({id,pci,freeBytes,totalBytes,vramLimitBytes,worker,flashLayerMs})=>{
        if(!pci||!worker?.backend||!worker.arch) throw Error('Missing GPU binding in probe');
        const {backend,arch,expertIpc}=worker;
        const layerMs=flashLayerMs===undefined?undefined:flashTimes(flashLayerMs)[rows];
        return {id,pci,freeBytes,totalBytes,vramLimitBytes,layerMs,worker:{backend,arch,expertIpc}};
      })});
    }
    if(!Number.isSafeInteger(context)) throw Error('Set a context for this trial');
    const snapshot={sites,context,rollback:7,returnHead:true,mtp:true,balancePeers:true,...(required.length&&{include:required})};
    if(format!==undefined&&formats) throw Error('Remove "format" from the settings to choose one for each class of link');
    // Registration measures the links. Longer private chains stay exact.
    const directChain=sites.length>2&&!relayed;
    if(directChain&&formats) throw Error('--wan-format and --lan-format need a route of two sites or --relay. Set "format" in the settings for a longer private chain');
    const options={epoch,manifestSha256,rows,pipeline,...(relayed&&{relay:true,links}),...(format!==undefined||directChain?{format:format??'float32'}:
      {formats:{wan:linkFormat(values['wan-format']??'int8'),lan:linkFormat(values['lan-format']??'float32')}})};
    const {plan,session}=flashRoute(snapshot,options);
    await save(values.out,{snapshot,options});
    console.log(JSON.stringify({executionEnabled:false,fingerprint:session.fingerprint,sites:session.sites.map(s=>s.id),omitted:plan.omitted}));
  } else if(['plan','verify','load','run'].includes(mode)&&positionals.length===(mode==='plan'?2:3)&&
            Boolean(values.out)===(mode==='run'||mode==='load')) {
    const {snapshot,options}=await load(path);
    const {plan,session}=flashRoute(snapshot,options);
    if(mode==='plan') {
      const shards=plan.siteRanges.map((range,i)=>({...range,files:['flash-layout.json','MISTRAL-LICENSE.md',
        ...(!i?[flashPins.spine.file,flashPins.mtp.file]:[]),
        ...flashPins.layers.slice(range.firstLayer-1,range.lastLayer).map(d=>d.file),
        ...(i===plan.siteRanges.length-1?[flashPins.tail.file]:[])]}));
      console.log(JSON.stringify({executionEnabled:false,fingerprint:session.fingerprint,
        manifestSha256:session.manifestSha256,context:session.context,mtpDepth:session.mtpDepth,format:session.format,layerCounts:plan.layerCounts,expertMoves:plan.expertMoves,shards,
        relay:options.relay===true,policy:plan.policy,omitted:plan.omitted,networkEstimate:plan.networkEstimate,
        devices:plan.devices.map(({id,budgetBytes,estimatedVramBytes,spareBytes,stageMs})=>
          ({id,budgetBytes,estimatedVramBytes,spareBytes,stageMs}))},null,2));
    } else {
      const local=await load(settings);
      const index=session.sites.findIndex(s=>s.id===local.site);
      if(index<0||local.coordinator!==(index===0)) throw Error('Incorrect site or coordinator role');
      if(direct) {
        if(!index||!session.relay||session.sites.length<3||local.listen||local.next)
          throw Error('Use --peer-links on --server and on enrolled Flash workers with a relay route of at least three sites');
        if(values['peer-links']) local.peerLinks=true;
        if(values['peer-address']!==undefined) local.peerAddress=values['peer-address'];
        if(values['peer-listen']!==undefined) local.peerListen=values['peer-listen'];
        if(!local.peerLinks) throw Error('Flash peer addresses need --peer-links');
      }
      if(mode==='verify') {
        const m=await verifyFlashSite(local.modelDir,session,index,undefined,local.hashThreads);
        const assigned=flashFilesForSite(m,session,index);
        console.log(JSON.stringify({filesVerified:true,fingerprint:session.fingerprint,manifestSha256:session.manifestSha256,
          assignedFiles:assigned.length,localBytes:assigned.reduce((n,f)=>n+f.bytes,0),transferredBytes:0}));
      } else {
        if(local.approvedFingerprint!==session.fingerprint) throw Error('The site has not approved this route fingerprint');
        // Without TLS endpoints of its own, this site uses its Nano enrollment. The
        // running registration server then does the coordinator's part.
        const enrolled=mode==='run'&&!local.listen&&!local.next,state=resolve(values.state??defaultState);
        if(!enrolled&&values.state!==undefined) throw Error('--state belongs to an enrolled site, without "listen" and "next"');
        if(values.wait&&!(enrolled&&index===0)) throw Error('--wait applies only to the enrolled coordinator. Other sites wait by default.');
        if(values.once&&!(enrolled&&index>0)) throw Error('--once applies only to an enrolled worker');
        if(enrolled&&index===0) {
          let run=await control(state,{command:'flash',route:resolve(path),settings:resolve(settings),out:resolve(values.out),
            cwd:process.cwd(),track:true});
          if(!run?.id||run.fingerprint!==session.fingerprint) throw Error('Flash server did not confirm this request. Check the server version and status.');
          if(values.wait) {
            while(run.status==='running') {
              await pause(1000);
              run=await control(state,{command:'flash-status',id:run.id});
            }
            if(run.status!=='completed') throw Error('Flash request '+run.id+' '+run.status+'. Check the local server log and report.');
          }
          console.log(JSON.stringify(run));
          return;
        }
        // Reserve an exclusive destination before tying up any workers. A
        // failed request leaves an empty file, never a success report.
        const fd=await open(values.out,'wx',0o600);
        const text=r=>JSON.stringify(r,null,2)+'\n';
        // Stop at the first Ctrl+C with the cards unloaded, at once at the second.
        const stop=new AbortController(),interrupt=()=>stop.abort(),signals=['SIGINT','SIGTERM'];
        if(enrolled) for(const s of signals) process.once(s,interrupt);
        let result;
        try {
          if(enrolled&&!values.once) {
            // The worker stays for further requests. Each one gets a report of its own.
            await joinFlash({state,config:local,snapshot,options,keep:true,signal:stop.signal,async onResult(r,n) {
              if(n===1) await fd.writeFile(text(r));
              else await writeNext(values.out,n,text(r));
              console.log(JSON.stringify({completed:true,request:n,fingerprint:r.fingerprint,...r.route}));
            }});
            console.error('The cards are unloaded.');
            return;
          }
          result=enrolled?await joinFlash({state,config:local,snapshot,options,signal:stop.signal}):await runFlashSite(local,snapshot,options,{loadOnly:mode==='load'});
          await fd.writeFile(text(result));
        } finally {
          for(const s of signals) process.off(s,interrupt);
          await fd.close();
        }
        const short=!result.loadOnly&&flashShort(local,result);
        console.log(JSON.stringify(result.loadOnly?result:{completed:!short,fingerprint:result.fingerprint,...result.route,coverage:result.coverage}));
        if(short) throw Error(short);
      }
    }
  } else throw Error(usage);
}

if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url)
  flashTrial(process.argv.slice(2)).catch(error=>{console.error(error.message);process.exitCode=1;});
