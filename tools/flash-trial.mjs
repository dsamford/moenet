// The operator supplies a shared, trusted route input and one private config
// per site. A PR notification alone never starts a GPU process or listener.
import {readFile,writeFile,open} from 'node:fs/promises';
import {resolve} from 'node:path';
import {parseArgs} from 'node:util';
import {flashProbe,flashRoute,runFlashSite,verifyFlashSite} from '../runtime/wan/flash-runtime.mjs';
import {control,defaultState,joinFlash} from './gpu-registration.mjs';
import {linkFormat} from '../runtime/wan/link-format.mjs';
import {flashPins} from '../runtime/wan/flash-expert-pins.mjs';

const usage='node tools/flash-trial.mjs probe LOCAL.json --out SNAPSHOT.json | assemble SETTINGS.json COORDINATOR.json WORKER.json ... --out ROUTE.json [--wan-format int8] [--lan-format float32] | plan ROUTE.json | verify ROUTE.json LOCAL.json | run ROUTE.json LOCAL.json --out NEW_REPORT.json [--state DIR]';
const load=async path=>JSON.parse((await readFile(path,'utf8')).replace(/^\uFEFF/,''));
const save=(file,value)=>writeFile(file,JSON.stringify(value,null,2)+'\n',{flag:'wx',mode:0o600});
try {
  const {values,positionals}=parseArgs({allowPositionals:true,options:{out:{type:'string'},state:{type:'string'},'wan-format':{type:'string'},'lan-format':{type:'string'},help:{type:'boolean'}}});
  const [mode,path,settings]=positionals;
  const formats=values['wan-format']!==undefined||values['lan-format']!==undefined;
  if(values.help) console.log(usage);
  else if((formats&&mode!=='assemble')||(values.state!==undefined&&mode!=='run')) throw Error(usage);
  else if(mode==='probe'&&positionals.length===2&&values.out) {
    const local=await load(path);
    if(typeof local.coordinator!=='boolean'||!local.site) throw Error('Specify site and coordinator for probe');
    const {snapshot}=await flashProbe(local,local.coordinator);
    await save(values.out,snapshot);
  } else if(mode==='assemble'&&positionals.length>=4&&values.out) {
    const {context,epoch,manifestSha256,rows=8,pipeline=5,format}=await load(path);
    // Whitelist probe fields. Never copy local paths, prompts or TLS material.
    const sites=[];
    for(const file of positionals.slice(2)) {
      const {id,devices}=await load(file);
      if(!Array.isArray(devices)) throw Error('Expected a site probe');
      sites.push({id,devices:devices.map(({id,pci,freeBytes,totalBytes,vramLimitBytes,worker})=>{
        if(!pci||!worker?.backend||!worker.arch) throw Error('Missing GPU binding in probe');
        const {backend,arch,expertIpc}=worker;
        return {id,pci,freeBytes,totalBytes,vramLimitBytes,worker:{backend,arch,expertIpc}};
      })});
    }
    if(!Number.isSafeInteger(context)) throw Error('Set a context for this trial');
    const snapshot={sites,context,rollback:7,returnHead:true,mtp:true};
    if(format!==undefined&&formats) throw Error('Remove "format" from the settings to choose one for each class of link');
    // The usual formats of Nano: int8 over the internet, exact values at home.
    const options={epoch,manifestSha256,rows,pipeline,...(format!==undefined?{format}:
      {formats:{wan:linkFormat(values['wan-format']??'int8'),lan:linkFormat(values['lan-format']??'float32')}})};
    const {session}=flashRoute(snapshot,options);
    await save(values.out,{snapshot,options});
    console.log(JSON.stringify({executionEnabled:false,fingerprint:session.fingerprint}));
  } else if(['plan','verify','run'].includes(mode)&&positionals.length===(mode==='plan'?2:3)&&
            Boolean(values.out)===(mode==='run')) {
    const {snapshot,options}=await load(path);
    const {plan,session}=flashRoute(snapshot,options);
    if(mode==='plan') {
      const shards=plan.siteRanges.map((range,i)=>({...range,files:['flash-layout.json','MISTRAL-LICENSE.md',
        ...(!i?[flashPins.spine.file,flashPins.mtp.file]:[]),
        ...flashPins.layers.slice(range.firstLayer-1,range.lastLayer).map(d=>d.file),
        ...(i===plan.siteRanges.length-1?[flashPins.tail.file]:[])]}));
      console.log(JSON.stringify({executionEnabled:false,fingerprint:session.fingerprint,
        layerCounts:plan.layerCounts,expertMoves:plan.expertMoves,shards,
        devices:plan.devices.map(({id,budgetBytes,estimatedVramBytes,spareBytes})=>
          ({id,budgetBytes,estimatedVramBytes,spareBytes}))},null,2));
    } else {
      const local=await load(settings);
      const index=session.sites.findIndex(s=>s.id===local.site);
      if(index<0||local.coordinator!==(index===0)) throw Error('Incorrect site or coordinator role');
      if(mode==='verify') {
        await verifyFlashSite(local.modelDir,session,index);
        console.log(JSON.stringify({filesVerified:true,fingerprint:session.fingerprint}));
      } else {
        if(local.approvedFingerprint!==session.fingerprint) throw Error('The site has not approved this route fingerprint');
        // Without TLS endpoints of its own, this site uses its Nano enrollment. The
        // running registration server then does the coordinator's part.
        const enrolled=!local.listen&&!local.next,state=resolve(values.state??defaultState);
        if(!enrolled&&values.state!==undefined) throw Error('--state belongs to an enrolled site, without "listen" and "next"');
        if(enrolled&&index===0) {
          console.log(await control(state,{command:'flash',route:resolve(path),settings:resolve(settings),out:resolve(values.out)}));
          process.exit();
        }
        // Reserve an exclusive destination before tying up any workers. A
        // failed request leaves an empty file, never a success report.
        const fd=await open(values.out,'wx',0o600);
        let result;
        try {
          result=enrolled?await joinFlash({state,config:local,snapshot,options}):await runFlashSite(local,snapshot,options);
          await fd.writeFile(JSON.stringify(result,null,2)+'\n');
        } finally {await fd.close();}
        console.log(JSON.stringify({completed:true,fingerprint:result.fingerprint,...result.route}));
      }
    }
  } else throw Error(usage);
} catch(error) {console.error(error.message);process.exitCode=1;}
