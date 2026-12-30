// Offline only. No model, network, certificate or GPU access.
import {readFile} from 'node:fs/promises';
import {parseArgs} from 'node:util';
import {planFlash,planFlashDistributed} from '../runtime/wan/flash-placement.mjs';
const usage='Usage: node tools/flash-plan.mjs SNAPSHOT.json [--run] [--context TOKENS] [--no-mtp] [--whole-only]';
try {
  const {values,positionals}=parseArgs({allowPositionals:true,options:{
    context:{type:'string'},run:{type:'boolean'},'no-mtp':{type:'boolean'},'whole-only':{type:'boolean'},help:{type:'boolean'}
  }});
  if(values.help) console.log(usage);
  else {
    if(positionals.length!==1) throw Error(usage);
    const input=JSON.parse((await readFile(positionals[0],'utf8')).replace(/^\uFEFF/,''));
    let settings=input;
    if(values.run) {
      // A private run may contain tokens, text, identities and Nano costs.
      // Import only usable device budgets and backend reserve identifiers.
      if(!Array.isArray(input?.placement?.devices)) throw Error('Missing placement in saved run');
      settings={devices:input.placement.devices.map(({id,freeBytes,budgetBytes,vramLimitBytes,worker})=>({
        id,freeBytes,vramLimitBytes:vramLimitBytes??budgetBytes,
        ...(worker&&{worker:{backend:worker.backend,arch:worker.arch}})
      }))};
    }
    const planner=values['whole-only']?planFlash:planFlashDistributed;
    const plan=planner({...settings,...(values.context!==undefined&&{context:Number(values.context)}),
      ...(values['no-mtp']&&{mtp:false})});
    console.log(JSON.stringify(plan,null,2));
    if(!plan.fits) process.exitCode=2;
  }
} catch(error) {
  console.error(error.message);
  process.exitCode=1;
}
