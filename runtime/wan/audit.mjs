// Untimed shadow graph. The original local branch receives identical live
// activations and router decisions, and the remote branch drives generation.
import {mkdir,writeFile,lstat} from 'node:fs/promises';
import {dirname} from 'node:path';
import {pathToFileURL} from 'node:url';
import {config} from '../wan.mjs';
import {benchmark} from '../text.mjs';
import {startCluster} from './transport.mjs';
import {profiles} from './network.mjs';

export function verify(row,owners) {
  const sites=owners.flatMap(x=>x.blocks).sort((a,b)=>a-b);
  const rows=row.network.groupRows;
  const checks=row.placement.verified??[];
  if(!checks.length || checks.length!==sites.length*rows.length || checks.length!==row.network.calls)
    throw Error('Missing live graph comparison');
  const stats=owners.map(({blocks,device})=>({blocks,device,vectors:0,badValues:0,maxAbs:0}));
  for(const [i,r] of checks.entries()) {
    if(r.block!==sites[i%sites.length] || r.rows!==rows[Math.floor(i/sites.length)] ||
      !Number.isFinite(r.maxAbs)||r.maxAbs<0||!Number.isInteger(r.bad)||r.bad<0)
      throw Error('Mismatched graph comparison');
    const s=stats.find(x=>x.blocks.includes(r.block));
    s.vectors+=r.rows;
    s.badValues+=r.bad;
    s.maxAbs=Math.max(s.maxAbs,r.maxAbs);
  }
  return {calls:checks.length,vectors:stats.reduce((a,b)=>a+b.vectors,0),stats,
    passed:stats.every(x=>x.vectors>0 && x.badValues===0)};
}

async function main(args) {
  const c=config(args);
  if(!c) {console.log('node runtime/wan/audit.mjs --model PATH --out FILE.json --workers CPU,CPU --predict 4 [--blocks 3,4]');return;}
  if(await lstat(c.out).catch(e=>{if(e.code!=='ENOENT')throw e;})) throw Error('Choose a new output file');
  await mkdir(dirname(c.out),{recursive:true});
  const cluster=await startCluster(c.owners,c.o.model,c.threads);
  try {
    const b=await benchmark({...c.o,runs:1,show:false},{
      bridge:cluster.bridge,passive:true,verify:true,reference:c.reference,
      begin(){cluster.begin(profiles.loopback);},
      end(i,row){return {network:cluster.end(row)};}
    });
    const row=b.runs[0];
    const summary=verify(row,c.owners);
    const report={kind:'nano-graph-audit-v1',created:new Date().toISOString(),model:b.model,engine:b.engine,
      atol:1e-4,rtol:1e-3,vectorWidth:768,devices:c.inventory,prompt:b.prompt,
      reference:c.reference,referenceTensors:row.placement.referenceTensors,
      promptTokens:row.promptTokens,generatedTokens:row.generatedTokens,summary,checks:row.placement.verified};
    await writeFile(c.out,JSON.stringify(report,null,2)+'\n',{flag:'wx'});
    console.log(JSON.stringify(summary,null,2));
    if(!summary.passed) process.exitCode=2;
  } catch(e) {throw cluster.error??e;}
  finally {await cluster.close();}
}
if(process.argv[1] && import.meta.url===pathToFileURL(process.argv[1]).href)
  main(process.argv.slice(2)).catch(e=>{console.error(e.stack);process.exitCode=1;});
