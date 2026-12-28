// Cold process preparation is outside comparisons. Keep both deployments
// alive and explicitly alternate inference, never overlap model execution.
import {parseArgs} from 'node:util';
import {pathToFileURL} from 'node:url';
import {writeFile,readFile,lstat} from 'node:fs/promises';
import {config,run} from '../runtime/wan/suite.mjs';
import {deploy} from './paired-deploy.mjs';
import {check} from './spec-check.mjs';

export function order(runs,probe=true) {
  if(!Number.isInteger(runs)||runs<1||runs>20) throw Error('Expected 1..20 pairs');
  const list=[['compact','warmup'],['direct','warmup']];
  for(let i=1;i<=runs;i++) for(const mode of i%2?['compact','direct']:['direct','compact']) list.push([mode,i]);
  if(probe) list.push(['compact','probe'],['direct','probe']);
  return list;
}
export function scheduler(sequence) {
  let next=0,changed=Promise.withResolvers(),error,running=false;
  const events=[];
  function wake() {
    const prior=changed;
    changed=Promise.withResolvers();
    prior.resolve();
  }
  function cancel(e) {error??=e;wake();}
  async function schedule(mode,step,run) {
    const scheduled=sequence.findIndex(([m,i])=>mode===m&&step===i);
    while(!error&&scheduled>next) await changed.promise;
    if(error) throw error;
    if(running||scheduled!==next) throw Error('Invalid paired inference order');
    running=true;
    const started=new Date().toISOString();
    console.error(started,mode,step);
    try {
      const row=await run();
      events.push({mode,step,started,finished:new Date().toISOString(),wallMs:row.wallMs,tokenHash:row.tokenHash});
      next++;
      return row;
    } catch(e) {cancel(e);throw e;}
    finally {running=false;wake();}
  }
  return {events,schedule,cancel};
}

export async function paired({root,stage,engine,mtp,control,prompts,paths,prefix,runs,smoke=false,diagnostic=false,context='4096'}) {
  if(diagnostic&&(smoke||engine!=='native')) throw Error('Diagnostic pairs require native Linux workers');
  if(!smoke&&runs%2!==0) throw Error('Use an even number of pairs to balance order');
  const ref=JSON.parse(await readFile(control)),threads=ref.threads;
  if(Number(context)!==(ref.context??4096)) throw Error('Context must match the local control');
  const [first,...rest]=Object.keys(JSON.parse(await readFile(prompts)));
  if(!first||rest.length) throw Error('One paired prompt per trial');
  const cap=ref.rows.find(r=>r.k===0&&r.workload===first)?.cap;
  if(!cap) throw Error('Missing local control');
  const clock=scheduler(order(runs,!diagnostic));
  const sessions=[];
  const list=smoke?['direct']:['compact','direct'];
  const file=mode=>prefix+'-'+mode+'.json';
  for(const mode of [...list,'order']) {
    if(await lstat(file(mode)).catch(e=>{if(e.code!=='ENOENT') throw e;})) throw Error('Use a new report prefix');
  }
  try {
    for(const mode of list) {
      console.error(new Date().toISOString(),'Starting',mode,engine);
      const chain=mode==='direct';
      const d=await deploy({root,stage,threads,engine,chain,context:Number(context)});
      sessions.push(d);
    }
    const jobs=sessions.map(async(d,i)=>{
      const mode=list[i];
      try {
        const args=['--dir',d.dir,'--peers',d.peerFile,'--net-paths',paths,'--threads',String(threads),
          '--devices','CPU','--context',context,'--widths','responsive','--tokens',String(cap),
          '--public-prompts',prompts,'--control',control,'--mtp',mtp,'--codec','raw','--runs',String(runs),
          '--out',file(mode),...(smoke||diagnostic?[]:['--probe-recovery'])];
        const c=config(args);
        const deployment={mode,roles:d.roles,coordinator:'Windows',network:'WSL2 NAT',shaped:false,
          ...(diagnostic?{diagnostic:true}:{})};
        const report=await run(c,{deployment,...(smoke?{}:{schedule:(step,fn)=>clock.schedule(mode,step,fn)})});
        if(!smoke&&!diagnostic) check(ref,report);
        return report;
      } catch(e) {clock.cancel(e); throw e;}
    });
    const all=await Promise.allSettled(jobs);
    for(const r of all) if(r.status==='rejected') throw r.reason;
    if(diagnostic&&all.some(r=>r.value.rows.some(row=>!row.matchesGreedy||!row.matchesLogits))) {
      console.error('Native parity failed. Timing is diagnostic only.');
      process.exitCode=2;
    }
    if(!smoke) await writeFile(file('order'),JSON.stringify(clock.events,null,2)+'\n',{flag:'wx'});
    else {
      const row=all[0].value.rows[0];
      console.log(JSON.stringify({matchesGreedy:row.matchesGreedy,matchesLogits:row.matchesLogits,
        firstLogitDifference:row.firstLogitDifference,prompt:row.promptTokens,tokens:row.generatedTokens}));
      if(!row.matchesGreedy||!row.matchesLogits) process.exitCode=2;
    }
  } finally {await Promise.all(sessions.map(d=>d.close()));}
}

if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url) {
  const strings=['root','stage','engine','mtp','control','prompts','paths','prefix','runs','context'];
  const {values:v}=parseArgs({options:{...Object.fromEntries(strings.map(k=>[k,{type:'string'}])),
    smoke:{type:'boolean'},diagnostic:{type:'boolean'}}});
  await paired({engine:'native',control:'results/paired-local.json',prompts:'tools/paired-long.json',
    paths:'results/paired-observed.json',prefix:'results/paired',...v,runs:v.smoke?1:Number(v.runs??4)});
}
