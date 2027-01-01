// Opt-in, isolated localhost only. This launches two real GPU processes.
// Supply a trusted private request, worker admission and both executables.
// Combined device budgets must fit the reserved hardware.
import {spawn} from 'node:child_process';
import {createHash} from 'node:crypto';
import {cpus} from 'node:os';
import {join,resolve} from 'node:path';
import {mkdirSync,readFileSync,writeFileSync,openSync,closeSync} from 'node:fs';
import assert from 'node:assert/strict';
import {withTransport} from '../../transport/tests/fixture.mjs';
import {audit} from './round-audit.mjs';

const [base,launcher,worker,template,admission,output]=process.argv.slice(2);
assert(output,'Expected MAIN TRANSPORT GPU_EXE REQUEST.json ADMISSION.json NEW_RESULTS_DIR');
const read=file=>JSON.parse(readFileSync(file,'utf8').replace(/^\uFEFF/,''));
const link=resolve(launcher),exe=resolve(worker),out=resolve(output);
const request=read(template),site=read(admission);
assert(!request.remote && request.plan?.family===site.family);
assert(site.rows===16 && site.rollback===7);
const flash=site.family==='flash';
if(flash){
  assert(site.residual_only===true && !request.draft?.dflash2);
  assert.equal(request.plan.shards.length,3);
  const pins=request.plan.shards.map(s=>{assert(/^[a-f0-9]{64}$/i.test(s.sha256));return Buffer.from(s.sha256,'hex')});
  assert.equal(site.target_sha256,createHash('sha256').update(Buffer.concat(pins)).digest('hex'));
}else{
  assert(site.family==='nano' && request.draft?.dflash2 && !site.residual_only);
  assert(request.plan.tile===16 && request.plan.shards.length===1);
  assert.equal(site.target_sha256??site.dflash2_target_sha256,request.plan.shards[0].sha256);
}
assert.equal(site.capacity,request.plan.capacity);
assert(request.plan.logits);
assert(Number.isSafeInteger(site.prompt_tokens) && site.prompt_tokens>0,'Set the exact tokenized admission prompt length for audited generation');
const {first,end}=site.stage;
const {network,link_format,feature_format,residual_only}=site;
const snapshot=()=>cpus().reduce(([i,t],{times:x})=>[i+x.idle,t+x.idle+x.user+x.sys+x.nice+x.irq],[0,0]);
mkdirSync(out,{mode:0o700});
const saveLog=(file,data)=>writeFileSync(join(out,file),data,{flag:'wx',mode:0o600});
await withTransport(base,async({listen,dial,save,launch,sha})=>{
  const config={protocol:'moenet-prefill/2',plan_sha256:sha(readFileSync(admission)),
    timeout_ms:60000,establishment_timeout_ms:600000,heartbeat_ms:5000,handshake_ms:10000,shutdown_ms:60000};
  const gpu={exe,sha256:sha(readFileSync(exe)),plan:resolve(admission)};
  const transport={file:link,sha256:sha(readFileSync(link))};
  const [idle,total]=snapshot();
  // The transport owns all deadlines and graceful worker teardown. Never
  // apply the short timeout used by the simulated fault tests to a card.
  const listener=launch(link,{...listen,...config,worker:gpu},0);
  const port=await listener.port();
  const file=save('dial',JSON.stringify({...dial(port),...config}));
  const endpoint={transport,link:{file,sha256:sha(readFileSync(file))},timeout_ms:600000};
  const plan={...request,remote:[{first,end,network,link_format,feature_format,residual_only,endpoint}]};
  const spec=save('coordinator',JSON.stringify(plan));
  const log=join(out,'coordinator.log'),result=join(out,'result.json');
  const fd=openSync(log,'wx',0o600);
  const processDone=new Promise((done,fail)=>{
    const p=spawn(exe,['generate',spec,result],{stdio:['ignore','ignore',fd],windowsHide:true,
      env:{...process.env,MOENET_PREFIX_CHECK:String(site.prompt_tokens)}});
    p.on('error',fail);
    p.on('close',done);
  });
  closeSync(fd);
  const code=await processDone;
  // Before authentication the listener has no GPU worker. After a link
  // failure, let its own EOF and drain logic finish.
  const remote=await listener.done;
  saveLog('site.log',remote.log+'\n');
  assert.equal(code,0,'coordinator failed, check private logs');
  assert.equal(remote.code,0,'worker failed, check private logs');
  const reply=read(result);
  const evidence=audit(plan,reply,readFileSync(log,'utf8'));
  assert.equal(reply.speculation?.drafter,flash?(request.draft?'mtp':undefined):'dflash2');
  const [i,t]=snapshot();
  const summary={worker:gpu.sha256,transport:transport.sha256,request:sha(readFileSync(template)),
    admission:config.plan_sha256,hostBusyPct:t>total?100*(1-(i-idle)/(t-total)):null,
    prompt:evidence.promptTokens,generated:evidence.generated,speculation:reply.speculation,
    link:reply.remote[0],tokenSha:evidence.tokenSha,logitSha:evidence.logitSha};
  saveLog('summary.json',JSON.stringify(summary,null,2)+'\n');
  console.log(JSON.stringify(summary));
});
