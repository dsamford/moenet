import test from 'node:test';
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {gunzipSync,gzipSync} from 'node:zlib';
import {join,basename} from 'node:path';
import {fileURLToPath} from 'node:url';
import {tmpdir} from 'node:os';
import {mkdtemp,rm,readFile,writeFile,readdir} from 'node:fs/promises';
import {RunReporter,reportFiles} from '../tools/gpu-report.mjs';
import {finishExperts,expertsMain} from '../tools/expert-report.mjs';
import {routed,maxContext} from '../runtime/wan/network.mjs';
import {flashRouted,flashId} from '../runtime/wan/flash-model.mjs';
import {askReport,checkPart,frames,packPart,packParts,readPart,readParts,readReportHeader,reportFrame} from '../runtime/wan/run-report.mjs';
import {answerReport,gatherReports} from '../runtime/wan/gpu-site.mjs';

const cli=fileURLToPath(new URL('../tools/gpu-cli.mjs',import.meta.url));
const vector=n=>Array.from({length:512},(_,i)=>i<10?n:0);
const block=id=>({block:id,phase:'verify',evaluatedRows:5,keptRows:4,undecidedRows:0,
  evaluated:vector(5),kept:vector(4)});
const bucket=(ids,stream=1)=>({stream,complete:true,blocks:ids.map(block)});
const snapshot=(model,ids,stream=1)=>({
  kind:'moenet-expert-stats-v1',model,complete:true,droppedBatches:0,
  privateName:'secret-marker',run:'secret-run',coactivations:[{private:'sensitive'}],
  streams:[{...bucket(ids,stream),open:false,promptTokens:1234,startedAt:45}],totals:[block(99)]
});
async function setup(t,share) {
  const root=await mkdtemp(join(tmpdir(),'moenet-expert-report-'));
  for(const [name,value] of [['MOENET_EXPERT_SHARE',share?'1':'0'],['MOENET_EXPERT_PROFILE',root]]) {
    const old=process.env[name];process.env[name]=value;
    t.after(()=>{if(old===undefined) delete process.env[name];else process.env[name]=old;});
  }
  t.after(()=>rm(root,{recursive:true,force:true}));
  return root;
}
function reporter(root,site,sites,profile) {
  const r=new RunReporter({role:site?'worker':'coordinator',site,sites,dir:join(root,'reports'),peer:sites>1,log:()=>{}});
  r.set({profile,rows:4,promptTokens:3});
  r.gpu(site,{device:'Vulkan0',layers:1});
  r.begin();
  return r;
}

test('only an opted-in peer gets a final-position report ask, with failure and old requests unchanged',()=>{
  const part={status:'ok',result:{promptTokens:16384,outputTokens:256}};
  assert.deepEqual(askReport(part,false),reportFrame(frames.ask));
  assert.deepEqual(askReport(part,true,true),reportFrame(frames.ask,undefined,1));
  assert.deepEqual(askReport({...part,status:'failed'},true),reportFrame(frames.ask));
  assert.deepEqual(readReportHeader(askReport(part,true)),{kind:frames.ask,length:0,value:0,finalPosition:16639});
  for(const n of [0,maxContext+1]) assert.throws(()=>readReportHeader(reportFrame(frames.expertAsk,undefined,n)));
  assert.throws(()=>readReportHeader(reportFrame(frames.expertAsk,Buffer.alloc(1),1)));
});

for(const [name,profile,model,ids] of [['Flash','flash-mxfp4',flashId,flashRouted],['Nano','mxfp4','mistral-5-nano-mxfp4',routed]]) {
  test(name+' three-site collection gives only the coordinator the complete expert supplement',async t=>{
    const root=await setup(t,true);
    const sites=[0,1,2].map(i=>reporter(i?join(root,String(i)):root,i,3,profile));
    const received=[];
    for(const [i,r] of sites.entries()) {
      const file=join(root,'profile'+i+'.json');
      const start=Math.floor(ids.length*i/3),end=Math.floor(ids.length*(i+1)/3);
      const local=ids.slice(start,end);
      r.gpu(i,{firstLayer:start+1,lastLayer:end,layers:end-start});
      await writeFile(file,JSON.stringify(snapshot(model,local,i+1)));
      let closed=false;
      r.expertSource(i,{file,stream:i+1,finish:({finalPosition})=>{closed=finalPosition===4;}});
      const part=await r.conclude('ok',{finalPosition:4});
      assert.ok(closed);
      if(!i) continue;
      const wire=packPart(part);
      const text=gunzipSync(wire).toString();
      assert.doesNotMatch(text,/secret-marker|secret-run|sensitive|startedAt|coactivations/);
      assert.match(text,/expertTotals/);
      received.push(readPart(wire,i));
    }
    const returned=[];
    const peers=received.map(part=>({site:part.site,shared:true,part:{part},
      socket:{write(buf,cb){returned.push(buf);cb?.();return true;}}}));
    await gatherReports(sites[0],peers,{ms:2000});
    assert.equal(returned.length,2);
    for(const [i,wire] of returned.entries()) {
      const body=wire.subarray(16);
      assert.doesNotMatch(gunzipSync(body).toString(),/expertTotals|evaluatedRows|secret/);
      assert.equal(readParts(body,received[i]).parts.length,3);
      await sites[i+1].combine(body);
      assert.ok(!(await readdir(sites[i+1].dir)).includes('experts'));
    }
    const [file]=await reportFiles(sites[0].dir);
    const bytes=await readFile(file,'utf8');
    assert.doesNotMatch(bytes,/expertTotals|evaluatedRows|secret/);
    assert.equal(await readFile((await reportFiles(sites[1].dir))[0],'utf8'),bytes);
    const supplement=await readFile(join(sites[0].dir,'experts',basename(file)),'utf8');
    assert.doesNotMatch(supplement,/secret|startedAt|coactivations|modelDigest|1234/);
    const summary=JSON.parse(await expertsMain({file,json:true}));
    assert.ok(summary.complete);
    assert.equal(summary.observedBlocks,ids.length);
    assert.equal(summary.selections.evaluated,ids.length*50);
    assert.equal(summary.selections.kept,ids.length*40);
    const result=spawnSync(process.execPath,[cli,'experts','--state',root,'--json'],{encoding:'utf8'});
    assert.equal(result.status,0,result.stderr);
    assert.deepEqual(JSON.parse(result.stdout),summary);
    assert.match(await expertsMain({file}),/Block 3/);
  });
}

test('local-only workers still finish their own stream, and never send or reflect unknown fields',async t=>{
  const root=await setup(t,false),r=reporter(root,1,2,'mxfp4');
  let finished=false;
  r.expertSource(1,{stream:1,file:join(root,'missing'),finish:()=>{finished=true;}});
  const part=await r.conclude('ok');
  assert.equal(finished,true);
  assert.equal(part.expertTotals,undefined);
  assert.equal(readPart(packPart(part),1).expertTotals,undefined);
  for(const extra of [[{...bucket([3]),privateName:'x'}],[bucket([3]),bucket([4])],[{...bucket([3]),blocks:[{}]}]]) {
    const bad={...part,expertTotals:extra};
    assert.deepEqual(readPart(gzipSync(JSON.stringify(bad)),1),checkPart(part));
    assert.deepEqual(readPart(packPart(bad),1),checkPart(part));
  }
  const server=reporter(root,0,2,'mxfp4');
  const main=await server.conclude('ok');
  assert.doesNotMatch(gunzipSync(packParts([main,{...part,expertTotals:[bucket([3])]}])).toString(),/expertTotals/);
});

test('a two-site report ask finalizes the selected stream and drops a wrong GPU owner',async t=>{
  const root=await setup(t,true),worker=reporter(root,1,2,'mxfp4'),main=reporter(join(root,'main'),0,2,'mxfp4');
  const file=join(root,'profile.json');
  await writeFile(file,JSON.stringify(snapshot('mistral-5-nano-mxfp4',[routed.at(-1)],2)));
  worker.gpu(1,{firstLayer:28,lastLayer:28});
  let end;
  worker.expertSource(1,{file,stream:2,finish:info=>{end=info.finalPosition;}});
  const part=await main.conclude('ok',{result:{promptTokens:3,outputTokens:2}});
  const request=readReportHeader(askReport(part,true));
  let received,reply;
  const socket={write(wire,cb) {
    received=readPart(wire.subarray(16),1);
    reply=reportFrame(frames.reports,packParts([part,received]));
    cb?.();return true;
  }};
  const read=async n=>{const bytes=reply.subarray(0,n);reply=reply.subarray(n);return bytes;};
  await answerReport(worker,socket,read,0,undefined,request.finalPosition);
  assert.equal(end,4);
  assert.equal(received.expertTotals[0].stream,2);
  const rogue={...received,expertTotals:[bucket([routed[0]])]};
  assert.equal(readPart(gzipSync(JSON.stringify(rogue)),1).expertTotals,undefined);
  assert.equal(worker.waiting,false);
});

test('stale profiles, unreadable files and failed streams cannot be attributed to another request',async t=>{
  const root=await setup(t,true),file=join(root,'local.json');
  const profile=snapshot(flashId,[3]);
  await writeFile(file,JSON.stringify(profile));
  const part={role:'worker',status:'ok',options:{profile:'flash-mxfp4'},gpus:[{index:3}]};
  const finish=(source,data=part)=>finishExperts(new Map([[3,source]]),data,undefined,true,1);
  assert.equal(await finish({file,stream:2}),undefined);
  assert.equal(await finish({file,stream:1,finish(){throw Error('diagnostic');}}),undefined);
  const [failed]=await finish({file,stream:1},{...part,status:'stopped'});
  assert.equal(failed.complete,false);
  await writeFile(file,'invalid');
  assert.equal(await finish({file,stream:1}),undefined);
  await assert.rejects(expertsMain({file}),/No expert totals/);
});
