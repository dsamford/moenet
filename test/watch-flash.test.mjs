import test from 'node:test';
import assert from 'node:assert/strict';
import {watchFlash} from '../tools/watch-flash.mjs';

const headSha='abcd'.repeat(10),manifestSha256='1234'.repeat(16);
const windowsSha256='56ef'.repeat(16),linuxSha256='badc'.repeat(16);
function pull(changes={}) {
  const repo={id:18,full_name:'dsamford/moenet',private:false};
  return {number:19,state:'open',draft:false,merged:false,updated_at:'2026-12-30T19:31:00Z',
    head:{repo:{...repo},ref:'experiment/flash-multihost',sha:headSha},
    base:{repo:{...repo},ref:'main',sha:'43'.repeat(20)},
    body:['Private content $(must-never-run)','FLASH_TEST_READY='+headSha,
      'FLASH_MANIFEST_SHA256='+manifestSha256,'FLASH_WINDOWS_SHA256='+windowsSha256,
      'FLASH_LINUX_SHA256='+linuxSha256].join('\r\n'),...changes};
}

// Only a mock of execFile is used. No GitHub request or local command.
async function run(rows,args=['--once']) {
  const stdout=[],stderr=[],sleeps=[],requests=[];
  const code=await watchFlash(args,{output:s=>stdout.push(s),diagnostic:s=>stderr.push(s),
    wait:ms=>{sleeps.push(ms);assert.ok(sleeps.length<=rows.length);},
    execute:async (command,argv,options)=>{
      const row=rows[requests.length];
      requests.push({command,argv,shell:options.shell,timeout:options.timeout});
      if(row instanceof Error) throw row;
      return {stdout:typeof row==='string'?row:JSON.stringify(row)};
    }});
  assert.equal(requests.length,rows.length);
  for(const request of requests) assert.deepEqual(request,{
    command:'gh',argv:['api','--hostname','github.com','--method','GET','repos/dsamford/moenet/pulls/19'],
    shell:false,timeout:30000
  });
  assert.doesNotMatch([...stdout,...stderr].join('\n'),/Private content|must-never-run|secret-value/);
  if(code!==0) assert.deepEqual(stdout,[]);
  for(const ms of sleeps) assert.equal(ms,300000);
  return {code,stdout,stderr,sleeps};
}

test('Flash watcher only emits validated hashes after two matching reads',async()=>{
  const p=pull(),result=await run([p,p]);
  assert.equal(result.code,0);
  assert.deepEqual(result.stderr,[]);
  assert.equal(result.stdout.length,1);
  assert.deepEqual(JSON.parse(result.stdout[0]),{status:'ready',pr:19,headSha,manifestSha256,windowsSha256,linuxSha256});
  assert.deepEqual(result.sleeps,[]);
});

test('PR, repository, branch and explicit open/merged state are all required',async()=>{
  for(const change of [
    p=>p.number=18,p=>p.state='other',p=>delete p.draft,p=>delete p.merged,
    p=>p.head.repo.full_name='other/moenet',p=>p.base.repo.private=true,p=>delete p.head.repo.private,
    p=>p.base.repo.id++,p=>delete p.head.repo,p=>p.head.ref='experiment/flash-multihost-X',
    p=>p.base.ref='dev',p=>p.head.sha='0'.repeat(40),p=>p.base.sha='x'.repeat(40)
  ]) {
    const p=pull();change(p);
    assert.equal((await run([p],['--watch'])).code,1);
  }
  for(const changes of [{state:'closed'},{merged:true}])
    assert.equal((await run([pull(changes)],['--watch'])).code,3);
});

test('stale, incomplete and draft notices stay pending',async()=>{
  const stale=pull();
  stale.head.sha='ca'.repeat(20);
  for(const p of [stale,pull({draft:true}),pull({body:null}),pull({body:''}),
      pull({body:pull().body.split('\r\n').slice(0,-1).join('\n')})])
    assert.equal((await run([p])).code,2);
});

test('exact full lines and non-placeholder lowercase hashes must occur once each',async()=>{
  const {body}=pull();
  for(const line of body.split('\r\n').slice(1)) {
    const [key,hash]=line.split('=');
    for(const bad of [' '+line,line+' ',line+'\n'+line,line+'\n'+line.toLowerCase(),
      key+' ='+hash,key+'='+hash.slice(1),key+'=A'+hash.slice(1),key+'='+'0'.repeat(hash.length),
      key+'='+'d'.repeat(hash.length),line+'; echo secret-value']) {
      const p=pull({body:body.replace(line,bad)});
      assert.equal((await run([p])).code,1);
    }
  }
});

test('a new push, manifest, base change, draft or close between reads prevents handoff',async()=>{
  const p=pull(),pushed=pull();
  pushed.head.sha='ad'.repeat(20);
  pushed.body=pushed.body.replace(headSha,pushed.head.sha);
  const rebased=pull();
  rebased.base.sha='34'.repeat(20);
  for(const q of [pushed,rebased,pull({draft:true}),pull({updated_at:'later'}),
      pull({body:p.body.replace(linuxSha256,'f1'.repeat(32))})])
    assert.equal((await run([p,q])).code,2);
  assert.equal((await run([p,pull({state:'closed'})])).code,3);
});

test('a temporary failure discards the first read and the five-minute watcher starts fresh',async()=>{
  const transient=Object.assign(Error('secret-value'),{stderr:'HTTP 502 (secret-value)'});
  const p=pull();
  assert.equal((await run([p,transient])).code,1);
  const result=await run([pull({draft:true}),p,transient,p,p],['--watch']);
  assert.equal(result.code,0);
  assert.deepEqual(result.sleeps,[300000,300000]);
  for(const bad of ['not JSON',null,Error('secret-value'),Object.assign(Error(),{code:'ENOENT'})])
    assert.equal((await run([bad],['--watch'])).code,1);
});

test('help and invalid options never start polling or accept an alternate repository',async()=>{
  const help=await run([],['--help']);
  assert.match(help.stdout[0],/--once.*--watch/);
  assert.equal(help.code,0);
  for(const args of [[],['--once','--watch'],['--repo','other'],['--watch','secret-value']])
    assert.equal((await run([],args)).code,1);
});
