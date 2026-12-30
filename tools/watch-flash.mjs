// A readiness signal only. Never execute PR text, load code or download
// artifacts. Package users must verify the returned digests independently.
import {execFile} from 'node:child_process';
import {setTimeout as sleep} from 'node:timers/promises';
import {pathToFileURL} from 'node:url';
import {promisify} from 'node:util';

const repo='dsamford/moenet',pr=19,branch='experiment/flash-multihost';
const usage=`node tools/watch-flash.mjs --once | --watch
Read public github.com/${repo} PR #${pr} using gh. Poll every five minutes
with --watch. No downloads, builds, launches or registration changes.
Exit 0 prints validated readiness hashes as JSON after two matching reads.
Exit 2 means pending. Exit 3 means closed or merged. Exit 1 means error.`;
const markerKeys={
  FLASH_TEST_READY:'headSha',
  FLASH_MANIFEST_SHA256:'manifestSha256',
  FLASH_WINDOWS_SHA256:'windowsSha256',
  FLASH_LINUX_SHA256:'linuxSha256'
};
const pending=reason=>({status:'pending',reason});
const error=reason=>({status:'error',reason});
const validHash=(v,n)=>typeof v==='string'&&v.length===n&&/^[0-9a-f]+$/.test(v)&&!/^(.)\1+$/.test(v);

function inspect(data) {
  // GitHub's REST spelling for an OPEN pull request uses state "open"
  // and draft=false. Do not infer either from an absent field.
  if(data?.number!==pr) return error('wrong-pr');
  if(data.state==='closed'||data.merged===true) return {status:'closed'};
  if(data.state!=='open'||data.merged!==false||typeof data.draft!=='boolean') return error('invalid-state');
  const {head,base}=data;
  if(head?.ref!==branch||base?.ref!=='main'||[head,base].some(r=>
    r.repo?.full_name!==repo||r.repo.private!==false)||head.repo.id!==base.repo.id||
    !Number.isSafeInteger(base.repo.id)||base.repo.id<=0) return error('wrong-source');
  if(!validHash(head.sha,40)||!validHash(base.sha,40)) return error('invalid-revision');
  if(data.draft) return pending('draft');
  if(data.body===null) return pending('missing-markers');
  if(typeof data.body!=='string') return error('invalid-body');
  const hashes={};
  for(const line of data.body.split(/\r?\n/)) {
    // Reject duplicate and malformed assignments, even when a valid
    // copy appears elsewhere. Do not trim, expand or evaluate the value.
    const key=line.match(/\b(FLASH_TEST_READY|FLASH_(?:MANIFEST|WINDOWS|LINUX)_SHA256)\s*=/i)?.[1];
    if(!key) continue;
    const field=markerKeys[key],value=line.slice(key.length+1);
    if(!field||!line.startsWith(key+'=')||Object.hasOwn(hashes,field)||
       !validHash(value,field==='headSha'?40:64)) return error('invalid-markers');
    hashes[field]=value;
  }
  if(Object.keys(hashes).length!==Object.keys(markerKeys).length) return pending('missing-markers');
  if(hashes.headSha!==head.sha) return pending('stale-head');
  return {status:'ready',pr,...hashes};
}

async function read(execute) {
  let response;
  try {
    response=await execute('gh',['api','--hostname','github.com','--method','GET',
      'repos/'+repo+'/pulls/'+pr],{timeout:30000,maxBuffer:1024**2,encoding:'utf8',
      windowsHide:true,shell:false,env:{...process.env,GH_PROMPT_DISABLED:'1',GH_NO_UPDATE_NOTIFIER:'1'}});
  } catch(e) {
    // Never expose stderr, tokens or the server response. Only retry
    // recognized transient failures in watch mode.
    if(e.killed||/\b(?:HTTP (?:408|429|5\d\d)|timeout|timed out|connection reset|network is unreachable|no such host|error connecting to|temporary failure|rate limit exceeded)\b/i.test(e.stderr??''))
      return {result:error('transient')};
    return {result:error(e.code==='ENOENT'?'gh-missing':'gh-failed')};
  }
  try {
    const data=JSON.parse(response.stdout);
    return {data,result:inspect(data)};
  } catch {return {result:error('invalid-response')};}
}

async function check(execute) {
  const first=await read(execute);
  if(first.result.status!=='ready') return first.result;
  const second=await read(execute);
  if(second.result.status!=='ready') return second.result;
  const a=first.data,b=second.data;
  if(a.body!==b.body||a.base.sha!==b.base.sha||a.head.sha!==b.head.sha||
     a.updated_at!==b.updated_at||a.base.repo.id!==b.base.repo.id) return pending('changed');
  return second.result;
}

export async function watchFlash(argv,{execute=promisify(execFile),wait=sleep,
  output=console.log,diagnostic=console.error}={}) {
  if(argv.length===1&&argv[0]==='--help') {output(usage);return 0;}
  if(argv.length!==1||!['--once','--watch'].includes(argv[0])) {diagnostic(usage);return 1;}
  for(;;) {
    const result=await check(execute);
    if(result.status==='ready') {output(JSON.stringify(result));return 0;}
    diagnostic(JSON.stringify(result));
    if(result.status==='closed') return 3;
    if(argv[0]!=='--watch'||(result.status==='error'&&result.reason!=='transient'))
      return result.status==='pending'?2:1;
    await wait(5*60*1000);
  }
}

if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url)
  process.exitCode=await watchFlash(process.argv.slice(2));
