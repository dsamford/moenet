// A private Windows/WSL2 diagnostic. Each socket is opened by Windows
// except the WSL loopback control. Only the application payload is counted.
import {execFile,spawn} from 'node:child_process';
import {randomBytes} from 'node:crypto';
import {once} from 'node:events';
import {readFile,writeFile} from 'node:fs/promises';
import {networkInterfaces} from 'node:os';
import {createInterface} from 'node:readline';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {promisify} from 'node:util';
import assert from 'node:assert/strict';
import {labTls} from '../runtime/wan/lab-tls.mjs';
import {listenChain,dialChain} from '../runtime/wan/chain-tls.mjs';
import {limit,send} from '../runtime/wan/peer.mjs';
import {residential} from '../runtime/wan/network.mjs';
import {routeEdges} from '../runtime/wan/route.mjs';

const timeout=90000, echoBytes=16, bulkBytes=32*1024*1024;
const probes=200, repeats=5, warmEcho=20, warmBulk=4*1024*1024;
const distribution=process.env.MOENET_WSL_DISTRO??'Ubuntu-D';
let linuxNode=process.env.MOENET_WSL_NODE??'.nvm/versions/node/v22.21.1/bin/node';
const pairs=[
  ['C-W0','windows'],['C-W1','cross'],['C-W2','windows'],['C-W3','cross'],
  ['W0-W1','cross'],['W2-W1','cross'],['W2-W3','cross'],['WSL-local','wsl']
];
const markers={ok:Buffer.from('OK'),done:Buffer.from('DONE')};

// Retain surplus bytes if an ACK and the next transmission arrive together.
// Bulk reads only count received bytes. TLS provides integrity on the stream.
function receiver(socket) {
  const chunks=socket[Symbol.asyncIterator]();
  let rest=Buffer.alloc(0);
  return async function take(size,keep=false) {
    const out=keep?Buffer.allocUnsafe(size):null;
    for(let offset=0;offset<size;) {
      if(!rest.length) {
        const {value,done}=await chunks.next();
        if(done) throw Error('Truncated measurement stream');
        rest=value;
      }
      const n=Math.min(rest.length,size-offset);
      if(keep) rest.copy(out,offset,0,n);
      rest=rest.subarray(n);
      offset+=n;
    }
    return out;
  };
}

async function measure(socket,client) {
  const take=receiver(socket);
  const body=randomBytes(bulkBytes),ping=body.subarray(0,echoBytes);
  const raw={rttMs:[],bulkMs:[]};
  const elapsed=start=>Number(process.hrtime.bigint()-start)/1e6;
  async function sample(active,count,record) {
    const echo=count===echoBytes;
    if(active) {
      const bytes=echo?ping:body.subarray(0,count);
      const expected=echo?bytes:markers.ok;
      const start=process.hrtime.bigint();
      await send(socket,bytes);
      const response=await take(expected.length,true);
      const ms=elapsed(start);
      assert.ok(response.equals(expected),'Unexpected measurement response');
      if(record) raw[echo?'rttMs':'bulkMs'].push(ms);
    } else {
      const received=await take(count,echo);
      await send(socket,echo?received:markers.ok);
    }
  }
  // Exclude the handshake, random payload generation and cold samples.
  await send(socket,markers.ok);
  assert.ok((await take(markers.ok.length,true)).equals(markers.ok));
  for(const active of [client,!client]) {
    for(let i=-warmEcho;i<probes;i++) await sample(active,echoBytes,i>=0);
  }
  for(let i=-1;i<repeats;i++) {
    const first=i%2===0?client:!client;
    for(const active of [first,!first]) await sample(active,i<0?warmBulk:bulkBytes,i>=0);
  }
  await send(socket,markers.done);
  assert.ok((await take(markers.done.length,true)).equals(markers.done));
  return raw;
}

async function endpoint(role) {
  const input=[];
  for await(const part of process.stdin) input.push(part);
  const {cross,...opts}=JSON.parse(Buffer.concat(input));
  let listener,socket;
  try {
    if(role==='server') {
      const host=cross?networkInterfaces().eth0?.find(n=>n.family==='IPv4'&&!n.internal)?.address:'127.0.0.1';
      if(!host||cross&&process.platform!=='linux') throw Error('No WSL NAT interface');
      listener=await listenChain({...opts,host,port:0});
      console.log(JSON.stringify({host,port:listener.port}));
      socket=await limit(listener.accept(),timeout);
    } else socket=await dialChain(opts);
    assert.equal(socket.getProtocol(),'TLSv1.3');
    const result=await limit(measure(socket,role==='client'),timeout);
    console.log(JSON.stringify({node:process.version,platform:process.platform,cipher:socket.getCipher().name,...result}));
  } finally {
    socket?.destroy();
    await listener?.close();
  }
}

const script=fileURLToPath(import.meta.url);
function mount(path) {
  assert.match(path,/^[a-z]:[\\/]/i);
  return '/mnt/'+path[0].toLowerCase()+path.slice(2).replaceAll('\\','/');
}
function start(linux,role,options) {
  if(linux) for(const k of ['key','ca','cert']) options[k]=mount(options[k]);
  const args=linux?['-d',distribution,'--',linuxNode,mount(script),role]:[script,role];
  const child=spawn(linux?'wsl.exe':process.execPath,args,{windowsHide:true,stdio:['pipe','pipe','inherit']});
  const done=once(child,'close');
  const lines=createInterface({input:child.stdout})[Symbol.asyncIterator]();
  child.stdin.on('error',()=>{});
  child.stdin.end(JSON.stringify(options));
  return {
    async read(){
      const line=await limit(lines.next(),timeout);
      if(line.done) throw Error('Measurement endpoint closed without a result');
      return JSON.parse(line.value);
    },
    async finish(){assert.equal((await limit(done,timeout))[0],0);},
    close(){if(child.exitCode===null) child.kill();}
  };
}

async function probe(key,kind,credentials) {
  const {name,...worker}=credentials.workers[0];
  const server=start(kind!=='windows','server',{...worker,cross:kind==='cross',clientName:credentials.clientName});
  let client;
  try {
    const {host,port}=await server.read();
    client=start(kind==='wsl','client',{...credentials.client,host,port,servername:name});
    const [forward,reverse]=await Promise.all([client.read(),server.read()]);
    await Promise.all([client.finish(),server.finish()]);
    return {key,kind,forward,reverse};
  } finally {client?.close();server.close();}
}

function stats(xs) {
  assert.ok(xs.length>0&&xs.every(n=>Number.isFinite(n)&&n>0));
  const sorted=[...xs].sort((a,b)=>a-b);
  const percentile=p=>sorted[Math.ceil(sorted.length*p)-1];
  return {n:xs.length,min:sorted[0],p50:percentile(.5),p95:percentile(.95),max:sorted.at(-1)};
}
function direction(group,dir) {
  const records=group.map(r=>r[dir]);
  for(const r of records) {
    assert.equal(r.rttMs.length,probes);
    assert.equal(r.bulkMs.length,repeats);
    assert.equal(typeof r.cipher,'string');
  }
  const durations=records.flatMap(r=>r.bulkMs);
  return {rttMs:stats(records.flatMap(r=>r.rttMs)),goodputMbps:stats(durations.map(ms=>bulkBytes*8/ms/1000))};
}

export function summarize(sessions) {
  assert.deepEqual(sessions.map(({key,kind})=>[key,kind]),pairs);
  for(const s of sessions) {
    assert.equal(s.forward.platform,s.kind==='wsl'?'linux':'win32');
    assert.equal(s.reverse.platform,s.kind==='windows'?'win32':'linux');
    assert.equal(s.forward.cipher,s.reverse.cipher);
  }
  const profiles={};
  for(const kind of ['windows','wsl','cross']) {
    const group=sessions.filter(s=>s.kind===kind);
    profiles[kind]={forward:direction(group,'forward'),reverse:direction(group,'reverse')};
  }
  const pair=(src,dest)=>{
    const key=i=>i<0?'C':'W'+i;
    const forward=key(src)+'-'+key(dest),reverse=key(dest)+'-'+key(src);
    const item=sessions.find(s=>s.key===forward||s.key===reverse);
    const dir=item.key===forward?'forward':'reverse';
    return {session:item.key,direction:dir,...direction([item],dir)};
  };
  // The policy supports independent worker RTTs but only one rate in
  // each direction per worker. Pool all same-class samples for rates.
  const cap=mbps=>Math.min(8000,Math.max(1,mbps));
  const paths={client:{upMbps:8000,downMbps:8000},workers:[0,1,2,3].map(i=>{
    const p=i%2?profiles.cross:profiles.windows;
    return {rttMs:pair(-1,i).rttMs.p50,upMbps:cap(p.reverse.goodputMbps.p50),downMbps:cap(p.forward.goodputMbps.p50)};
  }),interWorkerRttMs:[0,1,2].map(i=>pair(i,i+1).rttMs.p50)};
  function route(chain) {
    return routeEdges(residential(paths),chain).map(({from,to,mbps})=>({
      from,to,policyMbps:mbps,...pair(from,to)
    }));
  }
  return {profiles,paths,direct:route(true),compact:route(false)};
}

async function main() {
  if(process.argv[2]==='--check') {
    const {sessions,profiles,paths,direct,compact}=JSON.parse(await readFile('results/paired-links.json'));
    assert.deepEqual(summarize(sessions),{profiles,paths,direct,compact});
    assert.deepEqual(paths,JSON.parse(await readFile('results/paired-paths.json')));
    console.log('Verified link statistics, policy and routes');
    return;
  }
  assert.equal(process.platform,'win32');
  const [out='results/paired-links.json',policy='results/paired-paths.json']=process.argv.slice(2);
  if(!linuxNode.startsWith('/')) {
    const {stdout}=await promisify(execFile)('wsl.exe',['-d',distribution,'--','printenv','HOME'],{windowsHide:true});
    linuxNode=stdout.trim()+'/'+linuxNode;
  }
  const started=new Date().toISOString();
  const lab=await labTls(1),sessions=[];
  try {
    for(const [key,kind] of pairs) {
      console.log('Measuring',key,kind);
      sessions.push(await probe(key,kind,lab));
    }
  } finally {await lab.close();}
  const result={kind:'moenet-wsl-links-v1',started,finished:new Date().toISOString(),
    method:{transport:'mTLS 1.3 TCP with no delay',echoBytes,bulkBytes,probes,repeats,warmEcho,warmBulk,
      clock:'Sender hrtime, one echo or bulk payload through receiver acknowledgement',
      orientation:'Forward starts at the first endpoint in each session name. Reverse uses the same socket.',
      policy:'Endpoint-class pooled median directional rates capped to 1..8000 Mbps. The coordinator ceiling is 8000. Each edge uses the smaller endpoint rate. Pair RTT uses the sender median.',
      quantiles:'nearest rank',placement:['Windows','WSL2','Windows','WSL2'],coordinator:'Windows'},
    sessions,...summarize(sessions)};
  const save=(p,data)=>writeFile(p,JSON.stringify(data,null,2)+'\n',{flag:'wx'});
  await save(out,result);
  await save(policy,result.paths);
  console.log(JSON.stringify({profiles:result.profiles,paths:result.paths}));
}
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url) {
  const role=process.argv[2];
  if(role==='server'||role==='client') await endpoint(role);
  else await main();
}
