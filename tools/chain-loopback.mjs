// Exercise the operator path with distinct loopback listeners. Start
// from the tail so each predecessor only needs its successor's address.
import {mkdtemp,unlink,rmdir,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {spawn} from 'node:child_process';
import {createInterface} from 'node:readline';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {once} from 'node:events';
import {labTls} from '../runtime/wan/lab-tls.mjs';
import {config,run} from '../runtime/wan/suite.mjs';
import {limit} from '../runtime/wan/peer.mjs';

export async function withChain({dir,devices,threads,codec,context,reverseMiddle=false},start,fn) {
  const tls=await labTls(4,true);
  const peers=[],workers=[],files=[];
  const host='127.0.0.1';
  let temp;
  try {
    temp=await mkdtemp(join(tmpdir(),'moenet-route-'));
    async function save(name,data) {
      const file=join(temp,name+'.json');
      await writeFile(file,JSON.stringify(data),{flag:'wx',mode:0o600});
      files.push(file);
      return file;
    }
    for(const index of reverseMiddle?[3,1,2,0]:[3,2,1,0]) {
      const {name,...credentials}=tls.workers[index];
      const options={dir,index,threads,context,device:devices[index],codec,host,port:0,...credentials,
        clientName:index?tls.workers[index-1].name:tls.clientName,
        ...(reverseMiddle&&index===2?{previous:{host,port:peers[1].returnPort,servername:peers[1].servername}}:{}),
        ...(reverseMiddle&&index===1?{returnPort:0,returnClientName:tls.workers[2].name}:
          index===3?{returnPort:0,returnClientName:tls.clientName}:
          {next:{host,port:peers[index+1].port,servername:peers[index+1].servername}})};
      const worker=await start(options,await save('worker-'+index,options));
      workers.push(worker);
      peers[index]={host,port:worker.port,returnPort:worker.returnPort,servername:name,...tls.client};
    }
    const result=await fn(peers,await save('peers',peers));
    await limit(Promise.all(workers.map(w=>w.done)),30000);
    return result;
  } finally {
    await Promise.allSettled(workers.map(w=>w.close()));
    try {
      for(const file of files) await unlink(file);
      if(temp) await rmdir(temp);
    } finally {await tls.close();}
  }
}

// Real worker CLIs in separate processes. Every socket uses literal
// loopback. No artificial delay is added to --peers sessions.
async function processWorker(options,file) {
  const script=fileURLToPath(new URL('../runtime/wan/chain-worker.mjs',import.meta.url));
  const child=spawn(process.execPath,[script,'--config',file],{
    stdio:['ignore','pipe','inherit'],windowsHide:true
  });
  const lines=createInterface({input:child.stdout});
  const done=once(child,'close').then(([code])=>{
    if(code!==0) throw Error('Chain worker '+options.index+' exited with '+code);
  });
  done.catch(()=>{});
  async function close() {
    if(child.exitCode===null) child.kill();
    await done.catch(()=>{});
  }
  try {
    const first=await limit(lines[Symbol.asyncIterator]().next(),180000);
    if(first.done) throw Error('Worker exited before listening');
    return {...JSON.parse(first.value),done,close};
  } catch(e) {await close();throw e;}
}

if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href) {
  const c=config([...process.argv.slice(2),'--peers','pending','--devices','CPU','--budget-gib','32',
    '--net-paths',fileURLToPath(new URL('./residential.json',import.meta.url))]);
  const result=await withChain({...c,devices:Array(4).fill('CPU')},processWorker,(_,file)=>run({...c,peers:file}));
  if(result.rows.some(r=>!r.matchesGreedy||!r.matchesLogits)) throw Error('Operator loopback parity failure');
}
