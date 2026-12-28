import {once} from 'node:events';
import {execFile,spawn} from 'node:child_process';
import {promisify} from 'node:util';
import {createInterface} from 'node:readline';
import {fileURLToPath} from 'node:url';
import {join,resolve} from 'node:path';
import {mkdtemp,readFile,rmdir,unlink,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {labTls} from '../runtime/wan/lab-tls.mjs';
import {limit} from '../runtime/wan/peer.mjs';
import {digest} from '../runtime/wan/layout.mjs';

function mount(p) {
  if(!/^[a-z]:[\\/]/i.test(p)) throw Error('Expected absolute drive path');
  return '/mnt/'+p[0].toLowerCase()+p.slice(2).replaceAll('\\','/');
}
async function endpoint(distro,node,options,engine,chain,windowsModel) {
  const linux=engine!=='windows',script=fileURLToPath(new URL('./paired-worker.mjs',import.meta.url));
  if(linux) for(const k of ['key','ca','cert']) options[k]=mount(options[k]);
  const child=spawn(linux?'wsl.exe':process.execPath,linux?['-d',distro,'--',node,mount(script)]:[script],
    {stdio:['pipe','pipe','inherit'],windowsHide:true});
  child.stdin.on('error',()=>{});
  const done=once(child,'close');
  done.catch(()=>{});
  const lines=createInterface({input:child.stdout})[Symbol.asyncIterator]();
  child.stdin.write(JSON.stringify({options,engine,chain,windowsModel})+'\n');
  async function close() {
    child.stdin.end();
    try {await limit(done,60000);} finally {if(child.exitCode===null) child.kill();}
  }
  try {
    const first=await limit(lines.next(),240000);
    if(first.done) throw Error('Endpoint closed during startup '+options.index);
    const data=JSON.parse(first.value);
    if(data.index!==options.index||data.platform!==(linux?'linux':'win32')||data.engine!==engine||
       !data.host||linux===(data.host==='127.0.0.1')) throw Error('Wrong endpoint location');
    return {...data,close};
  } catch(e) {await close();throw e;}
}

export async function deploy({root,stage,chain,threads,engine,context,distro='Ubuntu-D'}) {
  if(process.platform!=='win32'||!['native','interop'].includes(engine)) throw Error('Windows and WSL required');
  const sub=chain?'chain4':'compact4',dir=resolve(root,sub);
  const manifest=JSON.parse(await readFile(join(dir,'manifest.json')));
  if(engine==='interop') {
    for(const i of [1,3]) if(await digest(join(dir,manifest.banks[i].file))!==manifest.banks[i].sha256)
      throw Error('Interop worker file mismatch');
  }
  const home=(await promisify(execFile)('wsl.exe',['-d',distro,'--','printenv','HOME'],{windowsHide:true})).stdout.trim();
  const node=process.env.MOENET_WSL_NODE??home+'/.nvm/versions/node/v22.21.1/bin/node';
  const lab=await labTls(4,true),servers=[],peers=[],roles=[];
  let temp,peerFile,closed=false;
  async function close() {
    if(closed) return;
    closed=true;
    await Promise.allSettled(servers.map(s=>s.close()));
    try {
      if(peerFile) await unlink(peerFile);
      if(temp) await rmdir(temp);
    } finally {await lab.close();}
  }
  try {
    // W1 accepts connections from both Windows neighbors. W2 dials W1
    // for its input and W3 for output. No inbound Windows firewall rule.
    for(const i of [3,1,2,0]) {
      const linux=i%2===1,{name,...credentials}=lab.workers[i];
      const options={dir:linux?stage+'/'+sub:dir,device:'CPU',index:i,threads,context,
        ...credentials,clientName:chain&&i?lab.workers[i-1].name:lab.clientName};
      if(chain&&linux) {
        options.returnPort=0;
        options.returnClientName=i===3?lab.clientName:lab.workers[2].name;
      }
      if(chain&&!linux) {
        const next=peers[i+1];
        options.next={host:next.host,port:next.port,servername:next.servername};
        if(i===2) options.previous={host:peers[1].host,port:peers[1].returnPort,servername:peers[1].servername};
      }
      const server=await endpoint(distro,node,options,linux?engine:'windows',chain,join(dir,manifest.banks[i].file));
      servers.push(server);
      const {platform,engine:compute,node:version,host,port,returnPort}=server;
      peers[i]={host,port,returnPort,servername:name,timeoutMs:600000,...lab.client};
      roles[i]={index:i,platform,compute,node:version,blocks:manifest.banks[i].blocks};
    }
    temp=await mkdtemp(join(tmpdir(),'moenet-pairs-'));
    const path=join(temp,'peers.json');
    await writeFile(path,JSON.stringify(peers),{flag:'wx',mode:0o600});
    peerFile=path;
    return {dir,peerFile,roles,close};
  } catch(e) {await close();throw e;}
}
