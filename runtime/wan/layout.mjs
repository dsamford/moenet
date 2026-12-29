import {targetByHash} from './gpu-model.mjs';
import {createReadStream} from 'node:fs';
import {createHash} from 'node:crypto';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {join,resolve} from 'node:path';
import {readFile,stat} from 'node:fs/promises';
import {assign,routed} from './network.mjs';
import {checkCodec} from './residual.mjs';
import {startCluster,launch,engine} from './transport.mjs';
import {list} from '../text.mjs';
import {startPeer,connectPeer} from './peer.mjs';
import {labTls} from './lab-tls.mjs';

export async function digest(file) {
  const hash=createHash('sha256');
  for await(const chunk of createReadStream(file,{highWaterMark:8*1024*1024})) hash.update(chunk);
  return hash.digest('hex');
}

export function validateLayout(m,budget,pinned) {
  const chain=m.version===4,compact=m.version===3||chain,segments=m.version===2||compact;
  if(chain?m.chain!==true:m.chain!==undefined) throw Error('Wrong chain layout flag');
  if(compact?m.compact!==true:m.compact!==undefined) throw Error('Wrong compact layout flag');
  if((!segments&&m.version!==1) || (segments?m.segments!==true:m.segments!==undefined) ||
     m.modelSha256!==pinned || m.modelBytes!==targetByHash(pinned).bytes ||
     m.spine!=='spine.gguf'||!m.banks?.length || !/^[a-f0-9]{64}$/.test(m.spineSha256)) throw Error('Unknown layout');
  const blocks=m.banks.flatMap(b=>b.blocks);
  assign(['CPU'],blocks);
  if(m.spineTensors!==(chain?103:compact?118:1048-2*blocks.length)) throw Error('Missing spine tensors');
  if(segments&&(m.banks.length!==4||m.banks.some((b,i)=>b.blocks.length!==7||
     b.blocks.some((id,j)=>id!==routed[7*i+j])))) throw Error('Invalid contiguous segment assignment');
  // Source manifests only declare the topology once. Deployed chain banks
  // also carry it individually for transport and cost replay.
  const deployedChain=chain && (m.devices!==undefined||m.banks.some(b=>b.chain!==undefined));
  const counts=chain?[240,225,240,240]:[225,225,240,240];
  if(m.banks.some((b,i)=>!b.blocks.length || b.file!==(segments?'segment-':'bank-')+i+'.gguf' ||
    (deployedChain?b.chain!==true:b.chain!==undefined) ||
    (b.segment!==undefined&&b.segment!==segments) || !/^[a-f0-9]{64}$/.test(b.sha256)||
    b.tensors!==(compact?counts[i]:b.blocks.length*2+(segments?m.spineTensors:0)))) throw Error('Invalid bank');
  if(compact&&m.banks.reduce((sum,b)=>sum+b.tensors,m.spineTensors)!==1048)
    throw Error('Incomplete compact model');
  if(m.banks.some(b=>b.codec!==undefined)) {
    const codec=m.banks[0].codec;
    if(!(codec==='adaptive'?compact:codec==='exp-zstd'&&segments&&!chain)||m.banks.some(b=>b.codec!==codec))
      throw Error('Invalid codec configuration');
  }
  const sizes=[m.spineBytes,...m.banks.map(b=>b.bytes)];
  if(sizes.some(n=>!Number.isSafeInteger(n)||n<=0||n>budget)) throw Error('Shard exceeds per-node weight budget');
  return blocks.length;
}

// Keep the coordinator separate. A remote node can serve multiple disjoint
// banks on different ports. Account for their sum, even on a shared GPU.
export function placement(m,budget,nodes=m.banks.map((_,i)=>i+1),headBytes=0) {
  if(nodes.length!==m.banks.length) throw Error('Expected one placement per bank');
  const groups=new Map(),weightBytes=[m.spineBytes+headBytes];
  const bankNodes=nodes.map((node,i)=>{
    if(!groups.has(node)) {
      groups.set(node,weightBytes.length);
      weightBytes.push(0);
    }
    const index=groups.get(node);
    weightBytes[index]+=m.banks[i].bytes;
    return index;
  });
  if(weightBytes.some(n=>n>budget)) throw Error('Combined weights exceed per-node budget');
  return {bankNodes,weightBytes,headroomBytes:weightBytes.map(n=>budget-n)};
}

// Vulkan IDs are local to each host. Only probe when simulating on this host.
export function selectBanks(spec,banks,inventory) {
  if(spec==='CPU') return banks.map(()=>'CPU');
  if(spec!=='mixed'&&spec!=='auto') return spec.split(',');
  const pair=['amd','nvidia'].map(vendor=>inventory.filter(d=>d.vendor===vendor)
    .sort((a,b)=>b.freeMiB-a.freeMiB)[0]);
  if(banks.length>=2 && pair.every(Boolean)) {
    // Balance by bytes and leave 512 MiB per worker for backend scratch.
    const left=pair.map(d=>d.freeMiB*2**20);
    const ids=[];
    const order=banks.map(({bytes},i)=>({i,bytes})).sort((a,b)=>b.bytes-a.bytes);
    for(const {i,bytes} of order) {
      const need=bytes+512*2**20;
      const choices=[0,1].filter(j=>left[j]>=need).sort((j,k)=>
        Number(ids.includes(pair[j].id))-Number(ids.includes(pair[k].id)) || left[k]-left[j]);
      if(!choices.length) break;
      const j=choices[0];
      ids[i]=pair[j].id;
      left[j]-=need;
    }
    if(ids.filter(Boolean).length===banks.length && new Set(ids).size===2) return ids;
  }
  if(spec==='mixed') throw Error('Mixed trial requires two or more banks and sufficient free AMD and NVIDIA Vulkan memory');
  return banks.map(()=> 'CPU');
}

export async function prepare(c,pinned,headBytes=0) {
  const m=JSON.parse(await readFile(join(c.dir,'manifest.json'),'utf8'));
  const count=validateLayout(m,c.budget,pinned),file=join(c.dir,m.spine);
  if(m.banks.some(b=>b.codec!==undefined)) throw Error('Choose the codec at deployment, not in the weight manifest');
  const codec=c.codec??'raw',route=m.chain||codec==='adaptive';
  if(route&&c.peers&&(!m.chain||!c.policy?.estimate))
    throw Error('Direct peers require v4, a cost-aware width and --net-paths');
  if(m.chain&&!['raw','adaptive'].includes(codec)) throw Error('Chain layouts require raw or adaptive codec');
  if(codec==='adaptive'&&!m.compact) throw Error('Adaptive codec requires a compact v3 or v4 layout');
  if(codec!=='raw') {
    if(!m.segments) throw Error('Residual compression requires segment workers');
    checkCodec(codec==='adaptive'?'exp-zstd':codec);
    for(const bank of m.banks) bank.codec=codec;
  }
  if(m.segments) {
    if(!c.mtp) throw Error('Segments require the learned decoder with bounded rollback');
    for(const bank of m.banks) {
      bank.segment=true;
      if(m.chain) bank.chain=true;
    }
  }
  if((await stat(file)).size!==m.spineBytes||await digest(file)!==m.spineSha256) throw Error('Wrong client spine');
  const peers=c.peers?JSON.parse(await readFile(c.peers,'utf8')):null;
  if(c.peers&&(!Array.isArray(peers)||peers.length!==m.banks.length)) throw Error('Expected one peer per bank');
  for(const link of Object.values(c.links)) {
    if(link.paths && link.paths.length!==m.banks.length) throw Error('Expected one path per bank');
  }
  const allocation=placement(m,c.budget,peers?peers.map(p=>p.host.toLowerCase()):c.bankNodes,headBytes);
  const mode=c.devices??(peers?'manifest':'auto');
  if(peers && ['auto','mixed'].includes(mode)) throw Error('Use explicit peer-local device IDs');
  const inventory=['auto','mixed'].includes(mode)?list(engine):[];
  const devices=mode==='manifest'?m.banks.map(b=>b.device):selectBanks(mode,m.banks,inventory);
  if(devices.length!==m.banks.length) throw Error('Device count mismatch');
  const owners=m.banks.map((b,i)=>({...assign([devices[i]],b.blocks)[0],...(m.segments?{segment:true}:{}),
    context:c.context,...(m.compact?{compact:true}:{}),...(m.chain?{chain:true}:{}),...(b.codec?{codec:b.codec}:{})}));
  const servers=[],pids=[];
  let tls,cluster,peerCodecMs=0;
  async function close(){
    try {await cluster?.close();}
    finally {
      try {await Promise.all(servers.map(s=>s.close()));}
      finally {await tls?.close();}
    }
  }
  try {
    async function connect(owner,i) {
      const bank=m.banks[i],modelSha256=bank.sha256;
      if(peers) {
        const p=peers[i];
        if(!p||p.plaintextLoopback) throw Error('Remote peers require TLS');
        return connectPeer(owner,{...p,modelSha256,plaintextLoopback:false});
      }
      const {name,...credentials}=tls.workers[i];
      const host='127.0.0.1';
      let workerError;
      const server=await startPeer({host,port:0,owner,model:join(c.dir,bank.file),threads:c.threads,
        onError:e=>{workerError=e;},
        onCodec:ms=>{peerCodecMs+=ms;},
        modelSha256,clientName:tls.clientName,...credentials},(...args)=>{
          const worker=launch(...args);pids[i]=worker.pid;return worker;
        });
      servers.push(server);
      const peer=connectPeer(owner,{host,port:server.port,servername:name,modelSha256,...tls.client});
      for(const method of ['ready','compute']) {
        const call=peer[method];
        peer[method]=async (...args)=>{
          try{return await call(...args);}
          catch(e){throw workerError??e;}
        };
      }
      return peer;
    }
    if(route&&peers) {
      const {remoteCluster}=await import('./remote-route.mjs');
      cluster=await remoteCluster(m,owners,peers,c.policy.estimate);
    } else if(route) {
      // The route transport owns its TLS endpoints. Verify all four files
      // before launching the first stateful worker, one file at a time.
      const paths=m.banks.map(b=>resolve(c.dir,b.file));
      for(const [i,path] of paths.entries()) {
        const bank=m.banks[i];
        if((await stat(path)).size!==bank.bytes||await digest(path)!==bank.sha256)
          throw Error('Wrong segment file: '+bank.file);
      }
      const {startRoute}=await import('./route-transport.mjs');
      cluster=await startRoute(owners,paths,c.threads);
      pids.push(...cluster.pids);
    } else {
      // Lab TLS endpoints share this process. External peers expose no clock.
      if(!peers) tls=await labTls(owners.length);
      cluster=await startCluster(owners,null,c.threads,connect,peers?null:()=>peerCodecMs);
    }
    async function workerPeaks() {
      if(peers) return null;
      if(pids.length!==owners.length||pids.some(id=>!Number.isSafeInteger(id))) throw Error('Worker PID missing');
      const ids=pids.join(',');
      const cmd='Get-Process -Id '+ids+' -ErrorAction Stop | Select-Object Id,PeakWorkingSet64 | ConvertTo-Json -Compress';
      const {stdout}=await promisify(execFile)('powershell.exe',['-NoProfile','-NonInteractive','-Command',cmd],{windowsHide:true});
      const rows=[JSON.parse(stdout)].flat();
      return pids.map(id=>rows.find(r=>r.Id===id).PeakWorkingSet64);
    }
    return {file,count,cluster,workerPeaks,close,summary:{...m,devices,allocation,mode,inventory,weightBudget:c.budget,
      ...(route&&peers?{loopbackPeers:peers.every(p=>['127.0.0.1','::1'].includes(p.host))}:{}),
      fullExceedsBudget:m.modelBytes>c.budget,transport:'TLS 1.3 mutual authentication'}};
  }catch(e){await close();throw e;}
}
