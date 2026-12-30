// Can two computers in different homes connect directly, as moenet's
// --peer-links needs it? Node 22 or newer is enough: no model, no GPU, no files.
//
//   where one TCP port is open:   node link-check.mjs meet PORT
//   on each of the two computers: node link-check.mjs go HOST PORT PHRASE
//
// `meet` prints the phrase. It is valid until that program ends. The check
// takes about two minutes and prints a block without addresses to send back.
import {createHash,randomBytes} from 'node:crypto';
import {once} from 'node:events';
import {connect as tcp,isIP} from 'node:net';
import {networkInterfaces,platform,release} from 'node:os';
import {setTimeout as pause} from 'node:timers/promises';
import {connect,createServer} from 'node:tls';

const [,,role,...rest]=process.argv,rounds=3,dialMs=5000,bulk=4<<20,quiet=Number(process.env.LINK_CHECK_IDLE_S??45)*1000;
const say=(...a)=>console.log(...a),median=a=>[...a].sort((x,y)=>x-y)[a.length>>1];
const waitMs=Number(process.env.LINK_CHECK_WAIT_MS??8000);
const loopback=process.env.LINK_CHECK_LOOPBACK==='1';
// An error message can contain an address, so the results use only these words
// and Node's error codes.
const fail=(word,message=word)=>Object.assign(Error(message),{word});
const wordOf=e=>e.word??(/^[A-Z][A-Z0-9_]{2,40}$/.test(e.code)?e.code:'other error');
const limit=async(work,ms,what)=>{
  let timer;
  try {return await Promise.race([work,new Promise((_,no)=>{timer=setTimeout(()=>no(fail('timeout','No answer: '+what)),ms);})]);}
  finally {clearTimeout(timer);}
};
// Both ends know the phrase. It gives them the key, so no certificate is needed.
const secret=phrase=>createHash('sha256').update('moenet link check '+phrase).digest();
const psk={ciphers:'ECDHE-PSK-CHACHA20-POLY1305',minVersion:'TLSv1.2',maxVersion:'TLSv1.2'};
const caller=key=>({...psk,checkServerIdentity:()=>undefined,pskCallback:()=>({psk:key,identity:'moenet'})});
const answerer=key=>({...psk,pskIdentityHint:'moenet',pskCallback:()=>key});

const parse=line=>{try {return JSON.parse(line);} catch {throw fail('unexpected data');}};
// One JSON value per line, then raw bytes on request.
function talk(socket) {
  let held=Buffer.alloc(0),wake=()=>{},over;
  socket.on('data',d=>{held=Buffer.concat([held,d]);wake();});
  for(const e of ['close','end','error']) socket.on(e,()=>{over=true;wake();});
  const until=async ready=>{
    for(;;) {
      const found=ready();
      if(found!==undefined) return found;
      if(over) throw fail('closed by the other side');
      await new Promise(r=>{wake=r;});
    }
  };
  return {socket,
    put:value=>socket.write(JSON.stringify(value)+'\n'),
    get:(ms=60000,what='the other side')=>limit(until(()=>{
      const at=held.indexOf(10);
      if(at<0) {if(held.length>4096) throw fail('unexpected data');return undefined;}
      const line=held.subarray(0,at).toString();
      held=held.subarray(at+1);
      return parse(line);
    }),ms,what),
    skip:n=>limit(until(()=>{
      const part=Math.min(n,held.length);
      held=held.subarray(part);
      n-=part;
      return n===0?true:undefined;
    }),60000,'test data')};
}
async function secure(raw,key,client) {
  raw.on('error',()=>{});
  if(client) {
    const s=connect({...caller(key),socket:raw});
    s.on('error',()=>{});
    await limit(once(s,'secureConnect'),waitMs,'encryption');
    return talk(s);
  }
  const server=createServer(answerer(key)),done=Promise.withResolvers();
  server.on('secureConnection',s=>{s.on('error',()=>{});done.resolve(talk(s));});
  server.on('tlsClientError',done.reject);
  server.emit('connection',raw);
  return await limit(done.promise,waitMs,'encryption');
}
const plain=address=>address.replace(/^::ffff:/,'');

async function meet(port) {
  if(!(port>0&&port<65536)) throw Error('Usage: node link-check.mjs meet PORT');
  const phrase=randomBytes(10).toString('hex'),people=[],seen=new Map(),changed=new Set();
  const server=createServer(answerer(secret(phrase)),async socket=>{
    socket.on('error',()=>{});
    socket.setNoDelay(true);
    const t=talk(socket);
    try {
      const hello=await t.get(10000);
      if(hello.look) {
        seen.set(hello.look,{host:plain(socket.remoteAddress),port:socket.remotePort});
        return void t.put({host:plain(socket.remoteAddress),port:socket.remotePort});
      }
      if(people.length>=2) return void socket.destroy();
      const times=[];
      for(let i=0;i<5;i++) {const at=performance.now();t.put({ping:1});await t.get(10000);times.push(performance.now()-at);}
      people.push({...t,six:hello.six===true,rtt:median(times)});
      say('Computer '+people.length+' of 2 is here');
      for(const f of changed) f();
    } catch {socket.destroy();}
  });
  server.on('tlsClientError',()=>{});
  server.listen(port,loopback?'127.0.0.1':'0.0.0.0');
  await once(server,'listening');
  say('Waiting on TCP port '+port+'. Run this on both computers, with your public address instead of HOST:\n\n  node link-check.mjs go HOST '+port+' '+phrase+'\n');
  while(people.length<2) await new Promise(r=>changed.add(r));
  const [a,b]=people,both=f=>Promise.all([f(a,b,0),f(b,a,1)]);
  let good=0;
  for(const family of a.six&&b.six?[4,6]:[4]) for(let round=1;round<=rounds;round++) {
    const code=randomBytes(8).toString('hex');
    // Each one opens a new port, shows it here and frees it again.
    const ports=await both(async(x,_y,i)=>{x.put({family,round,code:code+i});return await x.get(60000,'a computer');});
    const at=ports.map((p,i)=>family===6?p.own:seen.get(code+i));
    const slow=Math.max(a.rtt,b.rtt);
    if(!at.every(x=>x&&isIP(x.host))) {await both(async x=>{x.put({skip:true});});continue;}
    await both(async(x,_y,i)=>{x.put({dial:at[1-i],client:i===0,wait:(slow-x.rtt)/2,sameHome:at[0].host===at[1].host});});
    const results=await both(x=>x.get(240000,'a result'));
    if(results.every(r=>r.ok)) good++;
    say('IPv'+family+' try '+round+': '+(results.every(r=>r.ok)?'direct connection':'no direct connection'));
  }
  await both(async x=>{x.put({end:true});});
  say(good?'Finished. Both computers show their results.':'Finished without a direct connection. moenet would use the relay between these two.');
  await pause(1000);
  server.close();
  for(const p of people) p.socket.destroy();
}

async function go(host,port,phrase) {
  if(!host||!(port>0&&port<65536)||!phrase) throw Error('Usage: node link-check.mjs go HOST PORT PHRASE');
  const key=secret(phrase),freshPort=()=>20000+randomBytes(2).readUInt16LE(0)%12000;
  const open=async options=>{
    const raw=tcp({host,port,family:4,noDelay:true,...options});
    raw.on('error',()=>{});
    try {
      await limit(once(raw,'connect'),waitMs,host+':'+port+'. Is the port open and "meet" running');
      return {raw,t:await secure(raw,key,true)};
    } catch(e) {raw.destroy();throw e;}
  };
  const six=loopback?undefined:Object.values(networkInterfaces()).flat().find(x=>!x.internal&&/^[23][0-9a-f]{3}:/i.test(x.address))?.address;
  const {t}=await open(),out=[];
  t.put({six:Boolean(six)});
  say('Connected. Waiting for the other computer.');
  let shown=false,kept=0,moved=0,early;
  try {for(;;) {
    const m=await t.get(20*60000,'the meeting point');
    if(m.ping) {t.put({pong:1});continue;}
    if(m.end) break;
    const {family,round,code}=m,errors={};
    let mine=freshPort(),own;
    if(family===4) for(let i=0;;i++) {
      let raw;
      try {
        const o=await open({localPort:mine});
        raw=o.raw;
        o.t.put({look:code});
        const seen=await o.t.get(waitMs,'the meeting point');
        own=raw.localAddress;
        if(!shown) say('Only for you: your public address is '+seen.host);
        shown=true;
        if(seen.port===mine) kept++;else moved++;
        // Windows cannot share the port, so it must be free before the next step.
        const closed=once(raw,'close').catch(()=>{});
        raw.resetAndDestroy();
        await closed;
        break;
      } catch(e) {
        raw?.destroy();
        const word='look '+wordOf(e);
        errors[word]=(errors[word]??0)+1;
        if(i===2) break;
        mine=freshPort();
      }
    } else own=six;
    t.put(family===6?{own:{host:six,port:mine}}:{ready:true});
    const plan=await t.get(60000,'the other computer');
    if(plan.skip) {out.push('IPv4 try '+round+': the port could not be opened '+JSON.stringify(errors));continue;}
    await pause(plan.wait);
    const start=performance.now();
    let raw,tries=0,line;
    while(!raw&&performance.now()-start<dialMs) {
      tries++;
      raw=await new Promise(resolve=>{
        const s=tcp({host:plan.dial.host,port:plan.dial.port,localPort:mine,localAddress:own,noDelay:true});
        const timer=setTimeout(()=>{s.destroy();resolve();},Math.max(1,dialMs-(performance.now()-start)));
        s.once('connect',()=>{clearTimeout(timer);resolve(s);});
        s.on('error',e=>{errors[wordOf(e)]=(errors[wordOf(e)]??0)+1;clearTimeout(timer);resolve();});
      });
      if(!raw) await pause(20+Math.random()*60);
    }
    const connected=performance.now()-start;
    try {
      if(!raw) throw fail('no connection within '+dialMs/1000+' s');
      const p=await secure(raw,key,plan.client),times=[];
      const ping=async()=>{const at=performance.now();p.put({ping:1});await p.get(10000);times.push(performance.now()-at);};
      const pong=async()=>{await p.get(10000);p.put({pong:1});};
      for(let i=0;i<20;i++) await (plan.client?ping():pong());
      const rates=[];
      for(const sender of [true,false]) {
        const at=performance.now();
        if(sender===plan.client) {p.socket.write(Buffer.alloc(bulk));await p.get(60000);}
        else {await p.skip(bulk);p.put({got:1});}
        rates.push(bulk*8/1e3/(performance.now()-at));
      }
      line='connected in '+Math.round(connected)+' ms, round trip '+(plan.client?median(times).toFixed(1)+' ms':'measured by the other one')+', '+rates.map(r=>Math.round(r)).join(' and ')+' Mbit/s';
      // Does the link outlive a pause? Once per kind of address.
      if(round===1) {await pause(quiet);await (plan.client?ping():pong());line+=', still there after '+quiet/1000+' s without data';}
      t.put({ok:true});
      await pause(300);
      p.socket.destroy();
    } catch(e) {
      raw?.destroy();
      line=(line?line+', then ':'')+'FAILED: '+wordOf(e);
      t.put({ok:false});
    }
    out.push('IPv'+family+' try '+round+': '+line+'. Dials '+tries+(plan.sameHome?', both behind the same public address':'')+(Object.keys(errors).length?', errors '+JSON.stringify(errors):''));
    say(out.at(-1));
  }} catch(e) {early=e;}
  t.socket.destroy();
  const os={win32:'Windows',linux:'Linux',darwin:'macOS'}[platform()]??platform();
  say('\nPlease send back these lines. They contain no address and no name.\n----');
  say('moenet link check 1, '+os+' '+(platform()==='win32'?release():'')+' Node '+process.version+', IPv6 '+(six?'yes':'no')+', router keeps the port '+kept+' of '+(kept+moved)+' times');
  // A second lock: nothing that looks like an address leaves, whatever went wrong.
  const hidden=text=>text.replaceAll(host,'(removed)').replace(/\b\d{1,3}(?:\.\d{1,3}){3}\b|(?:[0-9a-f]{0,4}:){2,}[0-9a-f.]*/gi,'(removed)');
  for(const l of out) say(hidden(l));
  if(early) say('Ended early: '+wordOf(early));
  say('----');
  if(early) throw early;
}
try {
  if(role==='meet') await meet(Number(rest[0]));
  else if(role==='go') await go(rest[0],Number(rest[1]),rest[2]);
  else throw Error('Usage:\n  node link-check.mjs meet PORT              where a TCP port is open\n  node link-check.mjs go HOST PORT PHRASE    on each of the two computers');
  process.exit(0);
} catch(e) {
  console.error(e.message);
  process.exit(1);
}
