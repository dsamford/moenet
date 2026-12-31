// A border layer: one routed layer shared by two neighbouring machines. The second one owns it.
// The first one runs its router and some of its experts, and sends the choice with their
// products as one message right behind the frame of the same batch. docs/native-backends.md
// has the arithmetic, runtime/backend/host/border.hpp the format. First version: two workers, a
// direct link, float32 frames and products, everything in one message. Nothing here changes a
// session without a border.
import {borderWireBytes} from './border-cost.mjs';
import {send} from './peer.mjs';
import {isBeat} from './run-report.mjs';

export const borderRoute=2; // the version of a private route that can name one
export const borderAbility=Object.freeze({versions:[1],sides:['first','second'],parts:['whole'],products:['float32'],input:['exact'],
  paths:['direct'],padding:['bucket16','none'],models:['flash'],rows:16});
// The number of products in a batch says something about its text. In steps of 16 an observer of the
// encrypted link sees less of it. 'none' is for comparisons.
export const borderPadding='bucket16';
export const sendsBorder=32,expectsBorder=64; // flags of a worker's ready frame
const head=48,used=10,magic=Buffer.from('MBL1');
const need=(ok,why)=>{if(!ok) throw Error('Border layer: '+why);};

// What a session says about the borders of a plan, in chain order. All of it is in the fingerprint.
export function sessionBorders(borders,sites,format) {
  if(!borders?.length) return;
  need([format].flatMap(f=>typeof f==='string'?f:Object.values(f)).every(f=>f==='float32'),'the first version needs float32 frames on every link');
  return borders.map(({from,to,layer,experts,set,inexact,padding=borderPadding})=>{
    const second=sites.findIndex(s=>s.cards[0].id===from),first=second-1;
    need(first>0&&sites[first].cards.at(-1).id===to&&sites[second].cards[0].first===layer&&sites[first].cards.at(-1).last===layer-1,
      'layer '+layer+' does not lie between two neighbouring workers');
    return {first,second,layer,experts,set,version:1,parts:'whole',products:'float32',input:'exact',path:'direct',padding,sameKernel:inexact!==true};
  });
}

// Which sides a card or a whole site has in a session.
export const siteBorders=(session,index)=>({first:session.borders?.find(b=>b.first===index),second:session.borders?.find(b=>b.second===index)});
// A resident worker may reconnect after a failed request. A border cannot
// move to the coordinator's relay, even for the next, independent request.
export function requiresDirectBorder(session,index,peerLinks) {
  const {first,second}=siteBorders(session,index);
  if(!first&&!second) return false;
  need(peerLinks===true,'this site needs --peer-links to share a layer');
  return true;
}
export function cardBorders(session,id) {
  const index=session.sites.findIndex(s=>s.cards.some(c=>c.id===id)),{first,second}=siteBorders(session,index),cards=session.sites[index]?.cards;
  return {...(first&&cards.at(-1).id===id&&{first}),...(second&&cards[0].id===id&&{second})};
}
export const borderFlags=({first,second})=>(first?sendsBorder:0)|(second?expectsBorder:0);

// One line for the native worker of each side. `block` is the layer's number in the model.
export const borderLine=(session,{layer,padding},block,ids)=>
  ['moenet-border-v1',session.manifestSha256,session.fingerprint,layer,block,padding,ids.join(',')].join(' ');

// The links of a session with a border. There is no way round a missing one: the message is
// not for the coordinator's eyes. Other sessions fall back to the relay as before.
export function checkBorderLinks(session,hops) {
  for(const b of session.borders??[]) {
    const hop=hops?.[b.first-1];
    need(hop?.mode==='direct'&&hop.from===session.sites[b.first].id&&hop.to===session.sites[b.second].id&&hop.format==='float32',
      session.sites[b.first].id+' and '+session.sites[b.second].id+' have no direct link, so this session stops before the first batch'+(hop?.reason?' ('+hop.reason+')':''));
  }
}

// `info` is the batch of the frame before the message. Checks everything that this process can
// know. The worker checks the choice and the products.
function check(message,{layer,padding},model,info) {
  const rows=message[16],products=message.readUInt16LE(20);
  need(message.readUInt32LE(12)===info.pos&&rows===info.rows&&message[17]===used&&message.readUInt16LE(18)===layer&&
    message[22]===0&&message[23]===0&&message.readUInt32LE(28)===0&&products<=rows*used,'a message for another batch');
  need(message.length===borderWireBytes({model,rows,path:'direct',padding},products),'a message with a wrong length');
  return products;
}
async function readMessage(start,read,border,model,info) {
  need(start.subarray(0,4).equals(magic),'no message behind the frame');
  const more=start.readUInt32LE(4),largest=borderWireBytes({model,rows:info.rows,path:'direct',padding:border.padding},info.rows*used);
  need(more>=head&&more+head<=largest,'a message with a wrong length');
  if(start.length<head) start=Buffer.concat([start,await read(head-start.length)]);
  const message=Buffer.concat([start,await read(more)]);
  return {message,products:check(message,border,model,info)};
}
const route=session=>Buffer.from(session.fingerprint,'hex').subarray(0,16);

// From the native worker of the first machine. It counts its own batches and knows no session.
export async function takeFromWorker(read,border,model,number,info) {
  const r=await readMessage(await read(head),read,border,model,info),{message}=r;
  need(message.readUInt32LE(8)===number&&message.subarray(24,48).every(b=>!b),'the worker answered for another batch');
  return r;
}
// On its way to the other machine it gets the numbers of the session, and loses them there.
export function seal(message,session,request,info) {
  message.writeUInt32LE(info.seq,8);
  message.writeUInt32LE(request,24);
  route(session).copy(message,32);
  return message;
}
export async function receive(read,border,model,session,request,info) {
  let start;
  do start=await read(16); while(start&&isBeat(start)); // a sign of life may stand between frame and message
  need(start,'the link ended behind a frame');
  const r=await readMessage(start,read,border,model,info),{message}=r;
  need(message.readUInt32LE(8)===info.seq&&message.readUInt32LE(24)===request&&message.subarray(32,48).equals(route(session)),
    'a message of another request, batch or route');
  return r;
}
export function toWorker(message,number) {
  message.writeUInt32LE(number,8);
  message.fill(0,24,48);
  return message;
}
export const sendMessage=(socket,message)=>send(socket,message);

// Exact counts of one side. They stay on this machine: with the size of every message, who knows
// the prompt could work out which experts the first machine holds. Others get rounded totals.
export function borderMeter(border,side,peer) {
  const phases={prefill:{batches:0,empty:0,bytes:0},decode:{batches:0,empty:0,bytes:0}};
  return {border,side,phases,
    add(phase,{message,products}) {const p=phases[phase]??={batches:0,empty:0,bytes:0};p.batches++;p.bytes+=message.length;if(!products) p.empty++;},
    shared:()=>Object.entries(phases).filter(([,p])=>p.batches).map(([phase,p])=>({layer:border.layer,side,peer,phase,
      batches:p.batches,emptyPercent:rounded(100*p.empty/p.batches),bytes:rounded(p.bytes)}))};
}
export const rounded=v=>v===0?0:Number(v.toPrecision(2));

// Native timing lines are asynchronous. Reset the totals with each resident
// request and ignore late lines from its predecessor. A worker with both
// roles measures outgoing computation and incoming wait on the same line.
export function borderTiming(base) {
  let last=base,samples=0,routeMs=0,expertsMs=0,waitMs=0;
  return {
    line(text,through) {
      const m=/^MOENET_GPU_BORDER (\d+) ROUTE ([\d.]+) EXPERTS ([\d.]+) WAIT ([\d.]+)$/.exec(text);
      if(!m) return;
      const [seq,route,experts,wait]=m.slice(1).map(Number);
      if(!Number.isSafeInteger(seq)||seq<=last||seq>through||![route,experts,wait].every(n=>Number.isFinite(n)&&n<=86400000)) return;
      last=seq;samples++;routeMs+=route;expertsMs+=experts;waitMs+=wait;
    },
    shared(side) {
      if(!samples) return;
      return {samples,...(side==='first'?{routeMs:rounded(routeMs),expertsMs:rounded(expertsMs)}:{waitMs:rounded(waitMs)})};
    }
  };
}

const evidence={
  first:/^MOENET_BORDER FIRST LAYER (\d+) BLOCK (\d+) EXPERTS (\d+) PAYLOAD (\d+) WEIGHTS (\d+) SCRATCH (\d+) HOST (\d+)$/,
  second:/^MOENET_BORDER SECOND LAYER (\d+) BLOCK (\d+) EXPERTS (\d+)$/};
export const isBorderLine=line=>line.startsWith('MOENET_BORDER ');
// The worker has to confirm exactly its approved parts. Returns what the first side's experts take.
export function borderMemory(lines,borders,expertBytes,blockOf) {
  const roles=['first','second'].filter(side=>borders[side]);
  need(lines.length===roles.length,'the worker confirmed other parts than approved');
  let memory;
  for(const [i,side] of roles.entries()) {
    const values=evidence[side].exec(lines[i])?.slice(1).map(Number),{layer,experts}=borders[side];
    need(values?.every(Number.isSafeInteger)&&values[0]===layer&&values[1]===blockOf(layer)&&values[2]===experts,'the worker confirmed another part than approved');
    if(side==='second') continue;
    const [payload,weights,scratch,host]=values.slice(3);
    need(payload===experts*expertBytes&&weights>=payload&&weights-payload+scratch<=16*2**20,'the worker took other memory than approved');
    memory={weights,scratch,host};
  }
  return memory;
}
