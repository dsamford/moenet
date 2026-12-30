// Whether a connection between two sites is a local network or the internet.
// The class only selects link settings. It never relaxes TLS, certificates or
// approval. Addresses stay on this site: a peer and a report get fixed words.
import {BlockList,SocketAddress,isIP} from 'node:net';
import {networkInterfaces} from 'node:os';

export const linkClasses=['local','internet'];
// In order of precedence. The last two only appear as the agreed result.
export const linkReasons=['peer-override','bound-address','private-near','private-far','public-address','sites-differ','older-peer'];
export const nearMs=5;
const words={'peer-override':'set for this peer','bound-address':'address it is bound to',
  'private-near':'private addresses and a short round trip','private-far':'private addresses, but a round trip over '+nearMs+' ms',
  'public-address':'a public address','sites-differ':'the settings of the two sites disagree','older-peer':'the other site is too old to agree on it'};
export const linkName=c=>c==='local'?'local network':'internet';
export const reasonText=r=>words[r]??'unknown reason';

// Dual-stack sockets write IPv4 as ::ffff:a.b.c.d. Link-local ones add a zone.
export function plainAddress(text) {
  const address=String(text??'').replace(/%.*$/,'');
  const family=isIP(address);
  if(!family) return null;
  // Canonicalize first so hexadecimal and expanded IPv4-mapped forms
  // match the same peer as a dotted IPv4 address.
  return new SocketAddress({address,family:'ipv'+family}).address.replace(/^::ffff:(?=\d+\.)/i,'');
}
const family=address=>'ipv'+isIP(address);
const privateRanges=new BlockList();
for(const [address,bits] of [['10.0.0.0',8],['172.16.0.0',12],['192.168.0.0',16],['169.254.0.0',16],['127.0.0.0',8],
  ['fc00::',7],['fe80::',10],['::1',128]]) privateRanges.addSubnet(address,bits,family(address));
export const isPrivate=address=>Boolean(address)&&privateRanges.check(address,family(address));

// CODE is a worker code. For the coordinator it is its certificate pin, or the
// first 16 characters of it.
function parsePeer(text) {
  const value=String(text).trim().toLowerCase();
  if(/^(?:[0-9a-f]{16}|[0-9a-f]{64})$/.test(value)) return value;
  const [address,bits,...rest]=value.split('/'),plain=address.includes('%')?null:plainAddress(address);
  if(plain&&!rest.length) {
    if(bits===undefined) return plain;
    if(/^\d{1,3}$/.test(bits)&&Number(bits)<=(isIP(plain)===4?32:128)) return plain+'/'+Number(bits);
  }
  throw Error('Expected a worker code, an IP address or a subnet such as 192.168.1.0/24, not '+String(text).slice(0,80));
}
// Each option replaces its own saved list. "auto" empties it. A peer moves to
// the list that names it last.
export function peerLists(saved={},{local,internet}={}) {
  const read=value=>{
    if(value===undefined) return undefined;
    const items=[value].flat().flatMap(v=>String(v).split(','));
    if(items.length>256) throw Error('Too many peers');
    if(items.some(v=>v.trim()==='auto')) {
      if(items.length>1) throw Error('Use auto alone');
      return [];
    }
    return [...new Set(items.map(parsePeer))];
  };
  const asked={local:read(local),internet:read(internet)};
  if(asked.local?.some(p=>asked.internet?.includes(p))) throw Error('A peer cannot be both local and internet');
  const keep=(name,other)=>asked[name]??(saved[name]??[]).map(parsePeer).filter(p=>!asked[other]?.includes(p));
  return {local:keep('local','internet'),internet:keep('internet','local')};
}
// A code beats an address, and an address beats a subnet. The smallest subnet wins.
function override(lists,codes,address) {
  let best,found;
  for(const name of linkClasses) for(const item of lists[name]) {
    let weight;
    if(codes.includes(item)) weight=1000;
    else if(address&&(isIP(item)||item.includes('/'))) {
      const [base,bits=isIP(base)===4?32:128]=item.split('/');
      if(isIP(base)!==isIP(address)) continue;
      const range=new BlockList();
      range.addSubnet(base,Number(bits),family(base));
      if(!range.check(address,family(address))) continue;
      weight=item.includes('/')?Number(bits):500;
    } else continue;
    // A full pin and its prefix, or two spellings of the same subnet,
    // can name the same peer on opposite lists. Resolve ties as internet.
    if(best===undefined||weight>best||(weight===best&&name==='internet')) [best,found]=[weight,name];
  }
  return found;
}

// The addresses an operator set aside for one kind of network.
export function siteBindings({'bind-internal':internal,'bind-external':external}={},interfaces=networkInterfaces()) {
  const own=new Set(Object.values(interfaces).flat().map(i=>plainAddress(i.address)));
  const out={};
  for(const [name,value] of [['internal',internal],['external',external]]) {
    if(value===undefined) continue;
    const address=plainAddress(value);
    // Every 127.x.x.x address works on Linux and Windows, listed or not.
    if(!address||!(own.has(address)||/^127\./.test(address)))
      throw Error('--bind-'+name+' '+String(value).slice(0,80)+' is not an address of this machine');
    out[name]=address;
  }
  if(out.internal&&out.internal===out.external)
    throw Error('--bind-internal and --bind-external need two addresses. With one address use --local-peer');
  return out;
}

// What this end of a connection says about it.
export function ownView({peers={local:[],internet:[]},codes=[],bindings={},localAddress,remoteAddress,rttMs}) {
  const here=plainAddress(localAddress),there=plainAddress(remoteAddress);
  const set=override(peers,codes,there);
  if(set) return {class:set,reason:'peer-override'};
  if(here&&here===bindings.internal) return {class:'local',reason:'bound-address'};
  if(here&&here===bindings.external) return {class:'internet',reason:'bound-address'};
  if(!isPrivate(here)||!isPrivate(there)) return {class:'internet',reason:'public-address'};
  return Number.isFinite(rttMs)&&rttMs<=nearMs?{class:'local',reason:'private-near'}:{class:'internet',reason:'private-far'};
}
export function readView(value) {
  // Only a site's own view travels here. Agreement reasons such as
  // sites-differ and older-peer are derived locally, after this exchange.
  if(!linkClasses.includes(value?.class)||!(
    explicit(value)||(value.class==='local'?value.reason==='private-near':
      value.reason==='private-far'||value.reason==='public-address')
  )) throw Error('Invalid link class');
  return {class:value.class,reason:value.reason};
}
// An operator's own choice, against what the automatic rule found.
const explicit=v=>v.reason==='peer-override'||v.reason==='bound-address';
export const linkDeciders=['this','other','both'];
// Both ends reach the same class from the same two views. A choice made on one
// site beats the automatic result of the other. Two choices that disagree, or
// an automatic rule that fails on either side, mean internet. An older peer
// cannot say anything, so only a choice made here counts.
export function agree(own,other) {
  if(!other) return explicit(own)?{class:own.class,reason:own.reason,by:'this',own}:{class:'internet',reason:'older-peer',by:'this',own};
  const [a,b]=[explicit(own),explicit(other)];
  if(a!==b) return a?{class:own.class,reason:own.reason,by:'this',own,other}:{class:other.class,reason:other.reason,by:'other',own,other};
  if(own.class===other.class) return {class:own.class,reason:own.reason,by:'both',own,other};
  if(a) return {class:'internet',reason:'sites-differ',by:'both',own,other};
  const mine=own.class==='internet';
  return {class:'internet',reason:(mine?own:other).reason,by:mine?'this':'other',own,other};
}
const view=v=>linkName(v.class)+' ('+reasonText(v.reason)+')';
export function describeLink({class:kind,reason,by,own,other,rttMs}) {
  const trip=Number.isFinite(rttMs)?'. Round trip '+rttMs.toFixed(1)+' ms':'';
  if(reason==='sites-differ') return 'internet, because the settings of the two sites disagree. This site: '+view(own)+'. Other site: '+view(other)+trip+
    '. Change one of them to agree';
  if(by==='both') return linkName(kind)+'. Both sites agree: here '+reasonText(own.reason)+', there '+reasonText(other.reason)+trip;
  const chosen=explicit({reason});
  return linkName(kind)+'. Decided by '+(by==='this'?'this':'the other')+' site\'s '+(chosen?'setting':'automatic check')+': '+reasonText(reason)+
    (chosen&&other?', over the automatic result '+view(by==='this'?other:own)+(by==='this'?' there':' here'):'')+trip;
}
