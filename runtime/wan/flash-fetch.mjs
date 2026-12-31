// Optional, worker-side provisioning for intermediate Flash sites. The local
// operator selects the cache and opts in. A route can select layer numbers
// only. It cannot select filenames, a network endpoint or different pins.
import {populateFlashCache} from './flash-fetch-cache.mjs';
import {lstat,mkdir,statfs} from 'node:fs/promises';
import {join} from 'node:path';
import {flashFiles,flashRevision,flashId} from './flash-model.mjs';
import {flashLayerSources} from './flash-split.mjs';
import {siteBorders} from './border.mjs';
import {flashFetchMetadata,flashFetchLayoutSha256} from './flash-fetch-pins.mjs';
import {fetchFlashRange,flashRangeBytes} from './flash-fetch-http.mjs';

export {flashFetchLayoutSha256};

// Offer a count of new files rather than the size of the local filesystem.
// A size match is only a planning hint. populateFlashCache rehashes every
// reused file and rechecks space before making any network request.
export async function flashFetchBudget(dir,{space=statfs,inspect=lstat}={}) {
  if(typeof dir!=='string'||!dir) throw Error('A local Flash cache directory is required');
  await mkdir(dir,{recursive:true,mode:0o700});
  if(!(await lstat(dir)).isDirectory()) throw Error('Expected a local Flash cache directory');
  const {layout,manifest:m}=flashFetchMetadata();
  const {bavail,bsize}=await space(dir);
  const free=bavail*bsize;
  if(!Number.isFinite(free)||free<0) throw Error('Cannot determine Flash cache space');
  const usable=free-64*1024**2-layout.length-m.license.bytes;
  const pins=m.layers.slice(1,-1);
  const groups=Math.min(pins.length,Math.max(0,Math.floor(usable/Math.max(...pins.map(p=>p.bytes)))));
  const cached=[];
  for(const pin of pins) {
    let st;
    try {st=await inspect(join(dir,pin.file));}
    catch(error) {if(error.code==='ENOENT') continue;throw error;}
    if(st.isFile()&&st.size===pin.bytes) cached.push(pin.layer);
  }
  if(!groups&&!cached.length) throw Error('Insufficient space for a single Flash layer in the local cache');
  return {groups,cached};
}

function assigned(session,index,m) {
  if(session?.manifestSha256!==flashFetchLayoutSha256||session.model!==flashId||
      session.revision!==flashRevision) throw Error('Expected the pinned public Flash layout');
  const sites=session.sites;
  if(!Array.isArray(sites)||!Number.isInteger(index)||index<=0||index>=sites.length-1)
    throw Error('Fetching Flash layers is supported only on intermediate sites');
  const cards=sites[index]?.cards;
  if(!Array.isArray(cards)||!cards.length) throw Error('No Flash layers assigned');
  let next=sites[index-1]?.cards?.at(-1)?.last+1;
  for(const {first,last} of cards) {
    if(!Number.isInteger(first)||first!==next||first<=1||!Number.isInteger(last)||
        last<first||last>=m.layers.length) throw Error('Invalid Flash layer assignment');
    next=last+1;
  }
  if(sites[index+1]?.cards?.[0]?.first!==next) throw Error('Invalid Flash layer boundary');
  // The first machine of a border layer runs experts of the next machine's first layer.
  return m.layers.slice(cards[0].first-1,next-1+(siteBorders(session,index).first?1:0));
}

// The full-source splitter authenticates all three text headers before
// computing output headers and ranges. No MTP, spine or tail payload is read.
async function sources(read) {
  const headers=[];
  for(const [i,pin] of flashFiles.slice(0,3).entries())
    headers.push(await read(i,0,pin.headerBytes));
  return flashLayerSources(headers);
}

async function download(pin,source,read,emit,log) {
  for(const block of source.header) await emit(block);
  let received=0,nextLog=512*1024**2;
  for(const {part,start,bytes} of source.ranges) {
    for(let offset=0;offset<bytes;offset+=flashRangeBytes) {
      const n=Math.min(bytes-offset,flashRangeBytes);
      await emit(await read(part,start+offset,n));
      received+=n;
      if(received>=nextLog) {
        log('Fetching '+pin.file+' '+received+'/'+pin.payload+' payload bytes');
        nextLog+=512*1024**2;
      }
    }
  }
}

// Invoke only after checking the caller's local --fetch-layers permission.
// Successful files are reusable across attempts and subsequent placements.
// Keep the ordinary site verification and memory checks before execution.
export async function ensureFlashLayers({dir,session,index,signal,log=()=>{}}) {
  signal?.throwIfAborted();
  const {layout,text,manifest:m}=flashFetchMetadata();
  const layers=assigned(session,index,m);
  const manifest={file:'flash-layout.json',bytes:layout.length,sha256:flashFetchLayoutSha256};
  let fetchedBytes=0,recipes;
  async function read(part,start,n) {
    const b=await fetchFlashRange(part,start,n,signal);
    fetchedBytes+=n;
    return b;
  }
  const missing=await populateFlashCache(dir,[m.license,...layers,manifest],async (pin,emit)=>{
    if(pin===m.license) return emit(text);
    if(pin===manifest) return emit(layout);
    log('Fetching missing public Flash layer '+pin.layer);
    recipes??=await sources(read);
    await download(pin,recipes[pin.layer-1],read,emit,log);
  },signal);
  const fetchedLayers=missing.filter(pin=>pin.layer).map(pin=>pin.layer);
  return {fetchedBytes,fetchedLayers,cachedLayers:layers.length-fetchedLayers.length};
}
