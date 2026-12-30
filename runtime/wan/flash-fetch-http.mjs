// The origin, revision and filenames are local release pins. Never accept
// remote URLs, request headers or credentials supplied by the session.
import {setTimeout as sleep} from 'node:timers/promises';
import {flashRepo,flashRevision,flashFiles} from './flash-model.mjs';

export const flashRangeBytes=32*1024**2;
const base='https://huggingface.co/'+flashRepo+'/resolve/'+flashRevision+'/';
class BadRange extends Error {}

async function request(src,start,bytes,signal) {
  const end=start+bytes-1;
  let url=new URL(src.file,base);
  for(let hop=0;hop<6;hop++) {
    const host=url.hostname;
    if(url.protocol!=='https:'||url.username||url.password||url.port||
        !(host==='huggingface.co'||host.endsWith('.huggingface.co')||host.endsWith('.hf.co')))
      throw new BadRange('Unexpected Flash model redirect');
    const res=await fetch(url,{signal,redirect:'manual',credentials:'omit',
      headers:{Range:'bytes='+start+'-'+end,'Accept-Encoding':'identity'}});
    if([301,302,303,307,308].includes(res.status)) {
      await res.body?.cancel();
      const next=res.headers.get('location');
      if(!next||!URL.canParse(next,url)) throw new BadRange('Invalid Flash model redirect');
      url=new URL(next,url);
      continue;
    }
    const h=res.headers;
    if(res.status!==206||h.get('content-range')!=='bytes '+start+'-'+end+'/'+src.bytes||
        ![null,'identity'].includes(h.get('content-encoding'))||
        (h.has('content-length')&&h.get('content-length')!==String(bytes))) {
      await res.body?.cancel();
      if([408,429].includes(res.status)||res.status>=500) throw Error('Retryable HTTP failure');
      throw new BadRange('Unexpected Flash byte range (HTTP '+res.status+')');
    }
    const out=Buffer.allocUnsafe(bytes);
    let i=0;
    for await(const part of res.body) {
      signal.throwIfAborted();
      if(i+part.length>bytes) throw new BadRange('Flash source exceeded requested range');
      out.set(part,i);
      i+=part.length;
    }
    if(i!==bytes) throw Error('Incomplete Flash source range');
    return out;
  }
  throw new BadRange('Too many Flash model redirects');
}

// Each attempt starts at the pinned origin to refresh any short-lived CDN
// URL. Keep signed locations and remote response text out of worker logs.
export async function fetchFlashRange(part,start,bytes,signal) {
  const src=flashFiles[part];
  if(!Number.isSafeInteger(part)||part<0||part>2||!Number.isSafeInteger(start)||start<0||
      !Number.isSafeInteger(bytes)||bytes<1||bytes>flashRangeBytes||start+bytes>src.bytes)
    throw Error('Invalid Flash source range');
  for(let retry=0;;retry++) {
    signal?.throwIfAborted();
    const limit=AbortSignal.timeout(180000);
    try {
      return await request(src,start,bytes,signal?AbortSignal.any([signal,limit]):limit);
    } catch(e) {
      signal?.throwIfAborted();
      if(e instanceof BadRange) throw e;
      if(retry>=4) throw Error('Failed to fetch Flash source part '+part+' at byte '+start+' after five attempts');
      await sleep(500*2**retry,undefined,{signal});
    }
  }
}
