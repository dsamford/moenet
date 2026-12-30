// The coordinator schedules the same ordered pipeline for both model families.
// A site's writes and reads progress independently. Reserve every lane for one
// batch synchronously so a later batch cannot overtake it on a faster link.
export function siteRelay(flow,peers) {
  if(!peers.length) throw Error('A relay needs a worker site');
  for(const peer of peers) Object.assign(peer,{uplink:flow.lane(),downlink:flow.lane()});
  return (computed,{submit,collect,direct,passthrough})=>{
    let sent=submit(peers[0],computed),result;
    for(const [i,peer] of peers.entries()) {
      // With a direct worker link the predecessor sends no reply here.
      if(direct?.(i)) continue;
      const next=peers[i+1];
      result=collect(peer,next,sent);
      if(!next) return result;
      if(passthrough?.(peer,next)) sent=result; // collect streams to next
      else {
        const batch=result.then(r=>r.reply);
        // A failed lane may cancel a queued submit before it awaits batch.
        batch.catch(()=>{});
        sent=submit(next,batch,peer);
      }
    }
    throw Error('The final site must reply to the coordinator');
  };
}
