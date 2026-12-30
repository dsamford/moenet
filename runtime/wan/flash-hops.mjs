// Where the time between two local Flash stages goes. For measurements only:
// MOENET_HOP_TRACE=1 on a Linux worker prints one MOENET_FLASH_HOPS line after each
// request. The native workers read the same monotonic clock, so stamps compare.
export const hopTracing=(source=process.env,platform=process.platform)=>platform==='linux'&&source.MOENET_HOP_TRACE==='1';
export const clock=()=>Number(process.hrtime.bigint())/1e6;

const round=n=>Math.round(n*1000)/1000;
function spread(values) {
  const v=values.sort((a,b)=>a-b),at=p=>round(v[Math.min(v.length-1,Math.floor(p*v.length))]);
  return {n:v.length,p50:at(.5),p99:at(.99)};
}

export function hopTrace() {
  const native=new Map(),batches=[];
  return {
    batches,
    line(id,line) {
      const [seq,,...ns]=line.split(' ').slice(1).map(Number);
      const [head,body,checked,decoded,ready,sent]=ns.map(n=>n/1e6);
      native.set(id+'/'+seq,{head,body,checked,decoded,ready,sent});
    },
    // `stages` has one entry per local stage: id, the worker's own sequence number
    // and the times of the parent. `send` covers the way to the next site.
    batch(b) {batches.push(b);},
    // One list per interval. A hop only counts if the next stage was waiting for it.
    parts() {
      const all=new Map(),add=(key,ms)=>{const v=all.get(key);if(v) v.push(ms);else all.set(key,[ms]);};
      const idle=new Map();
      for(const b of batches) {
        const from=b.stages.map(s=>native.get(s.id+'/'+s.seq));
        if(from.some(n=>!n)) continue;
        for(const [i,s] of b.stages.entries()) {
          const n=from[i],next=b.stages[i+1],key=name=>name+' '+b.rows+' '+s.id;
          add(key('compute'),n.decoded-n.checked);
          // With shared memory the parent isn't on the way.
          if(!s.shared) add(key('toWorker'),n.body-s.start);
          add(key('inputCheck'),n.checked-n.body);
          add(key('outputCheck'),n.ready-n.decoded);
          add(key('toParent'),s.reply-n.ready);
          if(next&&!(idle.get(next.id)>s.reply)) {
            if(!next.shared) add(key('parent'),next.start-s.reply);
            add(key('hop'),from[i+1].checked-n.decoded);
          }
          idle.set(s.id,s.reply);
        }
        if(b.send) {
          const [start,packed,flushed]=b.send;
          add('pack '+b.rows,packed-start);
          add('send '+b.rows,flushed-packed);
        }
      }
      return all;
    },
    summary() {return Object.fromEntries([...this.parts()].map(([k,v])=>[k,spread(v)]));}
  };
}
