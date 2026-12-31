// Pricing only. A cost record cannot change a budget, native binding or file range.
// Integer microseconds keep independent Flash assignments reproducible.
export const residentKeepRatio=1.03;
const size={flash:36,nano:28};
const name=x=>typeof x==='string'&&/^[A-Za-z0-9_.:-]{1,96}$/.test(x);
const hasOnly=(x,list)=>x&&typeof x==='object'&&!Array.isArray(x)&&Object.keys(x).every(k=>list.includes(k));
export const validResidentUs=x=>Number.isSafeInteger(x)&&x>=1&&x<=600000000;
export const fitsResidentFrame=plan=>plan.model!=='flash'||Buffer.byteLength(JSON.stringify(plan))<=48000;
const key=(site,id)=>site+'/'+id;
const edge=(site,from,to)=>site+'/'+from+'/'+to;
function requireCost(ok) {
  if(!ok) throw Error('Invalid resident expert placement costs');
}

// Explicit whitelist at the worker boundary. Never accept filenames, free memory,
// ordinals to launch, profiling records, or replacement device IDs here.
export function validateExpertPlan(plan,model,digest) {
  requireCost(hasOnly(plan,['model','modelSha256','cards','splits','links'])&&
    (model==='flash'||model==='nano')&&plan.model===model&&
    typeof plan.modelSha256==='string'&&/^[a-f0-9]{64}$/.test(plan.modelSha256)&&
    (digest===undefined||digest===plan.modelSha256));
  requireCost(Array.isArray(plan.cards)&&plan.cards.length>0&&plan.cards.length<=(model==='flash'?13:72)&&
    Array.isArray(plan.splits)&&plan.splits.length<=(model==='flash'?1024:0)&&
    (plan.links===undefined||Array.isArray(plan.links)&&plan.links.length<=512));
  const cards=new Map(),seen=new Set();
  for(const c of plan.cards) {
    requireCost(hasOnly(c,['site','id','us'])&&name(c.site)&&name(c.id)&&
      Array.isArray(c.us)&&c.us.length===size[model]&&c.us.every(validResidentUs)&&!cards.has(key(c.site,c.id)));
    cards.set(key(c.site,c.id),c.us);
  }
  for(const list of [plan.splits,plan.links??[]]) for(const c of list) {
    const split=list===plan.splits;
    requireCost(hasOnly(c,split?['site','from','to','layer','deltaUs']:['site','from','to','us'])&&
      name(c.site)&&name(c.from)&&name(c.to)&&c.from!==c.to&&cards.has(key(c.site,c.from))&&cards.has(key(c.site,c.to)));
    if(split) requireCost(Number.isInteger(c.layer)&&c.layer>=1&&c.layer<=size[model]);
    const id=edge(c.site,c.from,c.to)+'/'+(split?c.layer:'handoff');
    requireCost(!seen.has(id));
    seen.add(id);
    if(split) {
      const base=cards.get(key(c.site,c.from))[c.layer-1];
      requireCost(Array.isArray(c.deltaUs)&&c.deltaUs.length===15&&c.deltaUs.every(x=>Number.isSafeInteger(x)&&validResidentUs(base+x)));
    } else requireCost(validResidentUs(c.us));
  }
  if(!fitsResidentFrame(plan)) throw Error('Invalid resident expert placement costs: Flash exceeds 48000 bytes. Supply fewer split links.');
  return plan;
}

export function residentStages(plan,cards,model) {
  if(!plan||plan.model!==model) return;
  const data=cards.map(c=>plan.cards.find(e=>e.site===c.site&&e.id===(c.deviceId??c.id)));
  if(data.some(c=>!c)) return;
  // One directed local hand-off per boundary. Never apply a local copy
  // model to a WAN edge, which is already priced by estimatePipeline().
  const prefix=data.map((c,i)=>{
    const prior=data[i-1];
    const handoff=prior?.site===c.site?plan.links?.find(l=>l.site===c.site&&l.from===prior.id&&l.to===c.id):undefined;
    const p=[0];
    for(const n of c.us) p.push(p.at(-1)+n);
    return {p,extra:handoff?.us??0};
  });
  const cost=(i,start,n)=>{
    const {p,extra}=prefix[i];
    return n?(p[start+n]-p[start]+extra)/1000:0;
  };
  return {cost,
    costs(counts) {
      let start=0;
      return counts.map((n,i)=>{const v=cost(i,start,n);start+=n;return v;});
    },
    split(i,j,layer,experts) {
      const a=data[i],b=data[j];
      if(a.site!==b.site) return;
      const item=plan.splits.find(s=>s.layer===layer&&s.site===a.site&&s.from===a.id&&s.to===b.id);
      if(item) return item.deltaUs[experts/32-1]/1000;
    }
  };
}
