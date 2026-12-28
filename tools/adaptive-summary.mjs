// Strict paired experiment. Recheck the original traces before reporting rates.
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import {cost} from '../runtime/wan/network.mjs';
import {check} from './spec-check.mjs';

export function pool(link,k,rows) {
  const sum=f=>rows.reduce((n,r)=>n+f(r),0);
  const mean=f=>sum(f)/rows.length;
  const steps=rows.flatMap(r=>r.steps);
  const pauses=steps.map(s=>s.ms).sort((a,b)=>a-b);
  const quantile=p=>pauses.length?pauses[Math.ceil(pauses.length*p)-1]/1000:null;
  const width=d=>steps.filter(s=>s.draft===d).length;
  const tokens=sum(r=>r.generatedTokens);
  const passes=sum(r=>r.passes);
  const network=name=>mean(r=>r.network?.[name]??0);
  return {link,k,requests:rows.length,tokens,
    seconds:mean(r=>r.wallMs)/1000,firstSeconds:mean(r=>r.firstTokenMs)/1000,
    tps:1000*tokens/sum(r=>r.wallMs),batchP50s:quantile(.5),batchP95s:quantile(.95),
    accepted:sum(r=>r.accepted),proposed:sum(r=>r.drafted),
    corrections:steps.filter(s=>s.accepted<s.draft).length,
    rollbacks:steps.filter(s=>s.trimmed>0).length,trimmed:sum(r=>r.trimmed),replayRows:sum(r=>r.replayRows),
    width0:width(0),width1:width(1),width2:width(2),width3:width(3),
    passes,committedPerPass:passes?(tokens-rows.length)/passes:null,
    headSeconds:mean(r=>r.draftMs+r.syncMs)/1000,
    calls:network('calls'),upBytes:network('upBytes'),downBytes:network('downBytes'),
    propagationSeconds:network('propagationMs')/1000,transferSeconds:network('serializationMs')/1000,
    shapedSeconds:network('shapedMs')/1000};
}

export function summarize(local,wan) {
  check(local,local);
  check(local,wan);
  const network=Boolean(wan.policy);
  const online=Boolean(wan.policy?.calibration);
  const responsive=Boolean(wan.policy?.responsive);
  if(network) {
    const {estimate,...policy}=wan.policy;
    assert.deepEqual(policy,local.policy,'Use matched compute estimates');
  }
  assert.equal(local.drafter?.type,'nano-mtp');
  assert.equal(wan.count,28);
  assert.deepEqual(wan.inputs,local.inputs);
  assert.ok(local.recovery&&wan.recovery,'Recovery probes required');
  assert.deepEqual(Object.keys(local.links),['local']);
  assert.ok(!Object.hasOwn(wan.links,'local'));
  const decisions=r=>r.steps.map(({ms,...s})=>s);
  assert.deepEqual(decisions(wan.recovery),decisions(local.recovery),'Recovery decisions differ');
  const groups=[];
  const proposals=new Map();
  const {cap}=local.rows[0];
  const repeats=Math.max(...local.rows.map(r=>r.repeat));
  assert.ok(Number.isInteger(repeats)&&repeats>=1&&repeats<=20);
  for(const report of [local,wan]) {
    const widths=report===local?[0,3,'auto']:[3,'auto'];
    if(network) widths.push('net');
    if(online) widths.push('online');
    if(responsive) widths.push('responsive');
    const links=Object.keys(report.links);
    assert.ok(links.length&&report.rows.length===Object.keys(local.inputs).length*links.length*widths.length*repeats,
      'Incomplete matrix');
    for(const r of report.rows) {
      assert.ok(r.cap===cap&&r.repeat>=1&&r.repeat<=repeats&&Number.isInteger(r.repeat)&&widths.includes(r.k));
      assert.ok(r.matchesLogits&&r.logitHashes.length===r.generatedTokens);
      // Network-conditioned decisions are only comparable for matching paths.
      // Every token and logit fingerprint must match local greedy in check().
      // Online decisions are replayed against their own prior timers by
      // check(). Different timing histories can legitimately change widths.
      if(r.k!=='online'&&r.k!=='responsive') {
        const ref=r.k==='net'?
          report.rows.find(x=>x.link===r.link&&x.workload===r.workload&&x.k===r.k):
          local.rows.find(x=>x.workload===r.workload&&x.k===r.k);
        assert.ok(ref);
        assert.equal(r.text,ref.text);
        assert.deepEqual(decisions(r),decisions(ref),'Draft or rollback decisions differ');
      }
      if(network) {
        // Different widths can reach different batch boundaries. At matching
        // target prefixes the head must still produce the same IDs and gaps.
        let emitted=1;
        for(const step of r.steps) {
          for(const [j,id] of step.proposals.entries()) {
            const key=[r.workload,emitted,j].join('/');
            const value=[id,step.gaps[j]];
            if(proposals.has(key)) assert.deepEqual(value,proposals.get(key),'Draft differs at '+key);
            else proposals.set(key,value);
          }
          emitted+=step.committed;
        }
      }
      const elapsed=r.firstTokenMs+r.steps.reduce((t,s)=>t+s.ms,0);
      // Individual native step timers are printed with six significant digits.
      assert.ok(Math.abs(elapsed-r.wallMs)<Math.max(5,r.wallMs/1000),'Inconsistent per-batch timers');
    }
    for(const link of links) for(const k of widths) {
      const g=pool(link,k,report.rows.filter(r=>r.link===link&&r.k===k));
      const fixed=groups.find(x=>x.link===link&&x.k===3);
      const same=groups.find(x=>x.link==='local'&&x.k===k);
      const adaptive=groups.find(x=>x.link===link&&x.k==='auto');
      const frozen=groups.find(x=>x.link===link&&x.k==='net');
      const previous=groups.find(x=>x.link===link&&x.k==='online');
      groups.push({...g,speedupVsFixed:fixed?fixed.seconds/g.seconds:k===3?1:null,
        ...(network?{speedupVsAdaptive:adaptive?adaptive.seconds/g.seconds:k==='auto'?1:null}:{}),
        ...(online?{speedupVsNetwork:frozen?frozen.seconds/g.seconds:k==='net'?1:null}:{}),
        ...(responsive&&online?{speedupVsOnline:previous?previous.seconds/g.seconds:k==='online'?1:null}:{}),
        timeVsLocalGreedy:g.seconds/(groups[0]?.seconds??g.seconds),
        timeVsLocalSameMode:same?g.seconds/same.seconds:1});
    }
  }
  return groups;
}

// Reprice identical observed application frames. This is a link-only estimate,
// excluding compute, scheduling, packet headers and all transport overhead.
export function sensitivity(groups) {
  if(groups.some(g=>g.k==='net')) throw Error('Use network-sensitivity.mjs for network-dependent decisions');
  const link=groups.find(g=>g.link!=='local').link;
  const fixed=groups.find(g=>g.link===link&&g.k===3);
  const adaptive=groups.find(g=>g.link===link&&g.k==='auto');
  const extra=adaptive.calls-fixed.calls;
  return [5,25,100,1000,8000].map(upMbps=>{
    const path={upMbps,downMbps:300,rttMs:30};
    const fixedSerial=cost(path,fixed).serialMs, adaptiveSerial=cost(path,adaptive).serialMs;
    const crossover=extra?(fixedSerial-adaptiveSerial)/extra:null;
    return {...path,fixedSerialSeconds:fixedSerial/1000,adaptiveSerialSeconds:adaptiveSerial/1000,
      fixedNetworkSeconds:(fixed.calls*path.rttMs+fixedSerial)/1000,
      adaptiveNetworkSeconds:(adaptive.calls*path.rttMs+adaptiveSerial)/1000,
      adaptiveSavingSeconds:(fixedSerial-adaptiveSerial-extra*path.rttMs)/1000,
      equalCostRttMs:crossover!==null&&crossover>=0?crossover:null};
  });
}

if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href) {
  const [base,distributed,mode,...rest]=process.argv.slice(2);
  if(!base||!distributed||rest.length||mode&&mode!=='--sensitivity')
    throw Error('Expected LOCAL.json WAN.json [--sensitivity]');
  const groups=summarize(...await Promise.all([base,distributed].map(async p=>JSON.parse(await readFile(p,'utf8')))));
  const rows=mode?sensitivity(groups):groups;
  console.log(Object.keys(rows[0]).join(','));
  for(const g of rows) console.log(Object.values(g).map(x=>typeof x==='number'?+x.toFixed(6):x).join(','));
}
