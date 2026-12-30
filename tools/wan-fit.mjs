// Offline provenance for the request-local WAN controller. No text, tokens
// or worker identifiers are printed or embedded in the runtime table.
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {join} from 'node:path';
import {pathToFileURL} from 'node:url';
import {wireSize} from '../runtime/wan/link-format.mjs';
import {wanCost,wanCostFormat} from '../runtime/wan/wan-cost.mjs';

const median=xs=>{
  xs.sort((a,b)=>a-b);
  return Math.round((xs[(xs.length-1)>>1]+xs[xs.length>>1])/2);
};

// Include both timing repeats. Count an identical proposal trace only once
// for acceptance. A rejection censors all remaining positions in that row.
export function fitWanFormat(format,runs) {
  wanCostFormat(format);
  const reach=[0,0,0,0],hits=[0,0,0,0],seen=new Set(),times=[];
  for(const {steps,tokens,promptSha256} of runs) {
    const key=JSON.stringify([promptSha256,tokens,steps.map(s=>[s.proposals,s.accepted])]);
    const duplicate=seen.has(key);
    seen.add(key);
    let emitted=1;
    for(const [index,s] of steps.entries()) {
      const d=s.proposals.length,a=s.accepted;
      const last=index===steps.length-1;
      assert.ok(d<=4&&Number.isInteger(a)&&a>=0&&a<=d&&s.committed===a+1,'Expected capped fixed-4 rounds');
      assert.deepEqual(tokens.slice(emitted,emitted+a),s.proposals.slice(0,a),'Changed accepted tokens');
      if(a<d) assert.notEqual(tokens[emitted+a],s.proposals[a],'Invalid first miss');
      emitted+=s.committed;
      if(!duplicate) for(let j=0;j<d&&j<=a;++j) {
        reach[j]++;
        if(j<a) hits[j]++;
      }
      const {ms,draftMs,targetMs}=s;
      assert.ok([ms,draftMs,targetMs].every(v=>Number.isFinite(v)&&v>=0&&v<=600000)&&
        draftMs+targetMs<=ms+.001,'Invalid timing evidence');
      // The final round may skip commit work. Never estimate a marginal
      // verification cost from reduced widths near the output cap.
      if(d===4&&!last) times.push(s);
    }
    assert.equal(emitted,tokens.length,'Incomplete token trace');
  }
  assert.ok(times.length&&reach.every(n=>n>0),'Insufficient depth-4 evidence');
  const hit=hits.map((h,j)=>Math.round(1000*h/reach[j]));
  const row=median(times.map(s=>250*s.draftMs));
  const target4=median(times.map(s=>1000*s.targetMs));
  const other=median(times.map(s=>1000*Math.max(0,s.ms-s.targetMs-s.draftMs)));
  const seed={hit,row,target4,other};
  const q=wanCost(true,format).quote();
  const matches=q.row===row&&q.target3+q.edge[0]===target4&&q.other===other&&hit.every((v,i)=>q.hit[i]===v);
  return {format,timingRepeats:runs.length,steadyWidthRounds:times.length,uniqueTraces:seen.size,
    reach,hits,seed,additionalWireBytes:wireSize(1,false,format)+wireSize(1,true,format)-32,matches};
}

// Diagnostic on the fitting traces, never a speed prediction. The saved
// fixed-4 history stops being a valid counterfactual at the first change.
export function inspectWidths(format,steps) {
  const p=wanCost(true,format);
  for(const [index,s] of steps.entries()) {
    if(p.depth()!==4) return {roundsChecked:index,proposedDepth:p.depth()};
    p.observe({...s,draftUs:Math.round(s.draftMs*1000),elapsedUs:Math.round(s.ms*1000)});
  }
  return {roundsChecked:steps.length,proposedDepth:null};
}

// Deliberately scoped to the selected fixed-4 head-return 16K experiment.
// Source reports remain private. This command never edits the live policy.
export async function fitWanTrial(dir) {
  const read=async name=>JSON.parse(await readFile(join(dir,name+'.json'),'utf8'));
  const results=[],ids=new Set();
  let identity;
  for(const format of ['float32','bf16','int8']) {
    const runs=[];
    for(const letter of ['a','b']) {
      const name=format+'-'+letter,r=await read(name),t=await read(name+'.timing');
      assert.ok(t.complete&&t.status==='ok'&&t.id&&!ids.has(t.id)&&
        t.links.length===2&&t.links.every(l=>l.format===format&&l.network.class==='internet'),
        'Missing, repeated or mismatched WAN timing report');
      ids.add(t.id);
      assert.ok(r.strictGpu&&r.linkFormat===format&&r.returnMode==='head'&&r.draftPolicy==='fixed-4'&&
        r.promptTokens===16384&&r.tokens.length===4096&&r.stop==='cap'&&r.pipeline===12&&
        r.prefillRows===16&&r.residency.reused&&t.sites[0].options.request===r.residency.request&&
        Math.abs(t.sites[0].result.wallMs-r.timings.nativeMs)<.01,'Unmatched benchmark settings');
      const key=[r.promptSha256,r.modelSha256,r.headSha256,r.coverage.map(c=>c.blocks),
        r.workers,t.sites[0].software.decoderSha256];
      identity??=key;
      assert.deepEqual(key,identity,'Changed worker, placement, model or prompt');
      runs.push(r);
    }
    results.push({...fitWanFormat(format,runs),fixed4Audit:runs.map(r=>inspectWidths(format,r.steps))});
  }
  return results;
}

if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url) {
  if(process.argv.length!==3) throw Error('Usage: node tools/wan-fit.mjs DIRECTORY');
  const fits=await fitWanTrial(process.argv[2]);
  console.log(JSON.stringify(fits,null,2));
  if(fits.some(f=>!f.matches)) process.exitCode=1;
}
