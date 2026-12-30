// Offline diagnostics at recorded round boundaries. No model or GPU needed.
import {readFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import {parseArgs} from 'node:util';
import {maxGpuDraft} from '../runtime/wan/context.mjs';
import {segmentRowBytes} from '../runtime/wan/network.mjs';
import {lookupProposal,historyKeyTokens as suffix} from '../runtime/wan/wan-history.mjs';
export {lookupProposal};

const threshold=1000;
const ratio=(n,d)=>d?n/d:null;
const validToken=n=>Number.isInteger(n)&&n>=0&&n<262144;
function check(ok,msg) {if(!ok) throw Error('Draft analysis requires '+msg);}

// Once four tokens have been drafted, inspect only the margins available
// before generating another proposal. One weak margin jeopardizes its tail.
export function gatedWidth(gaps) {
  let weakest=Infinity;
  for(let j=0;j<gaps.length;j++) {
    weakest=Math.min(weakest,gaps[j]);
    if(j+1>=4&&weakest<threshold) return j+1;
  }
  return gaps.length;
}

export function draftOpportunities(report,{through}={}) {
  const {tokens,steps,generatedTokens,outputTokens,promptTokens,maxDraft,stop}=report;
  check(report.kind==='moenet-strict-gpu-v2'&&report.strictGpu===true&&
    Array.isArray(tokens)&&tokens.every(validToken)&&tokens.length===generatedTokens&&
    Number.isInteger(promptTokens)&&promptTokens>0&&Number.isInteger(outputTokens)&&
    outputTokens>=2&&outputTokens<=4096&&generatedTokens>0&&generatedTokens<=outputTokens&&
    (stop==='eog'||stop==='cap'&&generatedTokens===outputTokens)&&
    Number.isInteger(maxDraft)&&maxDraft>=1&&maxDraft<=maxGpuDraft&&Array.isArray(steps),
    'a free-generation GPU report with recorded proposals');
  check(through===undefined||Number.isInteger(through)&&through>=2&&through<=outputTokens,
    'a --through token count between 2 and the requested output length');
  const end=Math.min(through??generatedTokens,generatedTokens);
  check(!report.sendAhead,'a single-batch report, since chains can end without a bonus token');
  // Verified history suffixes have no MTP confidence, so the counterfactual
  // stopping rule cannot be applied to those proposals.
  const margins=report.draftPolicy!=='extend'&&steps.some(s=>s.gaps!==undefined);
  const bin=()=>({attempted:0,accepted:0});
  const byProposal=Array.from({length:maxDraft},(_,i)=>({
    proposal:i+1,...bin(),compared:0,extraTokens:0,
    ...(margins&&i>0&&{prefixBelow1000:bin(),prefixAtLeast4000:bin()})
  }));
  const gate={available:margins,minimumDraft:4,thresholdMilliLogits:threshold,
    shorterRounds:0,omittedRows:0,omittedMatches:0,omittedExtraTokens:0,roundsLosingMatches:0};
  const lookup={suffixTokens:suffix,priorCopies:2,minimumAgreement:suffix,maximumProposal:maxGpuDraft,
    rounds:0,proposed:0,matches:0,firstMisses:0,originalProposed:0,originalAccepted:0};
  let offset=1,rounds=0,ms=0,committedTokens=0,nextEligible=1;
  for(const [i,s] of steps.entries()) {
    const {proposals,accepted,committed,position,gaps}=s;
    const last=i===steps.length-1;
    check(position===promptTokens+offset-1&&Array.isArray(proposals)&&proposals.every(validToken)&&
      proposals.length<=Math.min(maxDraft,outputTokens-offset-1)&&
      Number.isInteger(accepted)&&accepted>=0&&accepted<=proposals.length&&
      (committed===accepted+1||last&&stop==='eog'&&accepted===proposals.length&&accepted===committed)&&
      committed>=1&&offset+committed<=generatedTokens&&
      proposals.slice(0,accepted).every((t,j)=>t===tokens[offset+j])&&
      (accepted===proposals.length||proposals[accepted]!==tokens[offset+accepted])&&
      Number.isFinite(s.ms)&&s.ms>0,'consistent round evidence at step '+i);
    const history=report.draftPolicy==='history'&&s.source==='history';
    if(margins) check(Array.isArray(gaps)&&gaps.length===(history?0:proposals.length)&&
      gaps.every(n=>Number.isInteger(n)&&n>=0&&n<=100000),'valid confidence gaps at step '+i);
    if(offset+committed<=end) {
      rounds++;
      ms+=s.ms;
      committedTokens+=committed;
      let weakest=Infinity;
      for(let j=0;j<proposals.length;j++) {
        const row=byProposal[j];
        row.attempted++;
        if(accepted>=j) row.compared++;
        if(accepted>j) row.accepted++;
        // An accepted EOG token ends the stream without a bonus token.
        if(committed>j+1) row.extraTokens++;
        if(margins&&!history) {
          const bucket=weakest<threshold?row.prefixBelow1000:weakest>=4000?row.prefixAtLeast4000:null;
          if(bucket) {bucket.attempted++;if(accepted>j) bucket.accepted++;}
          weakest=Math.min(weakest,gaps[j]);
        }
      }
      if(margins&&!history) {
        const width=gatedWidth(gaps);
        if(width<proposals.length) gate.shorterRounds++;
        gate.omittedRows+=proposals.length-width;
        gate.omittedMatches+=Math.max(0,accepted-width);
        gate.omittedExtraTokens+=Math.max(0,committed-width-1);
        if(accepted>width) gate.roundsLosingMatches++;
      }
      if(offset>=nextEligible) {
        const proposal=lookupProposal(tokens.slice(0,offset),outputTokens);
        // The cutoff only filters scoring. Never shorten a candidate to fit
        // the observed answer. Reserve the full span even on an early miss.
        if(proposal.length&&offset+proposal.length+1<=end) {
          nextEligible=offset+proposal.length+1;
          let hits=0;
          while(hits<proposal.length&&proposal[hits]===tokens[offset+hits]) hits++;
          lookup.rounds++;
          lookup.proposed+=proposal.length;
          lookup.matches+=hits;
          if(!hits) lookup.firstMisses++;
          lookup.originalProposed+=proposals.length;
          lookup.originalAccepted+=accepted;
        }
      }
    }
    offset+=committed;
  }
  check(offset===generatedTokens,'a complete trace');
  const perToken=ratio(ms,committedTokens);
  for(const row of byProposal) {
    row.yield=ratio(row.accepted,row.attempted);
    row.conditionalAcceptance=ratio(row.accepted,row.compared);
    row.breakEvenMs=ratio(row.extraTokens*perToken,row.attempted);
  }
  return {kind:'moenet-draft-opportunities-v1',
    interpretation:'Offline scoring at recorded boundaries only. No end-to-end speedup is implied. Width changes can alter target choices, future rounds and output quality.',
    method:'Lookup uses committed output only, scored against the saved answer afterward. The gate sees already drafted margins only. Byte totals exclude any replacement rounds.',
    pricing:'Break-even is the observed mean round time per committed token times the additional-token rate per attempted proposal. It is a cost budget, not measured marginal latency.',
    mode:report.draftPolicy??report.draftMode,pipeline:report.pipeline,promptSha256:report.promptSha256,
    requestedThrough:through??null,generatedTokens,scoredThrough:1+committedTokens,
    rounds,meanMsPerCommittedToken:perToken,byProposal,
    weakMargin:margins?{...gate,omittedBytesEachWay:gate.omittedRows*segmentRowBytes,
      breakEvenMsPerOmittedRow:ratio(gate.omittedExtraTokens*perToken,gate.omittedRows)}:
      {available:false,reason:report.draftPolicy==='extend'?'History extensions have no MTP margin.':'This trace did not record draft margins.'},
    lookup:{...lookup,meanMatched:ratio(lookup.matches,lookup.rounds),
      meanOriginalAccepted:ratio(lookup.originalAccepted,lookup.rounds),
      proposalDelta:lookup.proposed-lookup.originalProposed,matchDelta:lookup.matches-lookup.originalAccepted}};
}

if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url) {
  const {values,positionals}=parseArgs({options:{through:{type:'string'}},allowPositionals:true});
  if(!positionals.length) throw Error('Usage: node tools/gpu-draft-opportunities.mjs [--through N] REPORT.json [...]');
  const through=values.through===undefined?undefined:Number(values.through);
  const reports=[];
  for(const file of positionals) {
    const report=JSON.parse(await readFile(file,'utf8'));
    reports.push({file,...draftOpportunities(report,{through})});
  }
  console.log(JSON.stringify(reports,null,2));
}
