import assert from 'node:assert/strict';
import {batchRows,defaultRows} from '../../runtime/wan/context.mjs';
import {nativeEnvironment} from '../../runtime/wan/gpu-env.mjs';
import {pipelineDepth} from '../../runtime/wan/lanes.mjs';
import {siteConfig} from '../gpu-plan.mjs';
import {stageCap} from '../native-long.mjs';

// The simulator and arbitrary text runs have no fixed stage. Use the available
// prompt capacity in the hello until the decoder supplies the actual count.
export function labSite(config,{rows,depth,context,tokens}) {
  const plan=siteConfig(config,tokens??4096,stageCap,{rows,depth:pipelineDepth(depth),draftMode:"fixed"});
  if(context!==undefined) {
    batchRows(rows,context);
    if(tokens!==undefined&&context<plan.context) throw Error('Stage does not fit the requested context');
    plan.context=context;
    for(const owner of plan.owners) {
      owner.context=context;
      if(tokens===undefined) owner.promptTokens=context-stageCap;
    }
  }
  return plan;
}

export function labDecoderEnvironment(device,{context,rows=defaultRows},depth) {
  const env=nativeEnvironment(device);
  env.MOENET_CONTEXT=String(context);
  env.MOENET_PIPELINE=String(depth);
  if(rows!==defaultRows) env.MOENET_GPU_ROWS=String(rows);
  return env;
}

// Check the observed frames too. The direct timing route has no GPU ledger.
export function checkPromptRows(groupRows,promptTokens,rows) {
  for(let pos=0,i=0;pos<promptTokens;pos+=rows,i++)
    assert.equal(groupRows[i],Math.min(rows,promptTokens-pos),'wrong prefill width at position '+pos);
}
