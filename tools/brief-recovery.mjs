// Explicit offline post-processing for local-original brief-facts reports.
// node tools/brief-recovery.mjs --recover-label --input brief-facts.json --out audit.json
// Require a trusted local model-check.json beside the input, or supply --receipt.
// The output is a new derived artifact. No model response or score is replaced.
import {spawnSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {readFile,writeFile} from 'node:fs/promises';
import {dirname,join,resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {isDeepStrictEqual as same,parseArgs} from 'node:util';
import {gpuModel} from '../runtime/wan/gpu-model.mjs';
import {briefFactsCases,briefFactsFixture,renderBriefPage,scoreBriefFacts} from './brief-renderer.mjs';
import {modelStamp,verifyReceipt} from './local-original.mjs';

const sha=s=>createHash('sha256').update(s).digest('hex');
const idsHash=ids=>sha(JSON.stringify(ids));
const labels=['Time','Passengers','Open bays','Maintenance','Action'];
const requireCheck=(ok,message)=>{if(!ok) throw Error(message);};

// Exactly one internal spelling span in one label across the entire page.
// Keep both ends and at least 70% of the letters. Never edit spaces, a
// delimiter, a header or a value. Three letters handles Passacters -> Passengers.
function spelling(from,to) {
  let start=0,end=0;
  while(start<from.length&&from[start]===to[start]) start++;
  while(end<Math.min(from.length,to.length)-start&&from.at(-end-1)===to.at(-end-1)) end++;
  const before=from.slice(start,from.length-end),after=to.slice(start,to.length-end);
  const width=Math.max(before.length,after.length);
  if(!start||!end||!width||width>3||10*width>3*to.replaceAll(' ','').length||
     /[^a-z]/.test(before+after)||(before.length===after.length&&[...before].some((s,i)=>s===after[i]))) return;
  return {start,before,after};
}

// Independent, line-exact comparison with the pinned source. This accepts
// only the six-line format. Neither a matching token count nor a scorer that
// happens to recognize the right numbers can authorize any other changes.
function comparePage(fixture,text) {
  const pattern=/Dispatch (\d+), ([^.]+)\. The (\d\d:\d\d) inspection recorded (\d+) passengers waiting and (\d+) open bays\. ([^.]+\.) (No further action is required\.|The special recovery word is ([A-Z]+)\.)/g;
  const records=[...fixture.inputs.check.matchAll(pattern)];
  requireCheck(records.length===48&&records.every((record,i)=>Number(record[1])===i+1),'Invalid pinned dispatches');
  const words=[2,24,46].map(id=>records[id-1][8]);
  const lines=text.split('\n'),clean=lines.map(s=>s.replace(/\r$/,''));
  const {first,count}=fixture.range;
  requireCheck(words.every(Boolean)&&clean[0].replace(/^ /,'')===words.join(', ')&&lines.length===1+7*count,
    'Recovery words or page layout mismatch');
  let edit;
  for(let i=0;i<count;i++) {
    const dispatch=first+i,record=records[dispatch-1],base=1+7*i;
    requireCheck(clean[base]===''&&clean[base+1]==='Dispatch '+dispatch+', '+record[2],
      'Missing, reordered or incorrect dispatch');
    for(const [j,to] of labels.entries()) {
      const index=base+2+j,raw=clean[index],colon=raw.indexOf(':');
      requireCheck(colon>0&&raw.slice(colon)===': '+record[3+j],'Incorrect or extra field content');
      const from=raw.slice(0,colon);
      if(from===to) continue;
      const matches=labels.filter(label=>spelling(from,label));
      requireCheck(!edit&&!labels.includes(from)&&same(matches,[to]),'Unrecoverable or repeated label change');
      edit={dispatch,line:index+1,from,to,...spelling(from,to)};
      lines[index]=to+lines[index].slice(colon);
    }
  }
  requireCheck(edit,'No label recovery needed');
  return {edit,corrected:lines.join('\n')};
}

// tokenize(text, prompt) must use the pinned GGUF vocabulary. Add BOS and
// parse controls for the source prompt only. A noncanonical BPE sequence
// is intentionally ineligible for this conservative recovery path.
export async function recoverBriefLabel(row,{recoverLabel=false,tokenize}={}) {
  requireCheck(recoverLabel===true&&typeof tokenize==='function','Explicit --recover-label and tokenizer required');
  requireCheck(row?.kind==='moenet-local-original-v1'&&briefFactsCases.includes(row.name)&&
    row.modelSha256===gpuModel('mxfp4').sha256&&row.outputTokens===4096&&row.addSpecial===true&&row.parseSpecial===true&&
    row.stopType==='eos'&&row.stop==='eog'&&row.naturalEnd===true&&row.capped===false&&
    typeof row.text==='string'&&row.text.length<32768&&Array.isArray(row.tokens)&&
    row.tokens.length===row.generatedTokens&&row.tokens.at(-1)===2,'Invalid local extraction evidence');
  const fixture=briefFactsFixture(row.promptTokens,row.outputTokens,row.name),prompt=fixture.inputs.check;
  requireCheck(row.promptSha256===sha(prompt)&&Array.isArray(row.promptIds)&&row.promptIds.length===row.promptTokens&&
    idsHash(row.promptIds)===row.promptIdsSha256,'Extraction prompt mismatch');
  const {edit,corrected}=comparePage(fixture,row.text);
  const original=scoreBriefFacts(fixture,row);
  requireCheck(same(original.gates.failed,['instructionCompliance'])&&
    same(original.gates.checks.instructionCompliance.invalid,[edit.dispatch]),'Raw failure is not isolated');
  requireCheck(same(row.promptIds,await tokenize(prompt,true))&&same(row.tokens.slice(0,-1),await tokenize(row.text,false)),
    'Tokenizer does not reproduce the original evidence');
  const tokens=await tokenize(corrected,false);
  const derived={text:corrected,promptSha256:row.promptSha256,stop:'eog',tokens,generatedTokens:tokens.length};
  const verified=scoreBriefFacts(fixture,derived);
  requireCheck(verified.gates.passed,'Corrected extraction failed validation');
  const page=await renderBriefPage(fixture,derived,text=>tokenize(text,false));
  const {generatedTokens:normalizedTokens,...input}=page.input;
  return {kind:'moenet-brief-label-recovery-v1',generatedByModel:false,countsAsModelPass:false,
    raw:{id:row.name,generatedByModel:true,modelSha256:row.modelSha256,promptSha256:row.promptSha256,
      promptIdsSha256:row.promptIdsSha256,textSha256:sha(row.text),tokenSha256:idsHash(row.tokens),quality:original},
    audit:{policy:'one-internal-label-span-v1',edit,checkedRecords:fixture.range.count,valuesChanged:0},
    normalized:{generatedByModel:false,text:corrected,textSha256:sha(corrected),tokenSha256:idsHash(tokens),
      quality:{...verified,kind:'moenet-normalized-extraction-quality-v1',generation:{generatedByModel:false,normalizedTokens}}},
    rendered:{...page,input:{...input,generatedByModel:false,normalizedTokens}}};
}

async function main() {
  const {values:v}=parseArgs({options:{'recover-label':{type:'boolean'},
    ...Object.fromEntries(['input','out','tokenizer','model','receipt'].map(k=>[k,{type:'string'}]))}});
  requireCheck(v['recover-label']&&v.input&&v.out,'Supply --recover-label --input REPORT.json --out NEW.json');
  const raw=await readFile(v.input),receipt=JSON.parse(await readFile(v.receipt??join(dirname(v.input),'model-check.json')));
  const model=resolve(v.model??join(process.env.LOCALAPPDATA??'.','Moenet/models/mxfp4/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf'));
  const binary=resolve(v.tokenizer??'.cache/llama/llama-tokenize'+(process.platform==='win32'?'.exe':''));
  verifyReceipt(receipt,await modelStamp(model));
  const tokenize=(input,prompt)=>{
    const result=spawnSync(binary,['--offline','--ids','--stdin','--no-escape','-m',model,
      ...(prompt?[]:['--no-parse-special','--no-bos'])],{input,encoding:'utf8',windowsHide:true,timeout:60000});
    if(result.error) throw result.error;
    requireCheck(result.status===0,'Vocabulary-only tokenization failed');
    return JSON.parse(result.stdout);
  };
  const audit=await recoverBriefLabel(JSON.parse(raw),{recoverLabel:true,tokenize});
  verifyReceipt(receipt,await modelStamp(model));
  audit.raw.reportSha256=sha(raw);
  audit.audit.tokenizerSha256=sha(await readFile(binary));
  await writeFile(v.out,JSON.stringify(audit,null,2)+'\n',{flag:'wx'});
  console.log(JSON.stringify({kind:audit.kind,rawFailed:audit.raw.quality.gates.failed,
    edit:audit.audit.edit,renderedPassed:audit.rendered.quality.gates.passed,countsAsModelPass:false}));
}

if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url)
  main().catch(error=>{console.error(error.message);process.exitCode=1;});
