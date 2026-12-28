// Compare the public text workloads by measured lengths, preserving failed gates.
// Only public output equality is reported. Never copy output text into this report.
import {readFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';

function metrics(report) {
  if (report.kind!=='nano-gguf-text' || !Array.isArray(report.runs))
    throw Error('Expected a Nano text benchmark JSON report');
  const warm=report.runs.filter(r=>r.phase==='warm-server');
  if (!warm.length) throw Error('Need at least one warm request per report');
  const positive=v=>Number.isFinite(v)&&v>0;
  for (const r of warm) {
    if (![r.generatedTokens,r.promptTokens].every(v=>positive(v)&&Number.isInteger(v)) ||
        ![r.wallMs,r.serverDecodeMs,r.serverDecodeTPS,r.firstVisibleTextMs].every(positive) ||
        !['stop','length'].includes(r.finishReason)) throw Error('Missing visible answer or incomplete timing evidence');
    if (report.targetPromptTokens!=null && r.promptTokens!==report.targetPromptTokens)
      throw Error('Server prompt length differs from target');
  }
  const sum=k=>warm.reduce((n,r)=>n+r[k],0);
  const tokens=sum('generatedTokens');
  return {
    mode:report.mode, layers:report.layers, n:warm.length,
    meanFirstVisibleMs:sum('firstVisibleTextMs')/warm.length,
    meanWallMs:sum('wallMs')/warm.length,
    generatedTPS:tokens*1000/sum('wallMs'),
    // The first token can come from prefill. Preserve the server's count of
    // measured decode steps and aggregate rates weighted by decode duration.
    decodeTPS:warm.reduce((n,r)=>n+r.serverDecodeTPS*r.serverDecodeMs,0)/sum('serverDecodeMs')
  };
}

export function compareText(control,trial) {
  const a=metrics(control), b=metrics(trial);
  for (const field of ['model','bytes','engine','ctx','prompt','targetPromptTokens','maxNewTokens',
                        'reasoningEffort','reasoningBudget','threads','mtp','cachedPrompt','batchSize',
                        'microBatchSize','loadMode','repack']) {
    if ((control[field]??null)!==(trial[field]??null))
      throw Error('Different workload or engine setting: '+field);
  }
  const rows=[...control.runs,...trial.runs].filter(r=>r.phase==='warm-server');
  const identical=key=>rows.every(r=>r[key]===rows[0][key]);
  if (!['promptTokens','generatedTokens','finishReason'].every(identical))
    throw Error('Warm requests have different measured token counts or finish reasons');
  return {
    promptTokens:rows[0].promptTokens,generatedTokens:rows[0].generatedTokens,
    finishReason:rows[0].finishReason,
    sameVisibleText:rows.every(r=>typeof r.text==='string' && r.text.length)?identical('text'):null,
    control:a,trial:b,warmThroughputRatio:b.generatedTPS/a.generatedTPS
  };
}

export function comparePairs(reports) {
  if(!reports.length || reports.length%2)
    throw Error('Usage: node tools/compare-text.mjs CONTROL.json TRIAL.json [CONTROL2.json TRIAL2.json ...]');
  const pooled=reports.slice(0,2).map(r=>({...r,runs:[]}));
  for(const [i,report] of reports.entries()) {
    const group=pooled[i%2];
    if(i>=2) {
      compareText(reports[i%2],report);
      for(const key of ['mode','layers','cpuMoe','split']) {
        if(JSON.stringify(group[key])!==JSON.stringify(report[key]))
          throw Error('Inconsistent placement across repeats: '+key);
      }
      const adapters=r=>r.devices?.map(d=>[d.id,d.vendor,d.name]);
      if(JSON.stringify(adapters(group))!==JSON.stringify(adapters(report)))
        throw Error('Inconsistent devices across repeats');
    }
    pooled[i%2].runs.push(...report.runs);
  }
  return compareText(...pooled);
}

if(process.argv[1] && import.meta.url===pathToFileURL(process.argv[1]).href) {
  try {
    const paths=process.argv.slice(2);
    const reports=await Promise.all(paths.map(async p=>JSON.parse(await readFile(p,'utf8'))));
    console.log(JSON.stringify(comparePairs(reports),null,2));
  } catch(e) {console.error(e.message);process.exitCode=1;}
}
