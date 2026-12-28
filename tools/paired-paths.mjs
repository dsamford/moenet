import {readFile,writeFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import {summarize} from './wsl-links.mjs';

// These link probes are between individual peers. Applying a single
// endpoint limit to both loopback and the VM network would underprice
// one direction or overprice another.
export function measuredPaths(sessions) {
  const {compact,direct}=summarize(sessions);
  const rate=e=>Math.max(1,Math.min(8000,e.goodputMbps.p50));
  return {client:{upMbps:8000,downMbps:8000},
    workers:[0,1,2,3].map(i=>({rttMs:compact[i*2].rttMs.p50,
      upMbps:rate(compact[i*2+1]),downMbps:rate(compact[i*2])})),
    interWorkerRttMs:direct.slice(1,4).map(e=>e.rttMs.p50),
    interWorkerMbps:direct.slice(1,4).map(rate)};
}

if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url) {
  const [input='results/paired-links.json',out='results/paired-observed.json']=process.argv.slice(2);
  const {sessions}=JSON.parse(await readFile(input));
  await writeFile(out,JSON.stringify(measuredPaths(sessions),null,2)+'\n',{flag:'wx'});
}
