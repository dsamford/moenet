// node rust-port/tests/native/r9700-gap.mjs results/local/rdna4-ab/summary.json
// Use a single completed r9700-ab report. That runner checks replay digests,
// output bytes against off, GPU placement and profile before writing summary.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {fileURLToPath} from 'node:url';

// Reported by the lab on seven layers. The new report does not identify
// that exact workload, so these values never enter any ratio or decision.
const historicalSevenLayerMs = [
  {width:4, rust:8.7, hip:4.2},
  {width:16, rust:21.0, hip:8.2},
  {width:128, rust:66.0, hip:28.5},
  {width:512, rust:198.5, hip:81.3},
  {width:1024, rust:374.0, hip:167.0},
];
function median(values) {
  const sorted = [...values].sort((a,b)=>a-b);
  const i = Math.floor(sorted.length/2);
  return (sorted[i]+sorted[sorted.length-1-i])/2;
}
const positive = n=>Number.isSafeInteger(n)&&n>0;
const idle = n=>Number.isFinite(n)&&n>=0&&n<=20;

export function summarize(report) {
  const {device,rows,kind,runs,workerSha256,planSha256} = report;
  assert(Array.isArray(runs)&&runs.length&&positive(rows),'Empty AMD report');
  const {hip,sha256} = runs[0];
  for(const pin of [workerSha256,planSha256,sha256]) assert.match(pin,/^[0-9a-f]{64}$/);
  assert(device.backend==='hip'&&['matrix','auto'].includes(device.path)&&
    /^([a-f0-9]{4}):[a-f0-9]{2}:[01][a-f0-9]\.[0-7]$/.test(device.pci)&&
    Number.isSafeInteger(device.index)&&device.index>=0&&positive(device.budget_mib)&&
    /R9700/i.test(device.product)&&/^\d+$/.test(hip),'Expected one R9700 HIP matrix device');
  assert(['gpu_residuals','cpu_head'].includes(kind));
  const widths = [...new Set(runs.map(r=>r.width))];
  const profiles = [...new Set(runs.map(r=>r.profile))];
  const starts = runs.length/(widths.length*profiles.length);
  assert(positive(starts)&&starts<=100&&profiles[0]==='off'&&profiles.length>1,
    'Incomplete profile matrix or missing off control');
  const groups = new Map();
  let quiet = report.noise===false;
  let i = 0;
  for(let start=1; start<=starts; start++) {
    // The runner reverses profile order after every process start.
    const order = start%2 ? profiles : [...profiles].reverse();
    for(const width of widths) for(const profile of order) {
      const r = runs[i++];
      assert(positive(width)&&width<=4096&&typeof profile==='string'&&profile.length);
      assert(r.start===start&&r.width===width&&r.profile===profile,'Missing, duplicated or reordered trial');
      assert(r.sha256===sha256&&r.hip===hip,'Output or HIP runtime differs from off');
      quiet &&= r.noise===false&&idle(r.before?.cpuPct)&&idle(r.before?.gpuPct)&&idle(r.cpuPct)&&
        positive(r.before.free)&&r.before.free>=(device.budget_mib+2048)*2**20;
      for(const phase of [r.first,r.warm]) {
        assert(phase.tiles===Math.ceil(rows/width)&&phase.fullTiles===Math.floor(rows/width),
          'Incorrect full-tile coverage');
        const m = phase.fullMedianNs;
        assert(phase.fullTiles ? Number.isFinite(m)&&m>0&&m<=phase.fullSumNs : m===null,
          'Invalid full-tile median');
      }
      if(!groups.has(width)) groups.set(width,new Map());
      const g = groups.get(width);
      if(!g.has(profile)) g.set(profile,[]);
      g.get(profile).push(r);
    }
  }
  const measured = [];
  for(const [width,group] of groups) {
    const fullTiles = Math.floor(rows/width);
    const control = group.get('off');
    const phase = (trials,key)=>fullTiles ? median(trials.map(t=>t[key].fullMedianNs))/1e6 : null;
    for(const [profile,trials] of group) {
      const firstMs = phase(trials,'first'), warmMs = phase(trials,'warm');
      const firstVsOff = fullTiles ? phase(control,'first')/firstMs : null;
      const warmVsOff = fullTiles ? phase(control,'warm')/warmMs : null;
      // A candidate for further testing, never a deployment switch. Require
      // the 20% warm throughput gain in the paired starts as well as overall.
      const recommendRetest = quiet&&starts>=3&&kind==='gpu_residuals'&&fullTiles>0&&
        profile!=='off'&&warmVsOff>=1.2&&trials.every((t,j)=>
          control[j].warm.fullMedianNs>=1.2*t.warm.fullMedianNs);
      measured.push({width,profile,fullTiles,firstMs,warmMs,firstVsOff,warmVsOff,recommendRetest});
    }
  }
  return {workerSha256,planSha256,sha256,hip,rows,kind,starts,quiet,
    basis:'Median across starts of each pass’s full-tile median. Ratios are off / profile in this report only.',
    measured,historicalSevenLayerMs,historicalStatus:'Unpaired lab observations, excluded from all decisions.'};
}

if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)) {
  assert.equal(process.argv.length,3,'Supply one r9700-ab summary.json');
  console.log(JSON.stringify(summarize(JSON.parse(readFileSync(process.argv[2],'utf8'))),null,2));
}
