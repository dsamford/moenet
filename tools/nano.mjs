// Base experiment sizing only. This code neither loads the model nor probes GPUs.
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { bank } from './feasibility.mjs';
export const nano = JSON.parse(readFileSync(new URL('./nano-profile.json', import.meta.url), 'utf8'));
export function size(p = nano) {
  const count = ch => [...p.hybridLayerPattern].filter(c=>c===ch).length;
  const layers = count('E');
  const core = layers * p.experts;
  const used = layers * p.topK;
  const params = 2 * p.latent * p.expertHidden;
  const bytes = params/2 + params/p.scaleBlock;
  return {
    gdp: count('M'), sparse: count('*'), dense: count('-'), routed: layers,
    expertPlacements: core, selectedPerRow: used, fullCoverageFactor: p.experts/p.topK,
    expertMiB: bytes/2**20, coreGiB: core*bytes/2**30, coldMiBPerRow: used*bytes/2**20,
    stageFP32Bytes: p.width*p.residualStreams*4,
    wholeExpertBF16Bytes: used*p.latent*2*2,
    splitExpertBF16Bytes: used*(p.latent+p.expertHidden)*2*2
  };
}
// Public test metadata only. A bookkeeping gate, not a proof of correct execution.
export function checkMixedRun(events, order, p = nano) {
  if (!Array.isArray(order) || !p.trial.qualificationOrders.some(o =>
      o.length === order.length && o.every((v,i) => v === order[i]))) return false;
  if (!Array.isArray(events) || events.length !== order.length) return false;
  const first = events[0];
  return Boolean(first?.request && first?.step != null && first?.profile) && events.every((e,i) =>
    e?.request === first.request && e.step === first.step && e.stage === i &&
    e.profile === first.profile && e.revision === p.revision &&
    e.backend === order[i] && e.fallback === false && e.consumed === true &&
    Number.isInteger(e.completedRows) && e.completedRows > 0 && e.completedRows === first.completedRows &&
    Number.isFinite(e.deviceMs) && e.deviceMs > 0);
}
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const s = size();
  console.log(nano.checkpoint, nano.revision, s);
  console.log('Two projections per routed block. Local MTP draft, no transfer or compute time.');
  const rows = [];
  for (const rttMs of [.5,2,5,12,30,60]) {
    for (const k of [0, nano.mtpProposals]) {
      const m = bank({layers:s.routed, rttMs, k, accept:nano.trial.exampleConditionalAcceptance,
        goalTPS:nano.trial.targetTPS});
      rows.push({rttMs, k, commits:+m.tokens.toFixed(3), waitMs:m.waitMs,
        maxTPS:+m.ceilingTPS.toFixed(2), spareMs:+m.remainingMs.toFixed(1)});
    }
  }
  console.table(rows);
}
