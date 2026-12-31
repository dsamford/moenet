// CPU percentages are host-wide. Pass samples include the measured engine.
export function quietStart(samples) {
  return samples.length >= 3 && samples.slice(-3).every(m =>
    Number.isFinite(m.busyPct) && m.busyPct >= 0 && m.busyPct <= 35);
}

export function quiet(runs) {
  const reasons = [];
  const busy = (n, limit) => !Number.isFinite(n) || n < 0 || n > limit;
  if (runs.some(r => !quietStart(r.before))) reasons.push('background-before');
  if (runs.some(r => busy(r.externalAfterPct, 35))) reasons.push('background-after');
  if (runs.some(r => r.passes.some(p => busy(p.busyPct, 75)))) reasons.push('pass-load');
  const background = runs.flatMap(r => [r.externalBeforePct, r.externalAfterPct]);
  if (Math.max(...background) - Math.min(...background) > 10) reasons.push('background-spread');
  if (runs.some(r => !Number.isFinite(r.minFreeMiB) || r.minFreeMiB < 2048)) reasons.push('low-memory');
  return { qualified:reasons.length === 0, reasons };
}

// A pair reverses order. Across six rounds each arm occupies every position twice.
export function trialOrder(round, control, rustFirst) {
  const arms = control ? ['rust', 'oracle', 'demand'] : ['rust', 'oracle'];
  const shift = control ? Math.floor((round - 1) / 2) % arms.length : 0;
  const order = arms.slice(shift).concat(arms.slice(0, shift));
  return (round % 2 === 1) === rustFirst ? order : order.reverse();
}
