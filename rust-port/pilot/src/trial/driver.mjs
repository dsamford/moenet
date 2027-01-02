// Calls one function, or imports one test module, without Node's own globals.
import {readFileSync, writeSync} from 'node:fs';
import {registerHooks} from 'node:module';
const task = JSON.parse(readFileSync(0, 'utf8'));
const freeze = v => {
  if (v && typeof v === 'object') Object.values(v).forEach(freeze), Object.freeze(v);
  return v;
};
const plain = (v, depth = 0) => {
  if (depth > 200) return {$odd: 'too deep'};
  if (v === null || ['string', 'boolean'].includes(typeof v)) return v;
  if (typeof v === 'number') return Number.isFinite(v) ? v : {$odd: String(v)};
  if (Array.isArray(v)) return Array.from(v, x => plain(x, depth + 1));
  const p = typeof v === 'object' && Object.getPrototypeOf(v);
  if (p === Object.prototype || v && p === null)
    return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, plain(x, depth + 1)]));
  return {$odd: typeof v === 'object' ? 'object of a class' : typeof v};
};
const send = out => {
  let data = new TextEncoder().encode('\n' + task.mark + JSON.stringify(out) + '\n');
  while (data.length) {
    try { data = data.subarray(writeSync(1, data)); } catch (e) { if (e.code !== 'EAGAIN') throw e; }
  }
};
registerHooks({resolve: (name, from, next) => {
  if (!/^(\.\.?\/|file:\/\/\/work\/)/.test(name)) throw new TypeError(`"${name}" is no relative import`);
  return next(name, from);
}});
for (const k of ['process', 'Buffer', 'global', 'setImmediate', 'clearImmediate']) delete globalThis[k];
const args = freeze(task.args ?? []);
let out;
try {
  const m = await import('file:///work/' + task.module);
  out = task.fn ? {value: plain(m[task.fn](...args))} : {value: null};
} catch (e) {
  const names = [];
  for (let p = e; p && names.length < 10; p = Object.getPrototypeOf(p)) if (p.constructor?.name) names.push(p.constructor.name);
  out = {error: names, text: String(e?.message ?? e).slice(0, 300)};
}
send({...out, args: plain(args)});
