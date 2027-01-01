// Node 22+. Two real GPU processes, disposable pinned loopback TLS, no registration.
// MAIN TRANSPORT GPU_EXE REQUEST.json ADMISSION.json NEW_RESULTS_DIR [FP32_RESULT.json]
import {spawn} from 'node:child_process';
import {mkdirSync, readFileSync, writeFileSync, openSync, closeSync, writeSync} from 'node:fs';
import {request} from 'node:http';
import {cpus} from 'node:os';
import {join, resolve} from 'node:path';
import {createInterface} from 'node:readline';
import {withTransport} from '../../transport/tests/fixture.mjs';

const [base, launcher, worker, template, admission, output, reference] = process.argv.slice(2);
const read = path => JSON.parse(readFileSync(path, 'utf8').replace(/^\uFEFF/, ''));
const snapshot = () => cpus().reduce(([idle,total], {times:t}) =>
  [idle+t.idle,total+t.idle+t.user+t.sys+t.nice+t.irq], [0,0]);
let phase = 'inputs';
function check(ok, what) {
  if (!ok) { phase = what; throw Error(); }
}
function call(port, path, body) {
  return new Promise((done, fail) => {
    const data = body && JSON.stringify(body);
    const q = request({host: '127.0.0.1', port, path, method: body ? 'POST' : 'GET',
      signal: AbortSignal.timeout(600_000), agent: false,
      headers: body ? {'content-type':'application/json', 'content-length':Buffer.byteLength(data)} : {}}, r => {
      let text = '';
      r.setEncoding('utf8').on('data', d => { text += d; }).on('error', fail).on('end', () => {
        if (r.statusCode !== 200) { fail(Error()); return; }
        try { done(JSON.parse(text)); } catch { fail(Error()); }
      });
    });
    q.on('error', fail);
    q.end(data);
  });
}

async function main() {
  check(output && process.argv.length <= 9, 'arguments');
  const exe = resolve(worker), link = resolve(launcher), out = resolve(output);
  const {plan, prompt, cap, draft, pipeline, attention, remote} = read(template);
  const site = {...read(admission), prompt_tokens:0};
  const fp32 = reference && read(reference);
  check(typeof prompt === 'string' && prompt.length && !remote && cap === 64 && pipeline === 8 &&
    draft?.strategy === 'mtp' && plan.logits && !plan.tokens?.length, 'request');
  check(plan.family === 'flash' && plan.shards.length === 3 && site.family === 'flash' &&
    site.capacity === plan.capacity && site.rows === 16 && site.rollback === 7 &&
    site.residual_only === true && (site.link_format ?? (site.network === 'wan' ? 'int8' : 'float32')) === 'int8',
    'Flash INT8 admission');
  if (fp32) check(fp32.family === 'flash' && /^[a-f0-9]{64}$/.test(fp32.token_sha256), 'FP32 result');
  mkdirSync(out, {mode:0o700});
  const log = (name, text) => writeFileSync(join(out, name), text, {mode:0o600, flag:'wx'});
  phase = 'TLS setup';
  await withTransport(base, async ({listen, dial, launch, save, sha}) => {
    const pins = plan.shards.map(({sha256}) => {
      check(/^[a-f0-9]{64}$/i.test(sha256), 'shard pins');
      return Buffer.from(sha256, 'hex');
    });
    check(sha(Buffer.concat(pins)) === site.target_sha256, 'target pin');
    const spec = save('worker', JSON.stringify(site));
    const gpu = {exe, sha256:sha(readFileSync(exe)), plan:spec};
    const transport = {file:link, sha256:sha(readFileSync(link))};
    const config = {protocol:'moenet-prefill/2', plan_sha256:sha(readFileSync(spec)),
      timeout_ms:600000, establishment_timeout_ms:600000, heartbeat_ms:5000, handshake_ms:10000, shutdown_ms:60000};
    const listener = launch(link, {...listen, ...config, worker:gpu}, 0);
    let child, ended, fd, stopped = false, summary;
    try {
      const port = await listener.port();
      const file = save('dial', JSON.stringify({...dial(port), ...config}));
      const endpoint = {transport, link:{file, sha256:sha(readFileSync(file))}, timeout_ms:600000};
      const {network, link_format, feature_format, residual_only, stage:{first,end}} = site;
      const service = save('serve', JSON.stringify({plan, draft, pipeline, attention,
        remote:[{first,end,network,link_format,feature_format,residual_only,endpoint}],
        listen:'127.0.0.1:0', stop_with_stdin:true, state_mib:0, chats_mib:0}));
      phase = 'coordinator and worker startup';
      fd = openSync(join(out, 'coordinator.log'), 'wx', 0o600);
      const ready = Promise.withResolvers();
      const begin = performance.now(), [idle,total] = snapshot();
      child = spawn(exe, ['serve', service], {windowsHide:true, stdio:['pipe','ignore','pipe']});
      child.stdin.on('error', () => {});
      ended = new Promise(done => {
        child.once('error', () => ready.resolve(null));
        child.once('close', code => { ready.resolve(null); done(code); });
      });
      createInterface({input:child.stderr}).on('line', line => {
        writeSync(fd, line + '\n');
        const match = /^serving,127\.0\.0\.1:(\d+)$/.exec(line);
        if (match) ready.resolve(Number(match[1]));
        if (line === 'stopped') stopped = true;
      });
      // Sequential full-shard verification, first here and then on the worker.
      const deadline = setTimeout(() => ready.resolve(null), 1_230_000);
      const address = await ready.promise;
      clearTimeout(deadline);
      check(address, phase);
      const loadMs = Math.round(performance.now() - begin);
      phase = 'health';
      check((await call(address, '/health')).status === 'ok', phase);
      phase = 'chat count';
      const count = await call(address, '/v1/chat/count', {messages:[{role:'user',content:'Hello'}], max_tokens:64});
      check(count.prompt_tokens > 0 && count.max_tokens === 64 && count.context_length === plan.capacity, phase);
      const runs = [];
      let ids, negotiated;
      for (let i = 0; i < 2; ++i) {
        phase = 'completion ' + (i + 1);
        const r = await call(address, '/v1/completions', {prompt, temperature:0, max_tokens:cap, return_token_ids:true});
        const next = r.choices?.[0]?.token_ids;
        check(Array.isArray(next) && next.length > 0 && next.length <= cap &&
          next.every(n => Number.isInteger(n) && n >= 0 && n <= 0xffffffff), 'output token IDs');
        check(r.usage.completion_tokens === next.length && r.usage.prompt_tokens > 0 &&
          r.usage.prompt_tokens_details.cached_tokens === 0, 'uncached usage');
        if (ids) check(ids.length === next.length && ids.every((n,k) => n === next[k]) &&
          runs[0].prompt === r.usage.prompt_tokens, 'repeatability');
        ids = next;
        const peers = r.moenet?.remote_prompt;
        check(peers?.length === 1, 'one remote worker');
        const m = peers[0];
        check(m.first === first && m.end === end && m.frame_rows === 16 && m.link_format === 'int8' &&
          m.attention === 'exact' && m.residual_only === true && Number.isInteger(m.worker_tile_rows) && m.worker_tile_rows >= 16 &&
          m.worker_tile_rows <= (site.tile_rows ?? 512) && m.worker_tile_rows % 16 === 0 &&
          m.effective_tile_rows === Math.min(plan.tile, m.worker_tile_rows) &&
          Number.isInteger(m.window_frames) && m.window_frames >= 2 && m.window_frames <= pipeline,
          'negotiated Flash rows');
        if (negotiated) check(JSON.stringify(negotiated) === JSON.stringify(m), 'stable negotiation');
        negotiated = m;
        runs.push({prompt:r.usage.prompt_tokens, generated:ids.length, cached:0,
          promptMs:r.timings.prompt_ms, decodeMs:r.timings.predicted_ms});
      }
      const bytes = Buffer.alloc(ids.length * 4);
      ids.forEach((id,i) => bytes.writeUInt32LE(id, 4*i));
      const tokenSha = sha(bytes);
      if (fp32) check(fp32.prompt_tokens === runs[0].prompt, 'FP32 prompt count');
      const [i,t] = snapshot();
      summary = {loadMs, hostBusyPct:t>total?100*(1-(i-idle)/(t-total)):null,
        worker:gpu.sha256, transport:transport.sha256, request:sha(readFileSync(template)),
        admission:config.plan_sha256, chatCount:count.prompt_tokens, runs, negotiated, tokenSha,
        identical:true, matchesFp32:fp32 ? fp32.token_sha256 === tokenSha : null};
      phase = 'shutdown';
    } finally {
      // Even on failed checks let both processes exit before fixture cleanup.
      child?.stdin.end();
      const code = await ended;
      if (fd !== undefined) closeSync(fd);
      const remote = await listener.done;
      log('site.log', remote.log + '\n');
      if (summary) check(code === 0 && stopped && remote.code === 0, 'graceful shutdown');
    }
    log('summary.json', JSON.stringify(summary, null, 2) + '\n');
    console.log(JSON.stringify(summary));
  });
}

main().catch(() => {
  console.error('Flash service check failed during ' + phase + '. Inspect private logs.');
  process.exitCode = 1;
});
