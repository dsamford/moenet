// Loopback test fixture only. The baseline's CA is ephemeral and private.
import {spawn} from 'node:child_process';
import {createHash, X509Certificate} from 'node:crypto';
import {mkdtempSync, readFileSync, rmSync, rmdirSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {dirname, join, resolve} from 'node:path';
import {createInterface} from 'node:readline';
import {pathToFileURL} from 'node:url';

const host = '127.0.0.1';
const sha = data => createHash('sha256').update(data).digest('hex');
const pin = identity => sha(new X509Certificate(readFileSync(identity.cert)).raw);

export async function withTransport(baseline, run) {
  const {labTls} = await import(pathToFileURL(resolve(baseline, 'runtime/wan/lab-tls.mjs')));
  const dir = mkdtempSync(join(resolve(tmpdir()), 'moenet-transport-'));
  const files = new Set(), children = new Set();
  let seq = 0;

  function save(name, data) {
    if (!/^[\w.-]+$/.test(name)) throw Error('invalid fixture name');
    const path = join(dir, name + '-' + seq++ + '.json');
    writeFileSync(path, data, {flag: 'wx', mode: 0o600});
    files.add(path);
    return path;
  }

  function launch(exe, config, timeout = 40_000) {
    const plan = save('link', JSON.stringify(config));
    const proc = spawn(resolve(exe), [plan], {cwd: dir, windowsHide: true, timeout});
    children.add(proc);
    const lines = createInterface({input: proc.stderr});
    const chunks = [], log = [];
    let received = 0;
    proc.stdout.on('data', x => { received += x.length; chunks.push(x); });
    proc.stdin.on('error', () => {}); // a refused connection closes the pipe
    const address = Promise.withResolvers();
    lines.on('line', line => {
      log.push(line);
      const m = /^moenet_listening,(\d+)$/.exec(line);
      if (m) address.resolve(Number(m[1]));
    });
    const done = new Promise((resolve, reject) => {
      proc.on('error', reject);
      proc.on('close', (code, signal) => {
        children.delete(proc);
        address.resolve(null);
        resolve({code, signal, bytes: Buffer.concat(chunks), log: log.join('\n')});
      });
    });
    const port = async () => {
      const value = await address.promise;
      if (!value) throw Error((await done).log);
      return value;
    };
    return {stdin: proc.stdin, done, port, received: () => received};
  }

  let lab;
  try {
    lab = await labTls(1);
    const {client, clientName, workers: [server]} = lab;
    const link = (direction, identity, peer_name, peer, port = 0) => ({
      direction, address: host + ':' + port, peer_name, peer_sha256: pin(peer),
      cert: identity.cert, key: identity.key, ca: identity.ca,
      timeout_ms: 15_000, protocol: 'moenet-chain/1',
    });
    const listen = link('listen', server, clientName, client);
    const dial = port => link('dial', client, server.name, server, port);

    const track = path => {
      if (dirname(resolve(path)) !== dir) throw Error('invalid fixture path');
      files.add(path);
    };
    return await run({listen, dial, launch, dir, pin, sha, client, server, lab, save, track});
  } finally {
    const exits = Array.from(children, p => new Promise(resolve => {
      p.once('close', resolve);
      p.kill();
    }));
    await Promise.all(exits);
    await lab?.close();
    for (const file of files) rmSync(file, {force: true});
    rmdirSync(dir);
  }
}
