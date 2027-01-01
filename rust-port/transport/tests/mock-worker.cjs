// Copied as "prefill" to a private temporary directory. The transport uses
// the real pinned worker invocation, with Node standing in for a GPU worker.
const fs = process.getBuiltinModule('node:fs');
const plan = process.argv[2];
const {mode} = JSON.parse(fs.readFileSync(plan, 'utf8'));
const event = line => fs.appendFileSync(plan + '.events', line + '\n', {mode: 0o600});
event('pid ' + process.pid);
process.stdout.write(Buffer.alloc(24, 19));
setTimeout(() => process.exit(96), 35_000).unref(); // bound even a failed test run
switch (mode) {
  case 'echo':
    process.stdin.pipe(process.stdout);
    break;
  case 'crash':
    process.stdin.once('data', () => process.exit(42));
    break;
  case 'late-crash':
    process.stdin.resume();
    process.stdin.once('end', () => {
      event('eof');
      process.stdout.end(() => setTimeout(() => process.exit(42), 150));
    });
    break;
  case 'term': {
    // Unix only. The worker must receive EOF before the delayed stop.
    const hold = setInterval(() => {}, 10_000);
    process.stdin.resume();
    process.stdin.once('end', () => event('eof'));
    process.once('SIGTERM', () => {
      event('term');
      setTimeout(() => {
        event('drained');
        clearInterval(hold);
      }, 500);
    });
    break;
  }
  case 'hang':
  case 'drain':
    process.stdin.resume();
    process.stdin.once('end', () => {
      event('eof');
      if (mode === 'hang') {
        // Ignore EOF to exercise the transport's last-resort deadline.
        setInterval(() => {}, 10_000);
        return;
      }
      // Model the final batch completing after the controller disconnects.
      // Exceed a normal pipe buffer to verify that stdout keeps draining.
      setTimeout(() => {
        process.stdout.end(Buffer.alloc(2 << 20, 29), err => {
          if (err) throw err;
          event('drained');
        });
      }, 200);
    });
    break;
  default:
    throw Error('unexpected synthetic worker mode');
}
