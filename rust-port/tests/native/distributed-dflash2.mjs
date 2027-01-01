// Run the opt-in Rust loopback test with private certificates that live
// only for the duration of this process. No card or checkpoint required.
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {readFileSync} from 'node:fs';
import {join, resolve} from 'node:path';
import {withTransport} from '../../transport/tests/fixture.mjs';

const [baseline, transport, workerTests] = process.argv.slice(2);
assert(baseline && transport && workerTests, 'Give MAIN_CHECKOUT TRANSPORT_EXE GPU_TEST_BINARY');
await withTransport(baseline, async ({listen,dial,save,track,dir,sha}) => {
  const config = {protocol:'moenet-prefill/2', plan_sha256:sha('synthetic Nano readouts')};
  const link = join(dir,'dial.json');
  track(link);
  const fixture = save('readouts',JSON.stringify({
    transport:{file:resolve(transport),sha256:sha(readFileSync(transport))},
    listen:save('listener',JSON.stringify({...listen,...config})),
    dial:{...dial(1),...config},link,
  }));
  const result = spawnSync(resolve(workerTests),
    ['--ignored','--exact','prefill::tests::distributed_dflash2_loopback','--nocapture'],
    {encoding:'utf8',windowsHide:true,timeout:60_000,env:{...process.env,MOENET_DF_TEST:fixture}});
  if (result.error) throw result.error;
  assert.equal(result.status,0,result.stderr+'\n'+result.stdout);
  assert.match(result.stdout,/test result: ok\. 1 passed;/);
  console.log('Pinned TLS loopback passed for 64 prompt rows, two four-row rounds, a two-row rewind and a tile without features.');
});
