import test from 'node:test';
import assert from 'node:assert/strict';
import {resolve} from 'node:path';
import {flashConnectCommand as command} from '../tools/flash-connect.mjs';

test('one Flash connect enrolls then offers local capacity, with no route or model transfer by default',async()=>{
  const calls=[],configurations=[];
  const hooks={joinWorker:async opts=>calls.push(opts),connect:async ({config,keep})=>{
    configurations.push(config);
    assert.equal(keep,true);
    assert.equal(config.approvedFingerprint,undefined);
    assert.equal(config.coordinator,false);
  }};
  const base=['connect','--site','test','--state','cache','--model-dir','weights'];
  await command([...base,'--join','example.test','--pin','a'.repeat(64),'--port','1234'],hooks);
  assert.deepEqual(calls,[{join:'example.test',pin:'a'.repeat(64),port:'1234',profile:'mxfp4',state:resolve('cache'),hostname:'test','enroll-only':true}]);
  assert.equal(configurations[0].fetchLayers,false);
  assert.equal(configurations[0].peerLinks,false);
  await command([...base,'--peer-links','--fetch-layers','--exclude-devices','Vulkan2,Vulkan3'],hooks);
  assert.equal(calls.length,1);
  assert.equal(configurations[1].fetchLayers,true);
  assert.equal(configurations[1].peerLinks,true);
  assert.deepEqual(configurations[1].excludeDevices,['Vulkan2','Vulkan3']);
  assert.equal(configurations[1].maxContext,32768);
  for(const extra of [['--join','example.test'],['--pin','a'.repeat(64)],['--devices','Vulkan0,Vulkan0'],
    ['--max-context','1048577'],['--threads','0'],['--devices','Vulkan0','--exclude-devices','Vulkan0'],['--route','old.json']])
    await assert.rejects(command([...base,...extra],hooks));
  assert.equal(calls.length,1);
  assert.equal(configurations.length,2);
});

test('Flash auto sends file locations only to the local control port',async()=>{
  let received;
  const hooks={request:async (state,message)=>{received={state,message};return {id:'test',status:'completed'};}};
  await command(['auto','local.json','--settings','policy.json','--out','report.json','--state','cache','--wait'],hooks);
  assert.deepEqual(received,{state:resolve('cache'),message:{command:'flash-auto',settings:resolve('local.json'),
    trial:resolve('policy.json'),out:resolve('report.json'),cwd:process.cwd(),track:true}});
  await assert.rejects(command(['auto','local.json','--out','r.json'],hooks));
  await assert.rejects(command(['auto','local.json','--settings','policy.json','--out','r.json','--fetch-layers'],hooks));
});
