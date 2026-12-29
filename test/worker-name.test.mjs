import test from 'node:test';
import assert from 'node:assert/strict';
import {workerName} from '../runtime/wan/transport.mjs';
import {routed} from '../runtime/wan/network.mjs';

test('a GPU worker error names the worker, its device and its layers',()=>{
  assert.equal(workerName({index:1,device:'Vulkan0',strictGpu:true,blocks:routed.slice(7,17)}),
    'GPU worker W1 (Vulkan0, routed layers 8-17)');
  assert.equal(workerName({index:2,device:'Vulkan1',strictGpu:true,blocks:routed.slice(17)}),
    'GPU worker W2 (Vulkan1, routed layers 18-28)');
  assert.equal(workerName({device:'CPU',blocks:[3]}),'CPU expert worker');
});
