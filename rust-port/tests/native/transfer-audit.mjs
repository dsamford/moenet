import assert from 'node:assert/strict';

// An omitted mode, like auto, must never enable even one HIP peer copy.
// Check each link separately so an explicit peer elsewhere cannot mask it.
export function auditTransfer(source,destination,mode='auto',peer,staged) {
  const backends=['cuda','hip','intel','metal'];
  assert(backends.includes(source) && backends.includes(destination),'missing transfer backend');
  assert(['auto','peer','staged'].includes(mode),'invalid transfer mode');
  assert([peer,staged,peer+staged].every(n=>Number.isSafeInteger(n)&&n>=0),'invalid traffic counters');
  if(mode==='peer'){
    assert.equal(source,destination,'peer requires matching backends');
    assert.equal(staged,0,'unexpected host staging');
  }else if(mode==='staged'||source!==destination||source==='hip'){
    assert.equal(peer,0,'unexpected direct traffic');
  }
}
