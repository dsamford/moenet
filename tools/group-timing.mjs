import assert from 'node:assert/strict';
import {cost,extraRttMs,maxContext} from '../runtime/wan/network.mjs';

function duration(ms) {
  assert.ok(Number.isFinite(ms)&&ms>=0,'Invalid coordinator or decoder duration');
  return ms;
}

// Every call blocks the native graph until its reply arrives. The coordinator
// sees only part of that interval, so its serial timings give a lower bound.
// Allow 2 us for the integer target timer and six significant digits for the
// older per-step millisecond field.
const clockSlackMs=0.002;
const sumSlackMs=1e-4;

// Check the stored lengths against the span width, independently of the
// live ledger. Each direction includes its own 24-byte codec header.
export function wirePair(net,index,rows) {
  const pair=net.wireBytes[index],raw=36864*rows;
  assert.ok(Array.isArray(pair)&&pair.length===2,'Missing wire length pair');
  for(const bytes of pair) assert.ok(Number.isSafeInteger(bytes)&&bytes>24+raw*3/4&&bytes<=24+raw,
    'Invalid exp-zstd wire length');
  return pair;
}

export function checkTiming(row,routeMinimums=null) {
  const net=row.network;
  if(!net) return;
  const online=row.k==='online'||row.k==='responsive';
  const {groupRows,groupTimings:groups,workers,profile}=net;
  const segments=workers?.some(w=>w.segment===true);
  const compressed=workers?.some(w=>w.codec!==undefined);
  if(routeMinimums) {
    assert.equal(routeMinimums.length,groupRows.length);
  } else if(compressed) {
    assert.ok(segments&&workers.every(w=>w.codec==='exp-zstd'),'Invalid segment codec');
    assert.ok(Array.isArray(net.wireBytes)&&net.wireBytes.length===groupRows.length*4,
      'Incomplete compressed wire trace');
  } else assert.equal(net.wireBytes,undefined,'Unexpected compressed wire trace');
  if(groups===undefined&&!online&&!profile?.surge&&!segments) return;
  assert.ok(Array.isArray(groups)&&groups.length>0&&groups.length===groupRows.length,
    'Missing or incomplete group timings');
  assert.ok(Number.isSafeInteger(row.promptTokens)&&row.promptTokens>0);
  const prefillGroups=Math.ceil(row.promptTokens/64);
  assert.ok(Array.isArray(workers)&&workers.length>0);
  if(segments) {
    assert.ok(workers.length===4&&workers.every(w=>w.segment===true&&w.blocks.length===7),'Invalid segment workers');
    assert.equal(net.groupPositions?.length,groups.length,'Incomplete segment positions');
  }
  if(profile.paths) assert.equal(profile.paths.length,workers.length);

  let index=0,shaped=0,service=0;
  function charge(rows,position) {
    assert.equal(groupRows[index],rows,'Unexpected timed group size');
    if(segments) {
      assert.equal(net.groupPositions[index],position,'Unexpected segment position');
      assert.ok(Number.isInteger(position)&&position>=0&&Number.isInteger(rows)&&rows>=1&&rows<=64&&position+rows<=maxContext,
        'Invalid segment window');
    }
    const {shapedMs,serviceMs}=groups[index++];
    const extra=extraRttMs(profile,index,prefillGroups);
    shaped+=duration(shapedMs);
    service+=duration(serviceMs);
    const route=routeMinimums?.[index-1];
    let minimum=route?.floor??0;
    if(!route) for(const [i,w] of workers.entries()) {
      const path=profile.paths?.[i]??profile;
      const [upBytes,downBytes]=compressed?wirePair(net,(index-1)*4+i,rows):
        [16+(segments?36864:3152)*rows,16+(segments?36864:3072)*rows];
      const frame=cost(path,{upBytes,downBytes});
      minimum+=(segments?1:w.blocks.length)*(path.rttMs+extra+frame.serialMs);
    }
    assert.ok(shapedMs+sumSlackMs>=minimum,'Group shorter than its configured link delays');
    if(minimum===0) assert.equal(shapedMs,0,'Unexpected delay on unshaped link');
    return shapedMs+serviceMs+duration(route?.codecMs??0);
  }

  let prefill=0;
  for(let left=row.promptTokens;left>0;left-=64) prefill+=charge(Math.min(64,left),row.promptTokens-left);
  assert.ok(prefill<=duration(row.firstTokenMs)+clockSlackMs,'Prefill exceeds first-token time');
  let minimumWall=row.firstTokenMs,position=row.promptTokens;
  for(const s of row.steps) {
    let elapsed=charge(s.draft+1,position);
    if(online) {
      assert.equal(s.replay,0,'Unexpected online replay');
      assert.ok(Number.isSafeInteger(s.targetUs)&&s.targetUs>0,'Invalid online target timer');
      assert.ok(elapsed<=s.targetUs/1000+clockSlackMs,'Coordinator time exceeds target time');
      elapsed=s.targetUs/1000;
    } else if(s.replay) elapsed+=charge(s.replay,position);
    position+=s.committed;
    const stepMs=duration(s.ms);
    assert.ok(elapsed<=stepMs+clockSlackMs+stepMs*5e-6,'Target work exceeds step time');
    minimumWall+=elapsed;
  }
  assert.equal(index,groups.length,'Unaccounted timed groups');
  assert.ok(minimumWall<=duration(row.wallMs)+clockSlackMs,'Target work exceeds request time');
  assert.ok(Math.abs(shaped-duration(net.shapedMs))<=sumSlackMs,'Shaping total differs from groups');
  assert.ok(Math.abs(service-duration(net.serviceMs))<=sumSlackMs,'Service total differs from groups');
  const fromWorkers=workers.reduce((sum,w)=>sum+duration(w.serviceMs),0);
  assert.ok(Math.abs(service-fromWorkers)<=sumSlackMs,'Service total differs from workers');
}
