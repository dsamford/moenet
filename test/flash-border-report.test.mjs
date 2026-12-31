import test from 'node:test';
import assert from 'node:assert/strict';
import {duplexPair} from 'node:stream';
import {flashWorkerLinks} from '../tools/gpu-registration.mjs';
import {exactPlanner,receiveFlashAssignment} from '../tools/flash-discovery.mjs';
import {borderMeter,borderTiming} from '../runtime/wan/border.mjs';
import {beginReport} from '../runtime/wan/flash-report.mjs';
import {RunRecorder,packPart,packParts,readPart,readParts} from '../runtime/wan/run-report.mjs';
import {combineParts,readReport,render} from '../tools/gpu-report.mjs';

test('Flash border workers renew direct links on the next request without forcing expert profiling',()=>{
  const session={borders:[{first:1,second:2},{first:2,second:3}]};
  for(const i of [1,2,3]) {
    for(const enabled of [false,undefined]) assert.throws(()=>flashWorkerLinks(session,i,enabled,false),/--peer-links/);
    const worker=flashWorkerLinks(session,i,true,false);
    assert.ok(worker.required&&worker.promptHint&&worker.offer);
    worker.finish({failure:Error('broken link')},{before:{}});
    assert.ok(worker.offer);
    worker.finish({result:{}},{before:{}});
    assert.ok(worker.offer);
  }
  const other=flashWorkerLinks(session,4,true,false);
  assert.equal(other.promptHint,false);
  other.finish({failure:Error('broken link')},{before:{}});
  assert.equal(other.offer,false);
  other.finish({failure:Error('bad request')});
  assert.equal(other.offer,false);
  other.finish({result:{}});
  assert.ok(other.offer);
  assert.equal(flashWorkerLinks({},4,false,true).offer,false);
});

test('Automatic discovery with peer links disabled advertises no available border GPU',async t=>{
  const [socket,remote]=duplexPair(),sent=[],queue=[{offered:true},{op:'refresh',prices:1,pools:1,exact:exactPlanner,borders:1},{op:'stop'}];
  t.after(()=>{socket.destroy();remote.destroy();});
  const worker={backend:'hip',arch:'gfx1201',expertIpc:true,expertPoolV1:true,path:'matrix',experts:'int8'};
  const gpu={id:'Vulkan0',pci:'0000:01:00.0',freeBytes:32*2**30,worker};
  const lab={id:'lab',manifestSha256:'a'.repeat(64),devices:[gpu]};
  const workers=[{...worker,id:gpu.id,pci:gpu.pci,borderV1:true,expertAdmissionV2:true}];
  await assert.rejects(receiveFlashAssignment({beat:Buffer.alloc(16),log:()=>{},
    config:{site:'lab',coordinator:false,manifestSha256:lab.manifestSha256,peerLinks:false},id:'w',
    inventory:lab,probe:async()=>({snapshot:lab,workers}),state:import.meta.filename+'.unused',socket,read:socket,
    pricer:()=>undefined,put:async(_,m)=>{sent.push(m);},get:async()=>queue.shift()}),/Expected Flash placement/);
  assert.deepEqual(sent[1].borders,[]);
});

test('direct border reports share only rounded per-phase traffic and per-direction native timing',async()=>{
  const timing=borderTiming(7);
  for(const seq of [7,8,8,9,10]) timing.line('MOENET_GPU_BORDER '+seq+' ROUTE 0.191 EXPERTS 0.304 WAIT 0.272',9);
  timing.line('MOENET_GPU_BORDER 10 ROUTE 0.1.2 EXPERTS 0.304 WAIT 0.272',10);
  const peer={format:'float32'},path={link:{class:'internet'},shared:true},links={before:peer,after:peer,borderTiming:timing.shared};
  const recorder=new RunRecorder({site:2,role:'worker'});
  await beginReport([path],recorder,links,{index:2,sites:4,rows:8,formats:['float32'],sockets:()=>null});
  const sent=borderMeter({layer:24,set:'private'},'first',3),received=borderMeter({layer:12,set:'private'},'second',1);
  for(const phase of ['prefill','decode']) {
    sent.add(phase,{message:{length:98765},products:8});
    received.add('unknown',{message:{length:61748},products:10});
  }
  const counts={sentBytes:0,receivedBytes:0};
  links.traffic=Object.assign([{counts}],{after:{border:sent,counts:{...counts,sentBytes:123}},before:{border:received,counts:{...counts,receivedBytes:456}}});
  await path.measured();
  const own=recorder.finish('ok');
  const parts=Array.from({length:4},(_,site)=>site===2?readPart(packPart(own),site):
    new RunRecorder({site,role:site?'worker':'coordinator'}).finish('ok'));
  const back=readParts(packParts(parts),own),report=readReport(JSON.stringify(combineParts(back.parts)));
  const first=report.links.find(l=>l.to===3),second=report.links.find(l=>l.to===1);
  assert.equal(first.sentBytes,123);
  assert.equal(second.receivedBytes,456);
  assert.deepEqual(first.border.phases,['prefill','decode'].map(phase=>({phase,batches:1,bytes:99000})));
  assert.deepEqual(second.border.phases,[{phase:'unknown',batches:2,bytes:120000}]);
  assert.deepEqual(first.border.timing,{samples:2,routeMs:0.38,expertsMs:0.61,waitMs:null});
  assert.deepEqual(second.border.timing,{samples:2,routeMs:null,expertsMs:null,waitMs:0.54});
  assert.doesNotMatch(JSON.stringify(report.links),/private|products|emptyPercent|98765|61748/);
  assert.equal('border' in report.links.find(l=>l.to===0),false);
  assert.match(render(report),/border layer 24 sent to 3 \(rounded\).*99000 bytes/);
  assert.match(render(report),/border layer 12 received from 1 \(rounded\).*120000 bytes/);
});
