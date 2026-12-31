import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {gunzipSync} from 'node:zlib';
import {flashCodec} from '../runtime/wan/flash-codec.mjs';
import {flashPins} from '../runtime/wan/flash-expert-pins.mjs';
import {flashAlpn} from '../runtime/wan/flash-enrolled.mjs';
import {describeFlash} from '../runtime/wan/flash-report.mjs';
import {flashAllocations,forwardFlashDecoder,runFlashSite} from '../runtime/wan/flash-runtime.mjs';
import {packParts,readParts,RunRecorder} from '../runtime/wan/run-report.mjs';
import {combineParts,readReport} from '../tools/gpu-report.mjs';

// Use the production report schema without sampling hardware or writing files.
function recorder() {
  return Object.assign(new RunRecorder(),{
    attach(){},process(){},
    conclude(status,details){this.part=this.finish(status,details);}
  });
}

test('the decoder pipe preserves byte counters and short two-site capacity runs keep a failed report',async()=>{
  const snapshot=JSON.parse(await readFile(new URL('../examples/flash-lab.json',import.meta.url)));
  const card=snapshot.sites[0].devices[0],pci=card.pci='0000:01:00.0';
  const options={epoch:1,manifestSha256:'f'.repeat(64),format:'int8'};
  const config={site:'coordinator',coordinator:true,modelDir:'private-files',bin:'private-bin',
    prompt:'private-prompt',fillContextFromPrefix:true,outputTokens:8};
  const gpu={id:card.id,type:'GPU',name:'card',deviceId:pci,totalBytes:card.freeBytes,freeBytes:card.freeBytes};
  const worker={...card.worker,id:card.id,index:0,pci,slots:'0',path:'matrix'};
  const frame=Buffer.alloc(flashCodec.wireSize(1,false,'float32'));
  frame.write('MSG1');frame.writeUInt32LE(1,4);frame.writeUInt32LE(3,8);frame.writeUInt32LE(1,12);
  const reply=flashCodec.packFrame(frame.subarray(0,flashCodec.wireSize(1,true,'float32')),1,true,'int8');
  for(const [filled,mtpExercised] of [[true,true],[true,false],[false,true]]) {
    // Emulate the two-site handshake, a single worker reply and the matching drain.
    const answers=[],socket={authorized:true,alpnProtocol:flashAlpn,getProtocol:()=>'TLSv1.3',destroy(){},
      write(data,done) {
        if(data.length===53) {const ack=Buffer.from(data);ack.write('FLA');answers.push(ack);}
        else if(data.length===16) answers.push(data);
        else answers.push(reply.subarray(0,16),reply.subarray(16));
        done();
      }};
    const path={recorder:recorder(),socket,link:{class:'internet'},kind:'wan',signal:new AbortController().signal,
      read:async()=>answers.shift(),leave:async()=>{}};
    await runFlashSite(config,snapshot,options,{
      path,verify:async()=>flashPins,
      probe:async()=>({workers:[worker],gpus:[gpu],inventory:{backends:[{backend:'cuda',devices:[{...gpu,index:0}]}]}}),
      open:async(_bin,_spec,_session,d)=>({id:d.id,memory:{weights:1,cache:2,scratch:3},forward:async b=>b,close:async()=>0}),
      async drive(_config,_session,_manifest,connect,stages) {
        const {active,links}=await connect(),inputs=[frame.subarray(0,16),frame.subarray(16),null];
        const pipe={socket:{write:(_data,done)=>done(),destroy(){}},readUp:async()=>inputs.shift()};
        const route=await forwardFlashDecoder(active,links,stages,pipe);
        return {route,coverage:{filled,mtpExercised},report:{promptTokens:1,generatedTokens:1,steps:[],
          stop:'eog',text:'private-output',tokens:[123456]}};
      }
    });
    const {part}=path.recorder;
    assert.equal(part.status,filled&&mtpExercised?'ok':'failed');
    assert.equal(part.result.upBytes,flashCodec.wireSize(1,false,'int8'));
    assert.equal(part.result.downBytes,reply.length);
    assert.equal(part.links[0].receivedBytes,reply.length);
    assert.equal(part.result.outputTokens,1);
    assert.doesNotMatch(JSON.stringify(part),/private-|"tokens"|0000:01:00/);
  }
});

test('moved expert memory is charged exactly once to the receiving GPU',()=>{
  const local=['Vulkan2','Vulkan0'].map((deviceId,i)=>({id:'private-site/'+deviceId,deviceId,
    firstLayer:i+2,lastLayer:i+2,runtimeBytes:0}));
  const localCards=local.map(d=>({id:d.deviceId}));
  const move={from:local[0].id,to:local[1].id,layer:2,firstExpert:384};
  const plan={devices:[{id:'coordinator/Vulkan0'},...local],expertMoves:[move]};
  const stages=local.map(({id})=>({id,memory:{weights:100,cache:20,scratch:30}}));
  stages[0].memory.peer={device:move.to,weights:50,scratch:12,host:40};
  const allocated=flashAllocations(local,stages,new Map(local.map(d=>[d.id,1000])));
  const r=recorder();
  describeFlash(r,{config:{},plan,session:{},manifest:{},local,workers:localCards,gpus:localCards,stages,loadMs:[]});
  const part=r.finish('ok');
  assert.deepEqual(part.gpus.map(g=>[g.index,g.device,g.weightBytes,g.scratchBytes]),[[1,'Vulkan2',100,30],[2,'Vulkan0',150,42]]);
  assert.equal(part.gpus[0].moved.to,2);
  assert.deepEqual(part.gpus.map(g=>g.weightBytes+g.scratchBytes+g.stateBytes),allocated.map(d=>d.allocated));
  assert.doesNotMatch(JSON.stringify(part),/private-site/);
  // Every split is listed, whatever chose the experts, and none with their numbers.
  const set='d'.repeat(64),fixed={from:move.from,to:move.to,layer:2,experts:2,bytes:9};
  const again=recorder();
  describeFlash(again,{config:{},plan:{...plan,expertMoves:[{...fixed,ids:[4,457]},{...fixed,set,inexact:true}]},session:{},manifest:{},local,
    workers:localCards,gpus:localCards,stages:stages.map(s=>({...s,memory:{...s.memory,peer:undefined}})),loadMs:[]});
  const clean=again.finish('ok');
  assert.deepEqual(clean.gpus[0].splits,[{to:2,layer:2,experts:2,bytes:9,kind:'list',sameKernel:true},{to:2,layer:2,experts:2,bytes:9,kind:'private',sameKernel:false}]);
  // A border layer is one more split, with a card of another machine. Its
  // experts are on this machine's card, in addition to the layers here.
  const shared=recorder(),other='other-site/HIP0';
  describeFlash(shared,{config:{},plan:{devices:[...plan.devices,{id:other}],expertMoves:[],borders:[{from:local[1].id,to:other,site:'private-site',toSite:'other-site',layer:4,experts:32,bytes:7,set,padding:'none'}]},
    session:{},manifest:{},local,workers:localCards,gpus:localCards,loadMs:[],
    stages:stages.map((s,i)=>({...s,memory:{...s.memory,peer:undefined,...(i&&{border:{weights:7,scratch:3,host:1}})}}))});
  const border=shared.finish('ok');
  assert.deepEqual(border.gpus.map(g=>[g.weightBytes,g.scratchBytes]),[[100,30],[107,33]]);
  assert.deepEqual(border.gpus[1].splits,[{to:3,layer:4,experts:32,bytes:7,kind:'private',sameKernel:true}]);
  assert.doesNotMatch(JSON.stringify(border),/private-site|other-site|dddd/);
  // A legacy part or saved report can contain the digest. Accept its
  // measurements but strip the identifier before sharing or saving again.
  const legacy=structuredClone(clean);
  legacy.gpus[0].splits[1].set=set;
  const wire=packParts([legacy]);
  assert.ok(!gunzipSync(wire).includes(set));
  assert.deepEqual(readParts(wire,legacy).parts,[clean]);
  const saved=combineParts([legacy]);
  assert.deepEqual(readReport(JSON.stringify(saved)).sites[0].gpus[0].splits,clean.gpus[0].splits);
});
