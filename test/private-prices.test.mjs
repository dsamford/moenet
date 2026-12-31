// Prices for private expert sets. Made-up profiles, no card.
import test from 'node:test';
import assert from 'node:assert/strict';
import {existsSync} from 'node:fs';
import {mkdtemp,readFile,rm,stat,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {duplexPair} from 'node:stream';
import {flashRouted} from '../runtime/wan/flash-model.mjs';
import {routed} from '../runtime/wan/network.mjs';
import {exactLayout} from '../runtime/wan/resident-exact.mjs';
import {privateSet,readPrivateList} from '../runtime/wan/private-experts.mjs';
import {maxSessionSplits,phaseUs,priceCounts,validatePriceAnswer,validatePriceRequest} from '../runtime/wan/private-prices.mjs';
import {privateQuotes} from '../runtime/wan/private-quotes.mjs';
import {planPrivateFlash} from '../runtime/wan/flash-private-plan.mjs';
import {choosePrivateFlash} from '../runtime/wan/private-search.mjs';
import {sanitizeFlashProbe,validateFlashAssignment} from '../tools/flash-auto.mjs';
import {flashDiscovery,receiveFlashAssignment} from '../tools/flash-discovery.mjs';
import {compileResidentPlan,priceRoster} from '../tools/resident-planner.mjs';
import {keepSets,localPricer,privatePricer} from '../tools/private-prices.mjs';

const sha='a'.repeat(64),key='5c'.repeat(32),site='lab',shapes=[['prefill',8,400],['verify',1,60],['verify',4,240]];
// Some experts are far more popular than others, and different ones in every layer.
function profile(model,shapesOverride=shapes) {
  const shapes=shapesOverride;
  const native=model==='nano'?routed:flashRouted;
  const blocks=native.flatMap((block,l)=>shapes.map(([phase,rows,count])=>{
    const zero=()=>Array(512).fill(0),activationCounts=zero(),batchPresence=zero(),batchMinCounts=zero(),batchMaxCounts=zero(),rowMaxCounts=zero();
    let distinctExpertSum=0;
    for(let b=0;b<count;b++) {
      const seen=new Set();
      for(let r=0;r<rows;r++) {
        const row=new Set();
        for(let k=0;row.size<10;k++) row.add((Math.floor(512*(((b*37+r*11+k*53)%509)/509)**2)*77+l*13)%512);
        for(const id of row) {activationCounts[id]++;seen.add(id);}
        rowMaxCounts[Math.max(...row)]++;
      }
      for(const id of seen) batchPresence[id]++;
      batchMinCounts[Math.min(...seen)]++;batchMaxCounts[Math.max(...seen)]++;distinctExpertSum+=seen.size;
    }
    return {block,phase,rows,count,activationCounts,batchPresence,batchMinCounts,batchMaxCounts,rowMaxCounts,
      selections:count*rows*10,distinctExpertSum,helperBatches:0,helperRows:0,helperSelections:0};
  }));
  return {kind:'moenet-expert-stats-v1',model:'mistral-5-'+model+'-mxfp4',modelSha256:sha,runId:'1'.repeat(32),backend:'hip',device:0,
    arch:'gfx1201',path:'matrix',overlap:false,complete:true,droppedBatches:0,pairs:false,
    batches:shapes.map(([phase,rows,count])=>({phase,rows,count,rolledBackRows:0})),blocks};
}
const rates=[[500,60],[180,25],[350,40]];
const machine=(n=3,links=[[0,1],[0,2],[2,1]])=>({modelSha256:sha,
  cards:Array.from({length:n},(_,i)=>({site,id:'Vulkan'+i,baseMs:.4+i/10,memoryGBps:rates[i%3][0],computeTops:rates[i%3][1]})),
  links:links.map(([a,b],i)=>({site,from:'Vulkan'+a,to:'Vulkan'+b,latencyUs:20+i%5,bandwidthGBps:11+i%4,split:true}))});
const settings=machine();
const ask=(splits=[],cards=[])=>({version:1,modelSha256:sha,cards,splits});
const cut=(layer,a,...helpers)=>({layer,from:'Vulkan'+a,helpers:helpers.map(([b,n])=>['Vulkan'+b,n])});

test('a private ten-width Flash table stays local, even when too large to send',()=>{
  const settings=machine(10,every(10));
  const data=[profile('flash',[['prefill',8,47],['prefill',16,43],
    ...Array.from({length:8},(_,i)=>['verify',i+1,41+i*2])])];
  assert.throws(()=>compileResidentPlan('flash',{...settings,exact:true},data),/48000/);
  const p=privatePricer('flash',settings,data,{key});
  const request=ask([cut(1,0,[1,128])],['Vulkan0']);
  const answer=p.answer(request);
  assert.equal(answer.shapes.length,10);
  assert.equal(answer.whole[0].us.length,36);
  assert.equal(answer.splits[0].us.length,10);
  assert.ok(!JSON.stringify(answer).includes('"tiles"'));
  assert.throws(()=>privatePricer('flash',{...settings,cards:settings.cards.map(c=>({...c,computeTops:-1}))},data),/rates/);
});

for(const model of ['nano','flash']) test(model+' private prices carry non-expert work to verification and every split once',()=>{
  const cfg=machine(2,[[0,1]]);
  for(const c of cfg.cards) {delete c.baseMs;c.memoryGBps=2000;}
  const data=[profile(model)],reference=[];
  const plan=compileResidentPlan(model,{...cfg,exact:true},data,reference);
  const measured=reference[0].get(8)+.47;
  const [card]=priceRoster({plan,bindings:cfg.cards,reference},sha,
    [{id:site,devices:cfg.cards.map(c=>({...c,layerMs:measured}))}],{rows:8}).cards;
  const request=ask([cut(1,0,[1,128])],['Vulkan0']);
  const answer=layerMs=>privatePricer(model,cfg,data,{key,layerMs:{Vulkan0:layerMs}}).answer(request);
  const observed=answer({8:measured}),unmeasured=answer({});
  const v=observed.whole[0].us[0];
  assert.ok(Math.abs(phaseUs(observed.shapes,v,'verify',8)-card.us[0])<=1);
  assert.ok(Math.abs(phaseUs(observed.shapes,v,'prefill',8)-card.prefillUs[0])<=1);
  for(const [i,a] of observed.splits[0].us.entries()) {
    assert.deepEqual(a.map((x,j)=>x-unmeasured.splits[0].us[i][j]),[470,470,0]);
  }
  const at4=answer({4:reference[0].get(4)+.2,8:measured});
  const i=at4.shapes.findIndex(s=>s.rows===4);
  assert.equal(at4.whole[0].us[0][i]-unmeasured.whole[0].us[0][i],200);
  const one=privatePricer(model,cfg,[profile(model,[['prefill',8,40]])],{key,layerMs:{Vulkan0:{8:1}}}).answer(request);
  assert.equal(one.shapes[0].rows,0);
  assert.ok(Math.abs(one.whole[0].us[0][0]-1000)<80);
});

for(const model of ['nano','flash']) {
  const data=[profile(model)],pricer=privatePricer(model,settings,data,{key});
  // The hierarchical planner is a sibling PR. Exercise its independent
  // pricing adapter as soon as both are present in the same checkout.
  const adapter=new URL('../runtime/wan/private-price-cost.mjs',import.meta.url);
  test(model+': hierarchical planner agrees with cached owner quotes for a shared helper',
    {skip:!existsSync(adapter)&&'Requires the hierarchical placement branch'},async()=>{
      const {privatePriceCosts}=await import(adapter);
      const cards=settings.cards.map(c=>c.id);
      const request=ask([cut(1,0,[1,128],[2,64]),cut(2,2,[1,256])],cards);
      const seen=[],answer=await privateQuotes({site,model,...request,ask:async(id,q)=>{
        assert.equal(id,site);
        seen.push([q.cards.length,q.splits.length]);
        return pricer.answer(q);
      }});
      assert.deepEqual(seen,[[3,0],[0,2]]);
      for(const rows of [8,16]) {
        const terms=privatePriceCosts({model,modelSha256:sha,cards,request,answer,selected:[0,1],rows});
        const {shapes,whole,splits}=answer;
        const cost=(i,col,phase='prefill')=>phaseUs(shapes,splits[i].us.map(s=>s[col]),phase,rows);
        const base=(i,phase='prefill')=>phaseUs(shapes,whole[i*2].us[i],phase,rows);
        const delta=(i,phase)=>Math.round(cost(i,0,phase)-base(i,phase))||0;
        assert.deepEqual(terms.costUs,[delta(0,'verify'),0,delta(1,'verify')]);
        assert.deepEqual(terms.prefillUs,[delta(0),0,delta(1)]);
        assert.deepEqual(terms.serviceDeltaUs,[cost(0,1)-base(0),cost(0,2)+cost(1,2),cost(0,3)+cost(1,1)-base(1)].map(x=>Math.round(x)||0));
      }
    });
  test(model+': only enrolled cards and quoted combinations can be persisted',async t=>{
    const root=await mkdtemp(join(tmpdir(),'moenet-quotes-'));
    t.after(()=>rm(root,{recursive:true,force:true}));
    const file=join(root,'list.json'),config=join(root,'prices.json');
    await writeFile(config,JSON.stringify({[model]:{...settings,profiles:['profile.json']}}));
    await writeFile(join(root,'profile.json'),JSON.stringify(data[0]));
    const source={MOENET_EXPERT_PRIVATE_PRICES:config,MOENET_EXPERT_PRIVATE:file};
    const own=localPricer({id:site,manifestSha256:sha,devices:settings.cards.slice(0,2)},{source,model});
    assert.throws(()=>own.answer(ask([cut(1,0,[2,64])])),/outside this offer/);
    const q=ask([cut(1,0,[1,64])]);
    const [set]=own.answer(q).splits[0].sets;
    const m={site,layer:1,from:'Vulkan0',to:'Vulkan1',experts:64,set};
    for(const change of [{to:'Vulkan2'},{from:'Vulkan1'},{layer:2},{experts:128},{set:'e'.repeat(64)}])
      assert.throws(()=>own.keep([{...m,...change}],file),/not offered/);
    await assert.rejects(stat(file),{code:'ENOENT'});
    own.keep([m],file);
    assert.ok(readPrivateList(file,model,sha).has(set));
  });
  test(model+': the three times agree with the planner for shared numbers',()=>{
    const request=ask([cut(1,0,[1,64]),cut(1,0,[1,256]),cut(2,0,[2,384]),cut(3,0,[1,128],[2,256]),cut(4,2,[1,128])],['Vulkan0','Vulkan1','Vulkan2']);
    const a=validatePriceAnswer(pricer.answer(request),request,model);
    a.splits.forEach((o,q)=>{
      const {layer,from:owner,helpers}=request.splits[q],from=Number(owner.slice(6));
      const fixed=o.sets.map((set,i)=>({site,from:owner,to:helpers[i][0],layer,ids:pricer.sets([{site,layer,experts:helpers[i][1],set}])[0].ids}));
      const plan=compileResidentPlan(model,{...settings,exact:{fixed}},data);
      const cards=rates.map((_,i)=>({site,id:'Vulkan'+i,nanoSplit:true,spareBytes:40*2**30,firstLayer:i===from?1:20+i,lastLayer:i===from?19:20+i,
        worker:{backend:'hip',arch:'gfx1201',path:'matrix',experts:'int8',expertPoolV1:true}}));
      const theirs=exactLayout({model,cards,plan});
      assert.equal(theirs.fits,true);
      const part=(phase,i)=>phaseUs(a.shapes,o.us.map(t=>t[i]),phase),before=phase=>phaseUs(a.shapes,a.whole[from].us[layer-1],phase);
      const close=(mine,other)=>assert.ok(Math.abs(mine-other)<=2,mine+' is not '+other);
      close(part('verify',0)-before('verify'),theirs.costUs[from]);
      close(part('prefill',0)-before('prefill'),theirs.prefillUs[from]);
      close(part('prefill',1)-before('prefill'),theirs.serviceDeltaUs[from]);
      helpers.forEach(([to],i)=>close(part('prefill',i+2),theirs.serviceDeltaUs[Number(to.slice(6))]));
    });
  });

  test(model+': an answer has no expert numbers, no key and no usage counts',()=>{
    const request=ask([cut(3,0,[1,64]),cut(3,0,[1,128],[2,64])],['Vulkan0']),a=pricer.answer(request),text=JSON.stringify(a);
    const all=a.splits.flatMap((o,i)=>o.sets.map((set,k)=>({site,layer:3,experts:request.splits[i].helpers[k][1],set}))),sets=pricer.sets(all);
    assert.deepEqual(all.map(m=>m.set),sets.map(s=>privateSet(key,sha,3,s.ids)));
    // The second helper of a layer continues where the first one ends.
    assert.equal(new Set([...sets[1].ids,...sets[2].ids]).size,192);
    assert.ok(!text.includes(key)&&sets.every(s=>!text.includes(s.ids.slice(0,4).join())));
    assert.deepEqual(Object.keys(a),['version','modelSha256','shapes','whole','splits']);
    assert.deepEqual(a.shapes,[{phase:'prefill',rows:8,share:1},{phase:'verify',rows:1,share:.2},{phase:'verify',rows:4,share:.8}]);
    for(const wrong of [{...a,ids:[1]},{...a,splits:a.splits.map(o=>({...o,ids:[1]}))},{...a,splits:[...a.splits,a.splits[0]]},
      {...a,splits:a.splits.map(o=>({...o,us:o.us.map(([,k,...h])=>[Math.max(k,...h)-1,k,...h])}))},{...a,splits:[...a.splits].reverse()},{...a,whole:[]},{...a,shapes:a.shapes.slice(1)}])
      assert.throws(()=>validatePriceAnswer(wrong,request,model),/Private expert prices/);
  });
}

test('unmarked widths retain their shares when prefill has no tagged measurement',()=>{
  const unmarked=[{phase:'inference',rows:8,share:.25},{phase:'inference',rows:16,share:.75}];
  assert.equal(phaseUs(unmarked,[100,300],'prefill',8),250);
  assert.equal(phaseUs(unmarked,[100,300],'verify',16),250);
});

test('a request may only name known cards, the fixed counts and one model',()=>{
  const pricer=privatePricer('flash',settings,[profile('flash')],{key});
  for(const wrong of [{...ask(),modelSha256:'b'.repeat(64)},{...ask(),file:'x'},ask([cut(37,0,[1,64])]),ask([cut(1,0,[0,64])]),ask([cut(1,0)]),
    ask([cut(1,0,[1,32])]),ask([cut(1,0,[1,512])]),ask([cut(1,0,[1,64]),cut(1,0,[1,64])]),ask([cut(1,0,[1,64],[1,128])]),ask([cut(1,0,[1,256],[2,256])]),
    ask([],['Vulkan9'])]) assert.throws(()=>pricer.answer(wrong),/Private expert prices/);
  assert.throws(()=>validatePriceRequest(ask(Array(241).fill(cut(1,0,[1,64]))),'flash',sha),/too long/);
  // No measured link in this direction: no price, and no guess either.
  assert.deepEqual(pricer.answer(ask([cut(1,1,[0,64]),cut(1,0,[1,64],[3,64])])).splits,[null,null]);
  assert.throws(()=>pricer.sets([{site,layer:1,experts:64,set:'f'.repeat(64)}]),/not offered/);
});

test('the number of different questions is limited, repeated ones are free',()=>{
  const pairs=every(6),pricer=privatePricer('flash',machine(6,pairs),[usage],{key});
  const all=pairs.flatMap(([a,b])=>Array.from({length:36},(_,l)=>priceCounts.map(n=>cut(l+1,a,[b,n])))).flat();
  for(let i=0;i<maxSessionSplits;i+=200) pricer.answer(ask(all.slice(i,i+200)));
  pricer.answer(ask(all.slice(0,200)));
  assert.throws(()=>pricer.answer(ask([all[maxSessionSplits]])),/too many different questions/);
});

test('chosen sets go into the private list, with one key',async t=>{
  const dir=await mkdtemp(join(tmpdir(),'moenet-prices-')),file=join(dir,'list.json');
  t.after(()=>rm(dir,{recursive:true,force:true}));
  const one={layer:1,ids:[3,9]},two={layer:2,ids:[4]};
  keepSets(file,'flash',sha,key,[one]);
  keepSets(file,'flash',sha,key,[one,two]);
  assert.deepEqual([...readPrivateList(file,'flash',sha).values()],[one,two]);
  if(process.platform==='win32') {
    const {execFileSync}=await import('node:child_process');
    const script=`
      $ErrorActionPreference='Stop'
      $acl=[IO.File]::GetAccessControl($env:LIST_FILE)
      $user=[Security.Principal.WindowsIdentity]::GetCurrent().User
      $sid=[Security.Principal.SecurityIdentifier]
      $rules=$acl.GetAccessRules($true,$true,$sid)
      if (!$acl.AreAccessRulesProtected -or !$acl.GetOwner($sid).Equals($user) -or
          $rules.Count -ne 1 -or !$rules[0].IdentityReference.Equals($user) -or
          $rules[0].IsInherited -or $rules[0].AccessControlType -ne 'Allow' -or
          $rules[0].FileSystemRights -ne 'FullControl') { exit 1 }
    `;
    execFileSync(join(process.env.SystemRoot,'System32/WindowsPowerShell/v1.0/powershell.exe'),
      ['-NoProfile','-NonInteractive','-Command',script],{windowsHide:true,env:{SystemRoot:process.env.SystemRoot,LIST_FILE:file}});
  } else assert.equal((await stat(file)).mode&0o777,0o600);
  assert.equal(JSON.parse(await readFile(file,'utf8')).sets.length,2);
  assert.throws(()=>keepSets(file,'flash',sha,'d'.repeat(64),[two]),/another key/);
});

// A coordinator with one card, and a machine with several. `free` is in GiB.
const GiB=2**30,every=n=>Array.from({length:n},(_,a)=>Array.from({length:n},(_,b)=>[a,b])).flat().filter(([a,b])=>a!==b);
const card=(i,free,backend='hip',arch='gfx1201')=>({id:'Vulkan'+i,pci:'0000:0'+(i+1)+':00.0',freeBytes:Math.floor(free*GiB),totalBytes:Math.floor(free*GiB),
  worker:{backend,arch,expertIpc:backend==='hip',experts:'int8',path:'matrix',expertPoolV1:true}});
const usage=profile('flash');
const links=(m,latencyUs)=>latencyUs===undefined?m:{...m,links:m.links.map(l=>({...l,latencyUs}))};
function network(free,latencyUs) {
  const sites=[{id:'windows',devices:[card(0,31,'cuda','sm_120')]},{id:'lab',devices:free.map((f,i)=>card(i,f))}];
  const own=privatePricer('flash',{...machine(1,[]),cards:[{...machine(1).cards[0],site:'windows'}]},[usage],{key:'1'.repeat(64)});
  const lab=privatePricer('flash',links(machine(free.length,every(free.length)),latencyUs),[usage],{key}),sent=[];
  const ask=async(site,request)=>{const a=(site==='lab'?lab:own).answer(request);sent.push(request,a);return JSON.parse(JSON.stringify(a));};
  return {sites,lab,sent,choose:more=>choosePrivateFlash({sites,modelSha256:sha,ask,...more})};
}
const plan=(sites,route)=>planPrivateFlash({sites,privateExperts:route},{manifestSha256:sha});

test('whole layers win when they fit and no split pays, and lose when one does',async()=>{
  const slow=network(Array(7).fill(45),2000),r=await slow.choose();
  assert.deepEqual(r.route.moves,[]);
  assert.equal(r.roundMs,r.wholeRoundMs);
  assert.deepEqual(plan(slow.sites,r.route).expertMoves,[]);
  const fast=network(Array(7).fill(45)),s=await fast.choose();
  assert.ok(s.route.moves.length>0&&s.wholeRoundMs===r.roundMs&&s.batchMs*s.roundMs<r.batchMs*r.roundMs/1.03);
  assert.ok(plan(fast.sites,s.route).devices.every(d=>d.spareBytes>=0));
});

test('a layout that needs splits is found, fits, and gives away no numbers',async()=>{
  // No cut into whole layers fits these cards.
  const net=network([31,31,31,31,31,31,36]),r=await net.choose();
  assert.equal(r.wholeRoundMs,null);
  assert.ok(r.route.moves.length>0&&r.questions.lab<=maxSessionSplits);
  // Hundreds of layouts, a handful of exchanges.
  assert.ok(r.trips.lab<=20,'trips '+r.trips.lab);
  assert.ok(plan(net.sites,r.route).devices.every(d=>d.spareBytes>=0));
  const sets=net.lab.sets(r.route.moves),text=JSON.stringify([net.sent,r]);
  assert.ok(!/"ids"/.test(text)&&!text.includes(key)&&sets.every(s=>!text.includes(s.ids.slice(0,4).join())));

  // The planner for shared numbers says the same about these cards and sets, helpers included.
  const fixed=r.route.moves.map((m,i)=>({site:m.site,from:m.from,to:m.to,layer:m.layer,ids:sets[i].ids}));
  const priced=compileResidentPlan('flash',{...machine(7,every(7)),exact:{fixed,maxHelpers:12}},[usage]);
  const cards=plan(net.sites,r.route).devices.filter(d=>d.site==='lab').map(d=>({...d,id:d.deviceId,spareBytes:40*GiB}));
  const theirs=exactLayout({model:'flash',cards,plan:priced});
  assert.equal(theirs.fits,true);
  cards.forEach((c,i)=>{
    // Both sides work from rounded microseconds, five layers or so per card.
    const us=k=>priced.cards.find(p=>p.id===c.id)[k].slice(c.firstLayer-1,c.lastLayer).reduce((a,b)=>a+b,0);
    for(const [mine,base,delta] of [[r.expertCostMs,'us','costUs'],[r.expertPrefillMs,'prefillUs','prefillUs'],[r.expertServiceMs,'prefillUs','serviceDeltaUs']])
      assert.ok(Math.abs(mine[i+1]*1000-us(base)-theirs[delta][i])<=20,[c.id,base,mine[i+1]*1000,us(base)+theirs[delta][i]].join(' '));
  });
});

test('an unchanged machine keeps its layout, and a hopeless one is an error',async()=>{
  const net=network([31,31,31,31,31,31,36]),{route}=await net.choose(),again=await net.choose({previous:route});
  assert.equal(again.kept,true);
  assert.deepEqual(again.route,route);
  await assert.rejects(network([20,20,20,20]).choose(),/No private Flash layout fits/);
});

test('a second choice on the same connection asks nothing again',async()=>{
  const net=network([31,31,31,31,31,31,36]),kept={},cache=id=>kept[id]??={whole:new Map(),splits:new Map()},first=await net.choose({cache}),count=net.sent.length;
  const second=await net.choose({cache});
  assert.equal(net.sent.length,count);
  assert.deepEqual(second.route,first.route);
});

test('a machine without prices takes whole layers at its measured time, or none',async()=>{
  const net=network(Array(7).fill(45)),priced=id=>id!=='lab';
  await assert.rejects(net.choose({priced}),/lab gives no prices, and Vulkan0 has no measured layer time/);
  for(const d of net.sites[1].devices) d.flashLayerMs={8:.9};
  const r=await net.choose({priced});
  assert.deepEqual(r.route.moves,[]);
  // The lab can supply only 8-row measurements. Pricing the home at
  // 1-4 rows would make its layer count appear artificially cheap.
  const common=await choosePrivateFlash({sites:net.sites,modelSha256:sha,priced,
    ask:async(site,q)=>{
      const prior=net.sent.find(a=>a.whole?.length);
      return {...prior,whole:prior.whole.map(w=>({...w,us:w.us.map(l=>l.map(()=>l[0]))}))};
    }});
  assert.equal(r.roundMs,common.roundMs);
  assert.ok(net.sent.every(m=>m.splits.length===0));
});

test('an answer with anything else in it stops the choice',async()=>{
  const net=network(Array(7).fill(45));
  await assert.rejects(choosePrivateFlash({sites:net.sites,modelSha256:sha,ask:async(site,q)=>({...net.lab.answer({...q}),ids:[1]})}),/unknown answer/);
});

// Coordinator and worker over a pair of sockets, with the settings files of a real start.
async function connect(t,{consent=true,free=[31,31,31,31,31,31,36]}={}) {
  const dir=await mkdtemp(join(tmpdir(),'moenet-prices-')),list=join(dir,'list.json'),[windows,lab]=network(free).sites.map(s=>({...s,manifestSha256:sha}));
  const n=free.length,settings={...machine(n,every(n)),profiles:['usage.json']};
  settings.cards=settings.cards.map((c,i)=>({...c,pci:lab.devices[i].pci,arch:'gfx1201'}));
  await writeFile(join(dir,'prices.json'),JSON.stringify({flash:settings}));
  await writeFile(join(dir,'usage.json'),JSON.stringify(usage));
  for(const d of windows.devices) {d.flashLayerMs={8:.9};d.worker={backend:'cuda',arch:'sm_120',expertIpc:false};}
  const values={MOENET_EXPERT_PRIVATE:list,MOENET_EXPERT_PRIVATE_PRICES:consent?join(dir,'prices.json'):undefined,MOENET_EXPERT_PLACEMENT:undefined};
  const before=Object.keys(values).map(k=>[k,process.env[k]]),set=(k,v)=>{if(v===undefined) delete process.env[k];else process.env[k]=v;};
  for(const [k,v] of Object.entries(values)) set(k,v);
  const [a,b]=duplexPair(),queues=new Map([[a,[]],[b,[]]]),waiting=new Map(),sent=[],said=[];
  t.after(()=>{a.destroy();b.destroy();before.forEach(([k,v])=>set(k,v));return rm(dir,{recursive:true,force:true});});
  const get=socket=>{const m=queues.get(socket).shift();return m?Promise.resolve(m):new Promise(resolve=>waiting.set(socket,resolve));};
  const put=async(socket,m)=>{
    const to=socket===a?b:a,data=JSON.parse(JSON.stringify(m)),ready=waiting.get(to);
    sent.push(data);
    if(ready) {waiting.delete(to);ready(data);} else queues.get(to).push(data);
  };
  const io={put,get,beat:Buffer.alloc(16),log:x=>said.push(x)},site={coordinator:false,site:'lab',manifestSha256:sha,modelDir:'unused'};
  const workers=lab.devices.map(d=>({id:d.id,pci:d.pci,...d.worker,expertAdmissionV2:true}));
  const server=flashDiscovery({...io,busy:()=>false,pricer:()=>undefined});
  const worker=receiveFlashAssignment({...io,config:site,id:'worker',socket:b,read:b,inventory:sanitizeFlashProbe(lab),probe:async()=>({snapshot:lab,workers}),state:dir});
  worker.catch(()=>{});
  const offered=server.offer(a,a,await get(a));
  offered.catch(()=>{});
  return {server,worker,offered,windows,lab,list,site,sent,said,dir};
}

test('a session chooses private sets by itself, and only the owner learns the numbers',async t=>{
  const c=await connect(t),{session,route}=await c.server.assign({context:32768,epoch:1,privatePlacement:{}},{},c.windows,{}),got=await c.worker;
  await c.offered;
  const {moves}=route.snapshot.privateExperts,{sets,key:secret}=JSON.parse(await readFile(c.list,'utf8'));
  assert.ok(moves.length>0);
  assert.equal(validateFlashAssignment(c.site,sanitizeFlashProbe(c.lab),got).session.fingerprint,session.fingerprint);
  assert.deepEqual(moves.map(m=>m.set).sort(),sets.map(s=>privateSet(secret,sha,s.layer,s.ids)).sort());
  const everything=JSON.stringify([c.sent,c.said,session,got]);
  for(const hidden of [secret,c.dir,'"ids"','usage.json',...sets.map(s=>s.ids.slice(0,4).join())]) assert.equal(everything.includes(hidden),false);
  assert.ok(c.sent.filter(m=>m.op==='price').length<=20);
  assert.match(c.said.join(' '),/Private Flash placement estimate/);
});

test('without consent nobody is asked for a price, and nothing falls back to shared numbers',async t=>{
  const c=await connect(t,{consent:false});
  await assert.rejects(c.server.assign({context:32768,epoch:1,privatePlacement:{ids:[1]}},{},c.windows,{}),/Expected privatePlacement/);
  await assert.rejects(c.server.assign({context:32768,epoch:1,privatePlacement:{}},{},c.windows,{}),/lab gives no prices/);
  assert.equal(c.sent.some(m=>m.op==='price'||m.op==='assign'||m.privatePrices),false);
});
