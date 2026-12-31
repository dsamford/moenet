import test from 'node:test';
import assert from 'node:assert/strict';
import {expertSetDigest,parseExpertList} from '../runtime/wan/flash-pools.mjs';
import {cheapest,checkSamples,exactly,judge,listFile,mappings,measured,place,price,readSample,routeEntries,usage,wholeBlocks} from '../tools/expert-place.mjs';

const E=16,card=(where,level,experts,speed,exchangeMs)=>({where,level,freeBytes:experts*100+50,speed,exchangeMs});
const cards=(own,...list)=>({expertBytes:100,owner:{freeBytes:own*100,speed:500},cards:list});
const on=(w,k,b=3)=>[...w.get(b).keys()].filter(e=>w.get(b)[e]===k);

// Expert 0 and 1 in every row, 2..9 with falling use, 15 rare but always with 9, 10..14 rare.
function sample() {
  const batches=[];
  for(let i=0;i<200;i++) {
    const row=[0,1,2+(i%2),i%10===0?9:4+(i%4)];
    row.push(i%10===0?15:i%40<5?10+(i%5):8);
    batches.push({block:3,rows:[row]});
  }
  return batches;
}

// A sample as the worker writes it. Records: [kind,value] or [0,position,phase,{block:[[ids]]}].
function file(records,{runId='1'.repeat(32),modelSha256='a'.repeat(64),marked=true,layers=[]}={}) {
  const i32=(...v)=>{const b=Buffer.alloc(4*v.length);v.forEach((x,i)=>b.writeInt32LE(x,4*i));return b;};
  const i16=v=>{const b=Buffer.alloc(2*v.length);v.forEach((x,i)=>b.writeInt16LE(x,2*i));return b;};
  const meta=Buffer.from(JSON.stringify({kind:'moenet-expert-rows-v2',model:'m',runId,modelSha256,marked,layers}));
  return Buffer.concat([Buffer.from('MOEROWS2'),i32(meta.length),meta,...records.flatMap(([kind,value,phase=0,blocks={}])=>{
    const list=Object.entries(blocks),rows=list[0]?.[1].length??0;
    return [i32(kind,value,rows,list.length,phase),...list.map(([b,r])=>i16([Number(b),r[0].length,...r.flat()]))];
  })]);
}
// In small pieces, as a pipe or a slow disk would deliver them.
const parse=(b,blocks,piece=7)=>{
  let at=0;
  return readSample(to=>{const n=Math.min(piece,to.length,b.length-at);b.copy(to,0,at,at+n);at+=n;return n;},blocks);
};

test('the sample reader keeps streams and phases apart and refuses anything incomplete',()=>{
  const body=[[1,2],[0,0,0,{3:[[1,5,9],[2,5,511]],4:[[1],[2]]}],[2,0],[1,0],[0,2,1,{3:[[7,8,9]],4:[[3]]}],[2,3]],good=[...body,[4,2]];
  const all=parse(file(good));
  assert.deepEqual([all.streams,all.meta.model,all.batches.length],[2,'m',4]);
  assert.deepEqual(parse(file(good),[3]).batches,[{block:3,phase:'prefill',stream:1,rows:[[1,5,9],[2,5,511]]},{block:3,phase:'verify',stream:2,rows:[[7,8,9]]}]);
  assert.deepEqual(parse(file(good),[3],1<<20),parse(file(good),[3],1));
  // Without marks a stream starts at position 0.
  assert.equal(parse(file([[0,0,0,{3:[[1]]}],[0,1,1,{3:[[1]]}],[0,0,0,{3:[[2]]}],[4,3]],{marked:false})).streams,2);
  const bytes=file(good);
  for(const [damaged,why] of [[file(body),/no last record/],[bytes.subarray(0,-3),/ends inside/],[file([...body.slice(0,2),[3,0],...good.slice(2)]),/missing/],
    [file([...body,[4,3]]),/missing/],[file([...good,[1,0]]),/after the end/],[file([[0,0,0,{3:[[1]]}],[4,1]]),/outside/],[file([[1,0],[0,0,3,{3:[[1]]}],[4,1]]),/Invalid/],
    [file([[1,0],[0,0,0,{3:[[512]]}],[4,1]]),/Invalid/],[file([[1,0],[0,0,0,{3:[[1,1]]}],[4,1]]),/Invalid/],[file([[5,0],[4,0]]),/Invalid/],
    [Buffer.alloc(64),/older version/],[Buffer.alloc(3),/ends inside/]]) assert.throws(()=>parse(damaged),why);
  const other=o=>parse(file(good,{runId:'2'.repeat(32),...o})),same=all.meta.modelSha256;
  checkSamples([all],[other()],same);
  assert.throws(()=>checkSamples([all],[parse(file(good))]),/another run/);
  assert.throws(()=>checkSamples([all,other({modelSha256:'b'.repeat(64)})]),/different models/);
  assert.throws(()=>checkSamples([all],[],'b'.repeat(64)),/--model/);
  // Workers started by hand don't know the hash. Then the loaded tensors tell the models apart.
  const loose=(n,fingerprint)=>parse(file(good,{runId:n.repeat(32),modelSha256:null,layers:[{block:3,fingerprint}]}));
  checkSamples([loose('3','x')],[loose('4','x')]);
  assert.throws(()=>checkSamples([loose('3','x')],[loose('4','y')]),/different models/);
});

test('rare experts go to the slowest card, companions of busy ones stay, the rest stays near',()=>{
  const u=usage(sample(),E),c=cards(E,card('hip/a','box',E,500,.1),card('sycl/b','box',E,175,.2));
  const p=place(u,c,{rare:.05,lift:2});
  // 15 is as rare as others but nearly always with 9, which is not among the busiest quarter here.
  assert.deepEqual(on(p.where,0),[]);
  assert(on(p.where,1).length>0&&on(p.where,1).every(e=>e>=9));
  assert(on(p.where,-1).includes(0)&&on(p.where,-1).includes(1));
  const together=place(u,c,{rare:.2,lift:2,frequent:.75});
  assert(together.exempt>0&&on(together.where,-1).includes(15),'15 is used with 9 only');
  assert(on(place(u,c,{rare:.2,lift:1e9,frequent:.75}).where,1).includes(15));
  // Too little room at home: the next card in the box before the network, busier experts first.
  const full=place(u,cards(4,card('hip/net','lan',E,500,1),card('hip/a','box',3,500,.1)),{rare:0});
  assert.deepEqual(on(full.where,-1).slice(0,2),[0,1]);
  assert.equal(on(full.where,1).length,3);
  assert.equal(on(full.where,0).length,E-7);
  const count=e=>u.get(3).count[e];
  assert(Math.min(...on(full.where,-1).map(count))>=Math.max(...on(full.where,1).map(count)));
  assert(Math.min(...on(full.where,1).map(count))>=Math.max(...on(full.where,0).map(count)));
  assert.throws(()=>place(u,cards(4,card('x','box',3,500,.1))),/do not fit/);
  assert.throws(()=>listFile(full.where,cards(4,card('hip/net','lan',E,500,1),card('hip/a','box',3,500,.1))),/calculation only/);
});

test('balance separates experts that are used together',()=>{
  const batches=Array.from({length:100},(_,i)=>({block:3,rows:[[i%2?0:2,i%2?1:3]]})),c=cards(E,card('hip/a','box',E,500,.1));
  const {where}=place(usage(batches,4),c,{goal:'balance'});
  const at=where.get(3);
  assert.notEqual(at[0],at[1]);assert.notEqual(at[2],at[3]);
  const [r]=judge(batches,where,c);
  assert.deepEqual([r.rows,r.batches,r.ownJobs,r.levels[0].touched],[1,100,.5,1]);
  assert(Math.abs(r.exchangeMsPerRound-.1)<1e-9&&Math.abs(r.slowestShare-.5)<1e-9);
});

test('every expert is placed once and the list names each of them',()=>{
  const c=cards(9,card('hip/0000:cc:00.0','box',E,500,.1),card('sycl/0000:8b:00.0','box',E,175,.2));
  const {where}=place(usage(sample(),E),c,{rare:.02});
  const lines=listFile(where,c).trim().split('\n').slice(1),listed=lines.flatMap(l=>l.split(' ')[2].split(',').map(Number));
  assert.equal(new Set(listed).size,listed.length);
  assert.equal(listed.length+on(where,-1).length,E);
  assert(lines.every(l=>/^3 (hip|sycl)\/0000:..:00\.0 \d+(,\d+)*$/.test(l)));
  const made={model:'a'.repeat(64),route:'b'.repeat(64)},full=parseExpertList(listFile(where,c,made),E);
  assert.deepEqual([full.model,full.route,full.lines.flatMap(l=>l.ids)],[made.model,made.route,listed]);
  assert.throws(()=>listFile(where,c,{model:'latest'}),/SHA-256/);
  const total=judge(sample(),where,c)[0];
  assert(Math.abs(total.ownJobs+total.levels.reduce((s,l)=>s+l.jobs,0)-1)<1e-12);
});

test('the cheap goal matches trying every choice, keeps to the measured range and to each helper\'s room',()=>{
  const batches=[];
  let x=7;
  const u=()=>(x=(x*48271)%2147483647)/2147483647;
  for(const block of [3,4,5]) for(let i=0;i<300;i++) batches.push({block,rows:Array.from({length:4},()=>[Math.floor(E*u()**(block-1)),Math.floor(E*u()**(block-1))])});
  batches.push({block:3,rows:[[15,14]]}); // another width does not count
  const priced=(c,points)=>({...c,cost:{rows:4,points}}),use=usage(batches,E);
  for(const [own,a,b] of [[38,16,0],[30,16,6],[24,12,16]]) {
    const points=[[[2,.05,.2],[12,.05,.3]],[[1,.02,.5],[16,.02,.9]]],lack=48-own;
    const got=cheapest(batches,use,cards(own,priced(card('hip/a','box',a,500,.1),points[0]),priced(card('sycl/b','box',b,175,.2),points[1])),{step:1,limitMs:Infinity});
    const line=([p,q],n)=>[1,2].map(k=>n<=p[0]?p[k]:p[k]+(n-p[0])/(q[0]-p[0])*(q[k]-p[k]));
    // Every number for every block on one of the two helpers.
    const price=(block,k,n)=>{
      if(!n) return 0;
      const count=use.get(block).count,rare=new Set([...count.keys()].sort((i,j)=>count[i]-count[j]||j-i).slice(0,n)),mine=batches.filter(z=>z.block===block&&z.rows.length===4);
      const share=mine.filter(z=>z.rows.flat().some(e=>rare.has(e))).length/mine.length,[idle,trip]=line(points[k],n);
      return (1-share)*idle+share*trip;
    };
    const table=[3,4,5].map(block=>[0,1].map(k=>Array.from({length:[12,16][k]+1},(_,n)=>price(block,k,n))));
    let low=Infinity;
    const walk=(i,left,ra,rb,ms)=>{
      if(i===3) {if(!left) low=Math.min(low,ms);return;}
      for(const [k,r] of [[0,ra],[1,rb]]) for(let n=0;n<=Math.min(r,left,table[i][k].length-1);n++) walk(i+1,left-n,ra-(k?0:n),rb-(k?n:0),ms+table[i][k][n]);
    };
    walk(0,lack,a,b,0);
    assert(Math.abs(got.ms-low)<1e-12,got.ms+' '+low);
    const total=k=>[3,4,5].reduce((n,z)=>n+on(got.where,k,z).length,0);
    assert(total(0)<=a&&total(1)<=b&&total(0)+total(1)===lack);
  }
  assert.throws(()=>cheapest(batches,use,cards(38,card('hip/a','box',16,500,.1))),/measured "cost"/);
  assert.throws(()=>cheapest(batches,use,cards(2,priced(card('hip/a','box',99,500,.1),[[2,.1,.2],[12,.1,.2]])),{limitMs:Infinity}),/do not fit/);
  // The figures decide how many a helper takes from one block: here 7 cost 0.1 ms.
  const slope=cards(34,priced(card('hip/a','box',99,500,.1),[[2,.05,.05],[12,.15,.15]]));
  assert.deepEqual([3,4,5].map(b=>on(cheapest(batches,use,slope,{step:7}).where,0,b).length).sort(),[0,7,7]);
  assert.throws(()=>cheapest(batches,use,{...slope,owner:cards(26).owner},{step:1}),/at most 0.1 ms/);
});

test('the default takes the rarest of few blocks, fast helpers first, slow ones only for little',()=>{
  const N=512,batches=[];
  let x=11;
  const u=()=>(x=(x*48271)%2147483647)/2147483647;
  for(const block of [1,2,3]) for(let i=0;i<400;i++) batches.push({block,rows:Array.from({length:4},()=>Array.from({length:4},()=>Math.floor(N*u()**2.5)))});
  const use=usage(batches,N),is=(where,name,experts)=>({...card(where,'box',experts,500,.1),card:name});
  const total=(p,k)=>[1,2,3].map(b=>on(p.where,k,b).length);
  const c=cards(3*N-256,is('sycl/b50','Arc Pro B50',N),is('hip/a','R9700',N),is('sycl/b70','Arc Pro B70',N));
  const p=cheapest(batches,use,c,{step:32});
  assert.deepEqual([total(p,0),total(p,1).toSorted((a,b)=>b-a),total(p,2)],[[0,0,0],[256,0,0],[0,0,0]]);
  assert.equal(p.ms,0);
  assert.deepEqual(price(batches,p.where,c),{ms:0,unknown:[]});
  // Only a slow card has room: never more than its limit from one block.
  const slow=cards(3*N-256,is('sycl/b50','Arc Pro B50',N)),q=cheapest(batches,use,slow,{step:32});
  assert.deepEqual(total(q,0).toSorted((a,b)=>b-a),[160,96,0]);
  assert(Math.abs(price(batches,q.where,slow).ms-q.ms)<1e-12&&q.ms>.1);
  assert.throws(()=>cheapest(batches,use,cards(3*N-500,is('sycl/b50','Arc Pro B50',N)),{step:32}),/do not fit/);
  // The other rule stays, and says what it costs or that nobody measured it.
  const near=place(use,c,{rare:.02});
  assert(total(near,0).every(n=>n>0)&&price(batches,near.where,c).ms>p.ms);
  const crowd=new Map([[1,new Int16Array(N).fill(0)]]);
  assert.deepEqual(price(batches,crowd,c),{ms:0,unknown:[{block:1,helper:'sycl/b50',moved:N}]});
  assert.equal(price(batches,crowd,cards(9,card('hip/x','box',N,500,.1))).unknown.length,1);
  assert.deepEqual([wholeBlocks(use,c),wholeBlocks(use,cards(N-5,is('hip/a','R9700',N))),wholeBlocks(use,cards(N-5,is('hip/a','R9700',N-1)))],[0,1,0]);
  for(const m of Object.values(measured)) assert(m.points.every(([,idle,trip])=>idle>=0&&trip>=idle));
});

// The cases of torrefaction's review of the first version.
test('a split moves exactly what the owner lacks, with the remainder in one block, or nothing at all',()=>{
  const batches=[3,4].map(block=>({block,rows:Array.from({length:4},()=>Array.from({length:10},(_,i)=>i))})),use=usage(batches);
  const c=(lack,...rooms)=>cards(1024-lack,...rooms.map((n,i)=>({...card('hip/0000:0'+(i+1)+':00.0','box',n,500,.1),card:'R9700'})));
  const sizes=p=>p.picks.map(x=>x.n).sort((a,b)=>b-a);
  for(const step of [8,1]) {
    assert.deepEqual(sizes(cheapest(batches,use,c(32,256),{step})),[32]);
    const far=c(257,257);
    far.cards[0].cost={...measured.R9700,most:256};
    const p=cheapest(batches,use,far,{step});
    assert.equal(sizes(p).reduce((a,b)=>a+b,0),257);
    assert.equal(p.picks.length,2);
  }
  // Nothing is lacking: no helper and no measured cost is needed.
  assert.deepEqual([...cheapest(batches,use,cards(1024,card('x','box',0,1,0))).where.values()].map(w=>w.some(k=>k>=0)),[false,false]);
  // More helpers make the steps larger, not the search endless.
  const many=[...Array(12).keys()].map(block=>({block,rows:batches[0].rows})),big=usage(many),began=performance.now();
  const wide=cheapest(many,big,{...c(0,512,512,512),owner:{freeBytes:(12*512-1000)*100,speed:500}},{work:1e6});
  assert(wide.step>8&&wide.picks.reduce((n,x)=>n+x.n,0)===1000&&performance.now()-began<20000);
  assert.throws(()=>cheapest(many,big,{...c(0,...Array(8).fill(512)),owner:{freeBytes:(12*512-1000)*100,speed:500}},{work:1e6}),/Too many helpers/);
});

test('fixed moves take the rarest, exactly as many as approved, and name them by a digest',()=>{
  const u=usage(sample(),E),c=cards(0,card('hip/0000:01:00.0','box',E,500,.1),card('sycl/0000:02:00.0','box',E,175,.2),card('hip/net','lan',E,500,1));
  const p=exactly(u,c,[{block:3,where:'hip/0000:01:00.0',experts:3},{block:3,where:'sycl/0000:02:00.0',experts:2}]);
  const rarest=[...u.get(3).count.keys()].sort((a,b)=>u.get(3).count[a]-u.get(3).count[b]||b-a);
  assert.deepEqual(on(p.where,1),rarest.slice(0,2).sort((a,b)=>a-b));
  assert.deepEqual(on(p.where,0),rarest.slice(2,5).sort((a,b)=>a-b));
  const [a,b]=mappings(p.where,c);
  assert.match(a.digest,/^[a-f0-9]{64}$/);
  assert.notEqual(a.digest,b.digest);
  assert.equal(a.digest,expertSetDigest(3,a.helper,on(p.where,0)));
  // The same split as entries of a route: digests, no expert numbers.
  assert.throws(()=>routeEntries(p.where,c),/needs "id"/);
  const named={...c,owner:{...c.owner,id:'lab/Vulkan0'},cards:c.cards.map((x,i)=>({...x,id:'lab/Vulkan'+(i+1)}))};
  assert.deepEqual(routeEntries(p.where,named),[{site:'lab',from:'lab/Vulkan0',to:'lab/Vulkan1',layer:1,experts:3,set:a.digest},
    {site:'lab',from:'lab/Vulkan0',to:'lab/Vulkan2',layer:1,experts:2,set:b.digest}]);
  named.cards[0].id='other/Vulkan1';
  assert.throws(()=>routeEntries(p.where,named),/same machine/);
  const move=(o={})=>[{block:3,where:'hip/0000:01:00.0',experts:3,...o}];
  for(const bad of [move({block:9}),move({where:'hip/0000:09:00.0'}),move({where:'hip/net'}),move({experts:0}),move({experts:E+1}),move({experts:E}),[...move(),...move()]])
    assert.throws(()=>exactly(u,c,bad));
});

test('a round costs the sum of the means of its blocks, whatever the number of samples',()=>{
  const batches=[3,4].map(block=>({block,rows:[[0,1]]})),many=[...Array(100).fill(batches[0]),batches[1]];
  const where=new Map([[3,new Int16Array(4).fill(0)],[4,new Int16Array(4).fill(-1)]]),c=cards(1,card('hip/a','box',4,500,1));
  assert.equal(judge(many,where,c)[0].exchangeMsPerRound,1);
  const phases=judge([{...batches[0],phase:'verify'},{...batches[1],phase:'prefill'}],where,c);
  assert.deepEqual(phases.map(r=>[r.phase,r.rows,r.exchangeMsPerRound]),[['prefill',1,0],['verify',1,1]]);
});
