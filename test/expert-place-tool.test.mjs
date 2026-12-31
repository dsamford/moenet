import test from 'node:test';
import assert from 'node:assert/strict';
import {parseExpertList} from '../runtime/wan/flash-pools.mjs';
import {cheapest,judge,listFile,measured,place,price,readBatches,usage,wholeBlocks} from '../tools/expert-place.mjs';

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

test('the sample reader follows the layout and rejects damaged files',()=>{
  const b=Buffer.alloc(16+16+4+12);
  b.writeInt32LE(1,0);b.writeInt32LE(100,4);
  b.writeInt32LE(0,16);b.writeInt32LE(7,20);b.writeInt32LE(2,24);b.writeInt32LE(1,28);
  b.writeInt16LE(3,32);b.writeInt16LE(3,34);
  [1,5,9,2,5,511].forEach((v,i)=>b.writeInt16LE(v,36+2*i));
  assert.deepEqual(readBatches(b),[{block:3,rows:[[1,5,9],[2,5,511]]}]);
  assert.throws(()=>readBatches(b.subarray(0,46)),/ends inside/);
  assert.throws(()=>readBatches(Buffer.alloc(16,255)),/Invalid/);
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
    const got=cheapest(batches,use,cards(own,priced(card('hip/a','box',a,500,.1),points[0]),priced(card('sycl/b','box',b,175,.2),points[1])),{step:1});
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
      if(i===3) {if(left<=0) low=Math.min(low,ms);return;}
      for(const [k,r] of [[0,ra],[1,rb]]) for(let n=0;n<=Math.min(r,table[i][k].length-1);n++) walk(i+1,left-n,ra-(k?0:n),rb-(k?n:0),ms+table[i][k][n]);
    };
    walk(0,lack,a,b,0);
    assert(Math.abs(got.ms-low)<1e-12,got.ms+' '+low);
    const total=k=>[3,4,5].reduce((n,z)=>n+on(got.where,k,z).length,0);
    assert(total(0)<=a&&total(1)<=b&&total(0)+total(1)>=lack);
  }
  assert.throws(()=>cheapest(batches,use,cards(38,card('hip/a','box',16,500,.1))),/measured "cost"/);
  assert.throws(()=>cheapest(batches,use,cards(2,priced(card('hip/a','box',99,500,.1),[[2,.1,.2],[12,.1,.2]]))),/do not fit/);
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
  assert.deepEqual(total(q,0).toSorted((a,b)=>b-a),[128,128,0]);
  assert(Math.abs(price(batches,q.where,slow).ms-q.ms)<1e-12&&q.ms>.1);
  assert.throws(()=>cheapest(batches,use,cards(3*N-400,is('sycl/b50','Arc Pro B50',N)),{step:32}),/do not fit/);
  // The other rule stays, and says what it costs or that nobody measured it.
  const near=place(use,c,{rare:.02});
  assert(total(near,0).every(n=>n>0)&&price(batches,near.where,c).ms>p.ms);
  const crowd=new Map([[1,new Int16Array(N).fill(0)]]);
  assert.deepEqual(price(batches,crowd,c),{ms:0,unknown:[{block:1,helper:'sycl/b50',moved:N}]});
  assert.equal(price(batches,crowd,cards(9,card('hip/x','box',N,500,.1))).unknown.length,1);
  assert.deepEqual([wholeBlocks(use,c),wholeBlocks(use,cards(N-5,is('hip/a','R9700',N))),wholeBlocks(use,cards(N-5,is('hip/a','R9700',N-1)))],[0,1,0]);
  for(const m of Object.values(measured)) assert(m.points.every(([,idle,trip])=>idle>=0&&trip>=idle)&&m.most<=m.points.at(-1)[0]);
});
