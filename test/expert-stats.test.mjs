import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdirSync,mkdtempSync,readFileSync,readdirSync,rmSync,statSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {readSampleFile} from '../tools/expert-place.mjs';
import {summarizeProfile} from '../tools/expert-profile.mjs';

const win=process.platform==='win32';
// Compiles a program against the recorder. Skips the test without a compiler.
function probe(t,source) {
  const compiler=process.env.CXX||(win?'cl.exe':'c++');
  if(spawnSync(compiler,[win?'/?':'--version'],{windowsHide:true}).error?.code==='ENOENT')
    return {skipped:t.skip('Needs a C++17 compiler')};
  const root=fileURLToPath(new URL('../',import.meta.url)),include=join(root,'runtime/backend/host');
  const dir=win?join(root,'.cache'):tmpdir();
  if(win) mkdirSync(dir,{recursive:true});
  const cwd=mkdtempSync(join(dir,'expert-stats-'));
  t.after(()=>rmSync(cwd,{recursive:true,force:true}));
  writeFileSync(join(cwd,'probe.cpp'),source);
  const exe=join(cwd,win?'probe.exe':'probe');
  const build=spawnSync(compiler,win?['/nologo','/std:c++17','/W4','/WX','/EHsc','/I'+include,'probe.cpp','/Fe:probe.exe']:
    ['-std=c++17','-Wall','-Wextra','-Wshadow','-Werror','-pthread','-I'+include,'probe.cpp','-o',exe],
    {cwd,encoding:'utf8',windowsHide:true,timeout:90000});
  assert.equal(build.status,0,build.stdout+build.stderr);
  return {cwd,read:f=>readFileSync(join(cwd,f),'utf8'),run() {
    const result=spawnSync(exe,[],{cwd,encoding:'utf8',windowsHide:true,timeout:60000});
    assert.equal(result.status,0,result.stdout+result.stderr);
    return result;
  }};
}

test('private expert profile counts same-row pairs, occupancy, timing and split jobs without exposing traces',t=>{
  const {run,cwd}=probe(t,String.raw`
#include "expert-stats.hpp"
#include <cassert>
#include <fstream>
#include <iterator>
#include <limits>
using mnb::ExpertStats;
std::string content(const std::string &file) {
    std::ifstream in(file,std::ios::binary);
    return {std::istreambuf_iterator<char>(in),{}};
}
bool shows(const std::string &file,const char *what) {return content(file).find(what)!=std::string::npos;}
template<class F> void fails(F f) {
    try {f();assert(false);} catch(const std::runtime_error &) {}
}
int main() {
    mnb::ExpertPhases phases(true,16384);
    assert(std::string(phases.next(true,0,16))=="warmup");
    assert(std::string(phases.next(false,16368,16))=="warmup");
    assert(std::string(phases.next(false,16384,8))=="warmup");
    assert(std::string(phases.next(false,16385,8))=="warmup");
    assert(std::string(phases.next(false,0,16))=="prefill");
    assert(std::string(phases.next(false,16380,8))=="inference");
    assert(std::string(phases.next(false,16384,5))=="verify");
    assert(std::string(phases.next(false,0,16))=="prefill");
    mnb::ExpertPhases unknown(false,0);
    assert(std::string(unknown.next(true,0,8))=="inference");
    const int32_t rows[]={511,0,1,2,3,4,5,6,7,8, 9,10,11,12,13,14,15,16,17,18};
    {
        ExpertStats s("flash.json","flash","hip","gfx1201","matrix",0,true,3,320,1);
        s.flush();
        assert(!std::filesystem::exists("flash.json"));
        fails([&]{s.record(3,2,10,nullptr,0.5,"prefill");});
        fails([&]{s.record(3,2,10,rows,-0.5,"prefill");});
        fails([&]{s.record(3,2,10,rows,0.5,"bad");});
        const int32_t bad[]={0,512,2,2};
        fails([&]{s.record(3,1,2,bad,0.5,"prefill");});
        fails([&]{s.record(3,1,2,bad+2,0.5,"prefill");});
        fails([&]{s.batch(2,std::numeric_limits<double>::quiet_NaN(),0,"verify");});
        fails([&]{s.record(3,2,10,rows,0.5,"prefill",0.25,0.3);});
        fails([&]{s.record(3,2,10,rows,0.5,"prefill",0.75,0.6);});
        fails([&]{s.record(3,2,10,rows,0.5,"prefill",-1,0.0);});
        s.record(3,2,10,rows,0.5,"prefill",0.25,0.125);
        fails([&]{s.batch(1,2.0,0,"prefill");});
        fails([&]{s.record(3,2,10,rows,0.2,"prefill");});
        s.record(4,2,10,rows,0.2,"prefill");
        s.batch(2,2.0,0,"prefill");
        s.flush();
        assert(std::filesystem::exists("flash.json"));
        for(int i=0;i<100;i++) {
            s.record(3,1,10,rows,0.125,"verify");
            s.batch(1,1.0,i%2,"verify");
            if(i%16==0) s.flush(); // batch() never waits, and the queue holds 32
        }
        s.record(3,2,10,rows,0.3,"verify");
        s.batch(2,1.3,0,"verify");
    } // flush on clean shutdown, including queued batches
    fails([]{ExpertStats s("flash.json","nano","cuda","sm_120","matrix",0,false);});
    {
        ExpertStats s("nano.json","nano","cuda","sm_120","matrix",0,false);
        s.record(2,2,10,rows,0.25,"inference");
        s.batch(2,0.75,0,"inference");
        // The resident case must publish without closing the worker.
        for(int i=0;i<80 && !std::filesystem::exists("nano.json");i++)
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        assert(std::filesystem::exists("nano.json"));
    }
    fails([]{
        ExpertStats s("no-directory/profile.json","nano","cuda","sm_120","matrix",0,false);
        assert(false); // reject before native readiness
    });
    const auto one=[&](ExpertStats &s) {
        s.record(3,1,10,rows,0.125,"verify");
        s.batch(1,1.0,0,"verify");
    };
    {
        // The folder goes away during a session and comes back.
        std::filesystem::create_directory("gone");
        ExpertStats s("gone/profile.json","nano","cuda","sm_120","matrix",0,false);
        one(s);
        assert(s.flush());
        std::filesystem::remove_all("gone");
        for(int i=0;i<4;i++) {
            one(s);
            assert(!s.flush());
        }
        assert(!s.flush()); // tries again, although nothing new happened
        assert(!std::filesystem::exists("gone"));
        std::filesystem::create_directory("gone");
        assert(s.flush());
        assert(shows("gone/profile.json","\"complete\":true"));
    }
    {
        std::filesystem::create_directory("lost");
        ExpertStats s("lost/profile.json","nano","cuda","sm_120","matrix",0,false);
        one(s);
        std::filesystem::remove_all("lost");
    } // never comes back: ends without an exception and without waiting
    {
        ExpertStats s("stopped.json","nano","cuda","sm_120","matrix",0,false);
        one(s);
        one(s);
        s.flush();
        assert(shows("stopped.json","\"complete\":true"));
        s.abandon();
        one(s);
        s.flush();
        assert(shows("stopped.json","\"complete\":false"));
    }
    // Counting stops at any moment, also while the file is being written.
    for(int i=0;i<60;i++) {
        const auto file="race"+std::to_string(i)+".json";
        ExpertStats s(file,"nano","cuda","sm_120","matrix",0,false);
        one(s);
        std::thread writing([&]{s.flush();});
        std::this_thread::sleep_for(std::chrono::microseconds(i*40));
        s.abandon();
        s.flush();
        assert(shows(file,"\"complete\":false"));
        writing.join();
    }
    {
        // Batches that were left out are in the file as soon as flush() returns.
        ExpertStats s("burst.json","nano","cuda","sm_120","matrix",0,false);
        for(int i=0;i<10;i++) {
            for(int j=0;j<2000;j++) one(s);
            s.flush();
            std::filesystem::copy_file("burst.json","burst"+std::to_string(i)+".json");
        }
    }
    {
        // Counts alone: no times and no pairs.
        mnb::ExpertIdentity id{std::string(64,'a'),{{3,512,10},{6,0,0}}};
        const std::string weights(10000,'w');
        id.layers[0].add("a.weight",8,weights.data(),weights.size());
        auto other=id;
        std::string changed=weights;
        changed[5000]='x'; // the sample in the middle sees it
        other.layers[0]=mnb::ExpertIdentity::Layer{3,512,10};
        other.layers[0].add("a.weight",8,changed.data(),changed.size());
        assert(other.layers[0].fingerprint!=id.layers[0].fingerprint);
        fails([&]{ExpertStats("bad.json","nano","sycl","xe2","matrix",0,false,-1,0,-1,7,false,false,{"abc",{}});});
        ExpertStats s("counts.json","nano","sycl","xe2","matrix",0,false,-1,0,-1,7,false,false,id);
        s.record(3,2,10,rows,-1,"verify");
        s.batch(2,1.0,0,"verify",0);
        fails([&]{s.record(3,2,10,rows,-0.5,"verify");});
        fails([&]{s.record(3,2,10,rows,-1,"verify",0.5,0.1);});
    }
    {
        // Files of others stay, and two recorders can share a folder or even a name.
        const std::string foreign="somebody else's file";
        std::ofstream("shared.json.tmp")<<foreign;
        ExpertStats a("shared.json","nano","cuda","sm_120","matrix",0,false);
        ExpertStats b("shared.json","nano","cuda","sm_120","matrix",1,false);
        ExpertStats c("other.json","nano","cuda","sm_120","matrix",2,false);
        for(int i=0;i<20;i++) {
            for(auto *s:{&a,&b,&c}) one(*s);
            std::thread first([&]{a.flush();}),second([&]{b.flush();});
            c.flush();
            first.join();
            second.join();
        }
        a.flush();
        assert(content("shared.json.tmp")==foreign);
        for(const auto *file:{"shared.json","other.json"}) assert(shows(file,"\"count\":20,"));
        std::filesystem::remove("shared.json.tmp");
    }
    {
        // No pause between batches, as during a long answer. The file has to keep up.
        using clock=std::chrono::steady_clock;
        ExpertStats s("live.json","nano","cuda","sm_120","matrix",0,false);
        const auto start=clock::now();
        std::filesystem::file_time_type last{};
        int updates=0;
        while(clock::now()-start<std::chrono::milliseconds(5500)) {
            one(s);
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            std::error_code ec;
            const auto at=std::filesystem::last_write_time("live.json",ec);
            if(!ec && at!=last) {
                last=at;
                ++updates;
            }
        }
        assert(updates==2 || updates==3); // about every 2 s, although there never was a pause
    }
    {
        // Far faster than any model, so that some batches cannot be counted.
        ExpertStats s("flood.json","nano","cuda","sm_120","matrix",0,false);
        for(int i=0;i<200000;i++) one(s);
    }
}
`);
  if(!run) return;
  const result=run();
  const read=f=>JSON.parse(readFileSync(join(cwd,f+'.json'),'utf8'));
  const flash=read('flash'),nano=read('nano');
  const verified=name=>read(name).batches.find(b=>b.phase==='verify').count;
  assert.deepEqual([flash.complete,flash.droppedBatches],[true,0]);
  assert.deepEqual([verified('gone/profile'),read('gone/profile').complete],[5,true]);
  assert.deepEqual([verified('stopped'),read('stopped').complete,read('stopped').droppedBatches],[2,false,0]);
  for(let i=0;i<10;i++) {
    const burst=read('burst'+i);
    assert.equal(verified('burst'+i)+burst.droppedBatches,2000*(i+1));
    assert.equal(burst.complete,!burst.droppedBatches);
  }
  const counts=read('counts');
  assert.deepEqual([counts.pairs,counts.coactivations,flash.pairs],[false,[],true]);
  assert.deepEqual([counts.blocks[0].count,counts.blocks[0].selections,counts.blocks[0].routedMs],[1,20,undefined]);
  assert.equal(counts.totals[0].evaluatedRows,2);
  assert.deepEqual([counts.modelSha256,flash.modelSha256,flash.layers,counts.notCounted],['a'.repeat(64),null,[],['draft']]);
  assert.deepEqual(counts.layers.map(({fingerprint,...l})=>l),[{block:3,experts:512,topK:10,sharedExperts:1},{block:6,experts:0}]);
  assert.ok(counts.layers.every(l=>/^[0-9a-f]{16}$/.test(l.fingerprint)));
  assert.match(counts.runId,/^[0-9a-f]{32}$/);
  assert.notEqual(counts.runId,flash.runId);
  assert.ok(counts.startedAt>1e12&&counts.startedAt<=counts.updatedAt);
  const flood=read('flood');
  assert.equal(verified('flood')+flood.droppedBatches,200000);
  assert.equal(flood.complete,flood.droppedBatches===0);
  for(const [warning,n] of [['PROFILE_NOT_WRITTEN',2],['COUNTING_STOPPED',61],['BATCHES_DROPPED',[flood,read('burst')].filter(s=>s.droppedBatches).length]])
    assert.equal(result.stderr.split('MOENET_GPU_EXPERT_WARNING '+warning).length-1,n,result.stderr);
  assert.equal(flash.kind,'moenet-expert-stats-v1');
  assert.deepEqual(flash.helper,{block:3,firstExpert:320,device:1});
  assert.equal(flash.overlap,true);
  assert.equal(nano.overlap,false);
  assert.equal(nano.helper,undefined);
  assert.equal(flash.blocks.length,4);
  const concurrent=flash.blocks.find(b=>b.block===3&&b.phase==='prefill');
  assert.equal(concurrent.mainMs.mean,0.25);
  assert.equal(concurrent.overlapMs.mean,0.125);
  assert.equal(concurrent.rowMaxCounts[18],1);
  assert.equal(concurrent.rowMaxCounts[511],1);
  assert.equal(concurrent.batchMaxCounts[511],1);
  assert.equal(concurrent.batchMaxCounts[18],0);
  assert.equal(concurrent.batchMinCounts[0],1);
  assert.equal(concurrent.batchPresence[18],1);
  assert.equal(nano.blocks[0].overlapMs,undefined);
  for(const stats of [flash,nano]){
    for(const b of stats.blocks){
      assert.equal(b.activationCounts.length,512);
      assert.equal(b.rowMaxCounts.reduce((s,n)=>s+n),b.count*b.rows);
      assert.equal(b.batchMaxCounts.reduce((s,n)=>s+n),b.count);
      assert.equal(b.batchMinCounts.reduce((s,n)=>s+n),b.count);
      assert.equal(b.batchPresence.reduce((s,n)=>s+n),b.distinctExpertSum);
      assert.equal(b.activationCounts.reduce((a,v)=>a+v,0),b.selections);
      assert.equal(b.selections,b.rows*b.count*10);
      assert.equal(b.helperSelections,b.block===3?b.count:0);
      assert.equal(b.helperBatches,b.helperSelections);
      assert.equal(b.helperRows,b.helperSelections);
      assert.equal(b.distinctExpertSum,b.selections);
    }
    for(const c of stats.coactivations){
      assert.ok(c.top.length<=64);
      assert.ok(c.top.every(([a,b])=>a<b&&(b<=8||b===511&&a<=8||a>=9&&b<=18)));
    }
    assert.ok(!/token|prompt|trace|hostname|user|timestamp|\.json/i.test(JSON.stringify(stats).replaceAll('"promptTokens"','')));
  }
  const active=flash.batches.find(b=>b.phase==='verify'&&b.rows===1);
  assert.deepEqual([active.rolledBackRows,active.count,active.decodeMs.p50,active.decodeMs.p95],[50,100,1,1]);
  const verify=flash.coactivations.find(c=>c.phase==='verify');
  assert.equal(verify.pairs,102*45);
  assert.equal(verify.distinctPairs,90);
  assert.deepEqual(verify.top[0],[0,1,101]);
  assert.equal(verify.top.length,64);
  assert.ok(!readdirSync(cwd).some(n=>n.endsWith('.tmp')));
  if(!win)assert.equal(statSync(join(cwd,'nano.json')).mode&0o777,0o600);
});


// The probe plays streams with random rollbacks and writes down every row. Here the
// same rows are counted once more the simple way: the last row at a position stayed.
test('streams and totals keep evaluated, kept, rejected and undecided rows apart',t=>{
  const {run,read}=probe(t,String.raw`
#include "expert-stats.hpp"
#include <cassert>
#include <cstring>
#include <fstream>
#include <random>
using mnb::ExpertStats;
std::mt19937 rng(7);
int pick(int n) {return int(rng()%unsigned(n));}
struct Play {
    ExpertStats &s;
    std::ofstream log;
    mnb::ExpertPhases phases;
    bool first=true;
    int sent=0;
    Play(ExpertStats &stats,const char *file,int prompt,bool marks):s(stats),log(file),phases(false,prompt,marks) {}
    void rows(int pos,int n,int back,int prompt) {
        const char *phase=phases.next(first,pos,n);
        first=false;
        for(int block:{3,4}) {
            int32_t ids[160];
            for(int t=0;t<n;t++) {
                std::vector<int32_t> row;
                while(row.size()<10) {
                    const int e=pick(3)?pick(40):pick(512);
                    if(std::find(row.begin(),row.end(),e)==row.end()) row.push_back(e);
                }
                std::sort(row.begin(),row.end());
                std::copy(row.begin(),row.end(),ids+t*10);
                log<<"row "<<block<<" "<<pos+t;
                for(int e:row) log<<" "<<e;
                log<<"\n";
            }
            s.record(block,n,10,ids,0.5,phase);
        }
        s.batch(n,1.0,back,phase,pos,prompt);
        if(++sent%16==0) s.flush(); // the queue holds 32, and this is faster than a model
    }
    // Rollbacks reach at most 7 rows before the furthest position, over several batches.
    int text(int length,int target,int prompt) {
        int end=0,top=0;
        while(end<length) {const int n=std::min(16,length-end); rows(end,n,0,prompt); end+=n;}
        top=end;
        while(end<target) {
            const int back=pick(end-std::max(length,top-7)+1),n=1+pick(8);
            rows(end-back,n,back,prompt);
            end+=n-back;
            top=std::max(top,end);
        }
        // The stream ends below its furthest position, and the window still counts from there.
        rows(end-5,1,5,prompt);
        return end-4;
    }
};
int main() {
    {
        ExpertStats s("plain.json","nano","cuda","sm_120","matrix",0,false,-1,0,-1,7,false);
        Play p(s,"plain.log",50,false);
        for(int i=0;i<7;i++) {p.log<<"start 50\n"; p.text(50,200,50); s.flush();}
    }
    {
        ExpertStats s("marked.json","flash","hip","gfx1201","matrix",0,false,-1,0,-1,7,true);
        Play p(s,"marked.log",0,true);
        for(int length:{33,48}) {
            p.log<<"warmup\n";
            p.rows(0,16,0,0);
            const int prompt=length==48?41:length; // one batch across the prompt's end
            p.log<<"start "<<prompt<<"\n";
            p.phases.start(prompt);
            s.stream_start(prompt);
            const int end=p.text(length,150,prompt),last=end-pick(4);
            p.phases.end();
            s.stream_end(last);
            p.log<<"end "<<last<<"\n";
            s.flush();
        }
        // An impossible final position decides nothing.
        p.log<<"start 20\n";
        p.phases.start(20);
        s.stream_start(20);
        p.text(20,60,20);
        p.phases.end();
        s.stream_end(3);
    }
    {
        // EXS1 zero means that the request was cut. An end inside the
        // prompt is equally impossible, even within the rollback window.
        ExpertStats s("short.json","nano","cuda","sm_120","matrix",0,false,-1,0,-1,7,true);
        Play p(s,"short.log",0,true);
        for(int end:{0,1,5}) {
            p.phases.start(5);
            s.stream_start(5);
            p.rows(0,5,0,5);
            p.phases.end();
            s.stream_end(end);
            s.flush();
        }
    }
    {
        // The flood leaves batches out. They must show in the stream they belong to.
        ExpertStats s("gap.json","nano","cuda","sm_120","matrix",0,false,-1,0,-1,7,false);
        int32_t ids[]={0,1,2,3,4,5,6,7,8,9};
        for(int i=0;i<100000;i++) {s.record(3,1,10,ids,0.5,"inference"); s.batch(1,1.0,0,"inference",i);}
        s.flush();
        s.record(3,1,10,ids,0.5,"inference");
        s.batch(1,1.0,0,"inference",0);
        s.flush();
    }
}
`);
  if(!run) return;
  run();
  function expected(log) {
    const totals=new Map(),streams=[];
    let current,warming=false;
    const close=()=>{
      if(!current) return;
      const {rows,prompt,end}=current,top=Math.max(-1,...rows.map(r=>r.pos))+1,last=new Map();
      const tables=new Map();
      // A row stays unless a later batch starts at or before its position.
      for(const [i,r] of rows.entries()) {
        for(const key of last.keys()) if(key.startsWith(r.block+'/')&&+key.split('/')[1]>=r.pos) last.delete(key);
        last.set(r.block+'/'+r.pos,i);
      }
      const length=Math.max(...rows.filter((r,i)=>last.get(r.block+'/'+r.pos)===i).map(r=>r.pos))+1;
      const final=end>=top-7&&end<=length?end:undefined;
      for(const [i,{block,pos,ids}] of rows.entries()) {
        const key=block+'/'+(pos<prompt?'prefill':'verify');
        const kept=last.get(block+'/'+pos)===i&&(pos<top-7||(final!==undefined&&pos<final));
        const undecided=last.get(block+'/'+pos)===i&&pos>=top-7&&final===undefined;
        for(const table of [tables,totals]) {
          if(!table.has(key)) table.set(key,{evaluatedRows:0,keptRows:0,undecidedRows:0,evaluated:Array(512).fill(0),kept:Array(512).fill(0)});
          const e=table.get(key);
          e.evaluatedRows++;e.keptRows+=kept;e.undecidedRows+=undecided;
          for(const id of ids) {e.evaluated[id]++;e.kept[id]+=kept;}
        }
      }
      streams.push({tables,final:final??null,prompt});
      current=undefined;
    };
    for(const line of log.trim().split(/\r?\n/)) {
      const [what,...n]=line.split(' '),v=n.map(Number);
      if(what==='warmup') {close();warming=true;}
      if(what==='start') {close();warming=false;current={prompt:v[0],rows:[]};}
      if(what==='end') current.end=v[0];
      if(what==='row'&&!warming) current.rows.push({block:v[0],pos:v[1],ids:v.slice(2)});
    }
    close();
    return {totals,streams};
  }
  const plainly=list=>new Map(list.map(({block,phase,...rest})=>[block+'/'+phase,rest]));
  const sorted=map=>[...map].sort(([a],[b])=>a<b?-1:1);
  for(const name of ['plain','marked']) {
    const profile=JSON.parse(read(name+'.json')),want=expected(read(name+'.log'));
    assert.deepEqual(sorted(plainly(profile.totals)),sorted(want.totals),name);
    const kept=want.streams.slice(-5),offset=want.streams.length-kept.length;
    assert.equal(profile.streams.length,kept.length);
    for(const [i,s] of profile.streams.entries()) {
      assert.equal(s.stream,offset+i+1);
      assert.equal(s.promptTokens,kept[i].prompt);
      assert.equal(s.finalPosition,kept[i].final);
      assert.equal(s.open,name==='plain'&&i===kept.length-1);
      assert.equal(s.complete,true);
      assert.ok(s.startedAt<=s.updatedAt);
      assert.deepEqual(sorted(plainly(s.blocks)),sorted(kept[i].tables),name+' stream '+s.stream);
    }
    for(const e of [...profile.totals,...profile.streams.flatMap(s=>s.blocks)])
      for(const part of ['evaluated','kept']) assert.equal(e[part].reduce((a,b)=>a+b),10*e[part+'Rows']);
    const rejected=profile.totals.reduce((n,e)=>n+e.evaluatedRows-e.keptRows-e.undecidedRows,0);
    assert.ok(rejected>50,'the streams should contain rejected rows');
  }
  assert.equal(JSON.parse(read('marked.json')).streams.at(-1).finalPosition,null);
  const short=JSON.parse(read('short.json'));
  assert.deepEqual(short.streams.map(s=>s.finalPosition),[null,null,5]);
  for(const [i,s] of short.streams.entries()) {
    assert.equal(s.blocks.length,2);
    for(const b of s.blocks)
      assert.deepEqual([b.evaluatedRows,b.keptRows,b.undecidedRows],i===2?[5,5,0]:[5,0,5]);
  }
  const gap=JSON.parse(read('gap.json'));
  assert.ok(gap.droppedBatches>0);
  assert.deepEqual(gap.streams.map(s=>s.complete),[false,true]);
});

test('experts on a list count for the helper that holds them, and the sample tells when it is not whole',t=>{
  const {run,cwd,read}=probe(t,String.raw`
#include "expert-stats.hpp"
#include <cassert>
#include <cstdlib>
using mnb::ExpertStats;
template<class F> void fails(F f) {try {f();} catch(const std::runtime_error &) {return;} assert(false);}
int main() {
#ifdef _WIN32
    _putenv_s("MNB_EXPERT_ROWS","1");
#else
    setenv("MNB_EXPERT_ROWS","1",1);
#endif
    const mnb::ExpertIdentity known{std::string(64,'a'),{}};
    const std::vector<mnb::ExpertPlace> placed={{3,"hip",{5,500}},{3,"sycl",{7}},{4,"sycl",{0,1}}};
    const auto open=[&](const std::string &name) {return std::make_unique<ExpertStats>(name,"mistral-5-flash-mxfp4","hip","gfx1201","matrix",0,true,-1,0,-1,7,true,true,known,std::string(),placed);};
    int32_t rows[20]={0,1,2,3,4,5,6,7,8,9, 500,20,21,22,23,24,25,26,27,28};
    {
        auto s=open("whole.json");
        s->record(3,2,10,rows,-1,"warmup"); s->batch(2,1,0,"warmup",0);
        s->stream_start(2);
        s->record(3,2,10,rows,-1,"prefill"); s->record(5,2,10,rows,-1,"prefill"); s->batch(2,1,0,"prefill",0,2);
        s->record(3,1,10,rows+10,-1,"verify"); s->record(5,1,10,rows,-1,"verify"); s->batch(1,1,0,"verify",2,2);
        s->stream_end(3);
        fails([&]{open("whole.json");}); // never writes into another run's files
    }
    {
        std::fclose(std::fopen("taken.json.rows","wb"));
        fails([&]{open("taken.json");});
    }
    {
        auto s=open("stopped.json");
        s->stream_start(0);
        s->record(3,1,10,rows,-1,"inference"); s->batch(1,1,0,"inference",0);
        s->flush();
        s->abandon();
    }
    {
        // More than the queue holds: whatever was left out, the sample says so.
        auto s=open("dropped.json");
        s->stream_start(0);
        for(int i=0;i<20000;i++) {s->record(3,1,10,rows,-1,"inference"); s->batch(1,1,0,"inference",i);}
    }
    fails([&]{ExpertStats("x.json","m","hip","a","p",0,true,-1,0,-1,7,true,true,known,{},{{3,"hip",{5}},{3,"sycl",{5}}});});
    fails([&]{ExpertStats("x.json","m","hip","a","p",0,true,-1,0,-1,7,true,true,known,{},{{3,"hip",{512}}});});
    fails([&]{ExpertStats("x.json","m","hip","a","p",0,true,3,320,1,7,true,true,known,{},placed);});
}
`);
  if(!run) return;
  const {stderr}=run(),sample=name=>readSampleFile(join(cwd,name+'.rows')),p=JSON.parse(read('whole.json'));
  const {placed,blocks}=summarizeProfile(p);
  assert.deepEqual(placed.map(x=>[x.block,x.backend,x.experts]),[[3,'hip',[5,500]],[3,'sycl',[7]],[4,'sycl',[0,1]]]);
  const block=(id,phase)=>p.blocks.find(b=>b.block===id&&b.phase===phase);
  assert.deepEqual(block(3,'prefill').placed,[{selections:2,batches:1,rows:2},{selections:1,batches:1,rows:1}]);
  assert.deepEqual([block(3,'prefill').helperSelections,block(3,'prefill').helperBatches,block(3,'prefill').helperRows],[3,1,2]);
  assert.deepEqual(block(3,'verify').placed,[{selections:1,batches:1,rows:1},{selections:0,batches:0,rows:0}]);
  assert.deepEqual([block(5,'prefill').helperSelections,block(5,'prefill').placed],[0,undefined]);
  assert.deepEqual(blocks.find(b=>b.block===3&&b.phase==='prefill').devices.map(d=>[d.device,d.experts,d.selections]),[[0,509,17],['hip helper 1',2,2],['sycl helper 2',1,1]]);
  for(const change of [b=>b.placed[0].selections++,b=>b.placed.pop(),b=>delete b.placed]) {
    const wrong=structuredClone(p);
    change(wrong.blocks.find(b=>b.block===3));
    assert.throws(()=>summarizeProfile(wrong));
  }
  const s=sample('whole.json');
  assert.deepEqual([s.meta.runId,s.meta.modelSha256,s.streams],[p.runId,'a'.repeat(64),1]);
  assert.deepEqual(s.batches.map(b=>[b.block,b.phase,b.rows.length]),[[3,'prefill',2],[5,'prefill',2],[3,'verify',1],[5,'verify',1]]);
  assert.deepEqual(s.batches[2].rows,[[500,20,21,22,23,24,25,26,27,28]]);
  assert.throws(()=>sample('stopped.json'),/last record/);
  if(JSON.parse(read('dropped.json')).droppedBatches) assert.throws(()=>sample('dropped.json'),/missing|last record/);
  else assert.equal(sample('dropped.json').batches.length,20000);
  assert.match(stderr,/ROWS_INCOMPLETE/);
  if(!win) assert.equal(statSync(join(cwd,'whole.json.rows')).mode&0o777,0o600);
});
