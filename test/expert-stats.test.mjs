import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdirSync,mkdtempSync,readFileSync,readdirSync,rmSync,statSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';

test('private expert profile counts same-row pairs, occupancy, timing and split jobs without exposing traces',t=>{
  const win=process.platform==='win32',compiler=process.env.CXX||(win?'cl.exe':'c++');
  if(spawnSync(compiler,[win?'/?':'--version'],{windowsHide:true}).error?.code==='ENOENT')
    return t.skip('Needs a C++17 compiler');
  const root=fileURLToPath(new URL('../',import.meta.url)),include=join(root,'runtime/backend/host');
  const dir=win?join(root,'.cache'):tmpdir();
  if(win) mkdirSync(dir,{recursive:true});
  const cwd=mkdtempSync(join(dir,'expert-stats-'));
  t.after(()=>rmSync(cwd,{recursive:true,force:true}));
  writeFileSync(join(cwd,'probe.cpp'),String.raw`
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
        fails([&]{s.record(3,2,10,rows,-1.0,"prefill");});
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
        s.flush();
        std::filesystem::remove_all("gone");
        for(int i=0;i<4;i++) {
            one(s);
            s.flush();
        }
        s.flush(); // tries again, although nothing new happened
        assert(!std::filesystem::exists("gone"));
        std::filesystem::create_directory("gone");
        s.flush();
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
  const exe=join(cwd,win?'probe.exe':'probe');
  const build=spawnSync(compiler,win?['/nologo','/std:c++17','/W4','/WX','/EHsc','/I'+include,'probe.cpp','/Fe:probe.exe']:
    ['-std=c++17','-Wall','-Wextra','-Wshadow','-Werror','-pthread','-I'+include,'probe.cpp','-o',exe],
    {cwd,encoding:'utf8',windowsHide:true,timeout:90000});
  assert.equal(build.status,0,build.stdout+build.stderr);
  const result=spawnSync(exe,[],{cwd,encoding:'utf8',windowsHide:true,timeout:30000});
  assert.equal(result.status,0,result.stdout+result.stderr);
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
    assert.ok(!/token|prompt|trace|hostname|user|timestamp|\.json/i.test(JSON.stringify(stats)));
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
