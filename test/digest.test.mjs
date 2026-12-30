import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {spawnSync} from 'node:child_process';
import {mkdtempSync,rmSync,writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';

const root=fileURLToPath(new URL('..',import.meta.url)),win=process.platform==='win32';

test('output rows hashed on the side thread keep their order and their digests',t=>{
  const compiler=process.env.CXX||(win?'cl.exe':'c++');
  if(spawnSync(compiler,[win?'/?':'--version'],{windowsHide:true}).error?.code==='ENOENT')
    return t.skip('Needs a C++20 compiler on PATH');
  const dir=mkdtempSync(join(tmpdir(),'moenet-digest-'));
  t.after(()=>rmSync(dir,{recursive:true,force:true}));
  writeFileSync(join(dir,'test.cpp'),`
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <bcrypt.h>
#pragma comment(lib, "bcrypt.lib")
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>
using Clock=std::chrono::steady_clock;
double ms(Clock::time_point t) {return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
void require(bool ok,const char *msg) {if(!ok) throw std::runtime_error(msg);}
// A row that starts with -1 cannot be hashed.
template<class... Rest> long hash_or_fail(void *a,PUCHAR b,int c,PUCHAR data,Rest... rest) {
    float first;
    std::memcpy(&first,data,sizeof(first));
    return first==-1?-1:BCryptHash(a,b,c,data,rest...);
}
#define BCryptHash hash_or_fail
#include "digest.hpp"
int main() {
    Digests digests;
    double total=-1;
    if(!digests.take(total).empty() || total!=0) return 2;
    // More rows than the queue holds, one buffer overwritten each time.
    std::vector<float> scores(4096);
    for(int request=0;request<3;++request) {
        for(int row=0;row<50+request;++row) {
            for(size_t i=0;i<scores.size();++i) scores[i]=float(1000*request+row)+float(i)/4096;
            digests.add(scores.data(),int(scores.size()));
        }
        const auto all=digests.take(total);
        if(!(total>0)) return 3;
        for(const auto &x:all) std::printf("%d %s\\n",request,x.c_str());
    }
    // A failure ends the run at the latest when the hashes are collected, and
    // a producer that is still adding rows hears of it too.
    const auto fails=[](auto f) {try {f();} catch(const std::runtime_error &) {return true;} return false;};
    scores[0]=-1;
    digests.add(scores.data(),int(scores.size()));
    if(!fails([&]{digests.take(total);})) return 4;
    if(!fails([&]{for(int i=0;i<1000;++i) digests.add(scores.data(),int(scores.size()));})) return 5;
    if(!fails([&]{digests.take(total);})) return 6;
    scores[0]=1;
    digests.add(scores.data(),int(scores.size()));
    if(digests.take(total).size()!=1) return 7;
    digests.add(scores.data(),int(scores.size())); // left behind on purpose
}
`);
  const exe=join(dir,win?'test.exe':'test'),include=join(root,'runtime/wan'),shim=join(root,'tools/pipeline-lab/shim');
  const built=spawnSync(compiler,win?['/nologo','/std:c++20','/EHsc','/I'+include,join(dir,'test.cpp'),'/Fe:'+exe,'/Fo:'+join(dir,'test.obj')]:
    ['-std=c++20','-O2','-pthread',...(process.env.DIGEST_CXXFLAGS?.split(' ')??[]),'-I'+shim,'-I'+include,join(dir,'test.cpp'),'-o',exe],{encoding:'utf8',windowsHide:true});
  assert.equal(built.status,0,built.stdout+built.stderr);
  const out=spawnSync(exe,[],{encoding:'utf8',windowsHide:true});
  assert.equal(out.status,0,out.stderr);
  const expected=[];
  for(let request=0;request<3;request++) for(let row=0;row<50+request;row++)
    expected.push(request+' '+createHash('sha256').update(Float32Array.from({length:4096},(_,i)=>Math.fround(1000*request+row+Math.fround(i/4096)))).digest('hex'));
  assert.deepEqual(out.stdout.trim().split(/\r?\n/),expected);
});
