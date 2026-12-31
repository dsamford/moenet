import test from 'node:test';
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {mkdtempSync,rmSync,writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';

// Builds the exact host-side map and job checks used by the native SYCL
// library. Product parity and queue lifetime still need an Intel GPU.
test('SYCL expert placements verify compact slots and the exact returned jobs for both geometries',t=>{
  const win=process.platform==='win32',compiler=process.env.CXX||(win?'cl.exe':'c++');
  if(spawnSync(compiler,[win?'/?':'--version'],{windowsHide:true}).error?.code==='ENOENT')
    return t.skip('Needs a C++17 compiler');
  const cwd=mkdtempSync(join(tmpdir(),'moenet-sycl-pool-'));
  t.after(()=>rmSync(cwd,{recursive:true,force:true}));
  const include=fileURLToPath(new URL('../runtime/backend',import.meta.url));
  writeFileSync(join(cwd,'test.cpp'),`
#include "sycl/pool-protocol.hpp"
#include <algorithm>
#include <cassert>
using namespace msy::split;
template<class F> void rejects(F f) {try {f();assert(false);} catch(const std::runtime_error &) {}}
int main() {
    check_shape(768,4096,80,7.f);
    check_shape(1536,7168,160,7.f);
    rejects([]{check_shape(768,4096,161,7.f);});
    rejects([]{check_shape(769,4096,1,7.f);});
    rejects([]{check_shape(1536,7168,16,NAN);});
    const uint32_t good[3]={511,15,244}, bad[3]={15,15,511};
    check_selection(good,3,512);
    rejects([&]{check_selection(bad,3,512);});
    rejects([&]{check_selection(good,3,511);});
    int32_t slots[512];
    for(int limit=32;limit<512;limit+=32) {
        for(int i=0;i<512;i++) slots[i]=i<limit?i:-1;
        placement p(slots,512);
        assert(p.kept.size()==size_t(limit));
        for(int n: {1,4,5,8,16}) for(int start: {0,limit-5,502}) {
            std::vector<int32_t> ids, jobs;
            for(int j=0;j<10*n;j++) {
                ids.push_back(start+j%10);
                if(ids.back()>=limit) jobs.push_back(j);
            }
            // Several helpers can return disjoint groups out of order.
            std::reverse(jobs.begin(),jobs.end());
            const uint32_t count=uint32_t(jobs.size()),total=uint32_t(ids.size());
            p.check_results(ids.data(),total,jobs.data(),count);
            if(!count) continue;
            rejects([&]{p.check_results(ids.data(),total,jobs.data(),count-1);});
            jobs[0]=int32_t(total);
            rejects([&]{p.check_results(ids.data(),total,jobs.data(),count);});
            jobs[0]=jobs[1];
            rejects([&]{p.check_results(ids.data(),total,jobs.data(),count);});
        }
    }
    slots[0]=-2;
    rejects([&]{placement p(slots,512);});
    slots[0]=0; slots[1]=2;
    rejects([&]{placement p(slots,512);});
    const int32_t arbitrary[]={0,-1,-1,1,-1,2};
    const placement p(arbitrary,6);
    assert(p.kept==std::vector<uint32_t>({0,3,5}));
    const int32_t ids[]={0,4,2},wrong[]={1,0},right[]={2,1};
    rejects([&]{p.check_results(ids,3,wrong,2);});
    p.check_results(ids,3,right,2);
}`);
  const exe=join(cwd,win?'test.exe':'test');
  const flags=win?['/nologo','/std:c++17','/EHsc','/W4','/I'+include,'test.cpp']:
    ['-std=c++17','-Wall','-Wextra','-I'+include,'test.cpp','-o',exe];
  for(const [bin,args] of [[compiler,flags],[exe,[]]]) {
    const r=spawnSync(bin,args,{cwd,encoding:'utf8',windowsHide:true,timeout:60000});
    assert.ifError(r.error);
    assert.equal(r.status,0,r.stdout+r.stderr);
  }
});
