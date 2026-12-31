import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtempSync,rmSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';

test('admitted expert lists reach the right helpers and their products the right jobs',t=>{
  const win=process.platform==='win32',compiler=process.env.CXX||(win?'cl.exe':'c++');
  if(spawnSync(compiler,[win?'/?':'--version'],{windowsHide:true}).error?.code==='ENOENT')
    return t.skip('Needs a C++17 compiler');
  const cwd=mkdtempSync(join(tmpdir(),'moenet-place-'));
  t.after(()=>rmSync(cwd,{recursive:true,force:true}));
  writeFileSync(join(cwd,'test.cpp'),`
#include "host/expert-pool.hpp"
#include <map>
#undef NDEBUG
#include <cassert>
#include <random>
using namespace mnb;

template<class F> void fails(F f) {try {f();} catch(const std::runtime_error &) {return;} assert(false);}

// A helper that answers with id * 1000 + latent. It knows the ids only through its slots.
struct mnb_pool {
    std::map<int32_t,std::vector<uint32_t>> ids;
    std::vector<float> out;
    bool busy=false;
    int calls=0,fail=0;
};
static int start(mnb_pool *p,int32_t block,const mnb_pool_job *jobs,uint32_t n,const float *x) {
    assert(!p->busy && n);
    if(p->fail) return -1;
    p->busy=true; p->calls++; p->out.clear();
    for(uint32_t i=0;i<n;i++) for(int k=0;k<2;k++) p->out.push_back(float(p->ids.at(block).at(jobs[i].slot)*1000)+x[jobs[i].row*2+k]);
    return 0;
}
static int finish(mnb_pool *p,const float **y,mnb_pool_times *) {assert(p->busy); p->busy=false; *y=p->out.data(); return 0;}
static void destroy(mnb_pool *) {}
static const char *error(mnb_device *) {return "planned";}

static std::vector<Placed> read(const std::string &s,uint32_t experts=64) {std::istringstream in(s); return placement(in,experts);}

static void test_admission() {
    const std::string model(64,'a'),route(64,'b');
    const std::string owner="cuda/0000:ca:00.0",a="hip/0000:cc:00.0",b="sycl/0000:cf:00.0";
    const std::string header="model "+model+"\\nroute "+route+"\\n";
    const std::string prefix="moenet-expert-admission-v2 "+model+" "+route+" "+owner+" ";
    const std::string one="29 "+a+" 3,7,511\\n",two="29 "+b+" 2,9\\n",three="31 "+a+" 0,7\\n";
    const std::string first="29 "+a+" 3 3,7,511 dot-wave",second="29 "+b+" 2 2,9 matrix",third="31 "+a+" 2 0,7 dot-wave";
    const std::string list=header+one+two+three,admission=prefix+first+";"+second+";"+third;
    const auto bind=[&](const std::string &text,const std::string &grant) {
        std::istringstream in(text);
        return admitted_list(in,grant,owner,{29,31},512,model);
    };
    const auto placed=bind(list,admission);
    assert(placed.size()==3 && placed[0].backend=="hip" && placed[1].backend=="sycl");
    assert(placed[0].path=="dot-wave" && placed[1].path=="matrix" && placed[2].path==placed[0].path);
    assert(placed[0].pci==placed[2].pci && placed[1].pci!=placed[0].pci);
    const auto x=local_slots(placed,29,512),y=local_slots(placed,31,512);
    assert(x[0]==0 && x[2]==-1 && x[3]==-1 && x[7]==-1 && x[9]==-1 && x[511]==-1 && x[510]==506);
    assert(y[0]==-1 && y[2]==1 && y[3]==2 && y[7]==-1 && y[9]==7 && y[511]==509);
    assert(bind(header+two,prefix+second).size()==1);
    const auto change=[](std::string s,const std::string &before,const std::string &after) {
        const auto pos=s.find(before);
        assert(pos!=std::string::npos);
        return s.replace(pos,before.size(),after);
    };
    for(const auto &bad:std::vector<std::string>{
        change(admission,"-v2","-v1"),change(admission,model,route),change(admission,route,model),
        change(admission,owner,a),change(admission,b,a),change(admission," 3 3,"," 4 3,"),
        change(admission,"3,7,511","3,8,511"),change(admission,"matrix","dot"),change(admission,"matrix","fp4"),
        change(admission,"dot-wave","baseline"),prefix+first+";"+second,admission+";",admission+";"+third,
        prefix+second+";"+first+";"+third}) fails([&]{bind(list,bad);});
    // The launcher cannot authorize a duplicate expert, a foreign block, an
    // alias for the owner, or conflicting runtimes at the same helper PCI.
    for(const auto &edit:std::vector<std::pair<std::string,std::string>>{
        {"31 ","30 "},{"2,9","2,7"},{b,"sycl/0000:ca:00.0"},{b,"sycl/0000:cf:00.8"},
        {b,"sycl/0000:cc:00.0"},{model,std::string(64,'c')}})
        fails([&]{bind(change(list,edit.first,edit.second),change(admission,edit.first,edit.second));});
    fails([&]{bind(list+"32 "+b+" 7\\n",admission);});
    fails([&]{bind(header+one+two,admission);});
}

int main() {
    test_admission();
    const std::string a="mock/0000:cc:00.0",b="mock/0000:cf:00.0";
    const auto one=read("# comment\\n\\n29 "+a+" 1,5,63\\n");
    assert(one.size()==1 && one[0].block==29 && one[0].pci=="0000:cc:00.0" && one[0].ids==(std::vector<uint32_t>{1,5,63}));
    const auto s=local_slots(one,29,64);
    assert(s[0]==0 && s[1]==-1 && s[2]==1 && s[5]==-1 && s[62]==60 && s[63]==-1);
    assert(local_slots(one,30,64)[63]==63);
    for(const std::string &bad: std::vector<std::string>{"","29","29 "+a,"29 "+a+" 1,","29 "+a+" 5,1","29 "+a+" 1,1","29 "+a+" 64","29 "+a+" -1","29 "+a+" 1 2",
                          "x "+a+" 1","-3 "+a+" 1","29 other/0000:cc:00.0 1","29 mock 1","29 mock/cc 1","29 "+a+" 1\\n29 "+a+" 2","29 "+a+" 1,2\\n29 "+b+" 2"})
        fails([&]{read(bad);});

    Library lib("mock");
    assert(!lib);
    lib.pool_start_v1=start; lib.pool_finish_v1=finish; lib.pool_destroy_v1=destroy; lib.last_error=error;
    std::mt19937 random(7);
    for(int round=0;round<300;round++) {
        // Any split of 64 experts over the owner and two helpers, also nothing or everything on one side.
        std::vector<Placed> list;
        for(int32_t block: {29,31}) {
            std::vector<uint32_t> at[3];
            for(uint32_t id=0;id<64;id++) at[round%5==0?random()%2+1:round%5==1?(random()%20==0):random()%3].push_back(id);
            for(int h=1;h<3;h++) if(!at[h].empty()) list.push_back({block,"mock",(h==1?a:b).substr(5),at[h]});
        }
        if(list.empty()) continue;
        mnb_pool pools[2];
        Helpers h;
        for(int i=0;i<2;i++) {
            Helpers::Card c;
            c.lib=&lib; c.pool=&pools[i]; c.backend="mock"; c.pci=(i?b:a).substr(5);
            h.cards.push_back(std::move(c));
        }
        for(const auto &p: list) pools[p.pci==b.substr(5)].ids[p.block]=p.ids;
        h.used=4; h.latent=2;
        h.add(list,64);
        const auto calls=h.callbacks();
        for(const auto &k: h.blocks) {
            const uint32_t rows=1+random()%16;
            std::vector<int32_t> ids;
            std::vector<float> x;
            for(uint32_t r=0;r<rows;r++) {
                for(uint32_t i=0,v=random()%8;i<4;i++,v+=1+random()%18) ids.push_back(int32_t(v));
                x.push_back(float(r)); x.push_back(float(r)+.5f);
            }
            const auto slots=local_slots(list,k.first,64);
            const auto expected=std::count_if(ids.begin(),ids.end(),[&](int32_t id) {return slots[size_t(id)]<0;});
            const int n=calls.start(calls.context,k.first,rows,ids.data(),x.data());
            assert(n==expected);
            std::vector<int32_t> numbers(size_t(n)+1,-7);
            std::vector<float> y(size_t(n)*2+1,-7);
            if(n) assert(calls.finish(calls.context,numbers.data(),y.data())==n);
            assert(numbers.back()==-7 && y.back()==-7);
            std::vector<char> seen(ids.size(),0);
            for(int i=0;i<n;i++) {
                const auto j=size_t(numbers[size_t(i)]);
                assert(slots[size_t(ids[j])]<0 && !seen[j]); seen[j]=1;
                for(int c=0;c<2;c++) assert(y[size_t(i)*2+c]==float(ids[j]*1000)+x[j/4*2+c]);
            }
            // A batch that was started and never finished doesn't block the next one.
            calls.start(calls.context,k.first,rows,ids.data(),x.data());
            const int32_t wrong[4]={1,2,3,64};
            assert(calls.start(calls.context,k.first,1,wrong,x.data())==-1 && !h.error.empty());
            assert(calls.start(calls.context,30,1,ids.data(),x.data())==-1);
        }
        pools[0].fail=pools[1].fail=1;
        std::vector<int32_t> all(4);
        for(int i=0;i<4;i++) all[size_t(i)]=int32_t(list[0].ids[size_t(i)%list[0].ids.size()]);
        const float x[2]={0,0};
        assert(calls.start(calls.context,list[0].block,1,all.data(),x)==-1 && h.error.find("planned")!=std::string::npos);
    }
}
`);
  const backend=fileURLToPath(new URL('../runtime/backend',import.meta.url)),program=join(cwd,win?'test.exe':'test');
  const args=win?['/nologo','/std:c++17','/EHsc','/W4','/I'+backend,'test.cpp','/Fe:'+program]:
    ['-std=c++17','-O1','-Wall','-Wextra','-Werror','-I'+backend,'test.cpp','-o',program,'-ldl'];
  const built=spawnSync(compiler,args,{cwd,encoding:'utf8',windowsHide:true});
  assert.equal(built.status,0,built.stdout+built.stderr);
  const run=spawnSync(program,{cwd,encoding:'utf8',windowsHide:true});
  assert.equal(run.status,0,run.stdout+run.stderr);
});
