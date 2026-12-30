import test from 'node:test';
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {mkdtempSync,rmSync,writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';

const include=fileURLToPath(new URL('../runtime/wan',import.meta.url)),win=process.platform==='win32';

test('the fast choice of the best token equals the plain loop on every kind of input',t=>{
  const compiler=process.env.CXX||(win?'cl.exe':'c++');
  if(spawnSync(compiler,[win?'/?':'--version'],{windowsHide:true}).error?.code==='ENOENT')
    return t.skip('Needs a C++20 compiler on PATH');
  const dir=mkdtempSync(join(tmpdir(),'moenet-best-'));
  t.after(()=>rmSync(dir,{recursive:true,force:true}));
  writeFileSync(join(dir,'test.cpp'),`
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>
#include "best-score.hpp"
long checks=0;
bool same(const std::vector<float> &x) {
    ++checks;
    const int a=best_score(x.data(),int(x.size())),b=best_score_plain(x.data(),int(x.size()));
    if(a!=b) std::printf("length %zu fast %d plain %d\\n",x.size(),a,b);
    return a==b;
}
int main() {
    std::mt19937 random(7);
    std::normal_distribution<float> usual(0,4);
    const float inf=std::numeric_limits<float>::infinity(),nan=std::numeric_limits<float>::quiet_NaN();
    const float tiny=std::numeric_limits<float>::denorm_min(),huge=std::numeric_limits<float>::max();
    const float planted[]={0.f,-0.f,tiny,-tiny,huge,-huge,inf,-inf,nan,-nan,std::numeric_limits<float>::signaling_NaN()};
    // Every length around the vector width, each special value at each place, alone and as a tie.
    for(int n=1;n<=70;++n) {
        std::vector<float> x(n);
        for(float base:{0.f,-0.f,-3.f,-huge,tiny}) {
            std::fill(x.begin(),x.end(),base);
            if(!same(x)) return 1;
            for(int i=0;i<n;++i) for(float v:planted) {
                x[i]=v;
                if(!same(x)) return 2;
                for(int j=i+1;j<n;j+=1+n/9) {const float old=x[j]; x[j]=v==0?-v:v; if(!same(x)) return 3; x[j]=old;}
                x[i]=base;
            }
        }
    }
    // Rows of the real size: ordinary, with many equal scores, any bits at all.
    std::vector<float> x(262144);
    for(int round=0;round<60;++round) {
        for(auto &v:x) v=round%3==1?std::round(usual(random)):usual(random);
        if(!same(x)) return 4;
        const int i=random()%x.size(),j=random()%x.size();
        x[i]=x[j]=100; if(!same(x)) return 5;
        x[random()%x.size()]=planted[round%11]; if(!same(x)) return 6;
    }
    for(int round=0;round<200000;++round) {
        std::vector<float> y(1+random()%40);
        for(auto &v:y) {uint32_t bits=random(); if(round%2) bits&=0xbfffffff; std::memcpy(&v,&bits,4);}
        if(!same(y)) return 7;
    }
    for(auto &v:x) v=usual(random);
    const auto time=[&](auto f) {
        const auto start=std::chrono::steady_clock::now();
        int sum=0;
        for(int i=0;i<200;++i) {x[i]+=.001f; sum+=f(x.data(),int(x.size()));}
        const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()/200;
        return sum?ms:-ms;
    };
    const double plain=time(best_score_plain),fast=time(best_score);
    std::printf("%ld plain %.3f ms fast %.3f ms\\n",checks,plain,fast);
}
`);
  const exe=join(dir,win?'test.exe':'test');
  const built=spawnSync(compiler,win?['/nologo','/std:c++20','/O2','/EHsc','/I'+include,join(dir,'test.cpp'),'/Fe:'+exe,'/Fo:'+join(dir,'test.obj')]:
    ['-std=c++20','-O2',...(process.env.BEST_CXXFLAGS?.split(' ')??[]),'-I'+include,join(dir,'test.cpp'),'-o',exe],{encoding:'utf8',windowsHide:true});
  assert.equal(built.status,0,built.stdout+built.stderr);
  const out=spawnSync(exe,[],{encoding:'utf8',windowsHide:true});
  assert.equal(out.status,0,out.stdout+out.stderr);
  assert.ok(Number(out.stdout.split(' ')[0])>200000);
  t.diagnostic('checks: '+out.stdout.trim());
});
