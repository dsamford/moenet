#pragma once
// The few things that the decoder and its bridge need from the operating system.
// The Windows side holds the calls that were in decode.cpp and digest.hpp.
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bcrypt.h>
#pragma comment(lib, "bcrypt.lib")
#include <psapi.h>
#include <cstdlib>
#define MOENET_IMPORT __declspec(dllimport)
#else
#include <sys/resource.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#define MOENET_IMPORT
#endif
#include <cstddef>

namespace moenet_os {
#ifdef _WIN32
inline bool sha256(const void *data,size_t bytes,unsigned char (&digest)[32]) {
    return BCryptHash(BCRYPT_SHA256_ALG_HANDLE,nullptr,0,static_cast<PUCHAR>(const_cast<void *>(data)),ULONG(bytes),
                      digest,sizeof(digest))>=0;
}
// An empty value removes the variable.
inline bool set_env(const char *name,const char *value) {return _putenv_s(name,value)==0;}
// Bytes, or 0 if unknown.
inline size_t peak_memory() {
    PROCESS_MEMORY_COUNTERS stats{};
    return GetProcessMemoryInfo(GetCurrentProcess(),&stats,sizeof(stats))?stats.PeakWorkingSetSize:0;
}
#else
inline bool set_env(const char *name,const char *value) {
    return (*value?setenv(name,value,1):unsetenv(name))==0;
}
inline size_t peak_memory() {
    rusage use{};
    return getrusage(RUSAGE_SELF,&use)?0:size_t(use.ru_maxrss)*1024;
}
// FIPS 180-4. The decoder hashes whole score rows of about 1 MB, on a thread of its own.
inline bool sha256(const void *data,size_t bytes,unsigned char (&digest)[32]) {
    static constexpr uint32_t k[64]={
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
    uint32_t h[8]={0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    const auto rot=[](uint32_t x,int n){return (x>>n)|(x<<(32-n));};
    const auto block=[&](const unsigned char *p) {
        uint32_t w[64];
        for(int i=0;i<16;++i) w[i]=uint32_t(p[4*i])<<24|uint32_t(p[4*i+1])<<16|uint32_t(p[4*i+2])<<8|p[4*i+3];
        for(int i=16;i<64;++i) w[i]=w[i-16]+(rot(w[i-15],7)^rot(w[i-15],18)^(w[i-15]>>3))+w[i-7]+
            (rot(w[i-2],17)^rot(w[i-2],19)^(w[i-2]>>10));
        uint32_t s[8];
        std::memcpy(s,h,sizeof(s));
        for(int i=0;i<64;++i) {
            const uint32_t a=s[7]+(rot(s[4],6)^rot(s[4],11)^rot(s[4],25))+((s[4]&s[5])^(~s[4]&s[6]))+k[i]+w[i];
            const uint32_t b=(rot(s[0],2)^rot(s[0],13)^rot(s[0],22))+((s[0]&s[1])^(s[0]&s[2])^(s[1]&s[2]));
            for(int j=7;j;--j) s[j]=s[j-1];
            s[4]+=a;
            s[0]=a+b;
        }
        for(int i=0;i<8;++i) h[i]+=s[i];
    };
    const auto *p=static_cast<const unsigned char *>(data);
    size_t left=bytes;
    for(;left>=64;left-=64,p+=64) block(p);
    unsigned char last[128]={};
    if(left) std::memcpy(last,p,left);
    last[left]=0x80;
    const size_t end=left<56?64:128;
    for(int i=0;i<8;++i) last[end-1-i]=(unsigned char)(uint64_t(bytes)*8>>(8*i));
    for(size_t at=0;at<end;at+=64) block(last+at);
    for(int i=0;i<32;++i) digest[i]=(unsigned char)(h[i/4]>>(24-8*(i%4)));
    return true;
}
#endif
} // namespace moenet_os
