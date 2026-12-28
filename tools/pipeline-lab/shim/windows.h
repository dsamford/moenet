#include <algorithm>
// Lab only. The few Win32 calls used by decode.cpp and bridge.cpp, so the
// coordinator can run on Linux for parity tests. Never part of a release.
#pragma once
#include <arpa/inet.h>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <string>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#define __declspec(x)
#define MAKEWORD(a,b) ((a)|((b)<<8))
#define INVALID_SOCKET (-1)
using SOCKET=int;
using BOOL=int;
using DWORD=uint32_t;
using ULONG=uint32_t;
using PUCHAR=unsigned char *;
using HANDLE=void *;
constexpr int TRUE=1,FALSE=0;
struct WSADATA {};
inline int WSAStartup(int,WSADATA *) {return 0;}
inline int moenet_setsockopt(int fd,int level,int name,const char *value,size_t n) {
    if(level==SOL_SOCKET&&(name==SO_RCVTIMEO||name==SO_SNDTIMEO)) {
        const DWORD ms=*reinterpret_cast<const DWORD *>(value);
        timeval t{time_t(ms/1000),suseconds_t(ms%1000*1000)};
        return ::setsockopt(fd,level,name,&t,sizeof(t));
    }
    return ::setsockopt(fd,level,name,value,socklen_t(n));
}
#define setsockopt moenet_setsockopt
inline int _putenv_s(const char *name,const char *value) {
    return *value?setenv(name,value,1):unsetenv(name);
}

// A blocking Unix socket stands in for the overlapped named pipe.
static const HANDLE INVALID_HANDLE_VALUE=reinterpret_cast<HANDLE>(intptr_t(-1));
struct OVERLAPPED {HANDLE hEvent; ssize_t done;};
#define GENERIC_READ 0
#define GENERIC_WRITE 0
#define OPEN_EXISTING 0
#define FILE_FLAG_OVERLAPPED 0
#define SECURITY_SQOS_PRESENT 0
#define SECURITY_ANONYMOUS 0
#define ERROR_IO_PENDING 997
#define WAIT_OBJECT_0 0
inline int pipe_fd(HANDLE h) {return int(reinterpret_cast<intptr_t>(h));}
inline HANDLE CreateFileA(const char *path,int,int,void *,int,int,void *) {
    const std::string name=std::string("/tmp/")+(std::strrchr(path,'\\')+1);
    sockaddr_un a{};
    a.sun_family=AF_UNIX;
    std::strncpy(a.sun_path,name.c_str(),sizeof(a.sun_path)-1);
    const int fd=::socket(AF_UNIX,SOCK_STREAM,0);
    if(fd<0||::connect(fd,reinterpret_cast<sockaddr *>(&a),sizeof(a))) return INVALID_HANDLE_VALUE;
    return reinterpret_cast<HANDLE>(intptr_t(fd));
}
inline HANDLE CreateEventW(void *,BOOL,BOOL,void *) {return reinterpret_cast<HANDLE>(intptr_t(1));}
inline void CloseHandle(HANDLE h) {if(pipe_fd(h)>2) ::close(pipe_fd(h));}
inline BOOL WriteFile(HANDLE h,const void *p,DWORD n,void *,OVERLAPPED *o) {return (o->done=::write(pipe_fd(h),p,n))>0;}
inline BOOL ReadFile(HANDLE h,void *p,DWORD n,void *,OVERLAPPED *o) {return (o->done=::read(pipe_fd(h),p,n))>0;}
inline int GetLastError() {return errno;}
inline int WaitForSingleObject(HANDLE,DWORD) {return 1;}
inline BOOL GetOverlappedResult(HANDLE,OVERLAPPED *o,DWORD *n,BOOL) {*n=DWORD(o->done); return o->done>=0;}

struct PROCESS_MEMORY_COUNTERS {size_t PeakWorkingSetSize;};
inline HANDLE GetCurrentProcess() {return nullptr;}
inline BOOL GetProcessMemoryInfo(HANDLE,PROCESS_MEMORY_COUNTERS *c,size_t) {
    rusage u{};
    getrusage(RUSAGE_SELF,&u);
    c->PeakWorkingSetSize=size_t(u.ru_maxrss)*1024;
    return TRUE;
}

// SHA-256 for the logit digests, FIPS 180-4.
#define BCRYPT_SHA256_ALG_HANDLE nullptr
inline int BCryptHash(void *,void *,int,const unsigned char *data,ULONG n,unsigned char *out,size_t) {
    static const auto k=[] {
        struct {uint32_t v[64];} r{};
        int found=0;
        for(int p=2;found<64;p++) {
            bool prime=true;
            for(int d=2;d*d<=p;d++) if(p%d==0) prime=false;
            if(!prime) continue;
            long double x=__builtin_cbrtl((long double)p);
            r.v[found++]=uint32_t((x-(long double)uint64_t(x))*4294967296.0L);
        }
        return r;
    }();
    uint32_t h[8]={0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    const auto rot=[](uint32_t x,int c){return (x>>c)|(x<<(32-c));};
    const uint64_t total=((uint64_t(n)+8)/64+1)*64;
    for(uint64_t at=0;at<total;at+=64) {
        unsigned char b[64]={};
        if(at<n) std::memcpy(b,data+at,std::min<uint64_t>(64,n-at));
        if(n>=at&&n<at+64) b[n-at]=0x80;
        if(at+64==total) for(int i=0;i<8;i++) b[63-i]=(unsigned char)((uint64_t(n)*8)>>(8*i));
        uint32_t w[64];
        for(int i=0;i<16;i++) w[i]=uint32_t(b[4*i])<<24|uint32_t(b[4*i+1])<<16|uint32_t(b[4*i+2])<<8|b[4*i+3];
        for(int i=16;i<64;i++) w[i]=w[i-16]+(rot(w[i-15],7)^rot(w[i-15],18)^(w[i-15]>>3))+w[i-7]+
            (rot(w[i-2],17)^rot(w[i-2],19)^(w[i-2]>>10));
        uint32_t s[8];
        std::memcpy(s,h,sizeof(s));
        for(int i=0;i<64;i++) {
            const uint32_t a=s[7]+(rot(s[4],6)^rot(s[4],11)^rot(s[4],25))+((s[4]&s[5])^(~s[4]&s[6]))+k.v[i]+w[i];
            const uint32_t c=(rot(s[0],2)^rot(s[0],13)^rot(s[0],22))+((s[0]&s[1])^(s[0]&s[2])^(s[1]&s[2]));
            for(int j=7;j;j--) s[j]=s[j-1];
            s[4]+=a;
            s[0]=a+c;
        }
        for(int i=0;i<8;i++) h[i]+=s[i];
    }
    for(int i=0;i<32;i++) out[i]=(unsigned char)(h[i/4]>>(24-8*(i%4)));
    return 0;
}
