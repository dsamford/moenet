// Inference-side endpoint. Only the benchmark harness opens a local listener.
// Failure terminates this private server process: never continue with stale values.
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#else
#include <arpa/inet.h>
#include <cerrno>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>
#endif
#include "ggml.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <mutex>

namespace {
[[noreturn]] void fail(const char *msg) {
    std::fprintf(stderr, "moenet: %s\n", msg);
    std::fflush(stderr);
    std::_Exit(74);
}

#ifdef _WIN32
struct Link {
    SOCKET sock = INVALID_SOCKET;
    HANDLE pipe = INVALID_HANDLE_VALUE;
    HANDLE event = nullptr;
    // A long check can page in four cold segments before the first reply.
    const DWORD timeout = std::getenv("MOENET_LONG_CHECK") ? 600000 : 90000;
    uint32_t seq = 0;
    std::mutex mutex;

    int pipe_chunk(char *p, int length, bool writing) {
        // The link mutex permits one outstanding operation. Wait on a manual
        // reset event so a stalled coordinator cannot hang a graph forever.
        OVERLAPPED op{};
        op.hEvent = event;
        const BOOL done = writing ? WriteFile(pipe,p,DWORD(length),nullptr,&op)
                                  : ReadFile(pipe,p,DWORD(length),nullptr,&op);
        if (!done && (GetLastError()!=ERROR_IO_PENDING || WaitForSingleObject(event,timeout)!=WAIT_OBJECT_0))
            fail("coordinator pipe closed or timed out");
        DWORD transferred = 0;
        if (!GetOverlappedResult(pipe,&op,&transferred,FALSE)) fail("coordinator pipe I/O failed");
        return int(transferred);
    }

    void transfer(void *data, int length, bool writing) {
        char *p = static_cast<char *>(data);
        while (length > 0) {
            int n = pipe!=INVALID_HANDLE_VALUE ? pipe_chunk(p,length,writing)
                                               : (writing ? send(sock,p,length,0) : recv(sock,p,length,0));
            if (n <= 0) fail("expert channel closed or timed out");
            p += n;
            length -= n;
        }
    }

    Link() {
        auto key = std::getenv("MOENET_KEY");
        auto port = std::getenv("MOENET_PORT");
        auto path = std::getenv("MOENET_PIPE");
        if (!key || std::strlen(key)!=32) fail("bad coordinator key");
        if (std::getenv("MOENET_STRICT_GPU")) {
            constexpr char prefix[] = R"(\\.\pipe\moenet-)";
            constexpr size_t len = sizeof(prefix)-1;
            if (port || !path || std::strlen(path)!=len+32 || std::memcmp(path,prefix,len) ||
                std::strspn(path+len,"0123456789abcdef")!=32)
                fail("strict GPU requires a local coordinator pipe");
            pipe = CreateFileA(path,GENERIC_READ|GENERIC_WRITE,0,nullptr,OPEN_EXISTING,
                               FILE_FLAG_OVERLAPPED|SECURITY_SQOS_PRESENT|SECURITY_ANONYMOUS,nullptr);
            if (pipe==INVALID_HANDLE_VALUE) fail("coordinator pipe unavailable");
            event = CreateEventW(nullptr,TRUE,FALSE,nullptr);
            if (!event) fail("cannot create pipe event");
        } else {
            if (path || !port || std::atoi(port)<1 || std::atoi(port)>65535) fail("bad configuration");
            connect_loopback(std::atoi(port));
        }
        transfer(key,32,true);
    }

    ~Link() {
        if (event) CloseHandle(event);
        if (pipe!=INVALID_HANDLE_VALUE) CloseHandle(pipe);
    }

    void connect_loopback(int port) {
        WSADATA wsa;
        if (WSAStartup(MAKEWORD(2,2), &wsa)) fail("Winsock startup");
        sock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (sock == INVALID_SOCKET) fail("socket");
        BOOL yes = TRUE;
        if (setsockopt(sock,SOL_SOCKET,SO_RCVTIMEO,(const char *)&timeout,sizeof(timeout)) ||
            setsockopt(sock,SOL_SOCKET,SO_SNDTIMEO,(const char *)&timeout,sizeof(timeout)) ||
            setsockopt(sock,IPPROTO_TCP,TCP_NODELAY,(const char *)&yes,sizeof(yes))) fail("socket options");

        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        address.sin_port = htons((unsigned short)port);
        if (connect(sock, (sockaddr *)&address, sizeof(address))) fail("coordinator unavailable");
    }
};
#else
// A Unix socket takes the place of the named pipe. Its timeouts keep a stalled
// coordinator from hanging a graph forever.
struct Link {
    int sock=-1;
    uint32_t seq=0;
    std::mutex mutex;

    void transfer(void *data,int length,bool writing) {
        char *p=static_cast<char *>(data);
        while(length>0) {
            const ssize_t n=writing? ::send(sock,p,size_t(length),MSG_NOSIGNAL) : ::recv(sock,p,size_t(length),0);
            if(n<0 && errno==EINTR) continue;
            if(n<=0) fail("coordinator pipe closed or timed out");
            p+=n;
            length-=int(n);
        }
    }

    Link() {
        const char *key=std::getenv("MOENET_KEY"),*port=std::getenv("MOENET_PORT"),*path=std::getenv("MOENET_PIPE");
        if(!key || std::strlen(key)!=32) fail("bad coordinator key");
        if(std::getenv("MOENET_STRICT_GPU")) {
            constexpr char prefix[]="/moenet-";
            const char *name=path?std::strrchr(path,'/'):nullptr;
            if(port || !name || *path!='/' || std::strncmp(name,prefix,sizeof(prefix)-1) ||
               std::strlen(name)!=sizeof(prefix)-1+32 || std::strspn(name+sizeof(prefix)-1,"0123456789abcdef")!=32)
                fail("strict GPU requires a local coordinator pipe");
            sockaddr_un address{};
            address.sun_family=AF_UNIX;
            if(std::strlen(path)>=sizeof(address.sun_path)) fail("the path of the coordinator pipe is too long. Set a shorter TMPDIR");
            std::strcpy(address.sun_path,path);
            open(AF_UNIX,reinterpret_cast<sockaddr *>(&address),sizeof(address));
            // Another user could have created a socket of this name.
            ucred peer{};
            socklen_t size=sizeof(peer);
            if(getsockopt(sock,SOL_SOCKET,SO_PEERCRED,&peer,&size) || peer.uid!=getuid()) fail("coordinator pipe belongs to another user");
        } else {
            if(path || !port || std::atoi(port)<1 || std::atoi(port)>65535) fail("bad configuration");
            sockaddr_in address{};
            address.sin_family=AF_INET;
            address.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
            address.sin_port=htons(uint16_t(std::atoi(port)));
            open(AF_INET,reinterpret_cast<sockaddr *>(&address),sizeof(address));
            const int yes=1;
            if(setsockopt(sock,IPPROTO_TCP,TCP_NODELAY,&yes,sizeof(yes))) fail("socket options");
        }
        transfer(const_cast<char *>(key),32,true);
    }
    ~Link() {if(sock>=0) close(sock);}

    void open(int family,const sockaddr *address,socklen_t size) {
        // A long check can page in four cold segments before the first reply.
        const timeval timeout{std::getenv("MOENET_LONG_CHECK")?600:90,0};
        sock=socket(family,SOCK_STREAM|SOCK_CLOEXEC,0);
        if(sock<0 || setsockopt(sock,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof(timeout)) ||
           setsockopt(sock,SOL_SOCKET,SO_SNDTIMEO,&timeout,sizeof(timeout))) fail("socket options");
        if(connect(sock,address,size)) fail("coordinator pipe unavailable");
    }
};
#endif

void forward(ggml_tensor *dst, int ith, int, void *tag) {
    if (ith != 0) return;
    static Link link;
    std::lock_guard<std::mutex> lock(link.mutex);
    const uint32_t layer = (uint32_t)reinterpret_cast<uintptr_t>(tag);
    const auto rows = dst->ne[1];
    if (rows<1 || rows>64 || !ggml_is_contiguous(dst)) fail("unsupported microbatch");
    const uint32_t header[4] = {0x31454f4d, ++link.seq, layer, uint32_t(rows)};
    const int bytes = int(sizeof(header) + rows*(768+10+10)*4);
    std::vector<char> frame(bytes);
    std::memcpy(frame.data(),header,sizeof(header));
    size_t off=sizeof(header);
    for (int i=0;i<3;i++) {
        auto *s=dst->src[i];
        size_t size=4*(i==0 ? 768 : 10)*rows;
        if (s->type!=(i==1?GGML_TYPE_I32:GGML_TYPE_F32) || !ggml_is_contiguous(s) ||
            ggml_nbytes(s)!=size || !s->data) fail("source tensor format");
        std::memcpy(frame.data()+off,s->data,size);
        off+=size;
    }
    link.transfer(frame.data(),bytes,true);
    uint32_t reply[4];
    link.transfer(reply,sizeof(reply),false);
    if (std::memcmp(header,reply,sizeof(header))) fail("unmatched reply");
    link.transfer(dst->data,int(rows*768*4),false);
    for (int i=0;i<rows*768;i++) {
        if (!std::isfinite(static_cast<float *>(dst->data)[i])) fail("invalid expert output");
    }
}
} // namespace

#include "segment-bridge.inc"

bool moenet_enabled(int layer) {
    // Nano's separate MTP block follows the 40 trunk blocks. It belongs to
    // the local drafter even while all routed trunk blocks are offloaded.
#ifdef MOENET_FLASH
    // Trunk stages and the sidecar retain their own expert graphs. The
    // legacy Nano expert-only callback cannot consume Flash latent rows.
    (void)layer;
    return false;
#else
    if (layer==40) return false;
    auto mask=std::getenv("MOENET_MASK");
    if (!mask) return false;
    if (std::strlen(mask)!=40 || layer<0 || layer>=40) fail("unsupported model");
    return mask[layer]=='1';
#endif
}

bool moenet_verifying() {
    return std::getenv("MOENET_VERIFY")!=nullptr;
}

bool moenet_omitted(int layer) {
    if(moenet_worker()) return moenet_outside(layer);
    if (!std::getenv("MOENET_THIN")) return false;
    if (moenet_verifying()) fail("shadow audit requires a complete reference");
    return moenet_enabled(layer);
}

// Diagnostic builds of the graph keep the unmodified llama.cpp branch alive.
// Compare it to the worker on the exact same live inputs, then consume the
// worker result. Only numeric aggregates are logged. Never time these runs.
ggml_tensor *moenet_verify(ggml_context *ctx,int layer,ggml_tensor *remote,ggml_tensor *local) {
    ggml_tensor *args[]={remote,local};
    auto check=[](ggml_tensor *dst,int ith,int,void *tag) {
        if(ith) return;
        const float *a=static_cast<const float *>(dst->src[0]->data);
        const float *b=static_cast<const float *>(dst->src[1]->data);
        if (!ggml_is_contiguous(dst->src[1]) || dst->src[1]->type!=GGML_TYPE_F32 ||
            ggml_nelements(dst->src[0])!=ggml_nelements(dst->src[1])) fail("verification tensor layout");
        double worst=0;
        int bad=0;
        for(int64_t i=0;i<ggml_nelements(dst);i++) {
            const double diff=std::fabs(double(a[i])-b[i]);
            if (!std::isfinite(diff)) fail("non-finite verification comparison");
            if(diff>worst) worst=diff;
            if(diff>1e-4+1e-3*std::fabs(b[i])) ++bad;
        }
        std::memcpy(dst->data,a,ggml_nbytes(dst));
        std::fprintf(stderr,"moenet_verify %u %d %d %.10g\n",unsigned(reinterpret_cast<uintptr_t>(tag)),int(dst->ne[1]),bad,worst);
        std::fflush(stderr);
    };
    return ggml_custom_4d(ctx,GGML_TYPE_F32,768,remote->ne[1],1,1,args,2,check,1,
                          reinterpret_cast<void *>(uintptr_t(layer)));
}

ggml_tensor *moenet_build(ggml_context *ctx, int layer, ggml_tensor *x, ggml_tensor *ids, ggml_tensor *weights) {
    auto input=[&](ggml_tensor *t) {
        if (t->type!=GGML_TYPE_F32) t=ggml_cast(ctx,t,GGML_TYPE_F32);
        return ggml_is_contiguous(t)?t:ggml_cont(ctx,t);
    };
    ggml_tensor *args[]={input(x),ggml_is_contiguous(ids)?ids:ggml_cont(ctx,ids),input(weights)};
    return ggml_custom_4d(ctx,GGML_TYPE_F32,768,ids->ne[1],1,1,args,3,forward,1,
                          reinterpret_cast<void *>(uintptr_t(layer)));
}
