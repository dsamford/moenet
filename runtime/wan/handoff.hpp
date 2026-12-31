#pragma once
// The hand-off between two GPU workers on one Linux machine. Worker A copies a
// finished batch into shared memory and rings worker B, without a detour
// through their parent. The parent opens both descriptors, removes the file
// name at once and decides after both workers are ready. Without its start
// frame, or on Windows, everything stays on the pipes.
//   3 area, 4 bell: from the worker before      5 area, 6 bell: to the next one
// A bell is one end of a socket pair, so the death of either side shows up.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#ifdef __linux__
#include <atomic>
#include <cerrno>
#include <poll.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#endif

namespace moenet_native {
constexpr uint32_t handoff_magic=0x314f484d; // MHO1, for the area and the start frame
constexpr uint32_t handoff_receives=8,handoff_sends=16; // RDG3 and RDG4 flags: what this worker can do
constexpr uint32_t handoff_echo=4; // start frame: also show the parent every batch
constexpr uint32_t handoff_slots=4; // batches that can wait for the next worker

// Only for a next worker that has certainly closed its end. A stop of the whole site may cause
// that, so its caller can treat it differently from wrong data or a damaged area.
struct PeerEnded: std::runtime_error {using std::runtime_error::runtime_error;};

class Handoff {
public:
    // Called once before the ready frame. Returns the flags to announce. `first` is this
    // worker's first block, `next` that of the worker after it, 0 at the end of the model.
    uint32_t offer(int first,int next,size_t batch_bytes) {
#ifdef __linux__
        if(wanted("MOENET_HANDOFF_IN") && in.open(3,batch_bytes,0,uint32_t(first))) offered|=handoff_receives;
        if(wanted("MOENET_HANDOFF_OUT") && next && out.open(5,batch_bytes,uint32_t(first),uint32_t(next))) offered|=handoff_sends;
#else
        (void)first; (void)next; (void)batch_bytes;
#endif
        return offered;
    }
    // The start frame comes before the first batch, in place of its header.
    bool start(const uint32_t *h) {
        if(h[0]!=handoff_magic || started) return false;
        started=true;
        const uint32_t use=h[1]&(handoff_receives|handoff_sends);
        if(!use || use&~offered || h[1]&~(use|handoff_echo) || h[2] || h[3]) fail("invalid hand-off start");
        receiving=use&handoff_receives; sending=use&handoff_sends; echoing=h[1]&handoff_echo;
        return true;
    }
    bool receives() const {return receiving;}
    bool sends() const {return sending;}
    bool echoes() const {return echoing;}

    // `since` returns the milliseconds since this process was asked to stop, or -1. Without a stop
    // it waits for its neighbours as long as they live. The launcher kills a worker 5 seconds
    // after asking it to stop. So 3 seconds after that request, a neighbour that lives but no
    // longer reads or writes ends every wait with an error, and the counts can still be stored.
    void stops_when(long long (*since)()) {stopped_for=since;}

    // All stdin pipes close together. Forward EOF after the last note and
    // before flushing local counters, so the next worker can flush in parallel.
    void finish() {
#ifdef __linux__
        if(sending && ::shutdown(out.bell,SHUT_WR)<0 && errno!=ENOTCONN)
            fail("cannot close the hand-off to the next worker");
#endif
    }

#ifdef __linux__
    // Closing stdin can race the final stream mark arriving from the worker
    // before. Drain the notices in order and require EOF from both sources.
    // `stopped` ends the wait early, for a worker that was told to stop.
    template<class Stopped> bool header(uint32_t *h,Stopped stopped) {
        for(bool gone=false;;) {
            if((gone && parent_closed) || stopped()) return false;
            pollfd wait[2]={{gone?-1:in.bell,POLLIN,0},{parent_closed?-1:0,POLLIN,0}};
            // A signal just before poll() closes our stdin, which wakes it. Look again now and then
            // if stdin was closed already.
            if(poll(wait,2,parent_closed?100:-1)<0) {
                if(errno==EINTR) continue;
                fail("cannot wait for the worker before");
            }
            if(wait[0].revents) {
                const size_t n=receive(in.bell,&ring,sizeof(ring));
                // Only the parent ends a session. It also sees a dead worker.
                if(!n) {gone=true; continue;}
                if(n!=sizeof(ring)) fail("truncated hand-off notice");
                std::memcpy(h,ring.header,sizeof(ring.header));
                return true;
            }
            if(wait[1].revents) {
                char extra;
                if(std::fread(&extra,1,1,stdin)) fail("unexpected data beside the hand-off");
                if(std::ferror(stdin)) fail("cannot read the hand-off control pipe");
                parent_closed=true;
            }
        }
    }
    bool header(uint32_t *h) {return header(h,[] {return false;});}
    // Copies the batch that header() announced and checks every value. The slot
    // is free again on return, so the sender can never change a batch in use.
    void take(float *data,size_t count) {
        const uint32_t ticket=++in.count;
        Slot &slot=in.slot(ticket);
        const auto current=[&] {return slot.written.load(std::memory_order_acquire)==ticket &&
            !std::memcmp(slot.header,ring.header,sizeof(ring.header));};
        if(ring.ticket!=ticket || !current()) fail("stale or repeated hand-off");
        if(count*sizeof(float)>in.bytes) fail("hand-off exceeds its slot");
        const Copy copy=transfer(data,in.data(ticket),count);
        std::atomic_thread_fence(std::memory_order_acquire);
        if(!current()) fail("hand-off changed while it was read");
        if(copy.sum!=ring.sum) fail("damaged hand-off");
        if(!copy.finite) fail("nonfinite segment input");
        slot.taken.store(ticket,std::memory_order_release);
    }
    // Copies and checks one batch, then rings. `header` names the next worker's
    // first block, as its parent would.
    void give(const uint32_t *h,const float *data,size_t count) {
        if(count*sizeof(float)>out.bytes) fail("hand-off exceeds its slot");
        const uint32_t ticket=++out.count,before=ticket>handoff_slots?ticket-handoff_slots:0;
        const uint32_t earlier=before>handoff_slots?before-handoff_slots:0;
        Slot &slot=out.slot(ticket);
        const auto untouched=[&] {
            if(slot.written.load(std::memory_order_relaxed)!=before) fail("hand-off slot changed owner");
        };
        // Reuse a slot only after the next worker finished reading it.
        while(slot.taken.load(std::memory_order_acquire)!=before) {
            pollfd bell{out.bell,0,0};
            const bool late=overdue(),closed=poll(&bell,1,1)>0;
            const uint32_t taken=slot.taken.load(std::memory_order_acquire);
            if(taken!=before && taken!=earlier) fail("hand-off slot changed owner");
            untouched();
            if(!closed && !late) continue;
            // Wrong data counts more than the end of the next worker.
            for(size_t i=0;i<count;i++) {
                uint32_t bits;
                std::memcpy(&bits,data+i,sizeof(bits));
                if((bits&0x7f800000u)==0x7f800000u) fail("invalid segment output");
            }
            if(bell.revents&POLLHUP) throw PeerEnded("the next worker ended");
            fail(closed?"cannot wait for the next worker":"the next worker stopped reading");
        }
        untouched();
        Ring next{{h[0],h[1],out.to,h[3]},ticket,0};
        std::memcpy(slot.header,next.header,sizeof(next.header));
        const Copy copy=transfer(out.data(ticket),data,count);
        if(!copy.finite) fail("invalid segment output");
        next.sum=copy.sum;
        slot.written.store(ticket,std::memory_order_release);
        notify(next);
    }
    // Sends 16 bytes that belong between two batches, such as the mark of a stream. The
    // next worker gets them from header() at the same place in the order, without a slot.
    void note(const uint32_t *h) {notify({{h[0],h[1],h[2],h[3]},0,0});}

private:
    struct alignas(64) Slot {std::atomic<uint32_t> written,taken; uint32_t header[4];};
    struct Ring {uint32_t header[4],ticket,sum;};
    struct Copy {bool finite; uint32_t sum;};
    static_assert(sizeof(Slot)==64 && sizeof(Ring)==24 && std::atomic<uint32_t>::is_always_lock_free);

    // The parent writes magic, slots, bytes per slot and the first block of both
    // workers. Slot heads start at 64, batches at 4096.
    struct Area {
        uint8_t *base=nullptr;
        size_t bytes=0;
        uint32_t to=0,count=0;
        int bell=-1;
        bool open(int fd,size_t batch_bytes,uint32_t from,uint32_t next) {
            uint32_t h[5];
            struct stat file{},pipe{};
            if(fstat(fd,&file) || fstat(fd+1,&pipe) || !S_ISSOCK(pipe.st_mode) || file.st_size<4096) return unavailable();
            void *p=mmap(nullptr,size_t(file.st_size),PROT_READ|PROT_WRITE,MAP_SHARED|MAP_POPULATE,fd,0);
            if(p==MAP_FAILED) return unavailable();
            std::memcpy(h,p,sizeof(h));
            if(h[0]!=handoff_magic || h[1]!=handoff_slots || h[2]%4096 || h[2]<batch_bytes ||
               size_t(file.st_size)!=4096+size_t(h[1])*h[2]) fail("wrong hand-off area");
            if((from && h[3]!=from) || h[4]!=next) fail("hand-off to the wrong worker");
            base=static_cast<uint8_t *>(p); bytes=h[2]; to=next; bell=fd+1;
            return true;
        }
        static bool unavailable() {
            std::fprintf(stderr,"MOENET_GPU_HANDOFF unavailable\n");
            return false;
        }
        Slot &slot(uint32_t ticket) const {return reinterpret_cast<Slot *>(base+64)[ticket%handoff_slots];}
        float *data(uint32_t ticket) const {return reinterpret_cast<float *>(base+4096+(ticket%handoff_slots)*bytes);}
    } in,out;
    Ring ring{};
    bool parent_closed=false;

    void notify(const Ring &next) {
        for(size_t sent=0;sent<sizeof(next);) {
            const ssize_t n=::send(out.bell,reinterpret_cast<const char *>(&next)+sent,sizeof(next)-sent,MSG_NOSIGNAL|MSG_DONTWAIT);
            if(n>0) {sent+=size_t(n); continue;}
            if(n<0 && errno==EINTR) continue;
            if(n<0 && (errno==EAGAIN || errno==EWOULDBLOCK)) {
                if(overdue()) fail("the next worker stopped reading");
                pollfd bell{out.bell,POLLOUT,0};
                poll(&bell,1,100);
                continue;
            }
            if(n<0 && (errno==EPIPE || errno==ECONNRESET)) throw PeerEnded("the next worker ended");
            fail("cannot ring the next worker");
        }
    }
    // One pass copies, looks for a value that is not finite and adds up every
    // word, mixed with its position. Rows are multiples of 16 values.
    static Copy transfer(float *to,const float *from,size_t count) {
        typedef uint32_t words __attribute__((vector_size(16)));
        if(count%16) fail("invalid hand-off size");
        const words exponent={0x7f800000u,0x7f800000u,0x7f800000u,0x7f800000u};
        const words step={0x9e3779b0u,0x9e3779b0u,0x9e3779b0u,0x9e3779b0u};
        words bad[4]={},sum[4]={},key[4];
        for(uint32_t i=0;i<16;i++) key[i/4][i%4]=i*0x9e3779b9u;
        for(size_t i=0;i<count;i+=16) {
            words w[4];
            std::memcpy(w,from+i,sizeof(w));
            std::memcpy(to+i,w,sizeof(w));
            for(int k=0;k<4;k++) {
                bad[k]|=words((w[k]&exponent)==exponent);
                sum[k]+=w[k]^key[k];
                key[k]+=step;
            }
        }
        Copy result{true,0};
        for(int k=0;k<4;k++) for(int j=0;j<4;j++) {
            if(bad[k][j]) result.finite=false;
            result.sum=(result.sum<<5|result.sum>>27)^sum[k][j];
        }
        return result;
    }
    size_t receive(int fd,void *to,size_t bytes) {
        size_t got=0;
        while(got<bytes) {
            const ssize_t n=::recv(fd,static_cast<char *>(to)+got,bytes-got,MSG_DONTWAIT);
            if(n>0) {got+=size_t(n); continue;}
            if(n<0 && errno==EINTR) continue;
            if(n<0 && (errno==EAGAIN || errno==EWOULDBLOCK)) {
                if(overdue()) fail("the worker before stopped inside a notice");
                pollfd bell{fd,POLLIN,0};
                poll(&bell,1,100);
                continue;
            }
            break; // the other end closed
        }
        return got;
    }
    bool overdue() const {return stopped_for && stopped_for()>=3000;}
    static bool wanted(const char *name) {
        const char *value=std::getenv(name);
        if(!value) return false;
        if(std::string_view(value)!="1") fail("invalid hand-off request");
        return true;
    }
#else
    template<class Stopped> bool header(uint32_t *,Stopped) {return false;}
    bool header(uint32_t *) {return false;}
    void take(float *,size_t) {}
    void give(const uint32_t *,const float *,size_t) {}
    void note(const uint32_t *) {}

private:
#endif
    [[noreturn]] static void fail(const char *why) {throw std::runtime_error(why);}
    long long (*stopped_for)()=nullptr;
    uint32_t offered=0;
    bool started=false,receiving=false,sending=false,echoing=false;
};
} // namespace moenet_native
