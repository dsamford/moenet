// Private instrumentation for native segment workers. No route data goes
// through the coordinator pipe. Backend warm-up never arms the observer.
// A failed observation disarms the observer and never fails the decode. The
// next read then reports it.
#pragma once
#include "moenet_backend.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#if defined(MNB_OBSERVE_CUDA)
#define MNB_EVENT(name) cuda##name
#elif defined(MNB_OBSERVE_HIP)
#define MNB_EVENT(name) hip##name
#else
#error Select CUDA or HIP for expert observation
#endif

namespace mnb {
class ExpertObserver {
    using Event=MNB_EVENT(Event_t);
    using Queue=MNB_EVENT(Stream_t);
    struct Window {
        int32_t block;
        Event start=nullptr,stop=nullptr;
        Event origin=nullptr,main_start=nullptr,main_stop=nullptr;
        uint32_t rows=0;
        bool closed=false;
    };
    std::vector<Window> windows;
    size_t cursor=0,main_cursor=0;
    uint32_t width=0,limit=0;
    int32_t *slots=nullptr;
    bool active=false,timing=true;

    static void check(bool ok) {
        if(!ok) throw std::runtime_error("invalid or unavailable expert observation");
    }
    Window &current(int32_t block) {
        check(cursor<windows.size() && windows[cursor].block==block);
        return windows[cursor];
    }
    // The main branch may be submitted before or after the routed branch.
    Window &main_window(int32_t block) {
        check(main_cursor<windows.size() && windows[main_cursor].block==block);
        return windows[main_cursor];
    }
    template<class F> void guarded(F f) noexcept {
        if(!active) return;
        try {f();} catch(...) {active=false;}
    }
    // A decode that failed half way leaves its windows open. Every decode
    // passes the first routed block first, so start again there.
    void restart(int32_t block) {
        if(windows.empty() || block!=windows[0].block) return;
        for(auto &w:windows) {w.rows=0; w.closed=false;}
        cursor=main_cursor=0;
    }
    static float elapsed(Event a,Event b) {
        float value=0;
        check(MNB_EVENT(EventElapsedTime)(&value,a,b)==MNB_EVENT(Success) && std::isfinite(value) && value>=0);
        return value;
    }
public:
    ExpertObserver()=default;
    ExpertObserver(const ExpertObserver &)=delete;
    ExpertObserver &operator=(const ExpertObserver &)=delete;
    ~ExpertObserver() {
        for(auto &w:windows) {
            if(w.start) (void)MNB_EVENT(EventDestroy)(w.start);
            if(w.stop) (void)MNB_EVENT(EventDestroy)(w.stop);
            if(w.origin) (void)MNB_EVENT(EventDestroy)(w.origin);
            if(w.main_start) (void)MNB_EVENT(EventDestroy)(w.main_start);
            if(w.main_stop) (void)MNB_EVENT(EventDestroy)(w.main_stop);
        }
#if defined(MNB_OBSERVE_CUDA)
        if(slots) (void)cudaFreeHost(slots);
#else
        if(slots) (void)hipHostFree(slots);
#endif
    }
    size_t host_bytes() const {return windows.size()*width*limit*sizeof(int32_t);}
    void setup(const mnb_segment_desc &d,bool concurrent) {
        const char *file=std::getenv("MNB_EXPERT_FILE");
        if(!file || !*file) return;
        // Counting needs the ids only. Events are extra work for the GPU.
        const char *timed=std::getenv("MNB_EXPERT_TIMING");
        timing=!timed || std::strcmp(timed,"0");
        width=d.experts_used;
        limit=d.max_rows;
        for(uint32_t i=0;i<d.n_layers;++i) {
            if(d.layers[i].ffn!=MNB_FFN_ROUTED) continue;
            windows.push_back(Window{d.layers[i].block});
            if(!timing) continue;
            auto &w=windows.back();
            check(MNB_EVENT(EventCreate)(&w.start)==MNB_EVENT(Success));
            check(MNB_EVENT(EventCreate)(&w.stop)==MNB_EVENT(Success));
            if(concurrent) {
                check(MNB_EVENT(EventCreate)(&w.origin)==MNB_EVENT(Success));
                check(MNB_EVENT(EventCreate)(&w.main_start)==MNB_EVENT(Success));
                check(MNB_EVENT(EventCreate)(&w.main_stop)==MNB_EVENT(Success));
            }
        }
        if(windows.empty()) return;
        void *p=nullptr;
#if defined(MNB_OBSERVE_CUDA)
        check(cudaMallocHost(&p,host_bytes())==cudaSuccess);
#else
        check(hipHostMalloc(&p,host_bytes(),hipHostMallocDefault)==hipSuccess);
#endif
        slots=static_cast<int32_t *>(p);
    }
    // This event precedes the input dependency, so all timestamps have a
    // common, earlier origin on the same GPU even with a HIP split helper.
    void fork(int32_t block,Queue stream) {
        guarded([&]{
            if(!timing) return;
            restart(block);
            auto &w=main_window(block);
            check(w.origin && MNB_EVENT(EventRecord)(w.origin,stream)==MNB_EVENT(Success));
        });
    }
    void begin_main(int32_t block,Queue stream) {
        guarded([&]{
            if(!timing) return;
            auto &w=main_window(block);
            check(w.main_start && MNB_EVENT(EventRecord)(w.main_start,stream)==MNB_EVENT(Success));
        });
    }
    void end_main(int32_t block,Queue stream) {
        guarded([&]{
            if(!timing) return;
            auto &w=main_window(block);
            check(w.main_stop && MNB_EVENT(EventRecord)(w.main_stop,stream)==MNB_EVENT(Success));
            ++main_cursor;
        });
    }
    void begin(int32_t block,Queue stream) {
        guarded([&]{
            // With two timed streams fork() came first and has done this.
            if(!windows.empty() && !windows[0].origin) restart(block);
            auto &w=current(block);
            check(!w.rows && !w.closed);
            check(!timing || MNB_EVENT(EventRecord)(w.start,stream)==MNB_EVENT(Success));
        });
    }
    void routes(int32_t block,const int32_t *ids,uint32_t rows,Queue stream) {
        guarded([&]{
            auto &w=current(block);
            check(rows && rows<=limit && !w.rows);
            w.rows=rows;
            // Enqueue before grouped products can reuse ids. No host fence
            // here. The normal decode readback joins both streams first.
            check(MNB_EVENT(MemcpyAsync)(slots+cursor*limit*width,ids,
                size_t(rows)*width*sizeof(*ids),MNB_EVENT(MemcpyDeviceToHost),stream)==MNB_EVENT(Success));
        });
    }
    void end(int32_t block,Queue stream) {
        guarded([&]{
            auto &w=current(block);
            check(w.rows && (!timing || MNB_EVENT(EventRecord)(w.stop,stream)==MNB_EVENT(Success)));
            w.closed=true;
            ++cursor;
        });
    }
    int read(mnb_expert_sink_v2_fn sink,void *context) {
        if(!sink) {
            if(active || !slots) return -1;
            active=true;
            return 0;
        }
        if(!active || cursor!=windows.size()) return -1;
        for(size_t i=0;i<cursor;++i) {
            auto &w=windows[i];
            if(!w.closed || (w.origin && main_cursor!=cursor)) return -1;
            const float ms=timing?elapsed(w.start,w.stop):-1;
            float main_ms=-1,overlap_ms=-1;
            if(w.origin) {
                main_ms=elapsed(w.main_start,w.main_stop);
                const float a=elapsed(w.origin,w.start),b=elapsed(w.origin,w.main_start);
                const float intersection=std::min(a+ms,b+main_ms)-std::max(a,b);
                overlap_ms=std::clamp(intersection,0.0f,std::min(ms,main_ms));
            }
            if(sink(context,w.block,w.rows,width,slots+i*limit*width,ms,main_ms,overlap_ms)) return -1;
            w.closed=false;
            w.rows=0;
        }
        main_cursor=cursor=0;
        return 0;
    }
};
}
#undef MNB_EVENT

#define MNB_EXPERT_OBSERVER_EXPORT() \
extern "C" MNB_EXPORT int mnb_expert_read_v2(mnb_segment *s,mnb_expert_sink_v2_fn sink,void *context) { \
    return on(s,[&]{need(s->observer.read(sink,context)==0,"failed to read expert telemetry");}); \
}
