// Private instrumentation for native segment workers. No route data goes
// through the coordinator pipe. Backend warm-up never arms the observer.
#pragma once
#include "moenet_backend.h"
#include <cstdlib>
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
        uint32_t rows=0;
        bool closed=false;
    };
    std::vector<Window> windows;
    size_t cursor=0;
    uint32_t width=0,limit=0;
    int32_t *slots=nullptr;
    bool active=false;

    static void check(bool ok) {
        if(!ok) throw std::runtime_error("invalid or unavailable expert observation");
    }
    Window &current(int32_t block) {
        check(cursor<windows.size() && windows[cursor].block==block);
        return windows[cursor];
    }
public:
    ExpertObserver()=default;
    ExpertObserver(const ExpertObserver &)=delete;
    ExpertObserver &operator=(const ExpertObserver &)=delete;
    ~ExpertObserver() {
        for(auto &w:windows) {
            if(w.start) (void)MNB_EVENT(EventDestroy)(w.start);
            if(w.stop) (void)MNB_EVENT(EventDestroy)(w.stop);
        }
#if defined(MNB_OBSERVE_CUDA)
        if(slots) (void)cudaFreeHost(slots);
#else
        if(slots) (void)hipHostFree(slots);
#endif
    }
    size_t host_bytes() const {return windows.size()*width*limit*sizeof(int32_t);}
    void setup(const mnb_segment_desc &d) {
        const char *file=std::getenv("MNB_EXPERT_FILE");
        if(!file || !*file) return;
        width=d.experts_used;
        limit=d.max_rows;
        for(uint32_t i=0;i<d.n_layers;++i) {
            if(d.layers[i].ffn!=MNB_FFN_ROUTED) continue;
            windows.push_back(Window{d.layers[i].block});
            auto &w=windows.back();
            check(MNB_EVENT(EventCreate)(&w.start)==MNB_EVENT(Success));
            check(MNB_EVENT(EventCreate)(&w.stop)==MNB_EVENT(Success));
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
    void begin(int32_t block,Queue stream) {
        if(!active) return;
        auto &w=current(block);
        check(!w.rows && !w.closed);
        check(MNB_EVENT(EventRecord)(w.start,stream)==MNB_EVENT(Success));
    }
    void routes(int32_t block,const int32_t *ids,uint32_t rows,Queue stream) {
        if(!active) return;
        auto &w=current(block);
        check(rows && rows<=limit && !w.rows);
        w.rows=rows;
        // Enqueue before grouped products can reuse ids. No host fence
        // here. The normal decode readback joins both streams first.
        check(MNB_EVENT(MemcpyAsync)(slots+cursor*limit*width,ids,
            size_t(rows)*width*sizeof(*ids),MNB_EVENT(MemcpyDeviceToHost),stream)==MNB_EVENT(Success));
    }
    void end(int32_t block,Queue stream) {
        if(!active) return;
        auto &w=current(block);
        check(w.rows && MNB_EVENT(EventRecord)(w.stop,stream)==MNB_EVENT(Success));
        w.closed=true;
        ++cursor;
    }
    int read(mnb_expert_sink_v1_fn sink,void *context) {
        if(!sink) {
            if(active || !slots) return -1;
            active=true;
            return 0;
        }
        if(!active || cursor!=windows.size()) return -1;
        for(size_t i=0;i<cursor;++i) {
            auto &w=windows[i];
            float ms=0;
            if(!w.closed || MNB_EVENT(EventElapsedTime)(&ms,w.start,w.stop)!=MNB_EVENT(Success) ||
               sink(context,w.block,w.rows,width,slots+i*limit*width,ms)) return -1;
            w.closed=false;
            w.rows=0;
        }
        cursor=0;
        return 0;
    }
};
}
#undef MNB_EVENT

#define MNB_EXPERT_OBSERVER_EXPORT() \
extern "C" MNB_EXPORT int mnb_expert_read_v1(mnb_segment *s,mnb_expert_sink_v1_fn sink,void *context) { \
    return s?s->observer.read(sink,context):-1; \
}
