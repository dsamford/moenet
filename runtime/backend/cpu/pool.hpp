// Threads for the CPU reference where the compiler has no OpenMP.
#pragma once
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace mnb {
class Pool {
    std::mutex state,turn; // turn: one loop at a time
    std::condition_variable wake,done;
    std::vector<std::thread> workers;
    const std::function<void(int64_t)> *body=nullptr;
    std::atomic<int64_t> next{0};
    int64_t count=0,chunk=1;
    uint64_t round=0;
    size_t helpers=0,busy=0;
    static bool &inside() {static thread_local bool v=false; return v;}

    void work() {
        inside()=true;
        for(int64_t from;(from=next.fetch_add(chunk))<count;)
            for(int64_t i=from;i<std::min(count,from+chunk);i++) (*body)(i);
        inside()=false;
    }
    void serve(size_t number) {
        uint64_t seen=0;
        for(;;) {
            {
                std::unique_lock<std::mutex> lock(state);
                wake.wait(lock,[&]{return round!=seen;});
                seen=round;
                if(number>=helpers) continue;
            }
            work();
            std::lock_guard<std::mutex> lock(state);
            if(!--busy) done.notify_one();
        }
    }
public:
    std::atomic<int> threads{1};
    // Never destroyed: its threads wait until the process ends.
    static Pool &get() {static Pool *p=new Pool; return *p;}

    void run(int64_t n,const std::function<void(int64_t)> &f) {
        const int64_t wanted=std::min<int64_t>(threads,n);
        if(wanted<2 || inside()) {for(int64_t i=0;i<n;i++) f(i); return;}
        std::lock_guard<std::mutex> only(turn);
        {
            std::lock_guard<std::mutex> lock(state);
            // A new thread has seen no round and joins the one that starts below.
            while(workers.size()<size_t(wanted-1)) {
                const size_t number=workers.size();
                workers.emplace_back([this,number]{serve(number);});
            }
            body=&f; count=n; chunk=std::max<int64_t>(1,n/(wanted*4)); next=0;
            helpers=busy=size_t(wanted-1);
            ++round;
        }
        wake.notify_all();
        work();
        std::unique_lock<std::mutex> lock(state);
        done.wait(lock,[&]{return !busy;});
    }
};
struct Each {
    int64_t n;
    template<class F> void operator=(const F &f) const {Pool::get().run(n,f);}
};
} // namespace mnb
