// Private per-process demand counters for the native Nano and Flash workers.
// Only completed batches enter the bounded queue. The consumer owns every
// histogram and discards the slot lists after aggregating them.
#pragma once
#include <algorithm>
#include <array>
#include <bitset>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstddef>
#include <deque>
#include <exception>
#include <filesystem>
#include <functional>
#include <locale>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace mnb {
// A negotiated Nano long warm-up starts at zero, seeks once and exercises
// the rollback window. The next position-zero frame starts the real prompt.
// Flash does its decoder warm-up locally, without segment frames.
class ExpertPhases {
    bool warming;
    int boundary;
public:
    ExpertPhases(bool long_warmup,int prompt):warming(long_warmup),boundary(prompt){}
    const char *next(bool first,int pos,int rows) {
        if(!first && !pos) warming=false;
        if(warming) return "warmup";
        if(!boundary || (pos<boundary && pos+rows>boundary)) return "inference";
        return pos>=boundary?"verify":"prefill";
    }
};

class ExpertStats {
    using clock=std::chrono::steady_clock;
    using count=uint64_t;
    static constexpr int experts=512,max_slots=16*10;
    static void check(bool ok) {if(!ok) throw std::runtime_error("invalid expert observation");}
    static std::string phase_name(const char *name) {
        check(name!=nullptr);
        const std::string p(name);
        check(p=="prefill" || p=="verify" || p=="inference" || p=="warmup");
        return p;
    }
    static std::string quote(const std::string &name) {
        std::string out="\"";
        for(unsigned char c:name) {
            if(c=='"' || c=='\\') out+='\\';
            out+=c<32 || c>126?'?':char(c);
        }
        return out+'"';
    }
    // Fixed-memory quantiles. Eight buckets per octave, in milliseconds.
    struct Times {
        std::array<count,256> bins{};
        double sum=0,low=0,high=0;
        count n=0;
        void add(double ms) {
            if(!n || ms<low) low=ms;
            high=std::max(high,ms);
            sum+=ms;
            ++n;
            int exponent=0;
            const double m=std::frexp(ms,&exponent);
            const int index=ms==0?0:(exponent+12)*8+int(m*16)-8;
            ++bins[size_t(std::clamp(index,0,255))];
        }
        double quantile(count pct) const {
            count left=(pct*n+99)/100;
            for(int i=0;i<255;i++) {
                if(left<=bins[size_t(i)]) return std::min(high,std::ldexp((9+i%8)/16.,i/8-12));
                left-=bins[size_t(i)];
            }
            return high;
        }
        void print(std::ostream &out) const {
            out<<"{\"sum\":"<<sum<<",\"mean\":"<<sum/double(n)<<",\"min\":"<<low<<",\"max\":"<<high
               <<",\"p50\":"<<quantile(50)<<",\"p95\":"<<quantile(95)<<"}";
        }
    };
    struct Route {
        int block,k;
        double ms,main_ms,overlap_ms;
        std::array<int32_t,max_slots> ids;
    };
    struct Batch {
        std::string phase;
        int rows=0,rollback=0;
        double decode_ms=0;
        std::vector<Route> routes;
    };
    struct Block {
        Times time,main_time,overlap_time;
        std::array<count,experts> activations{};
        // For any contiguous high-ID split at k, the sum over maxima
        // >= k gives exactly how many rows or batches would use a helper.
        // No row order or per-token routing list leaves the aggregator.
        std::array<count,experts> row_max{},batch_max{},batch_min{},presence{};
        count slots=0,distinct=0,helper_slots=0,helper_batches=0,helper_rows=0;
    };
    struct Pairs {
        // A packed lower triangle per observed block/phase, shared by all row widths.
        std::vector<count> hits=std::vector<count>(experts*(experts-1)/2);
        count total=0;
        static int slot(int lo,int hi) {return hi*(hi-1)/2+lo;}
        void add(int a,int b) {
            if(a>b) std::swap(a,b);
            ++hits[size_t(slot(a,b))];
            ++total;
        }
        void print(std::ostream &out) const {
            using Pair=std::tuple<count,int,int>;
            std::vector<Pair> top;
            for(int hi=1;hi<experts;hi++) for(int lo=0;lo<hi;lo++) {
                const auto n=hits[size_t(slot(lo,hi))];
                if(n) top.emplace_back(n,-lo,-hi);
            }
            const size_t length=std::min<size_t>(64,top.size());
            std::partial_sort(top.begin(),top.begin()+ptrdiff_t(length),top.end(),std::greater<Pair>());
            out<<"\"pairs\":"<<total<<",\"distinctPairs\":"<<top.size()<<",\"top\":[";
            for(size_t i=0;i<length;i++) {
                const auto [n,lo,hi]=top[i];
                out<<(i?",":"")<<"["<<-lo<<","<<-hi<<","<<n<<"]";
            }
            out<<"]";
        }
    };
    struct Service {Times time; count rollback=0;};
    std::map<std::pair<std::string,int>,Service> batches;
    std::map<std::tuple<int,std::string,int>,Block> blocks;
    std::map<std::pair<int,std::string>,Pairs> pairs;
    const std::filesystem::path target;
    const std::string metadata;
    const int moved,first;
    void aggregate(const Batch &b) {
        auto &service=batches[{b.phase,b.rows}];
        service.time.add(b.decode_ms);
        service.rollback+=count(b.rollback);
        for(const auto &r:b.routes) {
            auto &block=blocks[{r.block,b.phase,b.rows}];
            auto &co=pairs[{r.block,b.phase}];
            block.time.add(r.ms);
            if(r.main_ms>=0) {
                block.main_time.add(r.main_ms);
                block.overlap_time.add(r.overlap_ms);
            }
            std::bitset<experts> ids;
            int helper=0,batch_max=0,batch_min=experts;
            for(int t=0;t<b.rows;t++) {
                const int32_t *row=r.ids.data()+t*r.k;
                const int before=helper;
                int row_max=0;
                for(int i=0;i<r.k;i++) {
                    const auto e=size_t(row[i]);
                    ++block.activations[e];
                    row_max=std::max(row_max,int(row[i]));
                    batch_min=std::min(batch_min,int(row[i]));
                    if(!ids.test(e)) ++block.presence[e];
                    ids.set(e);
                    if(r.block==moved && row[i]>=first) ++helper;
                    for(int j=0;j<i;j++) co.add(row[j],row[i]);
                }
                ++block.row_max[size_t(row_max)];
                batch_max=std::max(batch_max,row_max);
                if(helper>before) ++block.helper_rows;
            }
            ++block.batch_max[size_t(batch_max)];
            ++block.batch_min[size_t(batch_min)];
            block.slots+=count(b.rows*r.k);
            block.distinct+=ids.count();
            block.helper_slots+=count(helper);
            if(helper) ++block.helper_batches;
        }
    }
    std::string snapshot() const {
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out.precision(12);
        out<<"{\"kind\":\"moenet-expert-stats-v1\","<<metadata<<",\"batches\":[";
        bool comma=false;
        for(const auto &[key,b]:batches) {
            out<<(comma?",":"")<<"{\"phase\":"<<quote(key.first)<<",\"rows\":"<<key.second
               <<",\"count\":"<<b.time.n<<",\"rolledBackRows\":"<<b.rollback<<",\"decodeMs\":";
            b.time.print(out);
            out<<"}";
            comma=true;
        }
        out<<"],\"blocks\":[";
        comma=false;
        for(const auto &[key,b]:blocks) {
            const auto &[id,phase,rows]=key;
            out<<(comma?",":"")<<"{\"block\":"<<id<<",\"phase\":"<<quote(phase)<<",\"rows\":"<<rows
               <<",\"count\":"<<b.time.n<<",\"selections\":"<<b.slots<<",\"distinctExpertSum\":"<<b.distinct
               <<",\"helperSelections\":"<<b.helper_slots<<",\"helperBatches\":"<<b.helper_batches
               <<",\"helperRows\":"<<b.helper_rows<<",\"routedMs\":";
            b.time.print(out);
            if(b.main_time.n) {
                check(b.main_time.n==b.time.n && b.overlap_time.n==b.time.n);
                out<<",\"mainMs\":";
                b.main_time.print(out);
                out<<",\"overlapMs\":";
                b.overlap_time.print(out);
            }
            const auto histogram=[&](const char *name,const std::array<count,experts> &values) {
                out<<",\""<<name<<"\":[";
                for(size_t i=0;i<values.size();i++) out<<(i?",":"")<<values[i];
                out<<"]";
            };
            histogram("activationCounts",b.activations);
            histogram("rowMaxCounts",b.row_max);
            histogram("batchMaxCounts",b.batch_max);
            histogram("batchMinCounts",b.batch_min);
            histogram("batchPresence",b.presence);
            out<<"}";
            comma=true;
        }
        out<<"],\"coactivations\":[";
        comma=false;
        for(const auto &[key,p]:pairs) {
            out<<(comma?",":"")<<"{\"block\":"<<key.first<<",\"phase\":"<<quote(key.second)<<",";
            p.print(out);
            out<<"}";
            comma=true;
        }
        out<<"]}\n";
        if(!out) throw std::runtime_error("expert profile serialization failed");
        return out.str();
    }
    void publish(bool probe=false) const {
        auto temp=target;
        temp+=".tmp";
        const auto text=probe?std::string{}:snapshot();
        std::FILE *file=nullptr;
#ifdef _WIN32
        _wfopen_s(&file,temp.c_str(),L"wbx");
#else
        file=std::fopen(temp.c_str(),"wbx");
#endif
        if(!file) throw std::runtime_error("cannot create private expert profile");
        try {
#ifndef _WIN32
            namespace fs=std::filesystem;
            fs::permissions(temp,fs::perms::owner_read|fs::perms::owner_write);
#endif
            const auto bytes=std::fwrite(text.data(),1,text.size(),file);
            const int closed=std::fclose(file);
            file=nullptr;
            if(bytes!=text.size() || closed) throw std::runtime_error("expert profile write failed");
            if(probe) check(std::filesystem::remove(temp));
            else std::filesystem::rename(temp,target);
        } catch(...) {
            if(file) std::fclose(file);
            std::error_code ec;
            std::filesystem::remove(temp,ec);
            throw;
        }
    }

    // Single producer. Only the worker thread touches the aggregate tables.
    Batch current;
    std::mutex lock;
    std::condition_variable changed;
    std::deque<Batch> queue;
    bool stop=false;
    count sent=0,requested=0,written=0;
    std::exception_ptr failure;
    std::thread writer;
    void consume() {
        using namespace std::chrono;
        count done=0;
        auto idle=clock::now(),periodic=idle;
        std::unique_lock<std::mutex> guard(lock);
        for(;;) {
            if(done>written && ((requested>written && done>=requested) || (stop && queue.empty()) ||
                               clock::now()>=periodic || (queue.empty() && clock::now()>=idle))) {
                guard.unlock();
                publish();
                guard.lock();
                written=done;
                changed.notify_all();
            }
            if(queue.empty()) {
                if(stop) return;
                if(done==written) changed.wait(guard);
                else changed.wait_until(guard,std::min(idle,periodic));
                continue;
            }
            Batch b=std::move(queue.front());
            queue.pop_front();
            changed.notify_all();
            guard.unlock();
            if(done==written) periodic=clock::now()+seconds(30);
            aggregate(b);
            idle=clock::now()+seconds(2);
            ++done;
            guard.lock();
        }
    }
public:
    ExpertStats(const std::string &file,const std::string &model,const std::string &backend,
                const std::string &arch,const std::string &path,int device,bool overlap,
                int moved_block=-1,int first_moved=0,int peer_device=-1):
        target(std::filesystem::u8path(file)),
        metadata("\"model\":"+quote(model)+",\"backend\":"+quote(backend)+",\"arch\":"+quote(arch)+
                 ",\"path\":"+quote(path)+",\"device\":"+std::to_string(device)+",\"overlap\":"+(overlap?"true":"false")+
                 (moved_block<0?"":",\"helper\":{\"block\":"+std::to_string(moved_block)+
                  ",\"firstExpert\":"+std::to_string(first_moved)+",\"device\":"+std::to_string(peer_device)+"}")),
        moved(moved_block),first(first_moved) {
        check(!file.empty() && device>=0 && (moved<0 || (moved<64 && first>0 && first<experts && peer_device>=0 && peer_device!=device)));
        if(std::filesystem::exists(target)) throw std::runtime_error("expert profile already exists");
        // Check the same exclusive create and cleanup path before reporting
        // worker readiness. No empty JSON snapshot is exposed to readers.
        publish(true);
        writer=std::thread([this] {
            try {consume();}
            catch(...) {
                std::lock_guard<std::mutex> guard(lock);
                failure=std::current_exception();
                changed.notify_all();
            }
        });
    }
    ~ExpertStats() {
        {
            std::lock_guard<std::mutex> guard(lock);
            stop=true;
            changed.notify_all();
        }
        writer.join();
    }
    void record(int block,int rows,int topK,const int32_t *ids,double elapsed_ms,const char *phase,
                double main_ms=-1,double overlap_ms=-1) {
        const auto p=phase_name(phase);
        check(block>=0 && block<64 && rows>0 && rows<=16 && topK>0 && topK<=10 && ids &&
              std::isfinite(elapsed_ms) && elapsed_ms>=0);
        check((main_ms==-1 && overlap_ms==-1) ||
              (std::isfinite(main_ms) && std::isfinite(overlap_ms) && overlap_ms>=0 &&
               overlap_ms<=main_ms && overlap_ms<=elapsed_ms));
        check(current.routes.empty() || (current.phase==p && current.rows==rows));
        for(const auto &r:current.routes) check(r.block!=block);
        for(int t=0;t<rows;t++) {
            std::bitset<experts> seen;
            for(int i=0;i<topK;i++) {
                const auto id=ids[t*topK+i];
                check(id>=0 && id<experts && !seen.test(size_t(id)));
                seen.set(size_t(id));
            }
        }
        current.phase=p;
        current.rows=rows;
        current.routes.emplace_back();
        auto &r=current.routes.back();
        r.block=block;
        r.k=topK;
        r.ms=elapsed_ms;
        r.main_ms=main_ms;
        r.overlap_ms=overlap_ms;
        std::copy_n(ids,topK*rows,r.ids.data());
    }
    void batch(int rows,double decode_ms,int rolled_back_rows,const char *phase) {
        const auto p=phase_name(phase);
        check(rows>0 && rows<=16 && std::isfinite(decode_ms) && decode_ms>=0 && rolled_back_rows>=0);
        check(current.routes.empty() || (current.phase==p && current.rows==rows));
        current.rows=rows;
        current.phase=p;
        current.rollback=rolled_back_rows;
        current.decode_ms=decode_ms;
        std::unique_lock<std::mutex> guard(lock);
        changed.wait(guard,[&]{return failure || queue.size()<32;});
        if(failure) std::rethrow_exception(failure);
        queue.push_back(std::move(current));
        current=Batch{};
        ++sent;
        changed.notify_all();
    }
    void flush() {
        std::unique_lock<std::mutex> guard(lock);
        requested=sent;
        changed.notify_all();
        changed.wait(guard,[&]{return failure || written>=requested;});
        if(failure) std::rethrow_exception(failure);
    }
};
} // namespace mnb
