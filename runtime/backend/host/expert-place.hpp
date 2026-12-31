// Experiment, off by default: MOENET_EXPERT_PLACEMENT names a file that puts
// chosen experts of a block on other cards of this machine. The router, the
// logical expert numbers and the order of the final sum stay the same.
//   model SHA256                     what the list was made for. The launcher needs
//   route SHA256                     both, a standalone worker ignores them
//   block backend/pci id,id,...      one line per block and helper
//   # comment
// Everything a list leaves out stays with the owner of the block.
#pragma once
#include "library.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <fstream>
#include <memory>
#include <sstream>
#include <vector>

namespace mnb {
struct Placed {int32_t block; std::string backend,pci; std::vector<uint32_t> ids;};

struct MadeFor {std::string model,route;};

inline std::vector<Placed> placement(std::istream &in,uint32_t experts,MadeFor *made=nullptr) {
    const auto check=[](bool ok,const char *why) {if(!ok) throw std::runtime_error(std::string("expert placement: ")+why);};
    std::vector<Placed> list;
    std::string line;
    while(std::getline(in,line)) {
        if(line.empty() || line[0]=='#') continue;
        std::istringstream words(line);
        std::string block,where,ids,more;
        if(line.rfind("model ",0)==0 || line.rfind("route ",0)==0) {
            check(bool(words>>block>>where) && !(words>>more) && where.size()==64 && where.find_first_not_of("0123456789abcdef")==std::string::npos,"invalid SHA256");
            MadeFor ignored;
            auto &to=block=="model"?(made?made->model:ignored.model):(made?made->route:ignored.route);
            check(to.empty(),"named twice");
            to=where;
            continue;
        }
        check(bool(words>>block>>where>>ids) && !(words>>more),"expected: block backend/pci ids");
        Placed p{};
        const auto number=[&](std::string_view &t) {
            uint32_t v=0;
            const auto r=std::from_chars(t.data(),t.data()+t.size(),v);
            check(r.ec==std::errc{},"invalid number");
            t.remove_prefix(size_t(r.ptr-t.data()));
            return v;
        };
        std::string_view b(block),rest(ids);
        p.block=int32_t(number(b));
        check(b.empty() && p.block>=0,"invalid block");
        const auto cut=where.find('/');
        check(cut!=std::string::npos,"invalid helper");
        p.backend=where.substr(0,cut); p.pci=where.substr(cut+1);
        check((p.backend=="hip" || p.backend=="cuda" || p.backend=="sycl" || p.backend=="mock") && p.pci.size()==12,"invalid helper");
        for(;;) {
            const uint32_t id=number(rest);
            check(id<experts && (p.ids.empty() || id>p.ids.back()),"experts must ascend and exist");
            p.ids.push_back(id);
            if(rest.empty()) break;
            check(rest[0]==',' && rest.size()>1,"invalid expert list");
            rest.remove_prefix(1);
        }
        for(const auto &o: list) if(o.block==p.block) {
            check(o.backend!=p.backend || o.pci!=p.pci,"two lines for one block and helper");
            for(const uint32_t id: p.ids) check(!std::binary_search(o.ids.begin(),o.ids.end(),id),"an expert on two helpers");
        }
        list.push_back(std::move(p));
    }
    check(!list.empty(),"empty list");
    return list;
}

// What the launcher approved for this worker, in one line:
//   moenet-expert-admission-v1 MODEL ROUTE owner-backend/pci block helper-backend/pci count id,id,...
// Returns the lines of a list for the blocks loaded here. Throws unless they are exactly the
// approved one. The caller has opened no helper yet.
inline std::vector<Placed> admitted(std::istream &list,const std::string &admission,const std::string &owner,const std::vector<int32_t> &loaded,uint32_t experts) {
    const auto check=[](bool ok,const char *why) {if(!ok) throw std::runtime_error(std::string("expert placement refused: ")+why);};
    std::istringstream words(admission);
    std::string kind,model,route,from,block,to,count,ids;
    check(bool(words>>kind>>model>>route>>from) && kind=="moenet-expert-admission-v2","no approved split");
    MadeFor made;
    auto placed=placement(list,experts,&made);
    check(made.model==model && model.size()==64,"made for another model");
    check(made.route==route && route.size()==64,"made for another route");
    check(from==owner,"approved for another card");
    placed.erase(std::remove_if(placed.begin(),placed.end(),[&](const Placed &p) {
        return std::find(loaded.begin(),loaded.end(),p.block)==loaded.end();
    }),placed.end());
    // Then "block helper count ids" for each entry. Every one of them must be in the list, and nothing else.
    std::vector<char> approved(placed.size());
    while(words>>block) {
        check(bool(words>>to>>count>>ids),"no approved split");
        const auto at=std::find_if(placed.begin(),placed.end(),[&](const Placed &p) {return std::to_string(p.block)==block;});
        check(at!=placed.end(),"another block than approved");
        const auto p=std::find_if(at,placed.end(),[&](const Placed &p) {return std::to_string(p.block)==block && p.backend+"/"+p.pci==to;});
        check(p!=placed.end() && to!=owner,"another helper than approved");
        check(std::to_string(p->ids.size())==count,"another number of experts than approved");
        std::string text;
        for(const uint32_t id: p->ids) text+=(text.empty()?"":",")+std::to_string(id);
        check(text==ids,"other experts than approved");
        auto &once=approved[size_t(p-placed.begin())];
        check(!once,"approved twice");
        once=1;
    }
    check(!placed.empty(),"another block than approved");
    check(std::find(approved.begin(),approved.end(),0)==approved.end(),"another block or helper than approved");
    return placed;
}

// Slots of the experts that stay: ascending without gaps, -1 for the others.
inline std::vector<int32_t> local_slots(const std::vector<Placed> &list,int32_t block,uint32_t experts) {
    std::vector<int32_t> s(experts,0);
    for(const auto &p: list) if(p.block==block) for(const uint32_t id: p.ids) s[id]=-1;
    int32_t n=0;
    for(auto &v: s) if(v>=0) v=n++;
    return s;
}

// Sends each job to the pool that holds its expert.
struct Helpers {
    struct Card {
        const Library *lib=nullptr;
        mnb_device *dev=nullptr;
        mnb_pool *pool=nullptr;
        bool started=false;
        uint64_t payload=0; // packed experts handed over, without anything the helper adds
        std::string backend,pci;
        std::vector<mnb_pool_job> jobs;
        std::vector<int32_t> numbers;
        Card()=default;
        Card(Card &&o) noexcept:lib(o.lib),dev(o.dev),pool(o.pool),payload(o.payload),backend(std::move(o.backend)),pci(std::move(o.pci)) {o.pool=nullptr;}
        ~Card() {if(pool) lib->pool_destroy_v1(pool);}
        void ok(int status) const {if(status) throw std::runtime_error("expert helper "+backend+": "+lib->last_error(dev));}
    };
    struct Where {int32_t card=-1; uint32_t slot=0;};
    struct Batch {int32_t block; uint32_t rows,jobs; double send_ms,waited_ms; mnb_pool_times helper;};
    std::vector<Card> cards;
    std::vector<std::pair<int32_t,std::vector<Where>>> blocks;
    std::vector<Batch> batches; // since the last clear()
    uint32_t used=0,latent=0;
    int32_t current=0;
    uint32_t rows=0;
    bool measure=false;
    std::string error;
    using Clock=std::chrono::steady_clock;
    Clock::time_point begun;

    static double ms(Clock::time_point a,Clock::time_point b) {return std::chrono::duration<double,std::milli>(b-a).count();}

    void add(const std::vector<Placed> &list,uint32_t experts) {
        for(const auto &p: list) {
            const auto c=std::find_if(cards.begin(),cards.end(),[&](const Card &k) {return k.backend==p.backend && k.pci==p.pci;});
            if(c==cards.end()) throw std::runtime_error("expert helper is not open");
            auto b=std::find_if(blocks.begin(),blocks.end(),[&](const auto &k) {return k.first==p.block;});
            if(b==blocks.end()) b=blocks.insert(b,{p.block,std::vector<Where>(experts)});
            for(size_t i=0;i<p.ids.size();i++) b->second[p.ids[i]]={int32_t(c-cards.begin()),uint32_t(i)};
        }
    }
    int start(int32_t block,uint32_t n,const int32_t *ids,const float *rows_in) {
        const auto t0=Clock::now();
        const auto b=std::find_if(blocks.begin(),blocks.end(),[&](const auto &k) {return k.first==block;});
        if(b==blocks.end()) throw std::runtime_error("block without helpers");
        current=block; rows=n;
        for(auto &c: cards) {
            if(c.started) { // a batch that failed on the way
                const float *lost=nullptr;
                c.started=false;
                (void)c.lib->pool_finish_v1(c.pool,&lost,nullptr);
            }
            c.jobs.clear(); c.numbers.clear();
        }
        uint32_t total=0;
        for(uint32_t j=0;j<n*used;j++) {
            if(ids[j]<0 || size_t(ids[j])>=b->second.size()) throw std::runtime_error("invalid expert number");
            const Where w=b->second[size_t(ids[j])];
            if(w.card<0) continue;
            auto &c=cards[size_t(w.card)];
            c.jobs.push_back({w.slot,j/used}); c.numbers.push_back(int32_t(j));
            total++;
        }
        for(auto &c: cards) if(!c.jobs.empty()) {
            c.ok(c.lib->pool_start_v1(c.pool,block,c.jobs.data(),uint32_t(c.jobs.size()),rows_in));
            c.started=true;
        }
        begun=Clock::now();
        if(measure) batches.push_back({block,n,total,ms(t0,begun),0,{}});
        return int(total);
    }
    int finish(int32_t *numbers,float *to) {
        uint32_t at=0;
        const auto t0=Clock::now();
        for(auto &c: cards) if(!c.jobs.empty()) {
            const float *p=nullptr;
            mnb_pool_times t{};
            c.started=false;
            c.ok(c.lib->pool_finish_v1(c.pool,&p,measure?&t:nullptr));
            std::copy(c.numbers.begin(),c.numbers.end(),numbers+at);
            std::copy_n(p,c.jobs.size()*latent,to+size_t(at)*latent);
            at+=uint32_t(c.jobs.size());
            if(measure) { // the slowest helper decides
                auto &h=batches.back().helper;
                if(t.in_ms+t.work_ms+t.out_ms>h.in_ms+h.work_ms+h.out_ms) h=t;
            }
        }
        if(measure) batches.back().waited_ms=ms(t0,Clock::now());
        return int(at);
    }
    template<class F> int guarded(F f) noexcept {
        try {return f();}
        catch(const std::exception &e) {try {error=e.what();} catch(...) {}}
        catch(...) {}
        return -1;
    }
    mnb_helpers callbacks() {
        return {this,
            [](void *p,int32_t block,uint32_t n,const int32_t *ids,const float *x) {auto &h=*static_cast<Helpers *>(p); return h.guarded([&]{return h.start(block,n,ids,x);});},
            [](void *p,int32_t *numbers,float *to) {auto &h=*static_cast<Helpers *>(p); return h.guarded([&]{return h.finish(numbers,to);});}};
    }
};
} // namespace mnb
