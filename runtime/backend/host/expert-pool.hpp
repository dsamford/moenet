// Bind one admitted high-ID suffix through the expert-pool v1 ABI shared
// with the explicit placement experiment. No file, path or native ordinal
// is ever read from a network request.
#pragma once
#include "expert-move.hpp"
#include "expert-place.hpp"

namespace mnb {
inline bool pool_path(std::string_view backend,std::string_view path) {
    if(backend!="hip" && backend!="sycl" && backend!="cuda") return false;
    return path=="matrix" || path=="baseline" || (backend!="sycl" && path=="dot") ||
           (backend=="hip" && path=="dot-wave");
}
inline bool pool_capable(const Library &lib) {
    return lib.has_pool() && lib.place_experts_v1 && pool_path(lib.backend_name(),"baseline");
}

// Inline lists belong to one owner. Unlike a shared v1 file, extra records
// for blocks outside this segment are an error. Recheck every selected ID,
// in order, before opening any device. A helper has one kernel path across
// all its blocks, even when several runtimes each call their card index 0.
// moenet-expert-admission-v2 MODEL ROUTE OWNER BLOCK BACKEND/PCI COUNT IDS PATH;BLOCK ...
inline std::vector<Placed> admitted_list(std::istream &list,const std::string &admission,const std::string &owner,
                                        const std::vector<int32_t> &loaded,uint32_t experts,const std::string &model_sha) {
    const auto check=[](bool ok,const char *why) {if(!ok) throw std::runtime_error(std::string("expert placement refused: ")+why);};
    std::istringstream words(admission);
    std::string kind,model,route,from;
    check(bool(words>>kind>>model>>route>>from) && kind=="moenet-expert-admission-v2","no approved move");
    MadeFor made;
    auto placed=placement(list,experts,&made);
    check(made.model==model && model.size()==64 && (model_sha.empty() || model_sha==model),"made for another model");
    check(made.route==route && route.size()==64,"made for another route");
    check(from==owner,"approved for another card");
    const auto owner_pci=owner.substr(owner.find('/')+1);
    for(size_t i=0;i<placed.size();i++) {
        auto &p=placed[i];
        std::string record,block,to,count,ids,more;
        check(bool(std::getline(words,record,';')) && words.eof()==(i+1==placed.size()),"another number of moves");
        std::istringstream row(record);
        check(bool(row>>block>>to>>count>>ids>>p.path) && !(row>>more),"invalid approved move");
        check(std::to_string(p.block)==block && std::find(loaded.begin(),loaded.end(),p.block)!=loaded.end(),"another block than approved");
        check(p.backend+"/"+p.pci==to && expert_pci(p.pci) && p.pci!=owner_pci,"another helper than approved");
        check(pool_path(p.backend,p.path),"unsupported helper path");
        check(std::to_string(p.ids.size())==count,"another number of experts than approved");
        std::string text;
        for(uint32_t id:p.ids) text+=(text.empty()?"":",")+std::to_string(id);
        check(text==ids,"other experts than approved");
        for(size_t j=0;j<i;j++) if(placed[j].pci==p.pci)
            check(placed[j].backend==p.backend && placed[j].path==p.path,"conflicting paths for one helper");
    }
    return placed;
}

struct PoolMove {
    ExpertMove move;
    std::string backend,path,owner;
};

// Both ordinals may be zero when the runtimes differ. Verify the two PCI
// addresses independently in the loaded libraries before allocating.
template<size_t N>
inline PoolMove pool_move(std::string_view encoded,int begin,int end,const int (&blocks)[N]) {
    const auto last=[&]() {
        const auto at=encoded.rfind(',');
        if(at==std::string_view::npos || at+1==encoded.size())
            throw std::runtime_error("invalid native expert pool assignment");
        std::string value(encoded.substr(at+1));
        encoded.remove_suffix(encoded.size()-at);
        return value;
    };
    const auto owner=last(),path=last(),backend=last();
    const auto m=expert_move(encoded,begin,end,blocks);
    if(!pool_path(backend,path) || !expert_pci(owner) || m.pci==owner)
        throw std::runtime_error("invalid expert pool device or path");
    return {m,backend,path,owner};
}

// Lifetime: the caller destroys its segment before this object. Destruction
// then drains each pool before closing its device and library.
struct ResidentPool {
    std::unique_ptr<Library> foreign;
    std::unique_ptr<Session> session;
    Helpers helpers;
    std::vector<Placed> list;

    void bind(const Session &owner,int index,const PoolMove &choice,const mnb_segment_desc &d,int threads) {
        const auto &m=choice.move;
        const Library &own=owner.lib;
        char here[32]={},there[32]={};
        if(!pool_capable(own) || !pool_path(own.backend_name(),own.path(owner.dev)) ||
           own.device_location(index,here,sizeof(here)) || choice.owner!=here)
            throw std::runtime_error("owner changed before expert pool binding");
        if(own.backend_name()!=choice.backend) {
            foreign=std::make_unique<Library>(choice.backend);
            if(!*foreign) throw std::runtime_error(choice.backend+" expert helper: "+foreign->why);
        }
        const auto &lib=foreign?*foreign:own;
        if(!pool_capable(lib) || (!foreign && m.target==index) || m.target>=lib.device_count() ||
           lib.device_location(m.target,there,sizeof(there)) || m.pci!=there || m.pci==here)
            throw std::runtime_error("helper changed before expert pool binding");
        const auto candidate=query(lib,m.target);
        if((","+std::string(candidate.paths)+",").find(","+choice.path+",")==std::string::npos)
            throw std::runtime_error("expert pool path unavailable");
        session=std::make_unique<Session>(lib,m.target,choice.path.c_str(),threads);
        if(choice.path!=lib.path(session->dev)) throw std::runtime_error("expert pool path mismatch");
        install(owner,d,m.block,uint32_t(m.first),m.pci);
    }
    // Also used by the synthetic checker with two sessions on a single
    // device. A production worker always calls bind() with two PCI pins.
    void install(const Session &owner,const mnb_segment_desc &d,int32_t block,uint32_t first,const std::string &pci) {
        const Library &lib=session->lib;
        Helpers::Card card;
        card.backend=lib.backend_name(); card.pci=pci; card.lib=&lib; card.dev=session->dev;
        const mnb_pool_desc spec{sizeof(spec),d.latent,d.expert_width,d.max_rows*d.experts_used,d.relu_clamp};
        card.ok(lib.pool_create_v1(card.dev,&spec,&card.pool));
        helpers.cards.push_back(std::move(card));
        helpers.latent=d.latent; helpers.used=d.experts_used; helpers.max_rows=d.max_rows;
        list.push_back({block,lib.backend_name(),pci,{}});
        for(uint32_t id=first;id<d.experts;id++) list.back().ids.push_back(id);
        helpers.add(list,d.experts);
        const auto calls=helpers.callbacks();
        const auto slots=local_slots(list,block,d.experts);
        owner.ok(owner.lib.place_experts_v1(owner.seg,block,slots.data(),&calls));
    }

    void upload(const mnb_tensor &t) {
        const auto &p=list.front();
        if(t.block!=p.block || !projection(t.name)) return;
        const auto &c=helpers.cards.front();
        c.ok(c.lib->pool_tensor_v1(c.pool,&t,p.ids.data(),uint32_t(p.ids.size())));
    }
    void memory(mnb_memory &m) const {
        const auto &c=helpers.cards.front();
        c.ok(c.lib->pool_memory_v1(c.pool,&m));
    }
};
} // namespace mnb
