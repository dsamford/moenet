// A border layer in the segment worker. The launcher gives each of the two machines its approved
// part in one line, MNB_BORDER_FIRST or MNB_BORDER_SECOND:
//   moenet-border-v1 MODEL-SHA256 ROUTE LAYER BLOCK PADDING id,id,...
// The ids are the experts that the first machine holds. A worker can have both parts, for
// different blocks. On the pipe one message follows the frame of its batch: behind the reply of the
// first machine's last worker, and behind the request to the second one's first worker. Request
// number and route are zero there. The launcher fills them in and checks them, because a worker
// outlives a session.
#pragma once
#include "border.hpp"
#include "expert-move.hpp"
#include "expert-place.hpp"
#include "library.hpp"
#include <chrono>
#include <memory>

namespace mnb {
namespace border {
constexpr uint32_t sends_border=32,expects_border=64; // flags of the ready frame

struct Share {
    std::string model,route;
    uint16_t layer=0;
    int32_t block=-1;
    Padding padding=Padding::none;
    std::vector<uint32_t> ids;
};
inline Share share(const std::string &text,const std::string &model,uint32_t experts) {
    std::istringstream words(text);
    std::string kind,layer,block,padding,ids,more;
    Share s;
    const auto digest=[](const std::string &v) {return v.size()==64 && v.find_first_not_of("0123456789abcdef")==std::string::npos;};
    const auto number=[](std::string_view v,uint32_t most) {
        uint32_t n=0;
        const auto r=std::from_chars(v.data(),v.data()+v.size(),n);
        need(!v.empty() && r.ec==std::errc{} && r.ptr==v.data()+v.size() && n<=most,"invalid number");
        return n;
    };
    need(bool(words>>kind>>s.model>>s.route>>layer>>block>>padding>>ids) && !(words>>more) && kind=="moenet-border-v1","no approved part");
    need(digest(s.model) && digest(s.route) && s.model==model,"approved for another model");
    s.layer=uint16_t(number(layer,65535)); s.block=int32_t(number(block,65535));
    need(s.layer && (padding=="none" || padding=="bucket16" || padding=="full"),"invalid layer or padding");
    s.padding=padding=="full"?Padding::full:padding=="bucket16"?Padding::steps:Padding::none;
    for(std::string_view rest(ids);;) {
        const size_t end=rest.find(',');
        const uint32_t id=number(rest.substr(0,end),experts-1);
        need(s.ids.empty() || id>s.ids.back(),"experts must ascend");
        s.ids.push_back(id);
        if(end==std::string_view::npos) break;
        rest.remove_prefix(end+1);
    }
    need(s.ids.size()<experts,"the second machine keeps no expert");
    return s;
}
inline Shape shape(const Share &s,const mnb_segment_desc &d) {
    Shape v;
    v.experts=d.experts; v.used=d.experts_used; v.latent=d.latent; v.max_rows=d.max_rows; v.layer=s.layer; v.padding=s.padding;
    check(v);
    return v;
}
inline double since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
}

// The segment ends right before the block. Its card also holds the experts of this machine.
class First {
    const Session &s;
    const mnb_segment_desc d;
    const Share part;
    const Shape form;
    Helpers held;
    std::vector<int32_t> ids,places;
    std::vector<float> weights,latent,products;
public:
    double route_ms=0,experts_ms=0;

    First(const Session &session,const mnb_segment_desc &desc,int last,const Share &share):s(session),d(desc),part(share),form(shape(share,desc)) {
        need(s.lib.has_border(),"this backend cannot be the first machine");
        need(part.block==last+1,"the block does not follow this segment");
        s.ok(s.lib.border_bind_v1(s.seg,part.block));
        const uint32_t jobs=d.max_rows*d.experts_used;
        const mnb_pool_desc spec{sizeof(spec),d.latent,d.expert_width,jobs,d.relu_clamp};
        Helpers::Card card;
        card.lib=&s.lib; card.dev=s.dev; card.backend=s.lib.backend_name(); card.pci="own";
        card.ok(s.lib.pool_create_v1(card.dev,&spec,&card.pool));
        held.cards.push_back(std::move(card));
        held.latent=d.latent; held.used=d.experts_used; held.max_rows=d.max_rows;
        held.add({{part.block,s.lib.backend_name(),"own",part.ids}},d.experts);
        ids.resize(jobs); weights.resize(jobs); places.resize(jobs);
        latent.resize(size_t(d.max_rows)*d.latent); products.resize(size_t(jobs)*d.latent);
    }
    // Before segment_finish. `file` holds the block, `flash` as for the segment's own files.
    void load(const Gguf &file,bool flash) {
        std::vector<mnb_layer> layers;
        const auto next=describe(file,part.block,part.block,layers,flash);
        need(layers.size()==1 && layers[0].ffn==MNB_FFN_ROUTED && next.width==d.width && next.streams==d.streams && next.latent==d.latent &&
             next.expert_width==d.expert_width && next.experts==d.experts && next.experts_used==d.experts_used &&
             next.rms_eps==d.rms_eps && next.expert_scale==d.expert_scale,"the block has other sizes");
        const std::vector<const Gguf *> files={&file};
        check_expert_projections(part.block,next,files);
        const auto known=border_tensors(d);
        auto &c=held.cards.front();
        each_tensor(files,next,[&](const mnb_tensor &t) {
            if(projection(t.name)) {
                c.ok(c.lib->pool_tensor_v1(c.pool,&t,part.ids.data(),uint32_t(part.ids.size())));
                c.payload+=t.bytes/t.m*part.ids.size();
            }
            for(const auto &k: known) if(!std::strcmp(k.name,t.name)) s.ok(s.lib.segment_tensor(s.seg,&t));
        });
    }
    void report() {
        const auto &c=held.cards.front();
        mnb_memory m{}; m.struct_size=sizeof(m);
        c.ok(c.lib->pool_memory_v1(c.pool,&m));
        need(c.payload && m.weights>=c.payload && !m.state,"incorrect expert allocation");
        std::fprintf(stderr,"MOENET_BORDER FIRST LAYER %u BLOCK %d EXPERTS %zu PAYLOAD %llu WEIGHTS %llu SCRATCH %llu HOST %llu\n",part.layer,part.block,part.ids.size(),
            static_cast<unsigned long long>(c.payload),static_cast<unsigned long long>(m.weights),static_cast<unsigned long long>(m.scratch),static_cast<unsigned long long>(m.host));
    }
    // Right after the decode of this batch
    std::vector<uint8_t> message(uint32_t batch,uint32_t position,uint32_t rows) {
        auto t=std::chrono::steady_clock::now();
        s.ok(s.lib.border_route_v1(s.seg,rows,nullptr,ids.data(),weights.data(),latent.data()));
        route_ms=since(t);
        t=std::chrono::steady_clock::now();
        const int n=held.start(part.block,rows,ids.data(),latent.data());
        need(held.finish(places.data(),products.data())==n,"wrong number of products");
        experts_ms=since(t);
        for(size_t i=0;i<size_t(n)*d.latent;i++) need(std::isfinite(products[i]),"a product is not finite");
        const std::vector<int32_t> used(places.begin(),places.begin()+n);
        return pack(form,{0,batch,position,rows},ALL,ids.data(),weights.data(),used,products.data());
    }
};

// The segment begins with the block. `read` fills exactly the bytes asked for, or returns false.
class Second {
    const mnb_segment_desc d;
    const Share part;
    const Shape form;
    std::function<bool(void *,size_t)> read;
    Receiver in;
    Joined joined;
    std::vector<uint8_t> bytes;
    uint32_t warm=0;
    bool warming=true,cut=false;

    // The kernels start up without a message, so they get a valid one from here.
    void make_up(uint32_t rows) {
        std::vector<int32_t> ids,places;
        for(uint32_t r=0;r<rows;r++) for(uint32_t i=0;i<d.experts_used;i++) {
            const uint32_t id=i*(d.experts/d.experts_used);
            if(joined.away[id]) places.push_back(int32_t(ids.size()));
            ids.push_back(int32_t(id));
        }
        const std::vector<float> weights(ids.size(),1.f/float(d.experts_used)),products(places.size()*d.latent);
        const Batch b{0,++warm,0,rows};
        in.expect(b);
        const auto m=pack(form,b,ALL,ids.data(),weights.data(),places,products.data());
        in.accept(m.data(),m.size());
    }
    void fill(void *to,size_t n) {
        cut=!read(to,n);
        need(!cut,"border message missing");
    }
    void take() {
        if(in.has_products()) return;
        const auto t=std::chrono::steady_clock::now();
        bytes.resize(header);
        fill(bytes.data(),header);
        const size_t more=get<uint32_t>(bytes.data(),4);
        need(!std::memcmp(bytes.data(),"MBL1",4) && more<=largest(form)-header,"not a border message");
        bytes.resize(header+more);
        fill(bytes.data()+header,more);
        in.accept(bytes.data(),bytes.size());
        wait_ms=since(t);
    }
    static int choice(void *p,int32_t block,uint32_t rows,int32_t *ids,float *weights) {
        auto &x=*static_cast<Second *>(p);
        if(x.warming && x.joined.guarded([&]{x.make_up(rows); return 0;})) return -1;
        return Joined::choice(&x.joined,block,rows,ids,weights);
    }
public:
    double wait_ms=0; // reading and checking the message, with the wait for it

    // Before any upload. `localShare` are helpers of this machine for the same block, already open.
    Second(const Session &s,const mnb_segment_desc &desc,int first,const Share &share,const std::vector<Placed> &placed,Helpers &localShare,std::function<bool(void *,size_t)> source):
        d(desc),part(share),form(shape(share,desc)),read(std::move(source)),in(form,part.ids) {
        need(s.lib.has_border(),"this backend cannot be the second machine");
        need(part.block==first && d.n_layers && d.layers[0].block==first && d.layers[0].ffn==MNB_FFN_ROUTED,"the segment does not begin with the block");
        auto slots=local_slots(placed,part.block,d.experts);
        joined.from=&in; joined.latent=d.latent;
        joined.wait=[this](Part) {take();};
        joined.away.assign(d.experts,0);
        for(uint32_t id: part.ids) {
            need(slots[id]>=0,"an expert on both machines");
            joined.away[id]=1; slots[id]=-1;
        }
        int32_t next=0;
        for(auto &v: slots) if(v>=0) v=next++;
        need(next>0,"the second machine keeps no expert");
        for(const auto &p: placed) if(p.block==part.block) joined.local=localShare.callbacks();
        const auto calls=joined.callbacks();
        s.ok(s.lib.border_choice_v1(s.seg,part.block,choice,this));
        s.ok(s.lib.place_experts_v1(s.seg,part.block,slots.data(),&calls));
    }
    Second(const Second &)=delete;
    bool owns(int32_t block) const {return block==part.block;}
    void ready() { // the kernels are warm
        warming=false;
        in.reset();
        std::fprintf(stderr,"MOENET_BORDER SECOND LAYER %u BLOCK %d EXPERTS %zu\n",part.layer,part.block,part.ids.size());
    }
    void expect(uint32_t batch,uint32_t position,uint32_t rows) {
        joined.error.clear();
        in.expect({0,batch,position,rows});
    }
    void done() const {need(in.has_products(),"the block did not take its message");}
    const std::string &error() const {return joined.error;}
    bool ended() const {return cut;} // the input ended before the message was complete
};
} // namespace border
} // namespace mnb
