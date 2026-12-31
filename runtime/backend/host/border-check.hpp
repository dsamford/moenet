// --check-border: one or more routed blocks shared by neighbouring machines, against the same
// blocks in one segment. All machines are sessions on one device, so this proves the arithmetic,
// the state and the message, never speed or a network.
#pragma once
#include "border.hpp"
#include "expert-place.hpp"
#include "library.hpp"
#include <cmath>
#include <cstdio>
#include <memory>

namespace mnb {
namespace border {
using Row=std::vector<float>;
using Bytes=std::vector<uint8_t>;

// Compressed frames as a neighbour rebuilds them. Any codec does here: both machines see its
// result. int8 has one scale for 32 values, like the products' inputs.
enum class Frame {float32,bf16,int8};
inline Row rebuilt(Row x,Frame f) {
    if(f==Frame::bf16) for(float &v: x) {
        uint32_t u; std::memcpy(&u,&v,4);
        u=(u+0x7fff+((u>>16)&1))&0xffff0000u;
        std::memcpy(&v,&u,4);
    }
    if(f==Frame::int8) for(size_t b=0;b<x.size();b+=32) {
        const size_t n=std::min<size_t>(32,x.size()-b);
        float top=0;
        for(size_t i=0;i<n;i++) top=std::max(top,std::fabs(x[b+i]));
        const float d=top/127;
        for(size_t i=0;i<n;i++) x[b+i]=d>0?std::nearbyintf(x[b+i]/d)*d:0;
    }
    return x;
}

// Experts of one block on a card of this machine
inline void hold(Helpers &h,const Session &s,const mnb_segment_desc &d,int32_t block,const std::vector<uint32_t> &ids) {
    Helpers::Card card;
    card.backend=s.lib.backend_name(); card.pci="synthetic"; card.lib=&s.lib; card.dev=s.dev;
    const mnb_pool_desc spec{sizeof(spec),d.latent,d.expert_width,d.max_rows*d.experts_used,d.relu_clamp};
    card.ok(s.lib.pool_create_v1(card.dev,&spec,&card.pool));
    h.cards.push_back(std::move(card));
    h.latent=d.latent; h.used=d.experts_used; h.max_rows=d.max_rows;
    h.add({{block,s.lib.backend_name(),"synthetic",ids}},d.experts);
}

struct Machine {
    mnb_segment_desc d{};
    std::unique_ptr<Session> card; // its segment
    // towards the machine before
    bool second=false;
    Receiver in;
    Joined joined;
    std::vector<Bytes> parts;      // the messages of this batch, taken as the block asks for them
    size_t taken=0;
    std::unique_ptr<Session> beside; // a second card for the same layer
    std::unique_ptr<Helpers> localShare;
    int32_t split=-1;                // another block of this machine with experts on the second card
    std::unique_ptr<Helpers> own;
    // towards the machine behind
    bool first=false;
    int32_t block=-1;
    Shape shape;
    std::unique_ptr<Session> experts;
    std::unique_ptr<Helpers> held;

    ~Machine() {
        if(card) card->drop(); // before its helpers
        localShare.reset(); own.reset(); held.reset();
    }
    void take(Part part) {
        const auto there=[&]{return part==CHOICE?in.has_choice():in.has_products();};
        while(!there()) {
            need(taken<parts.size(),"a message is missing");
            const Bytes &m=parts[taken++];
            in.accept(m.data(),m.size());
        }
    }
    Row decode(const Batch &b,const Row &x) {
        if(second) {
            in.expect(b);
            taken=0;
            joined.error.clear();
        }
        Row y(x.size());
        try {card->decode(b.position,b.rows,x.data(),y.data());}
        catch(const std::exception &) {
            if(!joined.error.empty()) throw std::runtime_error(joined.error);
            throw;
        }
        if(second) {
            while(taken<parts.size()) { // the receiver has to refuse what is left over
                const Bytes &m=parts[taken++];
                in.accept(m.data(),m.size());
            }
            need(in.has_products(),"the block did not take its products");
        }
        return y;
    }
    // The message behind the last decode. `frame`: what the next machine will see, if it's not the exact result.
    std::vector<Bytes> message(const Batch &b,const Row *frame,bool split) {
        const uint32_t jobs=b.rows*shape.used;
        std::vector<int32_t> ids(jobs),places(jobs);
        Row weights(jobs),latent(size_t(b.rows)*shape.latent),products(size_t(jobs)*shape.latent);
        card->ok(card->lib.border_route_v1(card->seg,b.rows,frame?frame->data():nullptr,ids.data(),weights.data(),latent.data()));
        int n=0;
        if(held) {
            n=held->start(block,b.rows,ids.data(),latent.data());
            need(held->finish(places.data(),products.data())==n,"wrong number of products");
        }
        places.resize(size_t(n));
        if(!split) return {pack(shape,b,ALL,ids.data(),weights.data(),places,products.data())};
        return {pack(shape,b,CHOICE,ids.data(),weights.data(),places,products.data()),pack(shape,b,PRODUCTS,ids.data(),weights.data(),places,products.data())};
    }
};

struct Cut {
    std::vector<uint32_t> away; // experts in the machine before the cut
    std::vector<uint32_t> localShare; // on a second card of the machine behind it
};

// The layers of `all`, cut into neighbouring machines in front of the blocks named in `at`.
template<class C> struct Chain {
    C &c;
    std::vector<std::unique_ptr<Machine>> m;
    Frame frame=Frame::float32;
    bool split=false,exact=false; // exact: the first machine ignores a compressed frame
    uint32_t batch=0,request=1,end=0;
    std::function<void(std::vector<Bytes> &)> tamper; // changes the messages of border `at_border`
    size_t at_border=0;

    Chain(C &check,const mnb_segment_desc &all,const std::vector<uint32_t> &at,const std::vector<Cut> &cuts,Padding padding=Padding::none,const std::vector<uint32_t> &own={}):c(check) {
        const auto session=[&]{return std::make_unique<Session>(*c.lib,c.o.device,c.o.path.c_str(),c.o.threads);};
        uint32_t from=0;
        for(size_t i=0;i<=at.size();i++) {
            const uint32_t to=i<at.size()?at[i]:all.n_layers;
            auto box=std::make_unique<Machine>();
            auto &x=*box;
            x.d=all; x.d.layers=all.layers+from; x.d.n_layers=to-from;
            x.card=session();
            x.card->create(x.d);
            const auto &lib=x.card->lib;
            if(i) {
                const auto &cut=cuts[i-1];
                const int32_t block=x.d.layers[0].block;
                x.second=true;
                x.in=Receiver(m.back()->shape,cut.away);
                x.joined.from=&x.in; x.joined.latent=all.latent;
                x.joined.wait=[&x](Part p){x.take(p);};
                x.joined.away.assign(all.experts,0);
                std::vector<int32_t> slots(all.experts,0);
                for(uint32_t id: cut.away) {x.joined.away[id]=1; slots[id]=-1;}
                if(!cut.localShare.empty()) {
                    x.beside=session();
                    x.localShare=std::make_unique<Helpers>();
                    hold(*x.localShare,*x.beside,all,block,cut.localShare);
                    x.joined.local=x.localShare->callbacks();
                    for(uint32_t id: cut.localShare) slots[id]=-1;
                }
                int32_t next=0;
                for(auto &s: slots) if(s>=0) s=next++;
                const auto calls=x.joined.callbacks();
                x.card->ok(lib.border_choice_v1(x.card->seg,block,Joined::choice,&x.joined));
                x.card->ok(lib.place_experts_v1(x.card->seg,block,slots.data(),&calls));
            }
            if(!own.empty()) { // the machine's last routed block shares its experts too
                uint32_t k=x.d.n_layers;
                while(k && x.d.layers[k-1].ffn!=MNB_FFN_ROUTED) k--;
                if(k>(i?1u:0u)) {
                    x.split=x.d.layers[k-1].block;
                    if(!x.beside) x.beside=session();
                    x.own=std::make_unique<Helpers>();
                    hold(*x.own,*x.beside,all,x.split,own);
                    std::vector<int32_t> slots(all.experts,0);
                    for(uint32_t id: own) slots[id]=-1;
                    int32_t next=0;
                    for(auto &s: slots) if(s>=0) s=next++;
                    const auto calls=x.own->callbacks();
                    x.card->ok(lib.place_experts_v1(x.card->seg,x.split,slots.data(),&calls));
                }
            }
            if(i<at.size()) {
                x.first=true;
                x.block=all.layers[to].block;
                x.shape.experts=all.experts; x.shape.used=all.experts_used; x.shape.latent=all.latent; x.shape.max_rows=all.max_rows;
                x.shape.layer=uint16_t(to+1); x.shape.padding=padding;
                for(size_t k=0;k<16;k++) x.shape.route[k]=uint8_t(17*k+3);
                x.card->ok(lib.border_bind_v1(x.card->seg,x.block));
                if(!cuts[i].away.empty()) {
                    x.experts=session();
                    x.held=std::make_unique<Helpers>();
                    hold(*x.held,*x.experts,all,x.block,cuts[i].away);
                }
            }
            c.tensors(x.d,[&](const mnb_tensor &t) {
                if(x.localShare && projection(t.name) && t.block==x.d.layers[0].block) upload(*x.localShare,t,cuts[i-1].localShare);
                if(x.own && projection(t.name) && t.block==x.split) upload(*x.own,t,own);
                x.card->ok(lib.segment_tensor(x.card->seg,&t));
            });
            if(x.first) {
                auto next=all;
                next.layers=all.layers+to; next.n_layers=1;
                const auto known=border_tensors(all);
                c.tensors(next,[&](const mnb_tensor &t) {
                    if(x.held && projection(t.name)) upload(*x.held,t,cuts[i].away);
                    for(const auto &k: known) if(!std::strcmp(k.name,t.name)) x.card->ok(lib.segment_tensor(x.card->seg,&t));
                });
            }
            x.card->ok(lib.segment_finish(x.card->seg));
            m.push_back(std::move(box));
            from=to;
        }
    }
    static void upload(Helpers &h,const mnb_tensor &t,const std::vector<uint32_t> &ids) {
        const auto &p=h.cards.front();
        p.ok(p.lib->pool_tensor_v1(p.pool,&t,ids.data(),uint32_t(ids.size())));
    }
    void reset() {
        for(auto &x: m) {
            x->card->ok(x->card->lib.segment_reset(x->card->seg));
            if(x->second) x->in.reset();
        }
        batch=end=0; request++;
    }
    void rollback(uint32_t pos) {
        for(auto &x: m) x->card->ok(x->card->lib.segment_rollback(x->card->seg,pos));
        end=pos;
    }
    Row decode(const Row &in,uint32_t rows) {
        const Batch b{request,++batch,end,rows};
        Row x=in;
        for(size_t i=0;i<m.size();i++) {
            x=m[i]->decode(b,x);
            if(i+1==m.size()) break;
            const Row seen=rebuilt(x,frame);
            auto parts=m[i]->message(b,frame==Frame::float32 || exact?nullptr:&seen,split);
            if(i==at_border && tamper) tamper(parts);
            m[i+1]->parts=std::move(parts);
            x=seen;
        }
        end+=rows;
        return x;
    }
    Row run(uint32_t rows,const std::vector<uint32_t> &sizes) {
        reset();
        Row all;
        for(uint32_t at=0,i=0;at<rows;i++) {
            const uint32_t n=std::min(sizes[i%sizes.size()],rows-at);
            const Row y=decode(c.residuals(at,n),n);
            all.insert(all.end(),y.begin(),y.end());
            at+=n;
        }
        return all;
    }
};

// `n` experts spread over the whole range, or all the others
inline std::vector<uint32_t> spread_set(uint32_t experts,uint32_t n,bool others=false) {
    std::vector<char> in(experts);
    uint32_t stride=5;
    const auto shares=[](uint32_t a,uint32_t b) {while(b) {const uint32_t t=a%b; a=b; b=t;} return a>1;};
    while(shares(experts,stride)) stride+=2;
    for(uint32_t i=0;i<n;i++) in[(uint64_t(i)*stride+3)%experts]=1;
    std::vector<uint32_t> ids;
    for(uint32_t i=0;i<experts;i++) if(bool(in[i])!=others) ids.push_back(i);
    return ids;
}

template<class C> void run_check(C &c) {
    need(c.lib->has_border(),"this backend has no border layers yet");
    // Both kinds of mixer behind a cut, and a machine with a single block between two cuts
    static const mnb_layer blocks[]={{0,MNB_MIXER_ATTENTION,MNB_FFN_ROUTED,0},{1,MNB_MIXER_RECURRENT,MNB_FFN_ROUTED,0},
        {2,MNB_MIXER_ATTENTION,MNB_FFN_ROUTED,0},{3,MNB_MIXER_RECURRENT,MNB_FFN_NONE,0},{4,MNB_MIXER_RECURRENT,MNB_FFN_ROUTED,0}};
    auto d=c.d;
    d.layers=blocks; d.n_layers=5; d.experts=c.o.full?64:512; d.capacity=256;
    c.d=d;
    const uint32_t N=d.experts,H=N/2,rows=48;
    const std::vector<uint32_t> mixed={16,5,1,4,8,3};
    std::printf("border layers: %u blocks, %u experts, %u per row, all machines on one device\n",d.n_layers,N,d.experts_used);
    Row in=c.residuals(0,rows);
    Session whole(*c.lib,c.o.device,c.o.path.c_str(),c.o.threads);
    const auto load=[&](Session &s,uint32_t from,uint32_t count) {
        auto part=d; part.layers=blocks+from; part.n_layers=count;
        s.create(part);
        c.tensors(part,[&](const mnb_tensor &t){s.ok(s.lib.segment_tensor(s.seg,&t));});
        s.ok(s.lib.segment_finish(s.seg));
    };
    const auto plain=[&](Session &s,const Row &x) {
        Row y(x.size());
        s.ok(s.lib.segment_reset(s.seg));
        for(uint32_t at=0;at<rows;at+=16) s.decode(at,16,&x[at*c.width()],&y[at*c.width()]);
        return y;
    };
    load(whole,0,5);
    const Row want=plain(whole,in);
    c.verdict("finite uncut output",std::all_of(want.begin(),want.end(),[](float v){return std::isfinite(v);}),"yes");
    const auto text=[](const char *what,size_t n) {return std::string(what)+" "+std::to_string(n);};
    const auto cut=[&](uint32_t n,bool others=false) {return Cut{spread_set(N,others?N-n:n,others),{}};};

    // 1. Any share, both directions, both mixers behind the cut
    for(uint32_t n: {0u,1u,N/16,H,N-N/16,N-1}) {
        Chain<C> two(c,d,{n%2?2u:1u},{cut(n)});
        c.same(text("two machines, experts in the first",n),two.run(rows,mixed),want);
        if(n!=H) continue;
        for(uint32_t r=1;r<=16;r++) c.same(text("  rows",r),two.run(rows,{r}),want);
        Chain<C> other(c,d,{1},{cut(H,true)});
        c.same("the other half in the first",other.run(rows,mixed),want);
    }
    for(const Padding p: {Padding::steps,Padding::full}) for(const bool split: {false,true}) {
        Chain<C> two(c,d,{2},{cut(H)},p);
        two.split=split;
        c.same(std::string(p==Padding::full?"padded in full":"padded in steps")+(split?", two parts":""),two.run(rows,mixed),want);
    }
    // A machine can also share experts of an ordinary block with a second card. Each block has its own helpers.
    for(uint32_t n: {1u,N/4,H}) {
        Chain<C> two(c,d,{2},{cut(H)},Padding::none,spread_set(N,n));
        c.same(text("and an ordinary block on two cards, experts on the second",n),two.run(rows,mixed),want);
        c.verdict("  both machines have such a block",two.m[0]->split==1 && two.m[1]->split==4,"yes");
    }
    // 2. Several borders at once. The machine in the middle has one block and both roles.
    std::vector<uint32_t> localShare;
    {
        const auto away=spread_set(N,H);
        for(uint32_t id: spread_set(N,H,true)) if(localShare.size()<N/4) localShare.push_back(id);
        Chain<C> three(c,d,{1,2},{{away,localShare},cut(N/4,true)});
        c.same("three machines, one with two roles",three.run(rows,mixed),want);
        three.split=true;
        c.same("the same in two parts",three.run(rows,mixed),want);
        // The usual machine in the middle: several blocks, a second card, and three shares at once. Its first
        // block belongs to it and has experts before it and beside it, a later one only beside it. Behind
        // its last block it is the first machine of the next border. Every share is another set.
        const auto beside=spread_set(N,N/8);
        std::vector<uint32_t> last=cut(N/8,true).away;
        const auto make=[&](Padding p) {return std::make_unique<Chain<C>>(c,d,std::vector<uint32_t>{1,4},std::vector<Cut>{{away,localShare},{last,{}}},p,beside);};
        for(const Padding p: {Padding::none,Padding::steps,Padding::full}) for(const bool split: {false,true}) {
            auto many=make(p);
            many->split=split;
            const auto &x=*many->m[1];
            c.verdict("the middle one has all three shares",x.second && x.localShare && x.own && x.split==2 && x.first && x.held && x.block==4,"yes");
            c.same(std::string("  ")+(p==Padding::none?"plain":p==Padding::steps?"in steps":"in full")+(split?", two parts":""),many->run(rows,mixed),want);
        }
        auto many=make(Padding::steps);
        for(uint32_t n=1;n<=16;n++) c.same(text("  rows",n),many->run(rows,{n}),want);
        // Faults at the second border. The first one already did its part of the batch.
        std::vector<Bytes> other;
        const std::vector<std::pair<const char *,std::function<void(std::vector<Bytes> &)>>> faults={
            {"missing",[](std::vector<Bytes> &m){m.clear();}},
            {"of the batch before",[&](std::vector<Bytes> &m){m=other;}},
            {"for the other border",[](std::vector<Bytes> &m){put(m[0],18,uint16_t(2));}},
            {"with another expert of the first machine",[&](std::vector<Bytes> &m){ // one product more than sent
                const auto id=[&](size_t k){return uint32_t(get<uint16_t>(m[0].data(),header+2*k));};
                // In order, so only the missing product gives it away.
                for(size_t k=0;k<d.experts_used;k++) for(const uint32_t e: last)
                    if(!std::count(last.begin(),last.end(),id(k)) && (!k || e>id(k-1)) && (k+1==d.experts_used || e<id(k+1)))
                        return put(m[0],header+2*k,uint16_t(e));
                need(false,"no such expert in this row");
            }},
        };
        many->at_border=1;
        for(const auto &x: faults) {
            many->tamper=nullptr;
            many->reset();
            many->tamper=[&](std::vector<Bytes> &m){other=m;};
            many->decode(c.residuals(0,16),16);
            many->tamper=x.second;
            bool refused=false,ended=false;
            std::string why;
            try {many->decode(c.residuals(16,16),16);} catch(const std::exception &e) {refused=true; why=e.what();}
            many->tamper=nullptr;
            try {many->end=16; many->decode(c.residuals(16,16),16);} catch(const std::exception &) {ended=true;}
            c.verdict(std::string("second border, message ")+x.first,refused && ended,why);
        }
        c.same("  a new request after errors",many->run(rows,mixed),want);
        for(size_t border=0;border<2;border++) {
            many->at_border=border;
            many->tamper=[&](std::vector<Bytes> &m) {
                const size_t n=get<uint16_t>(m[0].data(),20),at=header+size_t(m[0][16])*d.experts_used*6+place_bytes(n);
                if(n) std::fill_n(m[0].begin()+ptrdiff_t(at),size_t(d.latent)*4,uint8_t(0));
            };
            c.verdict(text("planted: one product is zero at border",border+1),many->run(rows,mixed)!=want,"found");
        }
        many->tamper=nullptr;
        // 3. Rollback, also of a part of a batch. Then go on, with other rows in between.
        for(Chain<C> *chain: {&three,many.get()}) {
        auto &three=*chain;
        Row got,expected;
        for(uint32_t back=1;back<=d.max_rollback;back++) for(const uint32_t kept: {0u,3u}) {
            three.reset();
            three.decode(c.residuals(0,16),16);
            Row x=kept?c.residuals(16,kept):Row();
            const Row wrong=c.residuals(200+back,back);
            x.insert(x.end(),wrong.begin(),wrong.end());
            three.decode(x,kept+back);
            three.rollback(16+kept);
            for(uint32_t at=16+kept;at<32;) {
                const uint32_t n=std::min(5u,32-at);
                const Row y=three.decode(c.residuals(at,n),n);
                got.insert(got.end(),y.begin(),y.end());
                at+=n;
            }
            expected.insert(expected.end(),want.begin()+ptrdiff_t((16+kept)*c.width()),want.begin()+ptrdiff_t(32*c.width()));
        }
        c.same(chain==many.get()?"rollback with all three shares":"rollback on three machines",got,expected);
        }
        auto &a=*three.m[0]->card;
        std::vector<int32_t> ids(16*d.experts_used);
        Row w(ids.size()),l(16*d.latent);
        // The same call with the same rows, so only the rollback or reset can be the reason.
        const auto route=[&]{return a.lib.border_route_v1(a.seg,4,nullptr,ids.data(),w.data(),l.data())==0;};
        three.reset();
        three.decode(c.residuals(0,4),4);
        c.verdict("choice after a decode",route(),"given");
        three.rollback(3);
        c.verdict("no choice after a rollback",!route(),"refused");
        three.reset();
        three.decode(c.residuals(0,4),4);
        three.reset();
        c.verdict("no choice after a reset",!route(),"refused");
    }
    // Compressed frames: both machines start from the rebuilt values
    for(const Frame f: {Frame::bf16,Frame::int8}) {
        const std::string what=f==Frame::bf16?"bf16":"int8";
        Session front(*c.lib,c.o.device,c.o.path.c_str(),c.o.threads),back(*c.lib,c.o.device,c.o.path.c_str(),c.o.threads);
        load(front,0,1); load(back,1,4);
        const Row compressed=plain(back,rebuilt(plain(front,in),f));
        Chain<C> two(c,d,{1},{cut(H)});
        two.frame=f;
        c.same(what+" frame",two.run(rows,mixed),compressed);
        c.verdict(what+" changes the result",compressed!=want,"yes, so the check above means something");
        two.exact=true;
        const Row y=two.run(rows,mixed);
        double diff=0,size=0;
        for(size_t i=0;i<y.size();i++) {diff+=std::pow(double(y[i])-compressed[i],2); size+=std::pow(double(compressed[i]),2);}
        std::printf("    first machine from exact values instead: error %.2e, for information\n",std::sqrt(diff/size));
    }
    // 4. Every damaged message has to end the request, and a new request has to work.
    Chain<C> two(c,d,{1},{cut(H)},Padding::steps);
    const uint32_t U=d.experts_used;
    const size_t ids=header,weights=ids+2*16*U,places=weights+4*16*U;
    const auto count=[](const Bytes &m) {return size_t(get<uint16_t>(m.data(),20));};
    const auto first=[&](const Bytes &m) {return places+place_bytes(count(m));};
    Bytes kept;
    using Parts=std::vector<Bytes>;
    const std::vector<std::pair<const char *,std::function<void(Parts &)>>> damage={
        {"cut short",[](Parts &p){p[0].resize(p[0].size()-4);}},
        {"longer",[](Parts &p){p[0].resize(p[0].size()+4);}},
        {"only a header",[](Parts &p){p[0].resize(header);}},
        {"empty",[](Parts &p){p[0].clear();}},
        {"missing",[](Parts &p){p.clear();}},
        {"twice",[](Parts &p){p.push_back(p[0]);}},
        {"of the batch before",[&](Parts &p){p[0]=kept;}},
        {"another name",[](Parts &p){p[0][3]='2';}},
        {"another batch",[](Parts &p){p[0][8]^=1;}},
        {"another position",[](Parts &p){p[0][12]^=1;}},
        {"another number of rows",[](Parts &p){p[0][16]--;}},
        {"another layer",[](Parts &p){p[0][18]++;}},
        {"another request",[](Parts &p){p[0][24]^=1;}},
        {"another route",[](Parts &p){p[0][40]^=1;}},
        {"another product format",[](Parts &p){p[0][23]=1;}},
        {"products without a choice",[](Parts &p){p[0][22]=PRODUCTS;}},
        {"one product less",[&](Parts &p){put(p[0],20,uint16_t(count(p[0])-1));}},
        {"a place twice",[&](Parts &p){std::copy_n(p[0].begin()+ptrdiff_t(places),2,p[0].begin()+ptrdiff_t(places)+2);}},
        {"another expert",[&](Parts &p){put(p[0],ids,uint16_t(get<uint16_t>(p[0].data(),ids)+1));}},
        {"an expert out of range",[&](Parts &p){put(p[0],ids+2*(U-1),uint16_t(N));}},
        {"a weight that is not a number",[&](Parts &p){put(p[0],weights,NAN);}},
        {"a negative weight",[&](Parts &p){put(p[0],weights,-1.f);}},
        {"an infinite product",[&](Parts &p){put(p[0],first(p[0]),INFINITY);}},
        {"filler that is not zero",[](Parts &p){p[0].back()=1;}},
    };
    for(const auto &x: damage) {
        two.tamper=nullptr;
        two.reset();
        two.tamper=[&](Parts &p){kept=p[0];};
        two.decode(c.residuals(0,16),16);
        bool filler=true;
        two.tamper=[&](Parts &p){filler=product_bytes(two.m[0]->shape,uint32_t(count(p[0])))<p[0].size()-places; x.second(p);};
        bool refused=false,ended=false;
        std::string why;
        try {two.decode(c.residuals(16,16),16);} catch(const std::exception &e) {refused=true; why=e.what();}
        // Nothing may go on after that: neither the receiver alone nor the segment.
        two.tamper=nullptr;
        bool closed=false;
        try {two.m[1]->in.expect({two.request,two.batch+1,32,16});} catch(const std::exception &) {closed=true;}
        try {two.end=16; two.decode(c.residuals(16,16),16);} catch(const std::exception &) {ended=true;}
        c.verdict(std::string("message ")+x.first,refused && closed && ended && (std::strcmp(x.first,"filler that is not zero") || filler),why);
    }
    two.tamper=nullptr;
    c.same("a new request after errors",two.run(rows,mixed),want);
    {
        Chain<C> parts(c,d,{1},{cut(H)});
        parts.split=true;
        const std::vector<std::pair<const char *,std::function<void(Parts &)>>> order={
            {"products before the choice",[](Parts &p){std::swap(p[0],p[1]);}},
            {"the choice twice",[](Parts &p){p[1]=p[0];}},
            {"no products",[](Parts &p){p.pop_back();}},
            {"one part too many",[](Parts &p){p.push_back(p[1]);}},
        };
        for(const auto &x: order) {
            parts.reset();
            parts.tamper=x.second;
            std::string why;
            bool refused=false;
            try {parts.decode(c.residuals(0,16),16);} catch(const std::exception &e) {refused=true; why=e.what();}
            c.verdict(std::string("two parts, ")+x.first,refused,why);
        }
    }
    // 5. Errors with a valid form. Only the result can show them, so it has to.
    const auto differs=[&](const char *what,std::function<void(Parts &)> f) {
        two.tamper=std::move(f);
        const Row y=two.run(rows,mixed);
        c.verdict(std::string("planted: ")+what,y!=want,"found");
    };
    const size_t one=size_t(d.latent)*4;
    const auto at=[&](const Bytes &m) {const size_t r=m[16]; return header+r*U*6+place_bytes(count(m));};
    differs("two products swapped",[&](Parts &p){
        auto &m=p[0];
        if(count(m)>1) std::swap_ranges(m.begin()+ptrdiff_t(at(m)),m.begin()+ptrdiff_t(at(m)+one),m.begin()+ptrdiff_t(at(m)+one));
    });
    differs("one product is zero",[&](Parts &p){if(count(p[0])) std::fill_n(p[0].begin()+ptrdiff_t(at(p[0])),one,uint8_t(0));});
    differs("one weight off by 1%",[&](Parts &p){const size_t w=header+size_t(p[0][16])*U*2; put(p[0],w,get<float>(p[0].data(),w)*1.01f);});
    two.tamper=nullptr;
    {
        // The second machine believes in another set: one expert exchanged.
        Chain<C> wrong(c,d,{1},{cut(H)});
        auto set=spread_set(N,H);
        const auto others=spread_set(N,H,true);
        set.erase(std::find(set.begin(),set.end(),3u));
        set.push_back(others[0]);
        wrong.m[1]->in=Receiver(wrong.m[0]->shape,set);
        bool refused=false;
        std::string why;
        try {wrong.run(rows,mixed);} catch(const std::exception &e) {refused=true; why=e.what();}
        c.verdict("planted: another set in the second",refused,why);
    }
    c.same("the same without errors",two.run(rows,mixed),want);
}
} // namespace border
} // namespace mnb
