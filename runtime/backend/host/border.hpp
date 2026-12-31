// The message of a border layer: what the first machine sends to the second one behind the
// ordinary frame of the same batch. It holds the router's choice and the products of the first
// machine's experts. Little endian, 48 bytes of header:
//   0 "MBL1" | 4 u32 bytes behind the header | 8 u32 batch | 12 u32 position | 16 u8 rows
//   17 u8 experts per row | 18 u16 layer | 20 u16 products | 22 u8 part | 23 u8 format (0: float32)
//   24 u32 request | 28 u32 zero | 32 first 16 bytes of the route's fingerprint
// Then ids u16 and weights f32, both [rows][used], the places u16 (row * used + i, ascending,
// filled up to 4 bytes) and the products f32 [n][latent]. A message for a relay ends with zeros
// up to a padded number of products. The part "choice" has only ids and weights.
//
// Any violation throws. The request then ends on both machines: the second one may already have
// changed its state, so nothing can be sent again.
#pragma once
#include "../moenet_backend.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mnb {
namespace border {
constexpr size_t header=48;
constexpr uint32_t step=16; // products, for padding in steps
enum Part : uint8_t {ALL=0,CHOICE=1,PRODUCTS=2};
enum class Padding {none,steps,full};

struct Shape { // fixed for a session
    uint32_t experts=0,used=0,latent=0,max_rows=0;
    uint16_t layer=0;
    std::array<uint8_t,16> route{};
    Padding padding=Padding::none;
};
struct Batch {uint32_t request=0,batch=0,position=0,rows=0;};

inline void need(bool ok,const char *why) {if(!ok) throw std::runtime_error(std::string("border layer: ")+why);}
inline uint32_t padded(const Shape &s,uint32_t rows,uint32_t n) {
    const uint32_t all=rows*s.used;
    if(s.padding==Padding::full) return all;
    return s.padding==Padding::steps?std::min(all,std::max(step,(n+step-1)/step*step)):n;
}
inline size_t place_bytes(size_t n) {return (2*n+3)/4*4;}
inline size_t choice_bytes(const Shape &s,uint32_t rows) {return size_t(rows)*s.used*6;}
inline size_t product_bytes(const Shape &s,uint32_t n) {return place_bytes(n)+size_t(n)*s.latent*4;}
inline size_t largest(const Shape &s) {
    return header+choice_bytes(s,s.max_rows)+product_bytes(s,s.max_rows*s.used);
}
inline void check(const Shape &s) {
    need(s.used && s.used<=255 && s.used<=s.experts && s.experts<=65536 && s.latent && s.max_rows && s.max_rows<=MNB_MAX_ROWS &&
         s.max_rows*s.used<=65535 && s.layer,"invalid sizes");
}
template<class T> void put(std::vector<uint8_t> &m,size_t at,T v) {std::memcpy(m.data()+at,&v,sizeof(v));}
template<class T> T get(const uint8_t *m,size_t at) {T v; std::memcpy(&v,m+at,sizeof(v)); return v;}

// The first machine's side. `places` ascend. CHOICE ignores the products, PRODUCTS the choice.
inline std::vector<uint8_t> pack(const Shape &s,const Batch &b,Part part,const int32_t *ids,const float *weights,
                                 const std::vector<int32_t> &places,const float *products) {
    check(s);
    const uint32_t jobs=b.rows*s.used,n=part==CHOICE?0:uint32_t(places.size());
    need(b.rows && b.rows<=s.max_rows && n<=jobs,"invalid batch");
    const size_t choice=part==PRODUCTS?0:choice_bytes(s,b.rows);
    std::vector<uint8_t> m(header+choice+(part==CHOICE?0:product_bytes(s,padded(s,b.rows,n))));
    std::memcpy(m.data(),"MBL1",4);
    put(m,4,uint32_t(m.size()-header)); put(m,8,b.batch); put(m,12,b.position);
    m[16]=uint8_t(b.rows); m[17]=uint8_t(s.used); m[22]=part;
    put(m,18,s.layer); put(m,20,uint16_t(n)); put(m,24,b.request);
    std::copy(s.route.begin(),s.route.end(),m.begin()+32);
    size_t at=header;
    if(choice) {
        for(uint32_t j=0;j<jobs;j++) {
            need(ids[j]>=0 && uint32_t(ids[j])<s.experts,"invalid expert number");
            put(m,at+2*j,uint16_t(ids[j]));
        }
        std::memcpy(m.data()+at+2*size_t(jobs),weights,4*size_t(jobs));
        at+=choice;
    }
    if(part!=CHOICE) {
        for(uint32_t i=0;i<n;i++) put(m,at+2*size_t(i),uint16_t(places[i]));
        if(n) std::memcpy(m.data()+at+place_bytes(n),products,size_t(n)*s.latent*4);
    }
    return m;
}

// The second machine's side. expect() announces a batch, accept() takes its message or its two
// parts. `away` says which experts the first machine holds. Its products have to be exactly the
// chosen ones of those.
class Receiver {
    Shape s;
    std::vector<char> away;
    Batch b;
    bool open=false,chosen=false,complete=true,broken=false;

    void take(const uint8_t *m,size_t bytes) {
        need(open && !complete,"message without a batch");
        need(bytes>=header && !std::memcmp(m,"MBL1",4),"not a border message");
        need(get<uint32_t>(m,4)==bytes-header,"wrong length");
        need(get<uint32_t>(m,24)==b.request && get<uint32_t>(m,8)==b.batch && get<uint32_t>(m,12)==b.position,"another request, batch or position");
        need(std::equal(s.route.begin(),s.route.end(),m+32) && get<uint16_t>(m,18)==s.layer,"another route or layer");
        need(m[16]==b.rows && m[17]==s.used && !m[23] && !get<uint32_t>(m,28),"other sizes than agreed");
        const uint8_t part=m[22];
        need(part<=PRODUCTS && (part==PRODUCTS)==chosen,"part missing, repeated or out of order");
        const uint32_t jobs=b.rows*s.used,n=get<uint16_t>(m,20);
        need(n<=jobs && (part!=CHOICE || !n),"invalid number of products");
        const size_t choice=part==PRODUCTS?0:choice_bytes(s,b.rows);
        need(bytes==header+choice+(part==CHOICE?0:product_bytes(s,padded(s,b.rows,n))),"wrong length");
        size_t at=header;
        if(choice) {
            ids.resize(jobs); weights.resize(jobs);
            for(uint32_t j=0;j<jobs;j++) ids[j]=get<uint16_t>(m,at+2*j);
            std::memcpy(weights.data(),m+at+2*size_t(jobs),4*size_t(jobs));
            for(uint32_t j=0;j<jobs;j++) {
                need(uint32_t(ids[j])<s.experts && (j%s.used==0 || ids[j]>ids[j-1]),"invalid expert numbers");
                need(std::isfinite(weights[j]) && weights[j]>=0,"invalid expert weight");
            }
            chosen=true;
            at+=choice;
        }
        if(part==CHOICE) return;
        places.clear();
        for(uint32_t j=0;j<jobs;j++) if(away[size_t(ids[j])]) places.push_back(int32_t(j));
        need(places.size()==n,"products don't match the choice");
        for(uint32_t i=0;i<n;i++) need(get<uint16_t>(m,at+2*size_t(i))==places[i],"products don't match the choice");
        for(size_t i=at+2*size_t(n);i<at+place_bytes(n);i++) need(!m[i],"filler is not zero");
        at+=place_bytes(n);
        products.resize(size_t(n)*s.latent);
        if(n) std::memcpy(products.data(),m+at,products.size()*4);
        for(float v: products) need(std::isfinite(v),"a product is not finite");
        for(at+=products.size()*4;at<bytes;at++) need(!m[at],"filler is not zero");
        complete=true;
    }
public:
    std::vector<int32_t> ids,places;
    std::vector<float> weights,products;

    Receiver()=default;
    Receiver(const Shape &shape,const std::vector<uint32_t> &held):s(shape),away(shape.experts) {
        check(s);
        for(uint32_t id: held) {
            need(id<s.experts && !away[id],"invalid set");
            away[id]=1;
        }
    }
    void expect(const Batch &next) {
        need(!broken,"the request has ended");
        const bool ok=complete && next.rows && next.rows<=s.max_rows && (!open || next.request!=b.request || next.batch>b.batch);
        if(!ok) broken=true;
        need(ok,"batch out of order");
        b=next; open=true; chosen=complete=false;
    }
    void accept(const uint8_t *m,size_t bytes) {
        need(!broken,"the request has ended");
        try {take(m,bytes);} catch(...) {broken=true; throw;}
    }
    bool has_choice() const {return !broken && open && chosen;}
    bool has_products() const {return !broken && open && complete;}
    const Batch &batch() const {return b;}
    void reset() {open=chosen=broken=false; complete=true;} // both machines start again
};

// Joins the products of the first machine with those of helpers on this one. The callbacks run
// inside the block's decode. `wait` returns once the message, or its named part, is accepted.
struct Joined {
    Receiver *from=nullptr;
    std::function<void(Part)> wait;
    std::vector<char> away; // experts of the first machine
    mnb_helpers local{};    // optional
    bool local_work=false;
    int expected=0;
    uint32_t latent=0;
    std::string error;

    template<class F> int guarded(F f) noexcept {
        try {return f();}
        catch(const std::exception &e) {try {error=e.what();} catch(...) {}}
        catch(...) {}
        return -1;
    }
    static int choice(void *p,int32_t,uint32_t rows,int32_t *ids,float *weights) {
        auto &j=*static_cast<Joined *>(p);
        return j.guarded([&] {
            j.wait(CHOICE);
            need(j.from->has_choice() && rows==j.from->batch().rows,"no choice for this batch");
            std::copy(j.from->ids.begin(),j.from->ids.end(),ids);
            std::copy(j.from->weights.begin(),j.from->weights.end(),weights);
            return 0;
        });
    }
    // The number of jobs has to be known before the products are here. It follows from the choice.
    int start(int32_t block,uint32_t rows,const int32_t *ids,const float *latents) {
        need(from->has_choice() && rows==from->batch().rows && std::equal(from->ids.begin(),from->ids.end(),ids),"the block used another choice");
        expected=0;
        for(int32_t id: from->ids) expected+=away[size_t(id)];
        const int here=local.start?local.start(local.context,block,rows,ids,latents):0;
        need(here>=0,"an expert helper on this machine failed");
        local_work=here>0;
        return expected+here;
    }
    int finish(int32_t *jobs,float *to) {
        wait(PRODUCTS);
        need(from->has_products() && int(from->places.size())==expected,"no products for this batch");
        std::copy(from->places.begin(),from->places.end(),jobs);
        std::copy(from->products.begin(),from->products.end(),to);
        if(!local_work) return expected;
        const int here=local.finish(local.context,jobs+expected,to+size_t(expected)*latent);
        need(here>=0,"an expert helper on this machine failed");
        return expected+here;
    }
    mnb_helpers callbacks() {
        return {this,
            [](void *p,int32_t block,uint32_t rows,const int32_t *ids,const float *x) {auto &j=*static_cast<Joined *>(p); return j.guarded([&]{return j.start(block,rows,ids,x);});},
            [](void *p,int32_t *jobs,float *to) {auto &j=*static_cast<Joined *>(p); return j.guarded([&]{return j.finish(jobs,to);});}};
    }
};
} // namespace border
} // namespace mnb
