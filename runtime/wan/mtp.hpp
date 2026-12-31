// Price a verification pass and a further row independently. Integer units
// keep the native decision and the report verifier exactly comparable.
struct DraftCost {
    int64_t fixed_us=0, row_us=0, base_us=0, extra_us=0;
    int64_t token_us=0; // responsive only, priced from previous committed work

    bool valid() const {
        return fixed_us>=0 && fixed_us<=100000000 && row_us>=0 && row_us<=100000000 &&
               base_us>=1 && base_us<=100000000 && extra_us>=1 && extra_us<=100000000;
    }
    bool extend(const std::vector<int>& gaps,const int *trust,int remaining) const {
        // Units of 1/1000. Score only the prefix already drafted. Trust of
        // the uncomputed next position supplies its conditional prior.
        int64_t prefix=1000, gain=1000;
        const int d=int(gaps.size());
        for(int i=0;i<d;i++){
            int p=std::clamp(150+std::min(gaps[i],3000)/4+50*(trust[i]-2),50,950);
            prefix=prefix*p/1000;
            gain+=prefix;
        }
        if(token_us) {
            // Price the time saved in the continuation. The last possible
            // extension can avoid an entire one-input target pass.
            const bool strong=gaps.back()>=2000;
            const int next=(d==1?(strong?600:450):(strong?500:400))+25*(trust[d]-2);
            const int64_t saved=remaining==d+2?base_us:token_us;
            return (prefix*next/1000)*saved>1000*extra_us;
        }
        const int prior=(d==1?500:400)+50*(trust[d]-2);
        const int64_t increment=prefix*prior/1000;
        const int64_t marginal=extra_us+row_us;
        const int64_t pass=base_us+fixed_us+row_us+d*marginal;
        return pass*increment>gain*marginal;
    }
};

// Request-local online calibration. B + d*M prices an entire step, including
// transport. The configured link costs seed the model and are not added again.
struct OnlineCost {
    using us=int64_t;
    struct Sample {int depth; us elapsed, draft, target; int committed;};
    struct Quote {
        DraftCost price; // collapsed to base_us = B, extra_us = M
        us draft_row_us, pairs;
        int change=0;
    };
    std::vector<Sample> recent;
    static us median(std::vector<us> values) {
        std::sort(values.begin(),values.end());
        return (values[(values.size()-1)/2]+values[values.size()/2])/2;
    }
    static us blend(us prior,us observed,us weight) {
        if(!prior) return 0;
        observed=std::clamp(observed,std::max<us>(1,prior/4),4*prior);
        return (4*prior+weight*observed)/(4+weight);
    }
    Quote quote(const DraftCost &prior) const {
        const us base=prior.fixed_us+prior.row_us+prior.base_us;
        const us head=std::max<us>(1,prior.extra_us*2/5);
        const us slope=prior.extra_us+prior.row_us-head;
        if(recent.empty()) return {{0,0,base,head+slope},head,0};
        std::vector<us> targets[4],heads,residuals;
        for(const auto &s:recent) {
            targets[s.depth].push_back(s.target);
            heads.push_back(s.draft/s.depth);
        }
        // Compare only well populated widths. Use the widest available
        // separation to reduce the effect of jitter on the finite difference.
        int lo=0,hi=0;
        for(int d=1;d<=3;++d) if(targets[d].size()>=3) {
            if(!lo) lo=d;
            hi=d;
        }
        us paired=0, marginal=slope;
        if(lo<hi) {
            paired=std::min(targets[lo].size(),targets[hi].size());
            const us delta=median(targets[hi])-median(targets[lo]);
            marginal=blend(slope,delta/(hi-lo),paired);
        }
        for(const auto &s:recent)
            residuals.push_back(s.elapsed-s.draft-marginal*s.depth);
        const us intercept=blend(base,median(residuals),recent.size());
        const us per_draft=blend(head,median(heads),recent.size());
        return {{0,0,intercept,per_draft+marginal},per_draft,paired};
    }
    void observe(Sample sample) {
        if(recent.size()==12) recent.erase(recent.begin());
        recent.push_back(sample);
    }
    // Detect a persistent change using only completed observations. Do not
    // fit the row slope across a transition in the cost of a whole sweep.
    Quote responsive(const DraftCost &prior) {
        auto q=quote(prior);
        auto residuals=[&](size_t first) {
            std::vector<us> values;
            for(size_t i=first;i<recent.size();i++){
                const auto &s=recent[i];
                values.push_back(s.elapsed-s.draft-(q.price.extra_us-q.draft_row_us)*s.depth);
            }
            return values;
        };
        if(recent.size()>=5) {
            auto values=residuals(recent.size()>7?recent.size()-7:0);
            const us b=values.back(); values.pop_back();
            const us a=values.back(); values.pop_back();
            const us center=median(values);
            for(auto &v:values) v=std::abs(v-center);
            const us gate=std::max<us>({120000,center/6,3*median(values)});
            const int direction=std::min(a,b)>center+gate?1:std::max(a,b)<center-gate?-1:0;
            if(direction) {
                recent.erase(recent.begin(),recent.end()-2);
                q=quote(prior);
                q.change=direction;
            }
        }
        if(recent.size()>=3||q.change) {
            const us base=prior.base_us+prior.fixed_us+prior.row_us;
            const auto latest=residuals(recent.size()>5?recent.size()-5:0);
            q.price.base_us=std::clamp(median(latest),std::max<us>(1,base/4),4*base);
        }
        // Four prior passes with two proposals and two outputs apiece.
        us rows=8,outputs=8;
        for(const auto &s:recent){rows+=s.depth;outputs+=s.committed;}
        q.price.token_us=((4+us(recent.size()))*q.price.base_us+rows*q.price.extra_us)/outputs;
        return q;
    }
};

#include "wan-depth.hpp"
#include "wan-marginal.hpp"

// Single-sequence Nano MTP. The separate block has its own attention / indexer.
// Hidden rows come from the last target decode, including unmasked prompt rows.
struct Mtp {
    std::unique_ptr<moenet_native::DraftModel> model;
    const llama_vocab *vocab;
    std::vector<float> carry;
    double draft_ms=0, sync_ms=0;
    int sync_rows=0;
    // Only the separate CUDA MTP context may have a pending prefill commit.
    // Keep its batch and the target's output alive until the next tail pass.
    bool overlap=false;
    int pending_pos=0,pending_rows=0,deferred=0;
    double drain_ms=0;
    // Bounded evidence per conditional proposal position. A tail hidden by an
    // earlier rejection is unobserved, never a training signal.
    int trust[3]={2,2,2};
    std::vector<int> gaps;
    void observe(int accepted,int drafted) {
        for(int j=0;j<accepted;j++) trust[j]=std::min(4,trust[j]+1);
        if(accepted<drafted) trust[accepted]=std::max(0,trust[accepted]-1);
    }

    Mtp(std::unique_ptr<moenet_native::DraftModel> draft,const llama_vocab *v)
        :model(std::move(draft)),vocab(v),carry(moenet_native::hidden_width) {}

    ~Mtp() {
        if(pending_rows) model->finish();
    }
    void reset() {
        require(!pending_rows,"MTP commit pending across request boundary");
        model->start_request();
        deferred=0;
        drain_ms=0;
        model->clear();
        std::fill(carry.begin(),carry.end(),0.f);
        draft_ms=sync_ms=0;
        sync_rows=0;
        for(int &v:trust) v=2;
        gaps.clear();
        chain.open=false;
    }
    void drain() {
        if(!pending_rows) return;
        const auto start=Clock::now();
        model->finish();
        moenet_native::shader_log.batch("commit",pending_pos,pending_rows);
        require(model->end()==pending_pos+pending_rows,"deferred MTP commit mismatch");
        sync_rows+=pending_rows;
        pending_rows=0;
        const double wait=ms(start);
        drain_ms+=wait;
        sync_ms+=wait;
    }
    // Only target-confirmed inputs enter the persistent cache. Pair token p
    // with target state p-1, including across prefill and verification batches.
    void commit(llama_context *target,const tokens &xs,int pos,int count,bool prefill=false) {
        commit_states(llama_get_embeddings_nextn(target),xs,pos,count,prefill);
    }
    // Confirmed states from a chain are temporary host copies. Always finish
    // those commits synchronously before their storage can be reused.
    void commit_states(const float *h,const tokens &xs,int pos,int count,bool prefill=false) {
        const auto start=Clock::now();
        require(!pending_rows && !chain.open,"overlapping MTP commits");
        require(count>0 && count<=int(xs.size()) && model->end()==pos,"MTP prefix mismatch");
        require(h!=nullptr,"missing target states");
        model->commit(xs.data(),carry.data(),h,pos,count,!(prefill && overlap));
        if(prefill && overlap) {
            pending_pos=pos;
            pending_rows=count;
            ++deferred;
            std::copy_n(h+(count-1)*carry.size(),carry.size(),carry.data());
            sync_ms+=ms(start);
            return;
        }
        moenet_native::shader_log.batch("commit",pos,count);
        std::copy_n(h+(count-1)*carry.size(),carry.size(),carry.data());
        require(model->end()==pos+count,"MTP commit mismatch");
        sync_ms+=ms(start);
        sync_rows+=count;
    }
    llama_token guess(llama_token token,int pos,const float *h) {
        const auto g=model->guess(token,pos,h);
        moenet_native::shader_log.batch("draft",pos,1);
        // Integer milli-logits make each decision reproducible offline.
        gaps.push_back(g.gap);
        return g.token;
    }
    // Sending ahead: keep the draft rows in the cache and draft on from the head's
    // own predicted state, until a wrong guess ends the chain. Then discard them
    // and commit the confirmed rows with the target's states.
    struct Chain {bool open=false; int begin=0,pos=0; llama_token next=0; std::vector<float> h;} chain;
    void open_chain(llama_token pending,int pos) {
        require(!pending_rows && !chain.open && model->end()==pos,"stale draft cache");
        chain.open=true; chain.begin=chain.pos=pos; chain.next=pending; chain.h=carry;
    }
    tokens extend_chain(int k) {
        const auto start=Clock::now();
        require(chain.open && k>=0,"invalid draft chain");
        gaps.clear();
        if(k==0) return {};
        tokens result;
        for(int j=0;j<k;j++) {
            chain.next=guess(chain.next,chain.pos,chain.h.data());
            ++chain.pos;
            result.push_back(chain.next);
            model->state(chain.h.data());
            if(llama_vocab_is_eog(vocab,chain.next)) break;
        }
        draft_ms+=ms(start);
        return result;
    }
    void close_chain() {
        require(chain.open && model->trim(chain.begin),"cannot discard draft KV");
        chain.open=false;
    }
    tokens predict(llama_token pending,int pos,int k,bool adaptive,const DraftCost *cost,int remaining,
                   const WanDepth *wan=nullptr,const WanMarginal *marginal=nullptr) {
        require(!pending_rows && !chain.open,"MTP prediction before commit barrier");
        gaps.clear();
        if(k==0) return {};
        const auto start=Clock::now();
        require(model->end()==pos,"stale draft cache");
        tokens result;
        std::vector<float> h=carry;
        for(int j=0;j<k;j++) {
            pending=guess(pending,pos+j,h.data());
            const int gap=gaps.back();
            result.push_back(pending);
            if(llama_vocab_is_eog(vocab,pending) || j+1==k) break;
            if(wan && !wan->extend(gaps)) break;
            if(marginal && !marginal->extend(gaps)) break;
            if(adaptive && gap<1500+300*j-250*trust[j]) break;
            if(cost && !cost->extend(gaps,trust,remaining)) break;
            model->state(h.data());
        }
        require(model->trim(pos),"cannot discard draft KV");
        draft_ms+=ms(start);
        return result;
    }
};
