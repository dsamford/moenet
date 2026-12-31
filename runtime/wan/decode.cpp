// Greedy inference with prompt-lookup or learned MTP speculation, using llama.cpp's
// public C ABI. A request never uses another request's tokens or KV state.
#include "platform.hpp"
#include "llama.h"
#include "ggml-backend.h"
#include "segment-context.hpp"
#include "state-ring.hpp"
#include "native-backend.hpp"
#include "shader-log.hpp"
extern "C" MOENET_IMPORT size_t moenet_cache_bytes(const llama_context *);
extern "C" MOENET_IMPORT size_t moenet_compute_bytes(const llama_context *);
#ifdef MOENET_FLASH
extern "C" MOENET_IMPORT void moenet_flash_end_request();
#endif
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <sstream>
#include <iomanip>
#include <vector>
#include <stdexcept>
#include <memory>
#include <array>
#include <deque>
#include <condition_variable>
#include <mutex>
#include <thread>
#include "best-score.hpp"
#include "coordinator.hpp"

extern "C" MOENET_IMPORT void moenet_segments(int);
extern "C" MOENET_IMPORT bool moenet_returns_head();
extern "C" MOENET_IMPORT bool moenet_seed_prefix_rows(llama_context *,int,int);
extern "C" MOENET_IMPORT void moenet_batch(int,int,float *,float *);
extern "C" MOENET_IMPORT bool moenet_captured();
extern "C" MOENET_IMPORT void moenet_phase(int);
extern "C" MOENET_IMPORT void moenet_submit(int,int,const float *);
extern "C" MOENET_IMPORT void moenet_collect(int,int,float *);

namespace {
using tokens=std::vector<llama_token>;
struct ForcedBatch {tokens rows; int keep;};
// Guesses in a chain's first batch, and in each batch sent before earlier replies are back.
struct AheadPattern {
    int first=0,next=0;
    bool valid() const {return first>=1 && next>=1 && first<=moenet_native::gpu_max_drafts-next;}
};
using Clock=std::chrono::steady_clock;
double ms(Clock::time_point t) {return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
void require(bool ok, const char *msg) {if(!ok) throw std::runtime_error(msg);}

// Find the most recent earlier occurrence of the last 3 tokens. Runs may overlap.
// Read only prompt tokens and already committed model output.
tokens propose(const tokens &history,int k) {
    constexpr int n=3;
    if(!k) return {};
    int end=int(history.size());
    for(int i=end-n-1;i>=0;--i) {
        if(std::equal(history.begin()+i,history.begin()+i+n,history.end()-n))
            return {history.begin()+i+n,history.begin()+std::min(end,i+n+k)};
    }
    return {};
}

#include "coordinator-llama.hpp"
#include "mtp.hpp"
#include "wan-history.hpp"
#include "wan-cost.hpp"
#include "digest.hpp"

// Coordinator blocks before the chain, with their own state. Blocks after the
// chain use the main context. Both advance through the same positions in order,
// the head up to depth batches earlier. Depth 1 never constructs this.
struct Split {
    struct Pending {int pos,rows; bool stale=false;}; // stale: thrown away, reply still to come
    std::unique_ptr<moenet_native::FirstBlocks> first;
    int depth; // in frames
    std::deque<Pending> pending;
    // A batch crosses the chain in frames of at most this many rows.
    int frame,frames=0; // frames: sent and not read
    std::vector<float> streams;
    // Prefill only. Where the coordinator's own time goes.
    double head_ms=0,submit_ms=0,wait_ms=0,tail_ms=0;
    int batches=0; // frames read
    bool ahead=false; // sending ahead

    Split(std::unique_ptr<moenet_native::FirstBlocks> blocks,int n,int frame_rows,int most_rows)
        :first(std::move(blocks)),depth(n),frame(frame_rows),streams(size_t(most_rows)*moenet_native::stream_width) {}
    int parts(int rows) const {return (rows+frame-1)/frame;}
    template<class F> void each_frame(int pos,int rows,size_t width,F f) {
        for(int i=0;i<rows;i+=frame) f(pos+i,std::min(frame,rows-i),streams.data()+size_t(i)*width);
    }
    void read(int pos,int rows) {
        each_frame(pos,rows,moenet_returns_head()?moenet_native::hidden_width:moenet_native::stream_width,moenet_collect);
        frames-=parts(rows);
    }
    void reset() {
        require(pending.empty() && !frames,"pipelined batches left from a previous request");
        first->clear();
        head_ms=submit_ms=wait_ms=tail_ms=0;
        batches=0;
        ahead=false;
    }
    void drop_reply() {
        const auto p=pending.front();
        const auto start=Clock::now();
        read(p.pos,p.rows);
        wait_ms+=ms(start);
        pending.pop_front();
    }
    // Every reply must be read, but a stale one only when something waits behind it.
    void discard() {for(auto &p:pending) p.stale=true;}
    void drain() {while(!pending.empty()) {require(pending.front().stale,"unread reply");drop_reply();}}
    void prepare_head(tokens &xs,int pos) {
        const int rows=int(xs.size());
        const auto start=Clock::now();
        first->run(xs.data(),pos,rows,streams.data());
        head_ms+=ms(start);
        moenet_native::shader_log.batch("head",pos,rows,true);
    }
    void submit(tokens &xs,int pos) {
        // A deeper prompt queue must not let discarded send-ahead replies
        // accumulate beyond the original verification window.
        const int limit=ahead?std::min(depth,16):depth;
        const int rows=int(xs.size());
        while(!pending.empty() && frames+parts(rows)>limit && pending.front().stale) drop_reply();
        require(frames+parts(rows)<=limit,"pipeline depth exceeded");
        prepare_head(xs,pos);
        const auto start=Clock::now();
        each_frame(pos,rows,moenet_native::stream_width,moenet_submit);
        frames+=parts(rows);
        submit_ms+=ms(start);
        pending.push_back({pos,rows});
    }
    // Leaves the tail phase selected for the caller's decode.
    void collect(int pos,int rows) {
        while(!pending.empty() && pending.front().stale) drop_reply();
        require(!pending.empty() && pending.front().pos==pos && pending.front().rows==rows,"pipeline order lost");
        const auto start=Clock::now();
        read(pos,rows);
        pending.pop_front();
        wait_ms+=ms(start);
        moenet_phase(2);
        moenet_batch(pos,rows,streams.data(),nullptr);
        batches+=parts(rows);
    }
};

struct Engine {
    llama_context *ctx;
    const llama_vocab *vocab;
    int n_vocab;
    Mtp *head;
    Digests digests;
    Split *split=nullptr;
    int rows=0; // prompt rows computed together
#ifdef MOENET_FLASH
    bool resident=false;
#endif
    bool audit=false;
    double hash_ms=0;
    void decode(tokens &xs,bool all,int position) {
        if(split) split->submit(xs,position);
        finish(xs,all,position);
    }
    // With a split coordinator this takes the oldest submitted batch.
    void finish(tokens &xs,bool all,int position) {
        require(!xs.empty() && int(xs.size())<=std::max(64,rows),"invalid target batch");
        if(split) split->collect(position,int(xs.size()));
        else if(std::getenv("MOENET_SEGMENTS")) moenet_batch(position,int(xs.size()),nullptr,nullptr);
        project(xs,all,position);
    }
    void project(tokens &xs,bool all,int position) {
        std::vector<int8_t> logits(xs.size(),all?1:0);
        logits.back()=1;
        // A normalized return has only the output projection on the GPU.
        // Preserve its last-row projection on every target microbatch. With
        // no logits ggml would prune all math and leave just a host callback.
        if(!all && split && moenet_returns_head()) {
            const size_t micro=llama_n_ubatch(ctx);
            for(size_t end=micro;end<xs.size();end+=micro) logits[end-1]=1;
        }
        // Checkpoints inside a longer prompt batch need their scores too.
        if(audit && !all && xs.size()>64) for(size_t i=0;i<xs.size();i++) if((position+int(i)+1)%64==0) logits[i]=1;
        llama_batch batch{};
        batch.n_tokens=int(xs.size());
        batch.token=xs.data();
        batch.logits=logits.data();
        // The preceding MTP commit can overlap the next split head and ordered
        // pipe receive. Fence before reusing the target output storage.
        if(head) head->drain();
        const auto start=Clock::now();
        require(llama_decode(ctx,batch)==0,"target decode failed");
        llama_synchronize(ctx);
        moenet_native::shader_log.batch(split?"tail":"target",position,batch.n_tokens,!split);
        if(split) {
            require(moenet_captured(),"target tail incomplete");
            split->tail_ms+=ms(start);
        }
    }
    // Prompt batches of more than one frame: run each local graph once at the start and once at the
    // long prefix. No frame enters the chain, so the workers see the usual warm-up only.
    void warm_wide(int prefix) {
        require(head!=nullptr && split && split->pending.empty(),"warm-up requires MTP and a split head");
        const auto start=Clock::now();
        const auto memory=llama_get_memory(ctx);
        llama_set_embeddings_nextn(ctx,true,false);
        llama_memory_clear(memory,true);
        split->reset();
        head->reset();
        tokens xs(rows,1);
        const auto run=[&](int pos) {
            split->prepare_head(xs,pos);
            std::fill(split->streams.begin(),split->streams.end(),1.f);
            moenet_phase(2);
            moenet_batch(pos,rows,split->streams.data(),nullptr);
            project(xs,false,pos);
            head->commit(ctx,xs,pos,rows);
        };
        run(0);
        if(prefix) {
            const int at=prefix-rows;
            require(moenet_seed_prefix_rows(ctx,at,rows) && head->model->seed(at,rows) && split->first->seed(at,rows),
                    "coordinator warm prefix failed");
            std::fill(head->carry.begin(),head->carry.end(),0.f);
            run(at);
        }
        std::fprintf(stderr,"MOENET_WARMUP_ROWS %d %.0f ms\n",rows,ms(start));
    }
    // Warm the short tile, then the same tile at the actual prompt boundary.
    // The MTP head sees every commit width and a target rollback as well as
    // single-token draft logits. Position zero clears each stage on real input.
    void warm(int tile,int prefix,int drafts=3) {
        require(head!=nullptr && tile>=8,"warm-up requires MTP");
        const auto start=Clock::now();
        const auto memory=llama_get_memory(ctx);
        llama_set_embeddings_nextn(ctx,true,false);
        llama_memory_clear(memory,true);
        if(split) split->reset();
        head->reset();
        const auto warm_batch=[&](tokens &xs,bool all,int pos) {
#ifdef MOENET_FLASH
            // The Flash supervisor has no inference channel until ready.
            // Run both real local graphs but substitute a bounded unit-RMS
            // vector for the remote normalized hidden rows. Never submit,
            // collect, or enqueue a frame, even on a failed warm-up.
            require(split && split->pending.empty() && moenet_returns_head(),"Flash warm-up requires a split head");
            split->prepare_head(xs,pos);
            std::fill_n(split->streams.data(),xs.size()*moenet_native::hidden_width,1.f);
            moenet_phase(2);
            moenet_batch(pos,int(xs.size()),split->streams.data(),nullptr);
            project(xs,all,pos);
#else
            decode(xs,all,pos);
#endif
        };
        const llama_token token=1;
        tokens xs(tile,token);
        warm_batch(xs,false,0);
        head->commit(ctx,xs,0,tile);
        if(prefix) {
            const int at=prefix-tile;
            require(!split || split->pending.empty(),"bad warm-up order");
            require(moenet_seed_prefix_rows(ctx,at,tile) && head->model->seed(at,tile) &&
                    (!split || split->first->seed(at,tile)),"coordinator warm prefix failed");
            std::fill(head->carry.begin(),head->carry.end(),0.f);
            warm_batch(xs,false,at);
            head->commit(ctx,xs,at,tile);
        }
        int pos=prefix?prefix:tile;
        for(int i=0;i<drafts+2;++i) {
            const int rows=i==0?drafts+1:drafts+2-i;
            const int committed=i==0?1:rows;
            head->predict(token,pos,rows-1,false,nullptr,rows);
            xs.assign(rows,token);
            warm_batch(xs,true,pos);
            head->commit(ctx,xs,pos,committed);
            pos+=committed;
            if(committed<rows) {
                require(llama_memory_seq_rm(memory,0,pos,-1) &&
                        llama_memory_seq_pos_max(memory,0)==pos-1,"warm-up rollback failed");
                if(split) require(split->pending.empty() && split->first->trim(pos),"warm-up head rollback failed");
            }
        }
#ifdef MOENET_FLASH
        head->drain();
        head->reset();
        split->reset();
        llama_memory_clear(memory,true);
        require(llama_memory_seq_pos_max(memory,0)==-1 &&
                split->first->end()==0 && head->model->end()==0,
                "Flash warm-up left cached positions");
#endif
        std::fprintf(stderr,"MOENET_WARMUP %.0f ms\n",ms(start));
    }
    llama_token best(int i,std::ostringstream *prefix=nullptr) {
        const float *scores=llama_get_logits_ith(ctx,i);
        require(scores!=nullptr,"target logits unavailable");
        const int pick=best_score(scores,n_vocab);
        require(pick>=0,"non-finite target logit");
        // One full FP32 digest per committed output, including the correction
        // and the next pass after a rollback. Never hash the untrusted tail.
        if(audit) {
            const auto start=Clock::now();
            if(prefix) *prefix<<'"'<<score_digest(scores,n_vocab)<<'"';
            else digests.add(scores,n_vocab);
            hash_ms+=ms(start);
        }
        return pick;
    }
    // A chain starts at the last confirmed token. Its first batch holds that token
    // and `first` guesses, each later one `next` guesses more, sent without waiting.
    // A reply confirms the guesses of its own batch and the first one of the next
    // batch. The first wrong guess ends the chain: the target's token replaces it and
    // every later batch is thrown away. Which rows form a batch depends only on the
    // pattern and the tokens, never on timing. Nothing unconfirmed is emitted.
    template<class Emit,class Done>
    void generate_ahead(AheadPattern pattern,int cap,const tokens &out,const tokens &history,int prompt,int n,int tile,
                        Emit emit,Done done,std::ostringstream &steps,int &abandoned) {
        struct Flight {tokens xs; int pos,number; bool ahead;};
        constexpr int window=moenet_native::gpu_max_drafts,longest=16; // longest: rows drafted from predicted states
        const size_t limit=size_t(std::min(moenet_native::ahead_batches,split->depth));
        std::deque<Flight> flight;
        std::deque<llama_token> guesses; // sent or being sent, not confirmed
        tokens confirmed;                // target inputs of this chain
        std::vector<float> states;       // and the target's states for them
        const size_t width=head->carry.size();
        const auto memory=llama_get_memory(ctx);
        int number=split->batches,start=0,sent=0,discarded=0;
        require(split->pending.empty() && prompt==n,"incomplete prefill");
        split->ahead=true;
        split->first->begin_ahead(n-((n-1)%tile+1),n);
        auto last=Clock::now();
        double drafts_before=head->draft_ms;
        const auto spent=[&]{return std::array<double,6>{split->head_ms,split->submit_ms,split->wait_ms,split->tail_ms,head->sync_ms,hash_ms};};
        auto before=spent();
        while(!done()) {
            // Includes projections for every batch submitted this step, even
            // if a later rejection makes its reply stale.
            int mtp_drafted=0;
            if(!head->chain.open) {
                start=sent=int(history.size())-1;
                head->open_chain(out.back(),start);
                confirmed.clear();
                states.clear();
            }
            while(flight.size()<limit) {
                const bool first=flight.empty();
                const int left=cap-1-int(out.size())-int(guesses.size());
                const int size=std::min(first?pattern.first:pattern.next,left);
                if(!first && (size<1 || int(guesses.size())+pattern.next>window || sent-start+size>longest ||
                              llama_vocab_is_eog(vocab,head->chain.next))) break;
                const auto drafted=head->extend_chain(size);
                mtp_drafted+=int(drafted.size());
                Flight f{{},sent,++number,!first};
                if(first) f.xs.push_back(out.back());
                f.xs.insert(f.xs.end(),drafted.begin(),drafted.end());
                guesses.insert(guesses.end(),drafted.begin(),drafted.end());
                split->submit(f.xs,f.pos);
                sent+=int(f.xs.size());
                flight.push_back(std::move(f));
            }
            Flight f=std::move(flight.front());
            flight.pop_front();
            const int rows=int(f.xs.size()),checked=rows-1+int(!flight.empty());
            require(checked>=0 && size_t(checked)<=guesses.size(),"incomplete draft chain");
            const tokens proposals(guesses.begin(),guesses.begin()+checked);
            const auto target_start=Clock::now();
            require(llama_memory_seq_pos_max(memory,0)==f.pos-1,"stale recurrent context");
            finish(f.xs,true,f.pos);
            const double target_ms=ms(target_start);
            const float *h=llama_get_embeddings_nextn(ctx);
            require(h!=nullptr,"missing target states");
            int accepted=0,committed=0;
            bool over=false;
            while(committed<rows && !over && !done()) {
                const auto token=best(committed);
                const bool hit=!guesses.empty() && token==guesses.front();
                emit(token);
                ++committed;
                if(hit) {guesses.pop_front();++accepted;}
                else over=true;
            }
            const int thrown=discarded;
            discarded=0;
            const auto commit_start=Clock::now();
            confirmed.insert(confirmed.end(),f.xs.begin(),f.xs.begin()+committed);
            states.insert(states.end(),h,h+size_t(committed)*width);
            if(done()) {
                abandoned=int(flight.size());
            } else if(over) {
                discarded=int(flight.size());
                flight.clear();
                guesses.clear();
                split->discard();
                head->close_chain();
                for(int i=0;i<int(confirmed.size());i+=moenet_native::ahead_rows) {
                    const int size=std::min(moenet_native::ahead_rows,int(confirmed.size())-i);
                    head->commit_states(states.data()+size_t(i)*width,tokens(confirmed.begin()+i,confirmed.begin()+i+size),start+i,size);
                }
                if(committed<rows) require(llama_memory_seq_rm(memory,0,f.pos+committed,-1) &&
                    llama_memory_seq_pos_max(memory,0)==f.pos+committed-1,"target rollback failed");
            }
            const auto now=Clock::now();
            if(steps.tellp()>0) steps<<',';
            // Steps overlap: the parts lie inside ms, but include other batches' work.
            steps<<std::setprecision(12)<<"{\"batch\":"<<f.number<<",\"ahead\":\""<<(f.ahead?"used":thrown?"discarded":"none")
                 <<"\",\"discarded\":"<<thrown<<",\"rows\":"<<rows<<",\"mtpDrafted\":"<<mtp_drafted
                 <<",\"draftMs\":"<<(head->draft_ms-drafts_before)
                 <<",\"targetMs\":"<<target_ms<<",\"commitMs\":"<<ms(commit_start);
            const auto parts=spent();
            const char *names[]={"headMs","submitMs","waitMs","tailMs","syncMs","hashMs"};
            for(size_t i=0;i<parts.size();i++) steps<<",\""<<names[i]<<"\":"<<(parts[i]-before[i]);
            before=parts;
            steps<<",\"proposals\":[";
            for(size_t i=0;i<proposals.size();i++) steps<<(i?",":"")<<proposals[i];
            steps<<"],\"draft\":"<<checked<<",\"accepted\":"<<accepted<<",\"committed\":"<<committed<<",\"replay\":0,\"ms\":"
                 <<std::chrono::duration<double,std::milli>(now-last).count()<<"}";
            last=now;
            drafts_before=head->draft_ms;
        }
        // The route must be idle before the result line.
        split->discard();
        split->drain();
        split->ahead=false;
        split->first->end_ahead();
    }
    // With `given`, the prompt is a list of token ids. It has no checkpoints and
    // any length that fits. Otherwise `str` is the built-in text.
    void run(int k,int cap,const std::string &str,const tokens &oracle,const DraftCost &cost,const std::vector<ForcedBatch> &tape,
             int cost_format,AheadPattern pattern,const tokens *given=nullptr) {
        const bool adaptive=k==-1,probe=k==-2,responsive=k==-5,online=k==-4||responsive,net=k==-3||online;
        const bool shadow=k==-11,ahead=k==-12,extend=k==-13;
        const bool priced=k==-10,wan=k==-6||priced,use_history=k==-9,marginal=k==-7||use_history,forced=k==-8||shadow;
        WanCost controller(moenet_returns_head(),cost_format);
        WanMarginal learned_cost;
        if(moenet_returns_head()) learned_cost.extra_kib=48;
        WanDepth depth;
        OnlineCost estimator;
        if(adaptive||probe||net||wan||marginal||forced||extend) {
            require(head!=nullptr,"adaptive and recovery modes require MTP");
            require(!(wan||marginal||forced||extend)||std::getenv("MOENET_STRICT_GPU"),"WAN depth requires GPU workers");
            k=(wan||marginal||forced||extend)?moenet_native::gpu_max_drafts:3;
        }
        if(ahead) {
            require(head && split && split->depth>1 && moenet_native::send_ahead() && pattern.valid(),"sending ahead was not negotiated");
            k=moenet_native::gpu_max_drafts;
        }
        require(probe?(int(oracle.size())==cap && cap==14):oracle.empty(),"invalid recovery fixture");
        audit=head!=nullptr;
        double digest_ms=0;
        digests.take(digest_ms);
        require(k>=0 && k<=16 && cap>=2 && cap<=4096 && (given || (!str.empty() &&
                str.size()<=moenet_native::max_prompt_bytes && str.find_first_of("\r\n")==std::string::npos)),
                "invalid input");
        const bool learned=head && k>0;
        const bool gpu_steps=learned && std::getenv("MOENET_STRICT_GPU");
        if(head) {
            require((k<=3||((gpu_steps||ahead)&&k<=moenet_native::gpu_max_drafts)) && llama_n_rs_seq(ctx)>=unsigned(k),"MTP width exceeds rollback window");
            llama_set_embeddings_nextn(ctx,learned,false);
            head->reset();
        }
        tokens history(llama_n_ctx(ctx));
        // Only the explicitly templated Nano instruction fixtures use control tokens.
        const bool instructed=str.rfind("[MODEL_SETTINGS]",0)==0;
        int n;
        if(given) {
            require(given->size()<=history.size(),"prompt plus output cap exceeds context");
            n=int(given->size());
            std::copy(given->begin(),given->end(),history.begin());
        } else n=llama_tokenize(vocab,str.data(),int(str.size()),history.data(),int(history.size()),true,instructed);
#ifdef MOENET_FLASH
        // An explicit capacity trial takes an exact token prefix, including
        // any BOS. Never truncate normal requests or guess a byte boundary.
        if (!given && std::getenv("MOENET_FLASH_FILL")) {
            const int target=int(llama_n_ctx(ctx))-cap;
            require(target>0 && std::getenv("MOENET_PREFIX_CHECK") &&
                    target==std::stoi(std::getenv("MOENET_PREFIX_CHECK")),
                    "Flash fill needs a matching audited prefix");
            if (n<0) {
                // llama_tokenize reports the required buffer size negated.
                require(n>=-(moenet_native::max_prompt_bytes+2),"Flash tokenization failed");
                history.resize(size_t(-n));
                n=llama_tokenize(vocab,str.data(),int(str.size()),history.data(),int(history.size()),true,instructed);
            }
            require(n>=target,"not enough tokens for the requested Flash prefix");
            n=target;
        }
#endif
        require(n>0 && n<=int(llama_n_ctx(ctx))-cap,"prompt plus output cap exceeds context or tokenization failed");
        history.resize(n);
        const char *stage=given?nullptr:std::getenv("MOENET_PREFIX_CHECK");
        if(stage) require(audit && n==std::stoi(stage),"unexpected prefix-check token count");
        std::ostringstream prefixes;
        llama_memory_t memory=llama_get_memory(ctx);
        llama_memory_clear(memory,true);
        if(split) split->reset();
        require(llama_memory_seq_pos_max(memory,0)==-1 &&
                (!split || split->first->end()==0) && (!head || head->model->end()==0),
                "request did not start with empty memory");
        const auto start=Clock::now();
        const int tile=rows;
        // The first batches enter the chain ahead of their predecessors' replies.
        // The tail, prediction head and checkpoints still run strictly in order.
        int submitted=0;
        // Keep a short final frame separate. Otherwise b13735 can
        // rebalance the preceding microbatch to fill its rollback tail.
        const auto take=[&](int i) {
            const int count=std::min(tile,n-i);
            return split && tile>split->frame && count>split->frame ? count-count%split->frame : count;
        };
        const auto tokens_at=[&](int i){return tokens(history.begin()+i,history.begin()+i+take(i));};
        for(int i=0;i<n;i+=take(i)) {
            tokens p=tokens_at(i);
            if(split) {
                while(submitted<n && split->frames+split->parts(take(submitted))<=split->depth) {
                    tokens q=tokens_at(submitted);
                    split->submit(q,submitted);
                    submitted+=int(q.size());
                }
                finish(p,false,i);
            } else decode(p,false,i);
            if(learned) head->commit(ctx,p,i,int(p.size()),true);
            const int completed=i+int(p.size());
            // The final row of each prefill batch already has logits. Audit
            // that next-token decision without decoding or appending it.
            if(stage) for(int at=i+1;at<=completed;at++) if(at%64==0 || at==n) {
                // GPU tiles before the first checkpoint have written no entries yet.
                if(prefixes.tellp()>0) prefixes<<',';
                prefixes<<'['<<at<<',';
                std::ostringstream digest;
                const int next=best(at==completed?-1:at-i-1,&digest);
                prefixes<<next<<','<<digest.str()<<']';
            }
            if(std::getenv("MOENET_LONG_CHECK") && (completed%512==0 || completed==n))
                std::fprintf(stderr,"MOENET_PREFILL %d/%d\n",completed,n);
        }
        if(split) require(split->pending.empty() && submitted==n,"incomplete pipelined prefill");
        if(head) head->drain();
        tokens out;
        auto emit=[&](llama_token t){out.push_back(t);history.push_back(t);};
        emit(best(-1));
        const double first=ms(start);
#ifdef MOENET_FLASH
        const bool timing=head && std::getenv("MOENET_GPU_TIMING");
#else
        const bool timing=(stage || given) && head && std::getenv("MOENET_GPU_TIMING");
#endif
        if(timing) std::fprintf(stderr,"MOENET_GPU_PREFILL_MS %.3f MTP_SYNC_MS %.3f\n",first,head->sync_ms);
        if(timing && head->overlap) std::fprintf(stderr,"MOENET_GPU_MTP_OVERLAP COMMITS %d DRAIN_MS %.3f\n",
            head->deferred,head->drain_ms);
        if(timing && split) std::fprintf(stderr,"MOENET_GPU_PIPELINE DEPTH %d BATCHES %d HEAD_MS %.3f SUBMIT_MS %.3f WAIT_MS %.3f TAIL_MS %.3f\n",
            split->depth,split->batches,split->head_ms,split->submit_ms,split->wait_ms,split->tail_ms);
        auto done=[&](){return int(out.size())>=cap || (!forced && llama_vocab_is_eog(vocab,out.back()));};
        std::ostringstream steps;
        size_t maxCheckpoint=0;
        int step=0;
        int abandoned=0;
        if(ahead) {
            generate_ahead(pattern,cap,out,history,submitted,n,split->frame,emit,done,steps,abandoned);
        } else
        while(!done()) {
            auto begin=Clock::now();
            const int remaining=cap-int(out.size());
            const int pos=int(history.size())-1;
            const int width=std::min(priced?controller.depth():k,remaining-1);
            const auto quote=responsive?estimator.responsive(cost):online?estimator.quote(cost):OnlineCost::Quote{};
            const auto *price=online?&quote.price:net?&cost:nullptr;
            const double prior_drafts=learned?head->draft_ms:0;
            const double prior_parts[]={split?split->head_ms:0,split?split->submit_ms:0,split?split->wait_ms:0,
                                        split?split->tail_ms:0,head?head->sync_ms:0,hash_ms};
            const auto *record=forced?&tape.at(step):nullptr;
            // Exercise the real MTP prediction and cache rollback without
            // letting it choose the target's inputs, width or retained rows.
            // The pending token is from the tape even after an argmax differs.
            tokens shadow_proposals;
            if(shadow) {
                shadow_proposals=head->predict(record->rows.front(),pos,int(record->rows.size())-1,
                                               false,nullptr,remaining);
            }
            tokens guess;
            int64_t lookup_us=0;
            if(use_history) {
                const auto lookup_start=Clock::now();
                guess=history_proposal(out,width);
                lookup_us=std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-lookup_start).count();
            }
            const bool from_history=!guess.empty();
            if(from_history) {
                // Skip the speculative MTP pass only. Target scoring,
                // correction, MTP commit and rollback below are unchanged.
                head->gaps.clear();
            } else {
                guess=record?tokens(record->rows.begin()+1,record->rows.end()):
                    learned?head->predict(out.back(),pos,extend?std::min(width,4):width,adaptive,price,remaining,wan&&!priced?&depth:nullptr,
                                          marginal?&learned_cost:nullptr):propose(history,width);
            }
            // No second outstanding decode batch. A wrong prefix can discard
            // all seven guesses using the existing one-batch rollback window.
            const int mtp_rows=int(guess.size());
            if(extend && mtp_rows==4 && !llama_vocab_is_eog(vocab,guess.back())) {
                const auto suffix=ahead_suffix(out,guess,width);
                guess.insert(guess.end(),suffix.begin(),suffix.end());
            }
            // Dedicated, untimed recovery challenge only. Supply a valid
            // prefix of length 0,1,2,3 then a deliberately incorrect suffix.
            // The target still decides all emissions and the next position.
            if(probe && step<4) {
                require(width==3,"short recovery prefix");
                guess.resize(3);
                for(int j=0;j<3;j++) {
                    auto t=oracle[out.size()+j];
                    guess[j]=j<step?t:(t==1032?1033:1032);
                }
            }
            tokens xs{record?record->rows.front():out.back()};
            xs.insert(xs.end(),guess.begin(),guess.end());
            std::vector<uint8_t> saved;
            require(pos+int(xs.size())<=int(llama_n_ctx(ctx)),"replay batch exceeds context");
            require(llama_memory_seq_pos_max(memory,0)==pos-1,"stale recurrent context");
            if(!learned && !guess.empty()){
                saved.resize(llama_state_seq_get_size(ctx,0));
                require(saved.size() && llama_state_seq_get_data(ctx,saved.data(),saved.size(),0)==saved.size(),
                    "failed to checkpoint KV or recurrent state");
                maxCheckpoint=std::max(maxCheckpoint,saved.size());
            }
            // One target pass scores [last committed token, draft ...]. The
            // final row yields a bonus iff every proposed token was accepted.
            const auto target_start=Clock::now();
            decode(xs,true,pos);
            const auto target_us=std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-target_start).count();
            int accepted=0,committed=0,replay=0;
            std::ostringstream ranking;
            if(record) {
                // Score retained rows against the recorded input. The next
                // batch consumes its own recorded token, never this argmax.
                for(int j=0;j<record->keep;++j) {
                    auto winner=best(j);
                    const float *scores=llama_get_logits_ith(ctx,j);
                    int second=winner==0?1:0;
                    for(int v=0;v<n_vocab;++v) if(v!=winner && scores[v]>scores[second]) second=v;
                    ranking<<(j?",":"")<<std::setprecision(9)<<"["<<winner<<","<<scores[winner]
                           <<","<<second<<","<<scores[second]<<"]";
                    emit(winner);
                    ++committed;
                }
            } else
            for(int j=0;j<int(xs.size());j++){
                auto next=best(j);
                const bool hit=j<int(guess.size()) && next==guess[j];
                emit(next); ++committed;
                if(hit) ++accepted;
                if(!hit || done()) break;
            }
            const auto commit_start=gpu_steps?Clock::now():Clock::time_point{};
            int trimmed=0;
            if(learned && !done()) {
                head->commit(ctx,xs,pos,committed);
                trimmed=int(xs.size())-committed;
                if(trimmed) {
                    // Roll back attention, indexer and recurrent state within
                    // this target batch. No second sweep of the remote banks.
                    require(llama_memory_seq_rm(memory,0,pos+committed,-1) &&
                        llama_memory_seq_pos_max(memory,0)==pos+committed-1,"target rollback failed");
                    if(split) require(split->pending.empty() && split->first->trim(pos+committed),"coordinator head rollback failed");
                }
            } else if(!done() && committed<int(xs.size())){
                // Nano has recurrent layers. Retain no state from the rejected
                // tail. Replay the prior input and accepted prefix, leaving
                // the target's correction pending as the next input.
                llama_memory_clear(memory,true);
                require(llama_state_seq_set_data(ctx,saved.data(),saved.size(),0)==saved.size(),
                    "failed to restore KV or recurrent state");
                xs.resize(committed);
                decode(xs,false,pos);
                replay=committed;
            }
            const double commit_ms=gpu_steps && !done()?ms(commit_start):0;
            if(adaptive||net) head->observe(accepted,int(guess.size()));
            const auto elapsed_us=std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-begin).count();
            if(steps.tellp()>0) steps<<',';
            steps<<"{";
            if(extend) {
                steps<<"\"extendProposed\":"<<(int(guess.size())-mtp_rows)
                     <<",\"extendAccepted\":"<<std::max(0,accepted-mtp_rows)<<",";
            }
            if(wan || marginal || extend) {
                const auto draft_us=std::llround(1000*(head->draft_ms-prior_drafts));
                steps<<"\"elapsedUs\":"<<elapsed_us<<",\"draftUs\":"<<draft_us<<",";
                if(use_history)
                    steps<<"\"source\":\""<<(from_history?"history":"mtp")<<"\",\"lookupUs\":"<<lookup_us<<",";
                // Lookup hits provide no evidence of MTP cost or accuracy.
                if(priced) controller.observe(int(guess.size()),accepted,elapsed_us,draft_us,target_us);
                else if(wan) depth.observe(int(guess.size()),accepted,committed,elapsed_us,draft_us);
                else if(marginal && !from_history) learned_cost.observe(int(guess.size()),accepted,committed,elapsed_us,draft_us,target_us);
            }
            if(gpu_steps) {
                // Exclusive draft, target (including the WAN) and commit /
                // rollback intervals. s.ms also includes scoring and hashing.
                steps<<std::setprecision(12)<<"\"draftMs\":"<<(head->draft_ms-prior_drafts)
                     <<",\"targetMs\":"<<(target_us/1000.0)<<",\"commitMs\":"<<commit_ms<<",";
                // Parts of targetMs (the first four), of commitMs, and of the rest of ms.
                if(split) steps<<"\"headMs\":"<<(split->head_ms-prior_parts[0])<<",\"submitMs\":"<<(split->submit_ms-prior_parts[1])
                     <<",\"waitMs\":"<<(split->wait_ms-prior_parts[2])<<",\"tailMs\":"<<(split->tail_ms-prior_parts[3])
                     <<",\"syncMs\":"<<(head->sync_ms-prior_parts[4])<<",\"hashMs\":"<<(hash_ms-prior_parts[5])<<",";
            }
            if(online) {
                const auto draft_us=std::llround(1000*(head->draft_ms-prior_drafts));
                steps<<"\"elapsedUs\":"<<elapsed_us<<",\"targetUs\":"<<target_us<<",\"draftUs\":"<<draft_us
                     <<",\"quote\":{\"samples\":"<<estimator.recent.size()<<",\"pairs\":"<<quote.pairs
                     <<",\"baseUs\":"<<price->base_us<<",\"extraUs\":"<<price->extra_us
                     <<",\"headUs\":"<<quote.draft_row_us;
                if(responsive) steps<<",\"change\":"<<quote.change<<",\"tokenUs\":"<<price->token_us;
                steps<<"},";
                if(!done() && !guess.empty())
                    estimator.observe({int(guess.size()),elapsed_us,draft_us,target_us,committed});
            }
            if(head) {
                if(forced) steps<<"\"ranking\":["<<ranking.str()<<"],";
                if(shadow) {
                    steps<<"\"shadowProposals\":[";
                    for(size_t i=0;i<shadow_proposals.size();i++) steps<<(i?",":"")<<shadow_proposals[i];
                    steps<<"],";
                }
                if(learned && !probe && !forced) {
                    steps<<"\"gaps\":[";
                    for(size_t i=0;i<head->gaps.size();i++) steps<<(i?",":"")<<head->gaps[i];
                    steps<<"],";
                }
                steps<<"\"trimmed\":"<<trimmed<<",\"proposals\":[";
                for(size_t i=0;i<guess.size();i++) steps<<(i?",":"")<<guess[i];
                steps<<"],";
            }
            steps<<"\"draft\":"<<guess.size()<<",\"accepted\":"<<accepted
                 <<",\"committed\":"<<committed<<",\"replay\":"<<replay<<",\"ms\":"
                 <<std::setprecision(12)<<(elapsed_us/1000.0)<<"}";
            ++step;
        }
        const auto hashes=digests.take(digest_ms);
        const double elapsed=ms(start);
        if(timing) std::fprintf(stderr,"MOENET_GPU_GENERATED %zu WALL_MS %.3f DRAFT_MS %.3f SYNC_MS %.3f\n",
            out.size(),elapsed,head->draft_ms,head->sync_ms);
        std::vector<char> text(32768);
        // Show markers such as [THINK] in the answer to a given prompt, but
        // not the token that ends it. The token list keeps that one.
        const int shown=int(out.size())-int(given && llama_vocab_is_eog(vocab,out.back()));
        const auto detokenize=[&](){return llama_detokenize(vocab,out.data(),shown,text.data(),int(text.size()),!given,given!=nullptr);};
        int length=detokenize();
        if(length<0 && length!=INT32_MIN) {
            text.resize(size_t(-length));
            length=detokenize();
        }
        require(length>=0,"detokenization failed");
        const size_t peak=moenet_os::peak_memory();
        require(peak!=0,"memory accounting failed");
        std::ostringstream listed;
        for(size_t i=0;i<hashes.size();++i) listed<<(i?",":"")<<'"'<<hashes[i]<<'"';
#ifdef MOENET_FLASH
        if(resident) {
            require(split && split->pending.empty() && head && !head->pending_rows,
                    "Flash request still has pending batches");
            moenet_flash_end_request();
        }
#endif
        std::cout<<std::setprecision(10)<<"{";
        if(extend) std::cout<<"\"extendPolicyVersion\":2,";
        if(instructed) std::cout<<"\"instructionTemplateVersion\":1,";
        if(stage) std::cout<<"\"prefixes\":["<<prefixes.str()<<"],";
        if(head) head->model->evidence(std::cout,head->sync_rows);
        if(net) std::cout<<"\"cost\":{\"fixedUs\":"<<cost.fixed_us<<",\"rowUs\":"<<cost.row_us
                        <<",\"baseUs\":"<<cost.base_us<<",\"extraUs\":"<<cost.extra_us<<"},";
        if(head) std::cout<<"\"logitHashes\":["<<listed.str()<<"],\"hashMs\":"<<digest_ms<<",\"stop\":\""
            <<(llama_vocab_is_eog(vocab,out.back())?"eog":"cap")<<"\","
            <<"\"method\":\""<<(ahead?"ahead":forced?"prefix-replay":extend?"extend":use_history?"history":marginal?"marginal":priced?"cost":wan?"wan":probe?"probe":responsive?"responsive":online?"online":net?"network":adaptive?"adaptive":learned?"mtp":"greedy")<<"\",\"draftMs\":"<<head->draft_ms
            <<",\"syncMs\":"<<head->sync_ms<<",\"syncRows\":"<<head->sync_rows<<",";
        if(ahead) std::cout<<"\"pattern\":["<<pattern.first<<","<<pattern.next<<"],\"abandoned\":"<<abandoned<<",";
        std::cout<<"\"promptTokens\":"<<n<<",\"generatedTokens\":"<<out.size()
                 <<",\"firstTokenMs\":"<<first<<",\"wallMs\":"<<elapsed<<",\"checkpointBytes\":"<<maxCheckpoint
                 <<",\"peakWorkingSet\":"<<peak<<",\"steps\":["<<steps.str()
                 <<"],\"tokens\":[";
        for(size_t i=0;i<out.size();++i) std::cout<<(i?",":"")<<out[i];
        std::cout<<"],\"hex\":\""<<std::hex<<std::setfill('0');
        for(int i=0;i<length;i++) std::cout<<std::setw(2)<<int((unsigned char)text[i]);
        std::cout<<std::dec<<"\"}"<<std::endl;
    }
};

// `moenet-decode --tokenize MODEL` turns a prompt into token ids on the CPU. It
// loads the vocabulary only. Every input line is one piece in order:
//   id N        one token id, checked against the vocabulary
//   control HEX the name of one control token, such as [INST]
//   text HEX    UTF-8 text, in which such a name is ordinary text
// The text must come back from its tokens byte for byte.
std::string unhex(const std::string &hex) {
    require(!hex.empty() && hex.size()%2==0 && hex.size()<=2*size_t(moenet_native::max_prompt_bytes),"bad piece length");
    std::string out(hex.size()/2,'\0');
    for(size_t i=0;i<out.size();++i) {
        unsigned value=0;
        const auto *at=hex.data()+2*i;
        const auto parsed=std::from_chars(at,at+2,value,16);
        require(parsed.ec==std::errc{} && parsed.ptr==at+2,"bad piece encoding");
        out[i]=char(value);
    }
    return out;
}

void tokenize_prompt(const char *file) {
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.vocab_only=true;
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(file,mp),llama_model_free);
    require(model!=nullptr,"cannot load the vocabulary");
    const auto *vocab=llama_model_get_vocab(model.get());
    const int n_vocab=llama_vocab_n_tokens(vocab);
    const auto pieces=[&](const std::string &text,bool special) {
        tokens ids(text.size()+8);
        const int n=llama_tokenize(vocab,text.data(),int(text.size()),ids.data(),int(ids.size()),false,special);
        require(n>=0,"tokenization failed");
        ids.resize(n);
        return ids;
    };
    tokens all;
    std::string line;
    while(std::getline(std::cin,line)) {
        const auto space=line.find(' ');
        require(space!=std::string::npos,"bad piece");
        const std::string kind=line.substr(0,space),value=line.substr(space+1);
        if(kind=="id") {
            int id=-1;
            const auto end=value.data()+value.size();
            const auto parsed=std::from_chars(value.data(),end,id);
            require(parsed.ec==std::errc{} && parsed.ptr==end && id>=0 && id<n_vocab,"token id outside the vocabulary");
            all.push_back(id);
        } else if(kind=="control") {
            const auto ids=pieces(unhex(value),true);
            require(ids.size()==1 && llama_vocab_is_control(vocab,ids[0]),"the model has no such control token");
            all.push_back(ids[0]);
        } else {
            require(kind=="text","bad piece");
            const auto text=unhex(value);
            const auto ids=pieces(text,false);
            std::string back;
            for(const auto id:ids) {
                char piece[4096]; // The longest token has 2,048 bytes.
                const int n=llama_token_to_piece(vocab,id,piece,int(sizeof(piece)),0,true);
                require(n>=0 && !llama_vocab_is_control(vocab,id),"unexpected token in the text");
                back.append(piece,size_t(n));
            }
            require(back==text,"the vocabulary cannot represent this text exactly");
            all.insert(all.end(),ids.begin(),ids.end());
        }
    }
    const char *chat=llama_model_chat_template(model.get(),nullptr);
    std::cout<<"{\"tokenizer\":1,\"vocabulary\":"<<n_vocab<<",\"chatTemplate\":\""<<std::hex<<std::setfill('0');
    for(const char *c=chat;c && *c;++c) std::cout<<std::setw(2)<<int((unsigned char)*c);
    std::cout<<std::dec<<"\",\"tokens\":[";
    for(size_t i=0;i<all.size();++i) std::cout<<(i?",":"")<<all[i];
    std::cout<<"]}"<<std::endl;
}
}

#ifdef MOENET_FLASH
extern "C" MOENET_IMPORT int moenet_flash_width();
#endif
int main(int argc,char **argv) {
    try {
        if(argc==3 && !std::strcmp(argv[1],"--tokenize")) {
            try {tokenize_prompt(argv[2]);}
            catch(const std::exception &e) {
                std::cerr<<"moenet-tokenize: "<<e.what()<<std::endl;
                return 1;
            }
            return 0;
        }
        moenet_native::shader_log.start();
        require(argc==3 || argc==4,"usage: moenet-decode MODEL THREADS [MTP.gguf]");
#ifdef MOENET_FLASH
        require(moenet_flash_width()==5632 && argc==4 && std::getenv("MOENET_SEGMENTS") &&
                std::getenv("MOENET_STRICT_GPU") && moenet_native::return_head() &&
                !std::getenv("MOENET_SEND_AHEAD"),
                "Flash requires a matching compact GPU chain with MTP and head return");
#endif
        const int context=moenet_native::context_size();
        const int threads=std::stoi(argv[2]);
        require(threads>0 && threads<=128,"bad thread count");
        if(std::getenv("MOENET_SEGMENTS")) {
            require(argc==4 && std::getenv("MOENET_THIN"),"segments require compact spine and MTP");
            moenet_segments(0);
        }
        require(moenet_os::set_env("MOENET_MTP_REF",argc==4?"1":""),"cannot configure CPU reference mode");
        const char *strict=std::getenv("MOENET_STRICT_GPU");
        require(!strict || (argc==4 && std::getenv("MOENET_CHAIN")),"strict GPU requires the MTP chain");
        const int tile=strict?moenet_native::gpu_rows():64;
        const int depth=moenet_native::pipeline_depth(std::getenv("MOENET_PIPELINE"),tile);
        require(depth==1 || (argc==4 && std::getenv("MOENET_SEGMENTS") && std::getenv("MOENET_CHAIN")),
                "pipelining requires the MTP chain");
        // Rows of a prompt batch on the coordinator. One frame unless the operator chooses more.
        const int wide=strict && depth>1?moenet_native::coordinator_rows(tile,depth):tile;
        require(wide!=tile || !std::getenv("MOENET_COORDINATOR_ROWS"),"MOENET_COORDINATOR_ROWS requires a pipelined strict GPU decoder");
        const auto profile=moenet_native::init_backend(argc==4 && !strict);
        auto mp=llama_model_default_params();
        ggml_backend_dev_t devices[]={strict?moenet_native::strict_device(strict):nullptr,nullptr};
        mp.devices=devices;
        mp.n_gpu_layers=strict?-1:0;
        if(strict) {mp.split_mode=LLAMA_SPLIT_MODE_NONE; mp.main_gpu=0;}
        mp.use_extra_bufts=false;
        mp.load_mode=LLAMA_LOAD_MODE_MMAP;
        std::unique_ptr<llama_model,decltype(&llama_model_free)> model(
            llama_model_load_from_file(argv[1],mp),llama_model_free);
        require(model!=nullptr,"cannot load Nano");
        require(llama_model_n_layer(model.get())==moenet_native::trunk_blocks && llama_model_n_embd(model.get())==moenet_native::hidden_width,"unexpected model geometry");
        auto cp=llama_context_default_params();
        cp.n_ctx=context;
        cp.n_batch=cp.n_ubatch=wide;
        cp.n_threads=cp.n_threads_batch=threads;
        cp.offload_kqv=cp.op_offload=strict!=nullptr;
        const int drafts=strict?moenet_native::gpu_drafts():3;
        if(argc==4) {
            cp.n_rs_seq=drafts;
            // Keep greedy and multi-row verification on the same attention
            // computation path instead of switching fused CPU kernels.
            cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
        }
        const bool return_head=moenet_returns_head();
        require(return_head==bool(std::getenv("MOENET_RETURN_HEAD")) && (!return_head || (strict && depth>1)),
                "head return requires a pipelined strict GPU decoder");
        if(depth>1) moenet_phase(2);
        const bool cuda=strict && std::strncmp(strict,"CUDA",4)==0;
        auto target_cp=cp;
#ifdef MOENET_FLASH
        target_cp.n_batch=target_cp.n_ubatch=moenet_native::flash_target_capacity(cp.n_batch,cp.n_rs_seq);
#endif
        // The target sees one logical batch but uses the original CUDA
        // reduction shapes. Only the draft may change its arithmetic.
        if(cuda && wide>tile) target_cp.n_ubatch=tile;
        std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(model.get(),target_cp),llama_free);
        require(ctx!=nullptr,"cannot initialize context");
#ifdef MOENET_FLASH
        require(llama_n_ubatch(ctx.get())>=target_cp.n_ubatch,"insufficient Flash target rollback capacity");
#endif
        require(llama_n_ctx(ctx.get())==cp.n_ctx,"unexpected decoder context capacity");
        auto vocab=llama_model_get_vocab(model.get());
        std::unique_ptr<Mtp> head;
        if(argc==4) head=std::make_unique<Mtp>(std::make_unique<LlamaDraft>(argv[3],ctx.get(),mp,cp),vocab);
        if(head) head->overlap=cuda && depth>1 && std::getenv("MOENET_CUDA_OVERLAP");
        std::unique_ptr<Split> split;
        if(depth>1) split=std::make_unique<Split>(std::make_unique<LlamaFirst>(model.get(),target_cp),depth,tile,std::max(64,wide));
        Engine engine{ctx.get(),vocab,llama_vocab_n_tokens(vocab),head.get()};
        engine.split=split.get();
        engine.rows=wide;
#ifdef MOENET_FLASH
        if(const auto *mode=std::getenv("MOENET_FLASH_RESIDENT")) {
            require(std::strcmp(mode,"1")==0,"invalid MOENET_FLASH_RESIDENT");
            engine.resident=true;
        }
        // Warm the fixed-three Flash verifier, independent of the larger
        // rollback allocation used by the chain.
        constexpr int warm_drafts=3;
#else
        const int warm_drafts=drafts;
#endif
        const bool warmup=std::getenv("MOENET_WARMUP")!=nullptr;
        const int warm_prefix=warmup && strict?moenet_native::warm_prefix(context):0;
        const int warm_batches=warmup?1+int(warm_prefix!=0)+warm_drafts+2:0;
        const auto warm_start=Clock::now();
        if(warmup && wide!=tile) engine.warm_wide(warm_prefix);
        if(warmup) engine.warm(tile,warm_prefix,warm_drafts);
        const auto warm_ms=warmup?ms(warm_start):0.0;
        // Both coordinator contexts own target state. The MTP sidecar is separate.
        const auto target_cache=moenet_cache_bytes(ctx.get())+(split?split->first->cache_bytes():0);
        std::cout<<"{";
        const auto scratch=moenet_compute_bytes(ctx.get())+(split?split->first->compute_bytes():0)
                           +(head?head->model->compute_bytes():0);
#ifdef MOENET_FLASH
        if(engine.resident) std::cout<<"\"flashResidentVersion\":1,";
        std::cout<<"\"flashProtocol\":1,\"flashLocalWarmupVersion\":1,\"computeBytes\":"<<scratch
                 <<",\"mtpRows\":"<<(head?head->model->most_rows():0)<<",";
#else
        if(cuda) std::cout<<"\"computeBytes\":"<<scratch<<",\"mtpRows\":"<<head->model->most_rows()<<",";
#endif
        if(cuda) std::cout<<"\"cudaDevice\":\""<<strict<<"\",\"cudaPci\":\""
            <<std::getenv("MOENET_COORDINATOR_PCI")<<"\",\"cudaOverlap\":"<<(head->overlap?"true":"false")<<",";
        if(cuda) std::cout<<"\"draftKernels\":\""<<head->model->kernels()<<"\",";
        std::cout<<"\"eog\":[";
        bool first=true;
        for(int i=0;i<engine.n_vocab;i++) if(llama_vocab_is_eog(vocab,i)){
            std::cout<<(first?"":",")<<i; first=false;
        }
        std::cout<<"],\"weightBytes\":"<<llama_model_size(model.get())
                 <<",\"context\":"<<llama_n_ctx(ctx.get())
                 <<",\"cacheBytes\":"<<target_cache
                 <<",\"headCacheBytes\":"<<(head?head->model->cache_bytes():0)
                 <<",\"cpuProfile\":\""<<profile<<"\""
                 <<",\"headBytes\":"<<(head?head->model->weight_bytes():0)
                 <<",\"sendAhead\":"<<(split && moenet_native::send_ahead()?"true":"false")
                 <<",\"trueAheadVersion\":1,\"shadowReplayVersion\":1,\"extendPolicyVersion\":2,\"instructionTemplateVersion\":1,\"costPolicyVersion\":2"
                 <<",\"rollbackWindow\":"<<llama_n_rs_seq(ctx.get())
                 <<",\"returnHead\":"<<(return_head?"true":"false")
                 <<",\"gpuGuard\":"<<(strict?1:0)
                 <<",\"pipeline\":"<<depth
                 <<",\"prefillWindowRows\":"<<tile*moenet_native::pipeline_limit(tile)
                 <<",\"batchRows\":"<<tile
                 <<",\"promptIds\":1"
                 <<",\"coordinatorRows\":"<<wide
                 <<",\"targetMicroRows\":"<<llama_n_ubatch(ctx.get())
                 <<",\"warmup\":"<<(warmup?"true":"false")
                 <<",\"warmupMs\":"<<warm_ms
                 <<",\"warmupPrefix\":"<<warm_prefix
                 <<",\"warmupBatches\":"<<warm_batches
                 <<",\"reference\":"<<(head && !strict?"true":"false")<<"}"<<std::endl;
        std::string line;
        while(std::getline(std::cin,line)){
            // `ids K CAP ... COUNT ID...` instead of `K CAP ... TEXT`.
            const bool listed=line.rfind("ids ",0)==0;
            std::istringstream in(listed?line.substr(4):line);
            int k,cap;
            require(bool(in>>k>>cap),"expected K cap prompt");
            int cost_format=0;
            if(k==-10) require(bool(in>>cost_format) && cost_format>=1 && cost_format<=3,"invalid cost format");
            DraftCost cost;
            if(k==-3||k==-4||k==-5) require(bool(in>>cost.fixed_us>>cost.row_us>>cost.base_us>>cost.extra_us) &&
                              cost.valid(),"invalid sweep or row cost");
            tokens oracle;
            if(k==-2) {
                require(cap==14,"probe requires 14 positions");
                oracle.resize(cap);
                for(auto &t:oracle) require(bool(in>>t) && t>=0 && t<engine.n_vocab && !llama_vocab_is_eog(vocab,t),"invalid probe token");
            }
            std::vector<ForcedBatch> tape;
            if(k==-8||k==-11) {
                require(strict && head && cap>=2 && cap<=4096,"invalid replay size");
                int kept=0;
                while(kept<cap-1) {
                    int size,keep;
                    require(bool(in>>size>>keep)&&size>=1&&size<=8&&keep>=1&&keep<=size&&
                            keep<=cap-1-kept,"invalid replay batch");
                    ForcedBatch record{tokens(size),keep};
                    for(auto &t:record.rows) require(bool(in>>t)&&t>=0&&t<engine.n_vocab,"invalid replay token");
                    tape.push_back(std::move(record));
                    kept+=keep;
                }
            }
            AheadPattern pattern;
            if(k==-12) require(bool(in>>pattern.first>>pattern.next) && pattern.valid(),"invalid send-ahead pattern");
            if(listed) {
                int count=0;
                require(strict && head && (k>=0 || k==-6 || k==-7 || k==-9 || k==-10 || k==-12 || k==-13),
                        "token ids require the strict GPU decoder and a free generation");
                require(bool(in>>count) && count>0 && count<=context,"invalid prompt length");
                tokens ids(count);
                for(auto &t:ids) require(bool(in>>t) && t>=0 && t<engine.n_vocab,"invalid prompt token");
                std::string rest;
                require(!(in>>rest),"unexpected data after the prompt");
                engine.run(k,cap,{},oracle,cost,tape,cost_format,pattern,&ids);
                continue;
            }
            std::string prompt;
            std::getline(in,prompt);
            require(prompt.size()>1,"missing prompt");
            engine.run(k,cap,prompt.substr(1),oracle,cost,tape,cost_format,pattern);
        }
        split.reset();
        head.reset();
        ctx.reset();
        model.reset();
        llama_backend_free();
        return 0;
    } catch(const std::exception &e) {
        std::cerr<<"moenet-decode: "<<e.what()<<std::endl;
        return 1;
    }
}
