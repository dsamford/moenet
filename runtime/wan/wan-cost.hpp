#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>

// One controller per request. Mirror all integer arithmetic in wan-cost.mjs.
// Prices are microseconds. Probabilities and expected tokens are in thousandths.
struct WanCost {
    using us = int64_t;
    // Mirrors tools/wan-fit.mjs on the six 16K runs. Only the first four
    // conditional rates have offline evidence. Keep format 0 for v1 replay.
    struct Seed { int hit[4]; us row,target4,other; int wire32; };
    static constexpr Seed seeds[]={
        {{932,833,721,512},2864,84627,2273,32},
        {{941,827,696,542},2910,80892,2424,16},
        {{922,810,696,513},3012,80380,2723, 9},
    };
    int prior[7]={930,800,700,620,500,400,350};
    int hit[7], unseen[7]={}, reached[7]={};
    int last=3, held=0;
    us row=3500, target3=80000, extra, other=10000, change=4000;
    us previous=0, before_switch=0;
    int from=0;
    bool interrupted=false;
    bool calibrated;
    us edge[4], recent[3]={};
    int samples[4]={}, steady=0;

    explicit WanCost(bool head,int format=0):extra(head?2400:3600),calibrated(format!=0) {
        if(format<0 || format>3) throw std::invalid_argument("invalid cost format");
        if(calibrated) {
            const auto &seed=seeds[format-1];
            std::copy_n(seed.hit,4,prior);
            prior[4]=400; prior[5]=300; prior[6]=200;
            last=4;
            row=seed.row;
            other=seed.other;
            // Fixed-4 traces identify the anchor, not a slope. Split the
            // original head-return estimate between compute and wire time.
            extra=1200+((head?1200:1800)*seed.wire32+16)/32;
            target3=seed.target4-extra+(head?0:(3000*seed.wire32+16)/32);
        }
        std::fill_n(edge,4,extra);
        std::copy_n(prior,7,hit);
    }

    // Bound isolated stalls but allow sustained changes to move the estimate.
    static us update(us price,us sample) {
        return (7*price+std::clamp<us>(sample,0,3*price+1000)+4)/8;
    }

    us penalty(int d) const {
        if(!calibrated) return (d-3)*extra;
        us value=0;
        for(int j=3;j<d;++j) value+=edge[j-3];
        return value;
    }

    us price(int d) const {
        us p=1000, tokens=1000; // bonus or target correction
        for(int j=0;j<d;++j) {
            p=p*hit[j]/1000;
            tokens+=p;
        }
        // The measured target already contains both network directions.
        const us sweep=target3+penalty(d)+d*row+other;
        return (sweep+(d==last?0:change/6))*1000/tokens;
    }

    int depth() const {
        if(held<6) return last;
        int best=last;
        for(int d=std::max(3,last-1);d<=std::min(7,last+1);++d) {
            // A discarded proposal provides no evidence for going deeper.
            if(calibrated && d>last && d>4 && reached[d-2]<8) continue;
            if(price(d)<price(best)) best=d;
        }
        // Reconsider a stale, favorably priced next width at most once per
        // 32 steady rounds. Never explore by paying for a predicted loss.
        if(calibrated && best>last && held>=32 && unseen[best-1]>=32) return best;
        return price(best)*100<price(last)*97?best:last;
    }

    // Compare medians of steady windows across the same depth boundary.
    // Skip the transition round and never pool unrelated marginal costs.
    void measure(int d,us target) {
        if(d!=last) {
            change=update(change,target-target3-penalty(d));
            from=steady>=3?last:0;
            before_switch=previous;
            last=d;
            held=1;
            steady=0;
            return;
        }
        recent[steady++%3]=target;
        if(steady>=3) {
            const us lo=std::min({recent[0],recent[1],recent[2]});
            const us hi=std::max({recent[0],recent[1],recent[2]});
            previous=recent[0]+recent[1]+recent[2]-lo-hi;
            if(from) {
                const int j=std::min(from,d)-3;
                const us delta=(previous-before_switch)*(d-from);
                edge[j]=(3*edge[j]+std::clamp<us>(delta,-edge[j],3*edge[j]+1000)+2)/4;
                ++samples[j];
                from=0;
            }
            const us base=std::max<us>(0,previous-penalty(d));
            // Re-anchor after three consistently shifted observations.
            if((lo-penalty(d))*4>target3*5 || (hi-penalty(d))*4<target3*3)
                target3=base;
            else target3=update(target3,base);
        }
        ++held;
    }

    void observe(int d,int accepted,us elapsed,us draft,us target) {
        const int requested=depth();
        // Only the first miss was verified. Do not train on the discarded tail.
        for(int j=0;j<accepted;++j) hit[j]=(15*hit[j]+1008)/16;
        if(accepted<d) hit[accepted]=(15*hit[accepted]+8)/16;
        // A previously bad fourth proposal would otherwise never get a new
        // observation, even if the prompt changes or network cost triples.
        for(int j=0;j<7;++j) {
            if(j<d && j<=accepted) { unseen[j]=0; ++reached[j]; }
            else if(++unseen[j]>=16 && unseen[j]%8==0)
                hit[j]=(3*hit[j]+prior[j]+2)/4;
        }
        if(d<3 || d!=requested) {
            // A rejected EOG can resume at full width on the following step.
            // Neither side of this interruption is a steady timing pair.
            interrupted=true;
            held=from=steady=0;
            return;
        }
        if(interrupted) {
            interrupted=false;
            held=1;
            return;
        }
        row=update(row,draft/d);
        other=update(other,elapsed-draft-target);
        if(calibrated) {
            measure(d,target);
            return;
        }
        if(d!=last) {
            // Estimate switch overhead separately. Compare the two steady
            // neighbors of the switch to learn the marginal verification cost.
            change=update(change,target-target3-(d-3)*extra);
            from=last;
            before_switch=previous;
            last=d;
            held=1;
            return;
        }
        if(from) {
            extra=update(extra,(target-before_switch)*(d-from));
            from=0;
        }
        previous=target;
        target3=update(target3,target-(d-3)*extra);
        ++held;
    }
};
