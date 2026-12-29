#pragma once

// A single request owns this history. Mirror integer arithmetic in
// wan-marginal.mjs. As in wan-depth.hpp, decode.cpp supplies the STL headers.
struct WanMarginal {
    using us=int64_t;
    struct Sample { int draft,committed; us elapsed,head,target; };
    struct Quote { us token_us,head_us,target_us; int pairs,pooled; };
    std::vector<Sample> recent;
    int rounds=0;
    int accept[7]={860,800,700,600,500,400,350};
    // One additional 36 KiB request plus a 36 or 12 KiB reply.
    // Frame headers cancel. target already includes transfer AND verification.
    us extra_kib=72;
    static constexpr us prior_us_per_kib=100;

    static us median(std::vector<us>& a) {
        std::sort(a.begin(),a.end());
        return (a[(a.size()-1)/2]+a[a.size()/2])/2;
    }

    Quote quote(int d) const {
        // Price an extra committed token and draft row from the latest eight
        // rounds. A one-off stall should not make longer drafts look cheap.
        std::vector<us> elapsed,heads,deltas,pooled;
        const int n=int(recent.size());
        int committed=0;
        for(int i=std::max(0,n-8);i<n;i++){
            const auto &s=recent[i];
            elapsed.push_back(s.elapsed);
            heads.push_back(s.head/s.draft);
            committed+=s.committed;
        }
        // Only compare consecutive observations of adjacent depths. This
        // avoids attributing a long-term RTT change to a change of width.
        for(int i=1;i<n;i++){
            const auto &a=recent[i-1],&b=recent[i];
            if(a.draft+1!=b.draft && b.draft+1!=a.draft) continue;
            const us delta=(b.target-a.target)*(b.draft-a.draft);
            pooled.push_back(delta);
            if(std::min(a.draft,b.draft)==d) deltas.push_back(delta);
        }
        const int pairs=int(deltas.size());
        // Shrink sparse measurements toward the initial combined cost of
        // sending and processing a row. Never add a separate link tariff.
        const us prior=extra_kib*prior_us_per_kib;
        // All adjacent widths add the same bytes. Until an edge has three
        // measurements, borrow the median row cost from the other edges.
        auto& samples=pairs>=3?deltas:pooled;
        const int weight=int(samples.size());
        const us marginal=weight>=3?std::max<us>(0,median(samples)):prior;
        return {committed?median(elapsed)*us(elapsed.size())/committed:40000,
                n?median(heads):2500,(prior*2+marginal*weight)/(2+weight),pairs,int(pooled.size())};
    }

    bool extend(const std::vector<int>& gaps) const {
        const int d=int(gaps.size());
        if(d<3) return true;
        if(d>=7 || accept[0]<350) return false;
        // Collect a small baseline before considering six- and eight-row
        // verifications. Periodically try a narrower batch to refresh costs.
        if(rounds<6 && d>=3+rounds%2) return false;
        const int last=recent.empty()?3:recent.back().draft;
        if(rounds%16==9 && d>=last-1) return false;
        us prefix=1000;
        for(int j=0;j<d;j++){
            const int confidence=250+std::min(5840,gaps[j])/8;
            prefix=prefix*((2*confidence+accept[j])/3)/1000;
        }
        const us gain=prefix*accept[d]/1000;
        // One neighboring exploration at most every 16 rounds. Never push
        // through a low-probability prefix for calibration.
        if(rounds%16==1 && d>=last) return d==last && gain>=150;
        const auto q=quote(d);
        return gain*q.token_us>1000*(q.head_us+q.target_us);
    }

    void observe(int draft,int hits,int committed,us elapsed,us head,us target) {
        for(int j=0;j<hits;j++) accept[j]=(15*accept[j]+1008)/16;
        // No evidence about proposals after the first mismatch.
        if(hits<draft) accept[hits]=(15*accept[hits]+8)/16;
        if(draft<3) return;
        if(recent.size()==64) recent.erase(recent.begin());
        recent.push_back({draft,committed,elapsed,head,target});
        ++rounds;
    }
};
