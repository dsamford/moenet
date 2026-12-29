#pragma once

// Request-local depth controller for a live GPU route. Keep the original
// three proposals as the floor, unless EOG or the output cap ends the sweep.
// All decisions use only the draft logits and *prior* completed sweeps.
struct WanDepth {
    using us = int64_t;
    us sweep_us=120000, committed_milli=3000, row_us=2500;
    int accept[7]={860,840,820,790,750,700,650};

    bool extend(const std::vector<int> &gaps) const {
        const int d=int(gaps.size());
        if(d<3) return true;
        // Repeated first-token misses override even a confident draft head.
        if(d>=7 || accept[0]<350) return false;
        // The next draft saves work only if the entire prefix is accepted.
        // Shrink milli-logit margins toward observed conditional hit rates.
        us prefix=1000;
        for(int j=0;j<d;++j) {
            const int confidence=500+std::min(3840,gaps[j])/8;
            prefix=prefix*((2*confidence+accept[j])/3)/1000;
        }
        const us gain=prefix*accept[d]/1000;
        // Charge an extra head row and a conservative verification/transfer
        // allowance. The sweep timer already includes measured link latency.
        return gain*sweep_us > committed_milli*(row_us+std::max<us>(1500,row_us));
    }

    void observe(int drafted,int hits,int committed,us elapsed,us draft) {
        for(int j=0;j<hits;++j) accept[j]=(7*accept[j]+1000+4)/8;
        // An unverified suffix after the first miss provides no evidence.
        if(hits<drafted) accept[hits]=(7*accept[hits]+4)/8;
        if(!drafted) return;
        sweep_us=(7*sweep_us+std::clamp<us>(elapsed,1,3*sweep_us))/8;
        committed_milli=(7*committed_milli+1000*committed)/8;
        row_us=(7*row_us+std::clamp<us>(draft/drafted,1,3*row_us))/8;
    }
};
