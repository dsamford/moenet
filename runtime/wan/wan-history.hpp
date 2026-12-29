#pragma once

// Only the current request's already emitted output is eligible. Neither
// prompt tokens nor unverified drafts belong in this lookup. The caller
// bounds width by the rollback window and reserves a target bonus token.
inline tokens history_proposal(const tokens &out,int width) {
    constexpr int key=4;
    const int end=int(out.size());
    if(width<key || end<key+2*(key+width)) return {};
    int latest=-1;
    // Each match reserves its entire key and continuation, even if only a
    // shorter prefix agrees. Do not hunt for older pairs on disagreement.
    for(int i=end-key-width;i>=key;--i) {
        if(!std::equal(out.end()-key,out.end(),out.begin()+i-key)) continue;
        if(latest<0) {
            latest=i;
            i-=key+width-1;
            continue;
        }
        int count=0;
        while(count<width && out[latest+count]==out[i+count]) ++count;
        if(count<key) return {};
        return {out.begin()+latest,out.begin()+latest+count};
    }
    return {};
}
