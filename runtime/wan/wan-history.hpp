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

// Extend four MTP guesses by three rows in the SAME target pass. The last
// two emitted tokens and the four guesses form the query, never a source
// for the suffix itself. The entire older match precedes that query.
inline tokens ahead_suffix(const tokens &out,const tokens &draft,int width) {
    constexpr int key=2, mtp=4, extra=3;
    if(width<mtp+extra || int(draft.size())!=mtp) return {};
    const int end=int(out.size());
    for(int i=end-key-extra-mtp;i>=key;--i) {
        if(std::equal(out.end()-key,out.end(),out.begin()+i-key) &&
           std::equal(draft.begin(),draft.end(),out.begin()+i))
            return {out.begin()+i+mtp,out.begin()+i+mtp+extra};
    }
    return {};
}
