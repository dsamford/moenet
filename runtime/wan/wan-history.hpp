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

// Four MTP guesses and the two last committed tokens form the query.
// Only older, already committed output may supply an extension. Reserve
// each matching key and all three continuation rows before searching for
// another match. Neither span may overlap the query or the other span.
inline tokens ahead_suffix(const tokens &out,const tokens &draft,int width) {
    constexpr int key=2, mtp=4, extra=3, span=key+mtp+extra;
    if(width<mtp+extra || int(draft.size())!=mtp) return {};
    const int end=int(out.size());
    int recent=-1,older=-1;
    for(int i=end-span;i>=key;--i) {
        if(!std::equal(out.end()-key,out.end(),out.begin()+i-key) ||
           !std::equal(draft.begin(),draft.end(),out.begin()+i)) continue;
        if(recent>=0) { older=i; break; }
        recent=i;
        i-=span-1;
    }
    if(recent<0) return {};

    // Compare up to eight more tokens of left context, preserving disjoint
    // spans even after expanding the keys. A lone example needs at least
    // one additional match. For two equally specific examples, truncate
    // at the first disagreement rather than trusting whichever came last.
    int limit=std::min(8,end-recent-span);
    if(older>=0) limit=std::min(limit,recent-older-span);
    auto context=[&](int i) {
        int k=0;
        while(k<limit && k<i-key && out[i-key-1-k]==out[end-key-1-k]) ++k;
        return k;
    };
    const int a=context(recent);
    if(older<0 && a==0) return {};
    int source=recent, count=extra;
    if(older>=0) {
        const int b=context(older);
        if(b>a) source=older;
        if(a==b) {
            count=0;
            while(count<extra && out[recent+mtp+count]==out[older+mtp+count]) ++count;
        }
    }
    return {out.begin()+source+mtp,out.begin()+source+mtp+count};
}
