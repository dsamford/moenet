// The first index with the highest score, or -1 if any score is infinite or NaN.
// Same answer as the plain loop for every input. SSE2 is part of x64 itself.
#if defined(_M_X64) || defined(__x86_64__)
#include <emmintrin.h>
#endif

inline int best_score_plain(const float *scores,int n) {
    int pick=0;
    for(int i=0;i<n;++i) {
        if(!std::isfinite(scores[i])) return -1;
        if(scores[i]>scores[pick]) pick=i;
    }
    return pick;
}

inline int best_score(const float *scores,int n) {
#if defined(_M_X64) || defined(__x86_64__)
    if(n<8) return best_score_plain(scores,n);
    const __m128i exponent=_mm_set1_epi32(0x7f800000);
    __m128i bad=_mm_setzero_si128();
    __m128 top=_mm_loadu_ps(scores),top2=top;
    const auto look=[&](const float *at,__m128 &most) {
        const __m128 x=_mm_loadu_ps(at);
        // Infinities and NaN have every exponent bit set.
        bad=_mm_or_si128(bad,_mm_cmpeq_epi32(_mm_and_si128(_mm_castps_si128(x),exponent),exponent));
        most=_mm_max_ps(most,x);
    };
    int i=0;
    for(;i+8<=n;i+=8) {look(scores+i,top); look(scores+i+4,top2);}
    look(scores+n-8,top); // the rest, overlapping scores already seen
    look(scores+n-4,top2);
    if(_mm_movemask_epi8(bad)) return -1;
    float lanes[4];
    _mm_storeu_ps(lanes,_mm_max_ps(top,top2));
    float most=lanes[0];
    for(float x:lanes) if(x>most) most=x;
    // Comparing for equality keeps the plain loop's answer for ties and for -0 and +0.
    const __m128 wanted=_mm_set1_ps(most);
    for(i=0;i+4<=n;i+=4) if(_mm_movemask_ps(_mm_cmpeq_ps(_mm_loadu_ps(scores+i),wanted))) break;
    while(scores[i]!=most) ++i;
    return i;
#else
    return best_score_plain(scores,n);
#endif
}
