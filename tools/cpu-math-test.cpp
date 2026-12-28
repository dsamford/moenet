// Pure arithmetic conformance test. Compile with the same FP flags as
// the backend. No models, graph execution, networking or timers.
#include "../runtime/wan/cpu-math.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>

int main() {
    uint64_t hash=14695981039346656037ULL;
    int values=0;
    auto check=[&](float actual,float reference) {
        if(actual!=reference) throw std::runtime_error("rounding discrepancy in CPU math fixture");
        uint32_t bits;
        std::memcpy(&bits,&actual,sizeof(bits));
        hash=(hash^bits)*1099511628211ULL;
        ++values;
    };
    for(int i=-104*256;i<=89*256;++i) {
        const float x=float(i)/256;
        const float eg=moenet_exp32(x);
        check(eg,float(std::exp(double(x))));
        check(moenet_tanh32(x),float(std::tanh(double(x))));
        if(x<=20) check(moenet_log1p_positive(eg),float(std::log1p(double(eg))));
    }
    for(int i=-4096;i<=4096;++i) {
        const float x=float(i)/65536;
        check(moenet_tanh32(x),float(std::tanh(double(x))));
    }
    if (!std::signbit(moenet_tanh32(-0.0f)) || !std::isnan(moenet_tanh32(NAN))) return 1;
    check(moenet_tanh32(-INFINITY),-1);
    check(moenet_tanh32(INFINITY),1);
    check(moenet_exp32(-INFINITY),0);
    check(moenet_exp32(INFINITY),INFINITY);
    check(moenet_log1p_positive(0),0);
    check(moenet_log1p_positive(std::numeric_limits<float>::denorm_min()),std::numeric_limits<float>::denorm_min());
    if (!std::isnan(moenet_exp32(NAN))) return 1;
    std::printf("values=%d checksum=%016llx\n",values,static_cast<unsigned long long>(hash));
}
