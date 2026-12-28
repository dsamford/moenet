// Shared scalar nonlinearities for the pinned CPU backend. The arithmetic
// order is fixed and both builds disable contraction and fast math.
#pragma once
#include <math.h>

// exp(x) = 2^n * exp(r), |r| <= log(2)/2. Taylor through r^13 in
// binary64, rounded once to binary32. ldexp scales by a power of 2.
static inline double moenet_exp64(double x) {
    if (x != x) return x;
    if (x > 89.0f) return INFINITY;
    if (x < -104.0f) return 0.0f;
    const double z = (double)x * 1.4426950408889634074;
    const int n = (int)(z + (x < 0 ? -0.5 : 0.5));
    const double r = (double)x - n * 0.69314718055994530942;
    double p = 1.0/6227020800.0;
    p = 1.0/479001600.0 + r*p;
    p = 1.0/39916800.0 + r*p;
    p = 1.0/3628800.0 + r*p;
    p = 1.0/362880.0 + r*p;
    p = 1.0/40320.0 + r*p;
    p = 1.0/5040.0 + r*p;
    p = 1.0/720.0 + r*p;
    p = 1.0/120.0 + r*p;
    p = 1.0/24.0 + r*p;
    p = 1.0/6.0 + r*p;
    p = 0.5 + r*p;
    p = 1.0 + r*p;
    return n == 0 ? 1.0 + r*p : ldexp(1.0 + r*p, n);
}

static inline float moenet_exp32(float x) {
    return (float)moenet_exp64(x);
}

// The routed feed-forward layer soft-caps its projections with tanh.
// Use the odd Taylor expansion near zero to avoid subtracting almost
// equal numbers. The next term at 1/16 is below 5e-18. For larger
// arguments the exp ratio is well conditioned. Round once to float.
static inline float moenet_tanh32(float x) {
    if (x != x) return x;
    const double a = fabs((double)x);
    if (a > 10.0) return x < 0 ? -1.0f : 1.0f;
    if (a <= 0.0625) {
        const double z = a*a;
        double p = -1382.0/155925.0;
        p = 62.0/2835.0 + z*p;
        p = -17.0/315.0 + z*p;
        p = 2.0/15.0 + z*p;
        p = -1.0/3.0 + z*p;
        return (float)((double)x*(1.0 + z*p));
    }
    const double e = moenet_exp64(-2.0*a);
    const double t = (1.0-e)/(1.0+e);
    return (float)(x < 0 ? -t : t);
}

// Softplus input is exp32(g), so x >= 0. Reduce 1+x to
// [sqrt(1/2),sqrt(2)) and use log(m) = 2 atanh((m-1)/(m+1)).
// Keep x directly for small arguments, avoiding cancellation in m-1.
static inline float moenet_log1p_positive(float x) {
    if (!(x > 0.0f) || x == INFINITY) return x;
    double d = x;
    int n = 0;
    if (d > 0.4142135623730951) {
        double m = frexp(1.0 + d, &n);
        if (m < 0.70710678118654752) { m *= 2; --n; }
        d = m - 1.0;
    }
    const double t = d / (2.0 + d);
    const double s = t*t;
    double p = 1.0/19.0;
    for (int k=17; k>=1; k-=2) p = 1.0/k + s*p;
    return (float)(n * 0.69314718055994530942 + (2.0*t)*p);
}
