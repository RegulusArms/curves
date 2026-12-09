// Parallel Pollard rho with the negation map, for ECDLP over prime fields up to
// 110 bits, e.g. the Certicom ECCp-109 challenge.
//
// Walk state: canonical point X = a*G + s*b0*Q (s = +-1), where b0 is fixed per
// walk and only the host knows it, so the GPU tracks just a and the sign s.
//   step:    Y = ~(X + R[j]),  R[j] = c_j*G,  j = (h(X) + t) mod r
//   ~P:      P or -P, whichever has an even Montgomery y (the negation map)
//   2-cycle look-ahead: if h(Y) == j the step is rejected and retried with t+1
//   fruitless-cycle escape: every ALPHA iterations x is saved; if the walk
//   comes back to it within BETA iterations it is in a loop and steps by E instead.
// Distinguished points (dp zero bits in x) go to the host; two walks reaching the
// same x give a*G + b*Q = +-(a'*G + b'*Q), which solves for k = log_G(Q).
//
// Build:  make     Run: ./rho [--params file] [--dp 30] [--dpfile dps.bin] [--bench SECONDS]

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <random>
#include <chrono>
#include <algorithm>
#include <unordered_map>
#include <fstream>
#include <thread>
#include <mutex>
#include <atomic>
#include <sstream>
#include <cstddef>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <sys/statvfs.h>
#include <cerrno>
#include <stdio_ext.h>
#include <csignal>
#include <dirent.h>
#include <cuda_runtime.h>

typedef uint32_t u32;
typedef uint64_t u64;
typedef unsigned __int128 u128;
typedef __int128 i128;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

static const int RBITS = 10;
static const int R_COUNT = 1 << RBITS;   // step table size (large r makes fruitless cycles rare)
static const u32 ALPHA = 2048;           // cycle-check period (iterations, power of 2)
static const u32 BETA = 48;              // cycle-check window (longest loop detected)
static const u32 TMAX = 3;               // look-ahead retries before forcing a step

// Walk state is packed into 28 bytes (p < 2^110, so a coordinate's top limb has 14 bits):
//   X (uint4): x limbs 0-2, and in .w: x limb 3 (bits 0-13), y limb 3 (bits 14-27), flags (28-31)
//   Y (3 u32 planes of nwalks words): y limbs 0-2
static const u32 X_T_SHIFT = 29;         // X.w bits 29-30: look-ahead counter t
static const u32 X_ESC = 1u << 31;       // X.w bit 31: escape on the next step
static const u32 TOP_BITS = 14;
static const u32 TOP_MASK = (1u << TOP_BITS) - 1;

// ============================================================================
// Device field arithmetic: 4x32-bit limbs, Montgomery form with R = 2^128
// ============================================================================

struct fe { u32 v[4]; };

__constant__ u32 cP[4];
__constant__ u32 cPinv;     // -p^-1 mod 2^32
__constant__ u32 cOne[4];   // R mod p
__constant__ u32 cExp[4];   // p - 2
__constant__ int cExpBits;
__constant__ u32 cN[4];
__constant__ u32 cDPmask;
__constant__ uint4 cEx, cEy, cEc;   // escape point E = e*G (Montgomery) and e
__constant__ uint4 cDx, cDy;        // restart step D = d*G (Montgomery)
__constant__ int cRestart;          // 1: a walk's next start is its last start + D; 0: start_point(w, rc+1)

__device__ __forceinline__ fe ld(const uint4 &q) { fe r; r.v[0] = q.x; r.v[1] = q.y; r.v[2] = q.z; r.v[3] = q.w; return r; }
__device__ __forceinline__ uint4 st(const fe &a) { return make_uint4(a.v[0], a.v[1], a.v[2], a.v[3]); }

__device__ __forceinline__ bool geq_c(const u32 *a, const u32 *m) {
#pragma unroll
    for (int i = 3; i >= 0; i--) if (a[i] != m[i]) return a[i] > m[i];
    return true;
}
__device__ __forceinline__ void sub_c(u32 *a, const u32 *m) {
    u64 br = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) { u64 d = (u64)a[i] - m[i] - br; a[i] = (u32)d; br = (d >> 63) & 1; }
}

__device__ __forceinline__ fe fsub(const fe &a, const fe &b) {
    fe r; u64 br = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) { u64 d = (u64)a.v[i] - b.v[i] - br; r.v[i] = (u32)d; br = (d >> 63) & 1; }
    if (br) {
        u64 c = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) { c = (u64)r.v[i] + cP[i] + (c >> 32); r.v[i] = (u32)c; }
    }
    return r;
}

// One CIOS round in PTX carry chains: t = (t + a*b + m*p) / 2^32, m = t0*pinv.
// With inputs < 2p < 2^111 the running value stays below 2^144, so 5 limbs suffice.
#define CIOS_ROUND(BI)                                                          \
    asm("{\n\t.reg .u32 m;\n\t"                                                 \
        "mad.lo.cc.u32  %0, %5, %9, %0;\n\t"                                    \
        "madc.lo.cc.u32 %1, %6, %9, %1;\n\t"                                    \
        "madc.lo.cc.u32 %2, %7, %9, %2;\n\t"                                    \
        "madc.lo.cc.u32 %3, %8, %9, %3;\n\t"                                    \
        "addc.u32       %4, %4, 0;\n\t"                                         \
        "mad.hi.cc.u32  %1, %5, %9, %1;\n\t"                                    \
        "madc.hi.cc.u32 %2, %6, %9, %2;\n\t"                                    \
        "madc.hi.cc.u32 %3, %7, %9, %3;\n\t"                                    \
        "madc.hi.u32    %4, %8, %9, %4;\n\t"                                    \
        "mul.lo.u32     m, %0, %14;\n\t"                                        \
        "mad.lo.cc.u32  %0, m, %10, %0;\n\t"                                    \
        "madc.lo.cc.u32 %1, m, %11, %1;\n\t"                                    \
        "madc.lo.cc.u32 %2, m, %12, %2;\n\t"                                    \
        "madc.lo.cc.u32 %3, m, %13, %3;\n\t"                                    \
        "addc.u32       %4, %4, 0;\n\t"                                         \
        "mad.hi.cc.u32  %1, m, %10, %1;\n\t"                                    \
        "madc.hi.cc.u32 %2, m, %11, %2;\n\t"                                    \
        "madc.hi.cc.u32 %3, m, %12, %3;\n\t"                                    \
        "madc.hi.u32    %4, m, %13, %4;\n\t}"                                   \
        : "+r"(t0), "+r"(t1), "+r"(t2), "+r"(t3), "+r"(t4)                      \
        : "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]), "r"(BI),          \
          "r"(p0), "r"(p1), "r"(p2), "r"(p3), "r"(pinv));                       \
    t0 = t1; t1 = t2; t2 = t3; t3 = t4; t4 = 0;

// Lazy ("_r") versions skip the final subtraction: for inputs < 2p the result is < 2p,
// because 4p < R = 2^128. Use them where the result only feeds another multiplication.
// Last round: inputs are < 2p < 2^111, so a3*b3 < 2^30 and its high word is always 0.
#define CIOS_ROUND_LAST(BI)                                                     \
    asm("{\n\t.reg .u32 m;\n\t"                                                 \
        "mad.lo.cc.u32  %0, %5, %9, %0;\n\t"                                    \
        "madc.lo.cc.u32 %1, %6, %9, %1;\n\t"                                    \
        "madc.lo.cc.u32 %2, %7, %9, %2;\n\t"                                    \
        "madc.lo.cc.u32 %3, %8, %9, %3;\n\t"                                    \
        "addc.u32       %4, %4, 0;\n\t"                                         \
        "mad.hi.cc.u32  %1, %5, %9, %1;\n\t"                                    \
        "madc.hi.cc.u32 %2, %6, %9, %2;\n\t"                                    \
        "madc.hi.cc.u32 %3, %7, %9, %3;\n\t"                                    \
        "addc.u32       %4, %4, 0;\n\t"                                         \
        "mul.lo.u32     m, %0, %14;\n\t"                                        \
        "mad.lo.cc.u32  %0, m, %10, %0;\n\t"                                    \
        "madc.lo.cc.u32 %1, m, %11, %1;\n\t"                                    \
        "madc.lo.cc.u32 %2, m, %12, %2;\n\t"                                    \
        "madc.lo.cc.u32 %3, m, %13, %3;\n\t"                                    \
        "addc.u32       %4, %4, 0;\n\t"                                         \
        "mad.hi.cc.u32  %1, m, %10, %1;\n\t"                                    \
        "madc.hi.cc.u32 %2, m, %11, %2;\n\t"                                    \
        "madc.hi.cc.u32 %3, m, %12, %3;\n\t"                                    \
        "madc.hi.u32    %4, m, %13, %4;\n\t}"                                   \
        : "+r"(t0), "+r"(t1), "+r"(t2), "+r"(t3), "+r"(t4)                      \
        : "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]), "r"(BI),          \
          "r"(p0), "r"(p1), "r"(p2), "r"(p3), "r"(pinv));                       \
    t0 = t1; t1 = t2; t2 = t3; t3 = t4; t4 = 0;

__device__ __forceinline__ fe fmul_r(const fe &a, const fe &b) {
    const u32 p0 = cP[0], p1 = cP[1], p2 = cP[2], p3 = cP[3], pinv = cPinv;
    u32 t0 = 0, t1 = 0, t2 = 0, t3 = 0, t4 = 0;
    CIOS_ROUND(b.v[0]) CIOS_ROUND(b.v[1]) CIOS_ROUND(b.v[2]) CIOS_ROUND_LAST(b.v[3])
    fe r; r.v[0] = t0; r.v[1] = t1; r.v[2] = t2; r.v[3] = t3;
    return r;
}
__device__ __forceinline__ fe fmul(const fe &a, const fe &b) {
    fe r = fmul_r(a, b);
    if (geq_c(r.v, cP)) sub_c(r.v, cP);
    return r;
}

// Portable CIOS Montgomery multiplication (reference; p < 2^127)
__device__ __forceinline__ fe fmul_c(const fe &a, const fe &b) {
    u32 t[6] = {0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int i = 0; i < 4; i++) {
        u64 c = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) { c = (u64)a.v[j] * b.v[i] + t[j] + (c >> 32); t[j] = (u32)c; }
        c = (u64)t[4] + (c >> 32); t[4] = (u32)c; t[5] = (u32)(c >> 32);
        u32 m = t[0] * cPinv;
        c = (u64)m * cP[0] + t[0];
#pragma unroll
        for (int j = 1; j < 4; j++) { c = (u64)m * cP[j] + t[j] + (c >> 32); t[j - 1] = (u32)c; }
        c = (u64)t[4] + (c >> 32); t[3] = (u32)c;
        t[4] = t[5] + (u32)(c >> 32);
    }
    fe r; r.v[0] = t[0]; r.v[1] = t[1]; r.v[2] = t[2]; r.v[3] = t[3];
    if (geq_c(r.v, cP)) sub_c(r.v, cP);
    return r;
}

// Montgomery squaring: 10 limb products for the square instead of 16, then SOS reduction
__device__ __forceinline__ fe fsqr_r(const fe &x) {
    const u32 *a = x.v;
    u32 t[8];
    u64 c;
    c = (u64)a[0] * a[1];                 t[1] = (u32)c;
    c = (u64)a[0] * a[2] + (c >> 32);     t[2] = (u32)c;
    c = (u64)a[0] * a[3] + (c >> 32);     t[3] = (u32)c; t[4] = (u32)(c >> 32);
    c = (u64)a[1] * a[2] + t[3];          t[3] = (u32)c;
    c = (u64)a[1] * a[3] + t[4] + (c >> 32); t[4] = (u32)c; t[5] = (u32)(c >> 32);
    c = (u64)a[2] * a[3] + t[5];          t[5] = (u32)c; t[6] = (u32)(c >> 32);
    t[7] = t[6] >> 31;
    t[6] = (t[6] << 1) | (t[5] >> 31);
    t[5] = (t[5] << 1) | (t[4] >> 31);
    t[4] = (t[4] << 1) | (t[3] >> 31);
    t[3] = (t[3] << 1) | (t[2] >> 31);
    t[2] = (t[2] << 1) | (t[1] >> 31);
    t[1] = t[1] << 1;
    t[0] = 0;
    u64 carry = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        u64 sq = i == 3 ? (u64)(a[3] * a[3]) : (u64)a[i] * a[i];   // a3 < 2^15: no high word
        c = (u64)t[2 * i] + (u32)sq + carry;               t[2 * i] = (u32)c;
        c = (u64)t[2 * i + 1] + (sq >> 32) + (c >> 32);    t[2 * i + 1] = (u32)c;
        carry = c >> 32;
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        u32 m = t[i] * cPinv;
        c = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) { c = (u64)m * cP[j] + t[i + j] + (c >> 32); t[i + j] = (u32)c; }
#pragma unroll
        for (int k = i + 4; k < 8; k++) { c = (u64)t[k] + (c >> 32); t[k] = (u32)c; }
    }
    fe r; r.v[0] = t[4]; r.v[1] = t[5]; r.v[2] = t[6]; r.v[3] = t[7];
    return r;
}
__device__ __forceinline__ fe fsqr(const fe &x) {
    fe r = fsqr_r(x);
    if (geq_c(r.v, cP)) sub_c(r.v, cP);
    return r;
}

__device__ __forceinline__ fe fone() { fe r; for (int i = 0; i < 4; i++) r.v[i] = cOne[i]; return r; }

// a^(p-2), fixed 4-bit window. Input and result are < 2p (not fully reduced).
// Used only by start_point (walk restarts, rare): the walk loop uses finv below, which is
// cheaper, but calling it from start_point too slowed the K=256 walk kernel ~5% on sm_86.
__device__ fe finv_fermat(const fe &a) {
    fe tbl[16];
    tbl[0] = fone(); tbl[1] = a;
#pragma unroll
    for (int i = 2; i < 16; i++) tbl[i] = fmul_r(tbl[i - 1], a);
    int top = (cExpBits - 1) & ~3;
    fe r = tbl[(cExp[top >> 5] >> (top & 31)) & 15];
    for (int i = top - 4; i >= 0; i -= 4) {
        r = fsqr_r(r); r = fsqr_r(r); r = fsqr_r(r); r = fsqr_r(r);
        u32 w = (cExp[i >> 5] >> (i & 31)) & 15;
        if (w) r = fmul_r(r, tbl[w]);
    }
    return r;
}

// ----------------------------------------------------------------------------
// Inversion by Bernstein-Yang divsteps ("safegcd"), constant time.
// f = p, g = a; each batch runs 30 divsteps on the low words, giving a matrix T
// with 2^30 (f', g') = T (f, g). The same matrix updates (d, e), kept so that
// f = d*a and g = e*a (mod p), with the division by 2^30 made exact by adding
// a multiple of p (Montgomery-style). Inputs < 2p < 2^111 need at most
// (49*111 + 57)/17 = 323 divsteps (Bernstein-Yang, Theorem 11.2), so 11 batches.
// At the end f = +-1, so a^-1 = +-d. Numbers are in signed 30-bit limbs:
// limbs 0-2 in [0, 2^30), limb 3 signed. |d|, |e| grow by < p per batch.
// ----------------------------------------------------------------------------
__constant__ int cP30[4];     // p in 30-bit limbs
__constant__ u32 cPinv30;     // p^-1 mod 2^30
__constant__ u32 cR3[4];      // R^3 mod p (turns a plain inverse of a Montgomery value back into Montgomery form)
__constant__ int cInvBatches; // batches of 30 divsteps
static const u32 M30 = (1u << 30) - 1;

struct trans { int u, v, q, r; };

// 30 divsteps on the low 32 bits of f and g (only their parities matter; 30 steps use 30 bits)
__device__ __forceinline__ int divsteps30(int delta, u32 f, u32 g, trans &t) {
    int u = 1, v = 0, q = 0, r = 1;
#pragma unroll
    for (int i = 0; i < 30; i++) {
        const u32 odd = 0u - (g & 1);                       // all ones if g is odd
        const u32 sw = odd & (u32)((-delta) >> 31);         // ... and delta > 0: swap, negate
        // if sw: (f, g, u, v, q, r, delta) <- (g, -f, q, r, -u, -v, -delta)
        u32 nf = f ^ ((f ^ g) & sw);
        u32 ng = (g ^ ((g ^ (0u - f)) & sw));
        int nu = u ^ ((u ^ q) & (int)sw), nv = v ^ ((v ^ r) & (int)sw);
        int nq = q ^ ((q ^ -u) & (int)sw), nr = r ^ ((r ^ -v) & (int)sw);
        delta = delta ^ ((delta ^ -delta) & (int)sw);
        // if g odd: g += f, (q, r) += (u, v)
        ng += nf & odd; nq += nu & (int)odd; nr += nv & (int)odd;
        f = nf; g = ng >> 1;
        u = nu << 1; v = nv << 1; q = nq; r = nr;
        delta++;
    }
    t.u = u; t.v = v; t.q = q; t.r = r;
    return delta;
}

// (f, g) <- T (f, g) / 2^30 (exact)
__device__ __forceinline__ void update_fg(int *f, int *g, const trans &t) {
    long long cf = (long long)t.u * f[0] + (long long)t.v * g[0];
    long long cg = (long long)t.q * f[0] + (long long)t.r * g[0];
    cf >>= 30; cg >>= 30;
#pragma unroll
    for (int i = 1; i < 4; i++) {
        cf += (long long)t.u * f[i] + (long long)t.v * g[i];
        cg += (long long)t.q * f[i] + (long long)t.r * g[i];
        f[i - 1] = (int)((u32)cf & M30); g[i - 1] = (int)((u32)cg & M30);
        cf >>= 30; cg >>= 30;
    }
    f[3] = (int)cf; g[3] = (int)cg;
}

// (d, e) <- (T (d, e) + (md, me) p) / 2^30, md, me in [0, 2^30) chosen to make it exact
__device__ __forceinline__ void update_de(int *d, int *e, const trans &t) {
    long long cd = (long long)t.u * d[0] + (long long)t.v * e[0];
    long long ce = (long long)t.q * d[0] + (long long)t.r * e[0];
    const long long md = (0u - (u32)cd * cPinv30) & M30, me = (0u - (u32)ce * cPinv30) & M30;
    cd += md * cP30[0]; ce += me * cP30[0];
    cd >>= 30; ce >>= 30;
#pragma unroll
    for (int i = 1; i < 4; i++) {
        cd += (long long)t.u * d[i] + (long long)t.v * e[i] + md * cP30[i];
        ce += (long long)t.q * d[i] + (long long)t.r * e[i] + me * cP30[i];
        d[i - 1] = (int)((u32)cd & M30); e[i - 1] = (int)((u32)ce & M30);
        cd >>= 30; ce >>= 30;
    }
    d[3] = (int)cd; e[3] = (int)ce;
}

// Montgomery inverse: input a < 2p, a != 0 mod p; result < 2p.
__device__ __noinline__ fe finv(const fe &a) {
    int f[4], g[4], d[4] = {0, 0, 0, 0}, e[4] = {1, 0, 0, 0};
#pragma unroll
    for (int i = 0; i < 4; i++) f[i] = cP30[i];
    g[0] = a.v[0] & M30;
    g[1] = ((a.v[0] >> 30) | (a.v[1] << 2)) & M30;
    g[2] = ((a.v[1] >> 28) | (a.v[2] << 4)) & M30;
    g[3] = (a.v[2] >> 26) | (a.v[3] << 6);
    int delta = 1;
    for (int b = 0; b < cInvBatches; b++) {
        trans t;
        delta = divsteps30(delta, (u32)f[0] | ((u32)f[1] << 30), (u32)g[0] | ((u32)g[1] << 30), t);
        update_fg(f, g, t);
        update_de(d, e, t);
    }
    // f = +-1; value = sign(f) * d + 16p (|d| < 12p), as a 128-bit number
    const long long s = f[3] < 0 ? -1 : 1;
    unsigned long long lo = 0, hi = 0;
    {
        long long c = 0;
        u32 w[5];
        // base 2^30 -> base 2^32 via a running signed accumulator
        long long L[4];
#pragma unroll
        for (int i = 0; i < 4; i++) L[i] = s * d[i] + 16LL * cP30[i];
        // value = L0 + L1*2^30 + L2*2^60 + L3*2^90
        c = L[0] + ((L[1] & 3) << 30);                        w[0] = (u32)c; c >>= 32;
        c += (L[1] >> 2) + ((L[2] & 15) << 28);               w[1] = (u32)c; c >>= 32;
        c += (L[2] >> 4) + ((L[3] & 63) << 26);               w[2] = (u32)c; c >>= 32;
        c += (L[3] >> 6);                                     w[3] = (u32)c;
        lo = ((unsigned long long)w[1] << 32) | w[0]; hi = ((unsigned long long)w[3] << 32) | w[2];
    }
    fe x; x.v[0] = (u32)lo; x.v[1] = (u32)(lo >> 32); x.v[2] = (u32)hi; x.v[3] = (u32)(hi >> 32);
    fe r3; r3.v[0] = cR3[0]; r3.v[1] = cR3[1]; r3.v[2] = cR3[2]; r3.v[3] = cR3[3];
    return fmul_r(x, r3);   // x < 28p < 2^115: x * R^3 / R = a^-1 R^2 = Montgomery form of the inverse
}

__device__ __forceinline__ fe from_mont(const fe &a) { fe one = {{1, 0, 0, 0}}; return fmul(a, one); }
__device__ __forceinline__ fe fneg(const fe &a) { fe z = {{0, 0, 0, 0}}; return fsub(z, a); }
__device__ __forceinline__ bool fis0(const fe &a) { return (a.v[0] | a.v[1] | a.v[2] | a.v[3]) == 0; }

// scalars mod n
__device__ __forceinline__ fe nadd(const fe &a, const fe &b) {
    fe r; u64 c = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) { c = (u64)a.v[i] + b.v[i] + (c >> 32); r.v[i] = (u32)c; }
    if (geq_c(r.v, cN)) sub_c(r.v, cN);
    return r;
}
__device__ __forceinline__ fe nneg(const fe &a) {
    if (fis0(a)) return a;
    fe r; for (int i = 0; i < 4; i++) r.v[i] = cN[i];
    sub_c(r.v, a.v);
    return r;
}

// ----------------------------------------------------------------------------
// Walk start points are derived from (session seed, walk, restart count), so the
// host can recompute them; coefficients are never tracked on the GPU.
// ----------------------------------------------------------------------------
__host__ __device__ __forceinline__ u64 splitmix(u64 &s) {
    s += 0x9E3779B97F4A7C15ull;
    u64 z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// scalar in [1, n) from two 64-bit words (mask to bitlen(n), one conditional subtract)
// b is masked to nbits_b bits instead (precompute: 1 bit, so b = 1; table solve: 16 bits)
__host__ __device__ __forceinline__ void seed_scalars(u64 seed, u32 w, u32 rc, const u32 *n, int nbits, int nbits_b,
                                                      u32 a[4], u32 b[4]) {
    u64 s = seed + (u64)w * 0xD1B54A32D192ED03ull + (u64)rc * 0xABC98388FB8FAC03ull;
    u32 *outs[2] = {a, b};
    for (int t = 0; t < 2; t++) {
        u64 hi = splitmix(s), lo = splitmix(s);
        u32 *o = outs[t];
        const int nb = t ? nbits_b : nbits;
        o[0] = (u32)lo; o[1] = (u32)(lo >> 32); o[2] = (u32)hi; o[3] = (u32)(hi >> 32);
        for (int i = 0; i < 4; i++) {
            int lo_bit = 32 * i;
            if (nb <= lo_bit) o[i] = 0;
            else if (nb < lo_bit + 32) o[i] &= (1u << (nb - lo_bit)) - 1;
        }
        bool ge = true;
        for (int i = 3; i >= 0; i--) if (o[i] != n[i]) { ge = o[i] > n[i]; break; }
        if (ge) { u64 br = 0; for (int i = 0; i < 4; i++) { u64 d = (u64)o[i] - n[i] - br; o[i] = (u32)d; br = (d >> 63) & 1; } }
        if ((o[0] | o[1] | o[2] | o[3]) == 0) o[0] = 1;
    }
}

__constant__ int cNbits, cNbitsB;
__constant__ u64 cSeed;

// X = ~(a*G + b*Q) via tables of 2^i*G, 2^i*Q (Montgomery affine)
__device__ __noinline__ void start_point(u32 w, u32 rc, const uint4 *TG, const uint4 *TQ, uint4 &ox, uint4 &oy, uint4 *S = nullptr) {
    u32 s[2][4];
    seed_scalars(cSeed, w, rc, cN, cNbits, cNbitsB, s[0], s[1]);
    bool inf = true; fe ax = fone(), ay = fone();
    for (int t = 0; t < 2; t++) {
        const uint4 *T = t ? TQ : TG;
        for (int i = 0; i < cNbits; i++) {
            if (!((s[t][i >> 5] >> (i & 31)) & 1)) continue;
            fe tx = ld(T[2 * i]), ty = ld(T[2 * i + 1]);
            if (inf) { ax = tx; ay = ty; inf = false; continue; }
            fe lam = fmul(fsub(ty, ay), finv_fermat(fsub(tx, ax)));
            fe x3 = fsub(fsub(fsqr(lam), ax), tx);
            ay = fsub(fmul(lam, fsub(ax, x3)), ay);
            ax = x3;
        }
    }
    if (S) { S[0] = st(ax); S[1] = st(ay); }   // the start itself, before the sign is fixed
    if (ay.v[0] & 1) ay = fneg(ay);
    ox = st(ax); oy = st(ay);
}

// Next start of a walk: S <- S + D (one addition), returned with y made even
__device__ __noinline__ void next_start(uint4 *S, uint4 &ox, uint4 &oy) {
    const fe sx = ld(S[0]), sy = ld(S[1]), dx = ld(cDx), dy = ld(cDy);
    const fe lam = fmul(fsub(dy, sy), finv(fsub(dx, sx)));
    const fe x3 = fsub(fsub(fsqr(lam), sx), dx);
    fe y3 = fsub(fmul(lam, fsub(sx, x3)), sy);
    S[0] = st(x3); S[1] = st(y3);
    if (y3.v[0] & 1) y3 = fneg(y3);
    ox = st(x3); oy = st(y3);
}

struct DPRec { uint4 x; u64 start_gi, dp_gi; u32 walk, rc, pad[2]; };   // x in Montgomery form

struct RTab { uint4 x[R_COUNT], y[R_COUNT], c[R_COUNT]; };

// Store a canonical point (x, y) and flags into the packed walk state
__device__ __forceinline__ void put_walk(uint4 *X, u32 *Y, u32 nw, u32 w, uint4 x, const uint4 &y, u32 flags) {
    x.w |= (y.w << TOP_BITS) | flags;
    X[w] = x; Y[w] = y.x; Y[nw + w] = y.y; Y[2 * nw + w] = y.z;
}

__global__ void init_kernel(uint4 *X, u32 *Y, const uint4 *TG, const uint4 *TQ, uint4 *S, u32 nwalks) {
    u32 w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= nwalks) return;
    uint4 x, y;
    start_point(w, 0, TG, TQ, x, y, S + 2 * (size_t)w);
    put_walk(X, Y, nwalks, w, x, y, 0);
}

// ----------------------------------------------------------------------------
// Main walk: each thread advances K walks per iteration with one inversion.
// Walk k of thread t lives at index k*nthreads + t (coalesced).
// After a distinguished point a walk restarts from its last start + D (or start_point(w, rc+1)).
// ----------------------------------------------------------------------------
template <int K>
__global__ void __launch_bounds__(256, 3)
walk_kernel(uint4 *X, u32 *Y, u64 *CX, u32 *RC, u64 *SG, const uint4 *TG, const uint4 *TQ, uint4 *S,
            const RTab *tab, int iters, u64 iter_base, DPRec *out, u32 *cnt, u32 cap) {
    __shared__ uint4 sRx[R_COUNT], sRy[R_COUNT];   // 32 KB
    for (int i = threadIdx.x; i < R_COUNT; i += blockDim.x) { sRx[i] = tab->x[i]; sRy[i] = tab->y[i]; }
    __syncthreads();

    const u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 nth = gridDim.x * blockDim.x;
    const u32 nw = nth * K;
    // Prefix products (< 2p < 2^111): limbs 0-2 here, the two 15-bit top limbs of walks 2m, 2m+1 in preH[m]
    u32 pre0[K], pre1[K], pre2[K], preH[K / 2];

    // dx for the step a walk will take next (packed X word)
    auto next_dx = [&](uint4 q) -> fe {
        fe rx;
        if (q.w & X_ESC) rx = ld(cEx);
        else { u32 j = (q.x + ((q.w >> X_T_SHIFT) & 3)) & (R_COUNT - 1); rx = ld(sRx[j]); }
        q.w &= TOP_MASK;
        return fsub(rx, ld(q));
    };

    // Simultaneous inversion is fused across iterations: while stepping the walks
    // of iteration i, the prefix products for iteration i+1 are built, so each walk
    // is read once per iteration. The walk order reverses every iteration.
    fe acc = fone();
    for (int m = 0; m < K / 2; m++) {
        u32 h = 0;
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const int k = 2 * m + e;
            pre0[k] = acc.v[0]; pre1[k] = acc.v[1]; pre2[k] = acc.v[2]; h |= acc.v[3] << (16 * e);
            acc = fmul_r(acc, next_dx(X[k * nth + tid]));
        }
        preH[m] = h;
    }

    for (int it = 0; it < iters; it++) {
        const u64 gi = iter_base + it;
        const u32 phase = (u32)gi & (ALPHA - 1);
        const bool save = phase == 0, check = phase != 0 && phase <= BETA;
        const bool fwd = it & 1;

        fe inv = finv(acc);
        acc = fone();
        for (int mm = 0; mm < K / 2; mm++) {
            const int m = fwd ? mm : K / 2 - 1 - mm;
            const u32 hold = preH[m];
            u32 hnew = 0;
#pragma unroll
            for (int ee = 0; ee < 2; ee++) {
                const int e = fwd ? ee : 1 - ee;
                const int k = 2 * m + e;
                const u32 w = k * nth + tid;
                uint4 q = X[w];
                const bool esc = q.w & X_ESC;
                const u32 t = (q.w >> X_T_SHIFT) & 3;
                const u32 ytop = (q.w >> TOP_BITS) & TOP_MASK;
                q.w &= TOP_MASK;
                const fe x = ld(q);
                fe y; y.v[0] = Y[w]; y.v[1] = Y[nw + w]; y.v[2] = Y[2 * nw + w]; y.v[3] = ytop;
                u32 j = 0;
                fe rx, ry;
                if (esc) { rx = ld(cEx); ry = ld(cEy); }
                else { j = (x.v[0] + t) & (R_COUNT - 1); rx = ld(sRx[j]); ry = ld(sRy[j]); }
                const fe dx = fsub(rx, x);
                fe pk; pk.v[0] = pre0[k]; pk.v[1] = pre1[k]; pk.v[2] = pre2[k]; pk.v[3] = (hold >> (16 * e)) & 0xffff;
                const fe dinv = fmul_r(inv, pk);
                inv = fmul_r(inv, dx);
                const fe lam = fmul_r(fsub(ry, y), dinv);   // < 2p; fsqr/fmul below reduce fully
                const fe x3 = fsub(fsub(fsqr(lam), x), rx);

                uint4 nx;
                if (!esc && t < TMAX && (x3.v[0] & (R_COUNT - 1)) == j) {
                    nx = q;                                   // would 2-cycle: retry with next entry
                    nx.w |= (ytop << TOP_BITS) | ((t + 1) << X_T_SHIFT);
                    X[w] = nx;
                } else {
                    fe y3 = fsub(fmul(lam, fsub(x, x3)), y);
                    if (y3.v[0] & 1) y3 = fneg(y3);
                    if ((x3.v[1] & cDPmask) == 0) {
                        u32 idx = atomicAdd(cnt, 1u);
                        u32 rc = RC[w];
                        if (idx < cap) {
                            DPRec r;
                            r.x = st(x3); r.start_gi = SG[w]; r.dp_gi = gi; r.walk = w; r.rc = rc;
                            r.pad[0] = r.pad[1] = 0;
                            out[idx] = r;
                        }
                        uint4 ny;
                        if (cRestart) next_start(S + 2 * (size_t)w, nx, ny);
                        else start_point(w, rc + 1, TG, TQ, nx, ny);
                        put_walk(X, Y, nw, w, nx, ny, 0);
                        nx.w |= ny.w << TOP_BITS;
                        RC[w] = rc + 1; SG[w] = gi + 1; CX[w] = 0;
                    } else {
                        nx = st(x3);
                        u32 flags = 0;
                        const u64 xlo = ((u64)x3.v[1] << 32) | x3.v[0];
                        if (save) CX[w] = xlo;
                        else if (check && CX[w] == xlo) flags = X_ESC;   // back where we were: fruitless cycle
                        put_walk(X, Y, nw, w, nx, st(y3), flags);
                        nx.w |= (y3.v[3] << TOP_BITS) | flags;
                    }
                }
                pre0[k] = acc.v[0]; pre1[k] = acc.v[1]; pre2[k] = acc.v[2]; hnew |= acc.v[3] << (16 * e);
                acc = fmul_r(acc, next_dx(nx));
            }
            preH[m] = hnew;
        }
    }
}

// Test hook: c = a*b, d = a^2, e = a * a^-1 in Montgomery domain, checked against host math
__global__ void field_test_kernel(const uint4 *a, const uint4 *b, uint4 *c, uint4 *d, uint4 *e, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = st(fmul(ld(a[i]), ld(b[i])));
        d[i] = st(fsqr(ld(a[i])));
        fe ai = ld(a[i]);
        if (i & 1) { u64 c = 0; for (int j = 0; j < 4; j++) { c = (u64)ai.v[j] + cP[j] + (c >> 32); ai.v[j] = (u32)c; } }   // a + p < 2p
        fe inv = finv(ai);
        e[i] = st(fmul(inv, ld(a[i])));
    }
}

// ============================================================================
// Host arithmetic (u128, moduli < 2^127)
// ============================================================================

static u128 addm(u128 a, u128 b, u128 m) { u128 r = a + b; return r >= m ? r - m : r; }
static u128 subm(u128 a, u128 b, u128 m) { return a >= b ? a - b : a + (m - b); }
static u128 mulm(u128 a, u128 b, u128 m) {
    u128 r = 0; a %= m;
    while (b) { if (b & 1) r = addm(r, a, m); a = addm(a, a, m); b >>= 1; }
    return r;
}
static u128 invm(u128 a, u128 m) {
    i128 t = 0, nt = 1, r = (i128)m, nr = (i128)(a % m);
    while (nr) { i128 q = r / nr, tmp; tmp = t - q * nt; t = nt; nt = tmp; tmp = r - q * nr; r = nr; nr = tmp; }
    if (r != 1) return 0;
    if (t < 0) t += (i128)m;
    return (u128)t;
}
// A duration for people: "850 ms" below a second, "2.35 s" up to two minutes, then minutes and hours
static std::string dur(double s) {
    char b[32];
    if (s < 0.01) snprintf(b, sizeof b, "%.1f ms", s * 1000);
    else if (s < 1) snprintf(b, sizeof b, "%.0f ms", s * 1000);
    else if (s < 120) snprintf(b, sizeof b, "%.2f s", s);
    else if (s < 7200) snprintf(b, sizeof b, "%.1f min", s / 60);
    else snprintf(b, sizeof b, "%.1f h", s / 3600);
    return b;
}
static int bitlen(u128 x) { int n = 0; while (x) { n++; x >>= 1; } return n; }

static u128 parse_u128(const std::string &s) {
    u128 r = 0;
    for (char c : s) { if (c < '0' || c > '9') { fprintf(stderr, "bad number: %s\n", s.c_str()); exit(1); } r = r * 10 + (c - '0'); }
    return r;
}
static std::string str(u128 x) {
    if (!x) return "0";
    std::string s; while (x) { s += char('0' + (int)(x % 10)); x /= 10; }
    return std::string(s.rbegin(), s.rend());
}
static uint4 to4(u128 x) { uint4 r; r.x = (u32)x; r.y = (u32)(x >> 32); r.z = (u32)(x >> 64); r.w = (u32)(x >> 96); return r; }
static u128 from4(const uint4 &q) { return (u128)q.x | ((u128)q.y << 32) | ((u128)q.z << 64) | ((u128)q.w << 96); }

struct Curve { u128 p, a, b, n, gx, gy, qx, qy, k_known; bool has_k; };
struct Pt { u128 x, y; bool inf; };

static Pt padd(const Curve &C, const Pt &P, const Pt &Q) {
    if (P.inf) return Q;
    if (Q.inf) return P;
    u128 p = C.p, lam;
    if (P.x == Q.x) {
        if (addm(P.y, Q.y, p) == 0) return Pt{0, 0, true};
        u128 num = addm(mulm(3, mulm(P.x, P.x, p), p), C.a, p);
        lam = mulm(num, invm(addm(P.y, P.y, p), p), p);
    } else {
        lam = mulm(subm(Q.y, P.y, p), invm(subm(Q.x, P.x, p), p), p);
    }
    u128 x3 = subm(subm(mulm(lam, lam, p), P.x, p), Q.x, p);
    u128 y3 = subm(mulm(lam, subm(P.x, x3, p), p), P.y, p);
    return Pt{x3, y3, false};
}
static Pt pmul(const Curve &C, u128 k, Pt P) {
    Pt R{0, 0, true};
    while (k) { if (k & 1) R = padd(C, R, P); P = padd(C, P, P); k >>= 1; }
    return R;
}
static bool on_curve(const Curve &C, const Pt &P) {
    u128 p = C.p;
    u128 rhs = addm(addm(mulm(mulm(P.x, P.x, p), P.x, p), mulm(C.a, P.x, p), p), C.b, p);
    return mulm(P.y, P.y, p) == rhs;
}

// Certicom ECCp-109 challenge (solved Nov 2002 by Chris Monico's distributed team).
// n computed with PARI/GP ellcard; the curve order is prime.
static Curve eccp109() {
    Curve C;
    C.p  = parse_u128("564538252084441556247016902735257");
    C.a  = parse_u128("321094768129147601892514872825668");
    C.b  = parse_u128("430782315140218274262276694323197");
    C.n  = parse_u128("564538252084441531840258143378149");
    C.gx = parse_u128("97339010987059066523156133908935");
    C.gy = parse_u128("149670372846169285760682371978898");
    C.qx = parse_u128("44646769697405861057630861884284");
    C.qy = parse_u128("522968098895785888047540374779097");
    C.has_k = false; C.k_known = 0;
    return C;
}

static Curve load_params(const char *path) {
    std::ifstream f(path);
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    Curve C{}; std::string key, val; int got = 0;
    while (f >> key >> val) {
        if (key == "p") C.p = parse_u128(val), got |= 1;
        else if (key == "a") C.a = parse_u128(val), got |= 2;
        else if (key == "b") C.b = parse_u128(val), got |= 4;
        else if (key == "n") C.n = parse_u128(val), got |= 8;
        else if (key == "gx") C.gx = parse_u128(val), got |= 16;
        else if (key == "gy") C.gy = parse_u128(val), got |= 32;
        else if (key == "qx") C.qx = parse_u128(val), got |= 64;
        else if (key == "qy") C.qy = parse_u128(val), got |= 128;
        else if (key == "k") C.k_known = parse_u128(val), C.has_k = true;
    }
    if (got != 255) { fprintf(stderr, "params file needs p a b n gx gy qx qy\n"); exit(1); }
    return C;
}

// ============================================================================
// Host Montgomery arithmetic (2x64 limbs, R = 2^128) for exact walk replay
// ============================================================================

struct HF { u128 p; u64 p0, p1, pinv; u128 one; };

static u128 hmul(const HF &F, u128 a, u128 b) {
    u64 a0 = (u64)a, a1 = (u64)(a >> 64);
    u64 t0 = 0, t1 = 0, t2 = 0;
    for (int i = 0; i < 2; i++) {
        u64 bi = i ? (u64)(b >> 64) : (u64)b;
        u128 c = (u128)a0 * bi + t0; t0 = (u64)c;
        c = (u128)a1 * bi + t1 + (u64)(c >> 64); t1 = (u64)c;
        c = (u128)t2 + (u64)(c >> 64); t2 = (u64)c; u64 t3 = (u64)(c >> 64);
        u64 m = t0 * F.pinv;
        c = (u128)m * F.p0 + t0;
        c = (u128)m * F.p1 + t1 + (u64)(c >> 64); t0 = (u64)c;
        c = (u128)t2 + (u64)(c >> 64); t1 = (u64)c; t2 = t3 + (u64)(c >> 64);
    }
    u128 r = ((u128)t1 << 64) | t0;
    return r >= F.p ? r - F.p : r;
}
static u128 hsub(const HF &F, u128 a, u128 b) { return a >= b ? a - b : a + (F.p - b); }
static u128 hinv(const HF &F, u128 a) {
    u128 e = F.p - 2, r = F.one;
    for (int i = bitlen(e) - 1; i >= 0; i--) { r = hmul(F, r, r); if ((e >> i) & 1) r = hmul(F, r, a); }
    return r;
}

// ============================================================================
// Distinguished points: compact in-memory index + full records on disk
// ============================================================================

struct FileRec { uint4 x; u64 session, start_gi, dp_gi; u32 walk, rc; };   // 48 bytes, x Montgomery
struct DPHeader { char magic[8]; u128 curve[8]; u64 table_seed; u32 dp, pad; };

// Precompute table: DPs of walks that start at a*G + G, so their logs are known once replayed.
// Kept as 32-byte records (low 64 bits of x + what replay needs); the file grows as it is built.
// <table>.sessions lists the session seeds the records refer to, one hex number per line.
struct TabRec { u64 key, start_gi; u32 len, walk, rc; uint16_t sess, gpu; };
struct TabHeader { char magic[8]; u64 pad0; u128 curve[6]; u64 table_seed; u32 dp, recsize; };
static const u64 GOLD = 0x9E3779B97F4A7C15ull;
static volatile sig_atomic_t g_sigint = 0;
static void on_sigint(int) { if (g_sigint) _exit(130); g_sigint = 1; }

// Index of all DPs, for finding two with the same x. Compact open addressing: one 8-byte
// slot per DP = 26-bit fingerprint (low bits of x) | 38-bit id (precompute tables pass 2^32). Ids are handed out in
// order and map to (source file, record number) through a short list of runs, so the
// full record stays on disk. A fingerprint match is confirmed against the record's
// 64-bit key on disk (the caller's "same" check), so false matches cost one read.
// The table is sized once from a RAM budget; if it ever fills, it is rebuilt 1.5x larger
// from the DP files (no old + new copy in memory at once).
struct DPIndex {
    u64 *slots = nullptr;
    size_t n = 0, used = 0;
    struct Run { u64 first_id, src_idx; };   // ids first_id.. map to src_idx.. (packed source | record)
    std::vector<Run> runs;
    u64 next_id = 1;                          // 0 marks an empty slot

    static u64 key(const uint4 &x) { u64 k = ((u64)x.y << 32) | x.x; return k ? k : 1; }
    // Anonymous memory, huge pages where the kernel allows, and touched up front by many
    // threads: left lazy, the first inserts each fault in a fresh page while the GPU threads
    // wait on the DP lock, which slowed the first minute or two of big runs several-fold.
    void alloc(size_t nslots) {
        if (slots) munmap(slots, n * sizeof(u64));
        n = std::max<size_t>(nslots, 1 << 16); used = 0;
        void *m = mmap(nullptr, n * sizeof(u64), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (m == MAP_FAILED) { fprintf(stderr, "cannot allocate %.1f GB for the DP index; use a smaller --index-gb\n", n * 8 / 1e9); exit(1); }
        madvise(m, n * sizeof(u64), MADV_HUGEPAGE);
        slots = (u64 *)m;
        const size_t nt = std::max(1u, std::min(64u, std::thread::hardware_concurrency()));
        const size_t chunk = (n + nt - 1) / nt;
        std::vector<std::thread> th;
        for (size_t t = 0; t < nt; t++) th.emplace_back([=] {
            size_t a = std::min(n, t * chunk), b = std::min(n, a + chunk);
            if (b > a) memset(slots + a, 0, (b - a) * sizeof(u64));
        });
        for (auto &x : th) x.join();
    }
    size_t home(u64 k) const { return (size_t)(((u128)(k * 0x9E3779B97F4A7C15ull) * n) >> 64); }
    u64 value(u64 id) const {   // id -> packed (source << SRC_SHIFT | record)
        size_t lo = 0, hi = runs.size();
        while (hi - lo > 1) { size_t mid = (lo + hi) / 2; if (runs[mid].first_id <= id) lo = mid; else hi = mid; }
        return runs[lo].src_idx + (id - runs[lo].first_id);
    }
    static const int ID_BITS = 38;
    static const u64 ID_MASK = (1ull << ID_BITS) - 1;
    static u64 fp(u64 k) { return k & ((1ull << (64 - ID_BITS)) - 1); }
    void place(u64 k, u64 id) {
        size_t i = home(k);
        while (slots[i]) i = i + 1 == n ? 0 : i + 1;
        slots[i] = (fp(k) << ID_BITS) | id; used++;
    }
    bool full() const { return (used + 1) * 100 > n * 92; }
    // Returns the packed value of an existing DP with the same key, or -1 after inserting.
    template <class Same> long long insert(u64 k, u64 v, Same same) {
        size_t i = home(k);
        const u64 f = fp(k);
        while (slots[i]) {
            if ((slots[i] >> ID_BITS) == f) { u64 ov = value(slots[i] & ID_MASK); if (same(ov, k)) return (long long)ov; }
            i = i + 1 == n ? 0 : i + 1;
        }
        if (next_id > ID_MASK) { fprintf(stderr, "more than 2^38 DPs: use a larger --dp\n"); exit(1); }
        const u64 id = next_id++;
        if (runs.empty() || runs.back().src_idx + (id - runs.back().first_id) != v) runs.push_back({id, v});
        slots[i] = (f << ID_BITS) | id; used++;
        return -1;
    }
};

// Affine points in Montgomery form, for the CPU walks
struct HP { u128 x, y; bool inf; };
static u128 hadd2(const HF &F, u128 a, u128 b) { u128 r = a + b; return r >= F.p ? r - F.p : r; }
static HP hpadd(const HF &F, u128 am, const HP &P, const HP &Q) {
    if (P.inf) return Q;
    if (Q.inf) return P;
    u128 lam;
    if (P.x == Q.x) {
        if (hadd2(F, P.y, Q.y) == 0) return HP{0, 0, true};
        const u128 x2 = hmul(F, P.x, P.x);
        lam = hmul(F, hadd2(F, hadd2(F, hadd2(F, x2, x2), x2), am), hinv(F, hadd2(F, P.y, P.y)));
    } else lam = hmul(F, hsub(F, Q.y, P.y), hinv(F, hsub(F, Q.x, P.x)));
    const u128 x3 = hsub(F, hsub(F, hmul(F, lam, lam), P.x), Q.x);
    return HP{x3, hsub(F, hmul(F, lam, hsub(F, P.x, x3)), P.y), false};
}
static HP hpmul(const HF &F, u128 am, u128 k, HP P) {
    HP R{0, 0, true};
    while (k) { if (k & 1) R = hpadd(F, am, R, P); P = hpadd(F, am, P, P); k >>= 1; }
    return R;
}

struct Ctx {
    Curve C; HF F; int nbits; u32 dpmask;
    int restart = 1; u128 d = 0;   // restart rule (see cRestart) and D = d*G
    const RTab *tab; uint4 Ex, Ey, Ec;
};

struct Replayed { bool ok; u128 a, b, x, y; };   // x, y in normal form

// Re-run one walk segment exactly as the GPU did, now tracking a and b (start a*G + b*Qp).
// dpmask: the DP criterion the record was produced with (from its file's header);
// nbits_b: width of the walk's b scalar; key_only: the record holds only the low 64 bits of x.
static Replayed replay(const Ctx &X, const FileRec &r, u32 dpmask, const Pt &Qp, int nbits_b, bool key_only, int restart) {
    const Curve &C = X.C; const HF &F = X.F;
    Replayed out{false, 0, 0, 0, 0};
    u32 sa[4], sb[4]; uint4 n4 = to4(C.n); u32 n[4] = {n4.x, n4.y, n4.z, n4.w};
    seed_scalars(r.session, r.walk, r.rc, n, X.nbits, nbits_b, sa, sb);
    if (restart) seed_scalars(r.session, r.walk, 0, n, X.nbits, nbits_b, sa, sb);
    u128 a = (u128)sa[0] | ((u128)sa[1] << 32) | ((u128)sa[2] << 64) | ((u128)sa[3] << 96);
    if (restart) a = addm(a, mulm(X.d, r.rc, C.n), C.n);   // start rc = start 0 + rc*D
    u128 b = (u128)sb[0] | ((u128)sb[1] << 32) | ((u128)sb[2] << 64) | ((u128)sb[3] << 96);
    Pt P = padd(C, pmul(C, a, Pt{C.gx, C.gy, false}), pmul(C, b, Qp));
    if (P.inf) return out;
    u128 R2 = 1; for (int i = 0; i < 256; i++) R2 = addm(R2, R2, C.p);
    u128 x = hmul(F, P.x, R2), y = hmul(F, P.y, R2);
    if (y & 1) { y = F.p - y; a = subm(0, a, C.n); b = subm(0, b, C.n); }
    u32 t = 0; bool esc = false; u64 cx = 0;
    const u128 Ex = from4(X.Ex), Ey = from4(X.Ey), Ec = from4(X.Ec);
    for (u64 gi = r.start_gi; gi <= r.dp_gi; gi++) {
        const u32 phase = (u32)gi & (ALPHA - 1);
        const bool save = phase == 0, check = phase != 0 && phase <= BETA;
        u32 j = 0; u128 rx, ry, c;
        if (esc) { rx = Ex; ry = Ey; c = Ec; }
        else { j = ((u32)x + t) & (R_COUNT - 1); rx = from4(X.tab->x[j]); ry = from4(X.tab->y[j]); c = from4(X.tab->c[j]); }
        u128 lam = hmul(F, hsub(F, ry, y), hinv(F, hsub(F, rx, x)));
        u128 x3 = hsub(F, hsub(F, hmul(F, lam, lam), x), rx);
        if (!esc && t < TMAX && ((u32)x3 & (R_COUNT - 1)) == j) { t++; continue; }
        u128 y3 = hsub(F, hmul(F, lam, hsub(F, x, x3)), y);
        a = addm(a, c, C.n);
        if (y3 & 1) { y3 = F.p - y3; a = subm(0, a, C.n); b = subm(0, b, C.n); }
        t = 0; esc = false;
        if (((u32)(x3 >> 32) & dpmask) == 0) {
            const bool same = key_only ? (u64)x3 == ((u64)r.x.y << 32 | r.x.x) : x3 == from4(r.x);
            if (gi != r.dp_gi || !same) return out;   // diverged from the GPU
            out.ok = true; out.a = a; out.b = b;
            out.x = hmul(F, x3, 1); out.y = hmul(F, y3, 1);
            return out;
        }
        const u64 xlo = (u64)x3;
        if (save) cx = xlo;
        else if (check && cx == xlo) esc = true;
        x = x3; y = y3;
    }
    return out;
}

static bool try_solve(const Curve &C, const Replayed &e1, const Replayed &e2, u128 &k) {
    // a1 G + b1 Q = s (a2 G + b2 Q), s = +1 if y1 == y2 else -1
    u128 n = C.n, num, den;
    if (e1.y == e2.y) { num = subm(e2.a, e1.a, n); den = subm(e1.b, e2.b, n); }
    else { num = subm(0, addm(e1.a, e2.a, n), n); den = addm(e1.b, e2.b, n); }
    if (den == 0) return false;
    k = mulm(num, invm(den, n), n);
    Pt Q = pmul(C, k, Pt{C.gx, C.gy, false});
    return !Q.inf && Q.x == C.qx && Q.y == C.qy;
}

template <int K>
static void launch_walk(int blocks, int threads, uint4 *X, u32 *Y, u64 *CX, u32 *RC, u64 *SG, const uint4 *TG,
                        const uint4 *TQ, uint4 *S, const RTab *tab, int iters, u64 base, DPRec *out, u32 *cnt, u32 cap) {
    walk_kernel<K><<<blocks, threads>>>(X, Y, CX, RC, SG, TG, TQ, S, tab, iters, base, out, cnt, cap);
}

int main(int argc, char **argv) {
    const char *params = nullptr, *dpfile = "dps.bin";
    std::string gpus;
    std::vector<std::string> imports;
    std::string import_dir;
    int dp = 0, blocks = 0, bps = 2, threads = 256, verify_dps = 0, selftest = 0, K = 128;
    u64 table_seed = 0x109109109ull, session = 0;
    double target_ms = 400, bench = 0, index_gb = 0, table_max = 0, table_hours = 0;
    std::string table_path, wait_key;
    bool table_ram = false, precompute = false, ms_set = false;
    int random_keys = 0, cpu_threads = -1, cpu_walks = 0;   // --cpu: solve on CPU threads (0 = all cores)
    for (int i = 1; i < argc; i++) {
        std::string s = argv[i];
        auto next = [&]() { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", s.c_str()); exit(1); } return argv[++i]; };
        if (s == "--params") params = next();
        else if (s == "--dp") dp = atoi(next());
        else if (s == "--dpfile") dpfile = next();
        else if (s == "--blocks") blocks = atoi(next());
        else if (s == "--bps") bps = atoi(next());
        else if (s == "--gpus") gpus = next();
        else if (s == "--import") imports.push_back(next());
        else if (s == "--import-dir") import_dir = next();
        else if (s == "--k") K = atoi(next());
        else if (s == "--table-seed") table_seed = strtoull(next(), 0, 0);
        else if (s == "--seed") session = strtoull(next(), 0, 0);
        else if (s == "--verify-dps") verify_dps = atoi(next());
        else if (s == "--selftest") selftest = 1;
        else if (s == "--bench") bench = atof(next());
        else if (s == "--ms") target_ms = atof(next()), ms_set = true;
        else if (s == "--index-gb") index_gb = atof(next());
        else if (s == "--table") table_path = next();
        else if (s == "--table-ram") table_ram = true;
        else if (s == "--precompute") precompute = true;
        else if (s == "--table-max") table_max = atof(next());
        else if (s == "--table-hours") table_hours = atof(next());
        else if (s == "--random-keys") random_keys = atoi(next());
        else if (s == "--cpu") cpu_threads = atoi(next());
        else if (s == "--cpu-walks") cpu_walks = atoi(next());
        else if (s == "--wait-key") wait_key = next();
        else {
            printf("usage: %s [--params FILE] [--dp BITS] [--dpfile FILE] [--blocks N per GPU | --bps BLOCKS_PER_SM] [--gpus 0,1,..] [--k 16|24|32|48|64|128|256]\n"
                   "          [--import OTHER_DPFILE]... [--import-dir DIR]  (DP files from other machines, re-read while running;\n"
                   "          every *.bin in DIR is imported, including files that appear later)\n"
                   "          [--table-seed S] [--seed S] [--verify-dps N] [--selftest] [--bench SECONDS] [--ms LAUNCH_MS]\n"
                   "          [--index-gb GB]  (RAM for the DP index; default: enough for 3x the expected DPs, at most 60%% of RAM)\n"
                   "Precompute tables (DPs with known logs, reused for every key on the curve):\n"
                   "          --table FILE        use this table; with --precompute, extend it (saved as it grows, resumable)\n"
                   "          --table-ram         build the table in RAM only (with --precompute; gone when the program ends)\n"
                   "          --precompute        add to the table instead of solving; Ctrl-C stops (a file table is kept)\n"
                   "          --table-max N       stop adding at N entries (default: what fits in RAM, and on disk for a file)\n"
                   "          --table-hours H     the time there is to build it (picks the DP rule; default: unlimited)\n"
                   "          --cpu N             solve on N CPU threads instead of the GPUs (0 = every core; with a table:\n"
                   "                              the fastest way for small curves); --cpu-walks W walks per thread\n"
                   "          --random-keys N     with --table FILE: solve N random keys one after another, table loaded once\n"
                   "          --wait-key FILE     precompute until FILE appears (\"qx qy\" in decimal), then solve that key\n"
                   "Default curve: Certicom ECCp-109.  Params file: lines 'p ...', 'a ...', 'b ...', 'n ...',\n"
                   "'gx ...', 'gy ...', 'qx ...', 'qy ...' (decimal), optional 'k ...' for testing.\n", argv[0]);
            return 1;
        }
    }
    if (dp < 0 || dp > 32) { fprintf(stderr, "--dp must be 1..32 (0 = automatic)\n"); return 1; }
    const bool tmode = !table_path.empty() || table_ram;
    int restart_mode = 1;
    if (!wait_key.empty() && !ms_set) target_ms = 100;   // shorter launches: the switch to the key waits for one
    if (table_ram && !table_path.empty()) { fprintf(stderr, "use --table FILE or --table-ram, not both\n"); return 1; }
    if (table_ram && !precompute) { fprintf(stderr, "--table-ram builds a table, so it needs --precompute\n"); return 1; }
    if (precompute && !tmode) { fprintf(stderr, "--precompute needs --table FILE or --table-ram\n"); return 1; }
    if (!wait_key.empty() && !precompute) { fprintf(stderr, "--wait-key needs --precompute\n"); return 1; }
    if (tmode && bench) { fprintf(stderr, "--bench does not use a table\n"); return 1; }
    if (cpu_threads >= 0 && !tmode) { fprintf(stderr, "--cpu works with a table (--table FILE, or --table-ram --precompute)\n"); return 1; }
    if (random_keys && (table_path.empty() || precompute)) { fprintf(stderr, "--random-keys needs --table FILE (and no --precompute)\n"); return 1; }
    if (tmode && !imports.empty()) { fprintf(stderr, "--import does not work with a table\n"); return 1; }
    // An existing table fixes the DP rule (its walks end at its DPs)
    if (!table_path.empty()) {
        if (FILE *f = fopen(table_path.c_str(), "rb")) {
            TabHeader h;
            if (fread(&h, sizeof h, 1, f) == 1 && memcmp(h.magic, "ECTAB01", 8) == 0) {
                if (dp && dp != (int)h.dp) { fprintf(stderr, "%s was built with --dp %u; use that (or leave --dp out)\n", table_path.c_str(), h.dp); return 1; }
                dp = (int)h.dp;
            }
            fclose(f);
        }
    }
    // A run being resumed keeps the DP rule its file was started with: replay needs it,
    // and walks with different rules miss each other's collisions.
    if (!bench && !tmode) {
        if (FILE *f = fopen(dpfile, "rb")) {
            DPHeader h;
            if (fread(&h, sizeof h, 1, f) == 1 && memcmp(h.magic, "ECRHO03", 8) == 0 && h.dp) {
                if (dp && dp != (int)h.dp) {
                    fprintf(stderr, "%s was started with --dp %u; resume it with the same value (or use a new --dpfile)\n", dpfile, h.dp);
                    return 1;
                }
                dp = (int)h.dp;
                restart_mode = h.pad ? 1 : 0;   // files from before the restart step resume with the old rule
            }
            fclose(f);
        }
    }
    if (bps < 1 || bps > 16) { fprintf(stderr, "--bps must be 1..16\n"); return 1; }
    if (K != 16 && K != 24 && K != 32 && K != 48 && K != 64 && K != 128 && K != 256) { fprintf(stderr, "--k must be 16, 24, 32, 48, 64, 128 or 256\n"); return 1; }

    Ctx X;
    X.restart = restart_mode;
    Curve &C = X.C;
    C = params ? load_params(params) : eccp109();
    std::mt19937_64 krng(std::random_device{}() ^ ((u64)std::random_device{}() << 32));
    auto rand_key = [&]() { u128 r; do { r = (((u128)krng() << 64) | krng()) % C.n; } while (r < 2); return r; };
    if (random_keys) {   // the params file's key is not used: each test key is made here
        Pt g0{C.gx, C.gy, false};
        C.k_known = rand_key(); C.has_k = true;
        Pt q0 = pmul(C, C.k_known, g0); C.qx = q0.x; C.qy = q0.y;
    }
    Pt G{C.gx, C.gy, false}, Q{C.qx, C.qy, false};
    if (bitlen(C.p) > 110 || bitlen(C.n) > 124 || !(C.p & 1)) { fprintf(stderr, "p must be odd and at most 110 bits (packed walk state), n at most 124 bits\n"); return 1; }
    if (!on_curve(C, G) || !on_curve(C, Q)) { fprintf(stderr, "G or Q not on curve\n"); return 1; }
    if (!pmul(C, C.n, G).inf) { fprintf(stderr, "n*G != O: wrong order\n"); return 1; }

    printf("Curve: p = %s (%d bits)\n       n = %s (%d bits)\n", str(C.p).c_str(), bitlen(C.p), str(C.n).c_str(), bitlen(C.n));
    printf("       G = (%s, %s)\n       Q = (%s, %s)\n", str(C.gx).c_str(), str(C.gy).c_str(), str(C.qx).c_str(), str(C.qy).c_str());

    // Montgomery constants
    u128 Rmodp = 1; for (int i = 0; i < 128; i++) Rmodp = addm(Rmodp, Rmodp, C.p);
    auto mont = [&](u128 x) { return mulm(x, Rmodp, C.p); };
    u32 inv32 = 1; for (int i = 0; i < 5; i++) inv32 *= 2 - (u32)C.p * inv32;
    u64 inv64 = 1; for (int i = 0; i < 6; i++) inv64 *= 2 - (u64)C.p * inv64;
    u32 pinv = 0u - inv32;
    X.F = HF{C.p, (u64)C.p, (u64)(C.p >> 64), 0ull - inv64, Rmodp};
    X.nbits = bitlen(C.n);
    uint4 P4 = to4(C.p), N4 = to4(C.n), One4 = to4(Rmodp), E4 = to4(C.p - 2);
    int expbits = bitlen(C.p - 2);
    // Bernstein-Yang inversion: p in 30-bit limbs, p^-1 mod 2^30, R^3 mod p, and enough
    // batches of 30 divsteps for inputs < 2p: (49d + 57)/17 divsteps for d >= 46 bits
    int P30[4];
    for (int i = 0; i < 4; i++) P30[i] = (int)((C.p >> (30 * i)) & ((1u << 30) - 1));
    P30[3] = (int)(C.p >> 90);
    u32 pinv30 = inv32 & ((1u << 30) - 1);
    uint4 R3_4 = to4(mulm(mulm(Rmodp, Rmodp, C.p), Rmodp, C.p));
    int inv_batches;
    { int dbits = std::max(46, bitlen(C.p) + 1); inv_batches = ((49 * dbits + 57) / 17 + 29) / 30; }

    std::mt19937_64 rng(std::random_device{}() ^ ((u64)std::random_device{}() << 32));
    if (!session) session = rng();
    auto rand_n = [&](std::mt19937_64 &g) { u128 r = ((u128)g() << 64) | g(); return r % C.n; };

    // ---- iteration function R_j = c_j*G, escape point E = e*G (fixed by table seed)
    RTab *htab = new RTab;
    {
        std::mt19937_64 trng(table_seed);
        for (int j = 0; j < R_COUNT; j++) {
            u128 c = rand_n(trng);
            Pt R = pmul(C, c, G);
            htab->x[j] = to4(mont(R.x)); htab->y[j] = to4(mont(R.y)); htab->c[j] = to4(c);
        }
        u128 e = rand_n(trng);
        Pt E = pmul(C, e, G);
        X.Ex = to4(mont(E.x)); X.Ey = to4(mont(E.y)); X.Ec = to4(e);
        X.d = rand_n(trng);
    }
    Pt Dp = pmul(C, X.d, G);
    const uint4 Dx4 = to4(mont(Dp.x)), Dy4 = to4(mont(Dp.y));
    X.tab = htab;
    std::vector<uint4> TG(2 * X.nbits), TQ(2 * X.nbits);
    { Pt g = G, q = Q;
      for (int i = 0; i < X.nbits; i++) {
          TG[2 * i] = to4(mont(g.x)); TG[2 * i + 1] = to4(mont(g.y));
          TQ[2 * i] = to4(mont(q.x)); TQ[2 * i + 1] = to4(mont(q.y));
          g = padd(C, g, g); q = padd(C, q, q);
      } }

    // ---- GPUs
    int ndev = 0; CK(cudaGetDeviceCount(&ndev));
    std::vector<int> devs;
    if (gpus.empty()) for (int d = 0; d < ndev; d++) devs.push_back(d);
    else { std::stringstream ss(gpus); std::string t; while (std::getline(ss, t, ',')) devs.push_back(atoi(t.c_str())); }
    if (devs.empty()) { fprintf(stderr, "no CUDA GPUs found\n"); return 1; }

    std::vector<int> devblocks(devs.size());
    double expected_dps = 0, table_target = 0;
    u64 all_walks = 0;
    for (size_t di = 0; di < devs.size(); di++) {
        int d = devs[di];
        if (d < 0 || d >= ndev) { fprintf(stderr, "no GPU %d\n", d); return 1; }
        cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, d));
        devblocks[di] = blocks ? blocks : prop.multiProcessorCount * bps;
        all_walks += (u64)devblocks[di] * threads * K;
        printf("GPU %d: %s, %d SMs, sm_%d%d, %d blocks\n", d, prop.name, prop.multiProcessorCount, prop.major, prop.minor, devblocks[di]);
    }
    // Distinguished-point rarity: each walk wastes ~2^dp iterations at the end, so pick
    // dp to keep that near 5% of the expected work (more GPUs -> more walks -> lower dp).
    {
        const double exp_it = sqrt(3.14159265358979 * (double)C.n / 4.0);
        // The host takes about 4M DPs/s; GPUs do roughly 8000 iterations/s per walk
        const int dp_min = std::max(4, (int)ceil(log2((double)all_walks * 8000 / 4e6)));
        const bool dp_auto = !dp;
        if (tmode) {
            // Table size target: what fits in RAM (index 8 B/entry, plus 32 B if the records live
            // in RAM) and, for a file, on its disk. dp then balances the walk to a table entry
            // (curve/2 / (T * 2^dp) steps) against every walk's run to its DP (walks * 2^dp).
            const double ram = (double)sysconf(_SC_PHYS_PAGES) * (double)sysconf(_SC_PAGE_SIZE);
            double cap = 0.7 * ram / (8 / 0.85 + (table_ram ? sizeof(TabRec) : 0));
            if (!table_path.empty()) {
                std::string dir = table_path; size_t sl = dir.rfind('/'); dir = sl == std::string::npos ? "." : dir.substr(0, sl);
                struct stat st; double have = stat(table_path.c_str(), &st) == 0 ? (double)st.st_size : 0;
                struct statvfs vf;
                if (statvfs(dir.c_str(), &vf) == 0) cap = std::min(cap, (0.9 * (double)vf.f_bavail * vf.f_frsize + have) / sizeof(TabRec));
            }
            table_target = table_max > 0 ? std::min(table_max, cap) : cap;
            if (!dp) {
                // Pick dp for the fastest solve: the table covers entries * 2^dp points, so a walk
                // needs ~(curve/2)/coverage steps to reach it, and every walk runs ~2^dp to its DP.
                // Entries are limited by RAM/disk and, with --table-hours, by the time to build them.
                const double ell = (double)C.n / 2, rate_est = (double)all_walks * 8000;
                double best = 1e300;
                for (int d = dp_min; d <= 32; d++) {
                    double t = table_target;
                    if (table_hours > 0) t = std::min(t, rate_est * table_hours * 3600 / pow(2.0, d));
                    const double w = ell / std::max(1.0, t * pow(2.0, d)) + (double)all_walks * pow(2.0, d);
                    if (w < best) { best = w; dp = d; }
                }
            }
        }
        if (!dp) dp = std::max(8, std::min(32, (int)floor(log2(0.05 * exp_it / (double)all_walks))));
        if (dp_auto && dp < dp_min) dp = std::min(32, dp_min);
        const double ndps = exp_it / pow(2.0, dp);
        expected_dps = ndps;
        if (tmode) printf("Table: up to %.3g entries (%s), DP bits %d\n", table_target,
                          table_max > 0 ? "--table-max" : table_ram ? "what fits in RAM" : "what fits in RAM and on disk", dp);
        else printf("DP bits: %d -> ~%.3g distinguished points expected (~%.1f GB on disk, ~%.1f GB at 2.4x = 99%% of runs)\n",
               dp, ndps, ndps * 48 / 1e9, ndps * 2.42 * 48 / 1e9);
    }
    X.dpmask = dp == 32 ? 0xffffffffu : ((1u << dp) - 1);

    // Per GPU: upload constants, self-test device and host arithmetic.
    for (size_t di = 0; di < devs.size(); di++) {
        int d = devs[di];
        CK(cudaSetDevice(d));
        CK(cudaMemcpyToSymbol(cP, &P4, 16));
        CK(cudaMemcpyToSymbol(cN, &N4, 16));
        CK(cudaMemcpyToSymbol(cOne, &One4, 16));
        CK(cudaMemcpyToSymbol(cExp, &E4, 16));
        CK(cudaMemcpyToSymbol(cExpBits, &expbits, 4));
        CK(cudaMemcpyToSymbol(cP30, P30, 16));
        CK(cudaMemcpyToSymbol(cPinv30, &pinv30, 4));
        CK(cudaMemcpyToSymbol(cR3, &R3_4, 16));
        CK(cudaMemcpyToSymbol(cInvBatches, &inv_batches, 4));
        CK(cudaMemcpyToSymbol(cPinv, &pinv, 4));
        CK(cudaMemcpyToSymbol(cDPmask, &X.dpmask, 4));
        CK(cudaMemcpyToSymbol(cNbits, &X.nbits, 4));
        CK(cudaMemcpyToSymbol(cNbitsB, &X.nbits, 4));
        CK(cudaMemcpyToSymbol(cEx, &X.Ex, 16));
        CK(cudaMemcpyToSymbol(cEy, &X.Ey, 16));
        CK(cudaMemcpyToSymbol(cEc, &X.Ec, 16));
        CK(cudaMemcpyToSymbol(cDx, &Dx4, 16));
        CK(cudaMemcpyToSymbol(cDy, &Dy4, 16));
        CK(cudaMemcpyToSymbol(cRestart, &X.restart, 4));

        const int T = 4096;
        std::vector<uint4> ha(T), hb(T), hc(T), hd(T), he(T); std::vector<u128> xa(T), xb(T);
        for (int i = 0; i < T; i++) {
            xa[i] = (((u128)rng() << 64) | rng()) % C.p; xb[i] = (((u128)rng() << 64) | rng()) % C.p;
            if (i == 0) xa[i] = C.p - 1, xb[i] = C.p - 1;
            if (xa[i] == 0) xa[i] = 1;
            ha[i] = to4(mont(xa[i])); hb[i] = to4(mont(xb[i]));
        }
        uint4 *da, *db, *dc, *dd, *de;
        CK(cudaMalloc(&da, T * 16)); CK(cudaMalloc(&db, T * 16)); CK(cudaMalloc(&dc, T * 16));
        CK(cudaMalloc(&dd, T * 16)); CK(cudaMalloc(&de, T * 16));
        CK(cudaMemcpy(da, ha.data(), T * 16, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(db, hb.data(), T * 16, cudaMemcpyHostToDevice));
        field_test_kernel<<<(T + 255) / 256, 256>>>(da, db, dc, dd, de, T);
        CK(cudaGetLastError());
        CK(cudaMemcpy(hc.data(), dc, T * 16, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hd.data(), dd, T * 16, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(he.data(), de, T * 16, cudaMemcpyDeviceToHost));
        int bad = 0;
        for (int i = 0; i < T; i++) {
            u128 ma = from4(ha[i]), mb = from4(hb[i]);
            if (from4(hc[i]) != mont(mulm(xa[i], xb[i], C.p))) bad++;
            if (from4(hd[i]) != mont(mulm(xa[i], xa[i], C.p))) bad++;
            if (from4(he[i]) != Rmodp) bad++;
            if (hmul(X.F, ma, mb) != from4(hc[i])) bad++;
            if (hmul(X.F, hinv(X.F, ma), ma) != Rmodp) bad++;
        }
        cudaFree(da); cudaFree(db); cudaFree(dc); cudaFree(dd); cudaFree(de);
        if (bad) { fprintf(stderr, "SELF-TEST FAILED on GPU %d: %d field results wrong\n", d, bad); return 1; }
    }
    printf("Self-test: device and host field arithmetic OK\n");
    if (selftest) return 0;

    // ---- DP store (resumable), shared by all GPUs
    DPHeader hdr{}; memcpy(hdr.magic, "ECRHO03", 8);
    u128 cv[8] = {C.p, C.a, C.b, C.n, C.gx, C.gy, C.qx, C.qy};
    memcpy(hdr.curve, cv, sizeof(cv)); hdr.table_seed = table_seed;
    DPIndex index;
    {   // one allocation, sized for 3x the expected DPs (99.8% of runs), capped at 60% of RAM
        const double ram = (double)sysconf(_SC_PHYS_PAGES) * (double)sysconf(_SC_PAGE_SIZE);
        double want = 3.0 * expected_dps / 0.85 * 8;
        if (tmode) want = (table_target + 3.0 * expected_dps) / 0.85 * 8;
        const double bytes = bench ? 0 : index_gb > 0 ? index_gb * 1e9 : std::min(want, (tmode ? 0.75 : 0.6) * ram);
        index.alloc((size_t)(bytes / 8));
        if (!bench)
        {
            if (tmode) printf("DP index: %.1f GB of RAM, room for %.3g entries before it is rebuilt larger\n", index.n * 8 / 1e9, index.n * 0.92);
            else printf("DP index: %.1f GB of RAM, room for %.3g DPs (%.1fx the expected count) before it is rebuilt larger\n",
                        index.n * 8 / 1e9, index.n * 0.92, index.n * 0.92 / expected_dps);
        }
    }
    u64 nrec = 0;
    FILE *fdp = nullptr;
    // Own DP records are also kept in RAM when they fit (48 bytes each), so a full disk only
    // stops the file growing (pull/resume then see part of the run) instead of ending it.
    std::vector<FileRec> ram_recs;
    bool in_ram = false, disk_full = false;
    u64 nrec_disk = 0;   // records known to be whole in the file
    if (tmode) { in_ram = true; disk_full = true; }   // a table solve keeps its few own DPs in RAM only
    else if (!bench) {
        const double ram = (double)sysconf(_SC_PHYS_PAGES) * (double)sysconf(_SC_PAGE_SIZE);
        const double need = 2.42 * expected_dps * sizeof(FileRec);
        in_ram = need + index.n * 8.0 < 0.8 * ram;
        if (in_ram) ram_recs.reserve((size_t)(1.2 * expected_dps));
        std::string dir = dpfile; size_t sl = dir.rfind('/'); dir = sl == std::string::npos ? "." : dir.substr(0, sl);
        struct statvfs vf;
        if (statvfs(dir.c_str(), &vf) == 0) {
            const double fr = (double)vf.f_bavail * vf.f_frsize;
            if (fr < need)
                printf("Disk: %.1f GB free in %s, the DP file may need %.1f GB: %s\n", fr / 1e9, dir.c_str(), need / 1e9,
                       in_ram ? "records are kept in RAM, so the run goes on if the disk fills (the file then stops growing)"
                              : "NOT enough RAM to keep them there either; free disk space or raise --dp");
        }
        if (in_ram) printf("DP records: kept in RAM as well as on disk (~%.1f GB at the expected count)\n", expected_dps * sizeof(FileRec) / 1e9);
    }
    struct Pend { u64 old; FileRec r; u32 mask; };   // existing index value, new record and its DP mask
    std::vector<Pend> pending;
    u128 answer = 0;
    int last_hit = 0;
    auto t_solved = std::chrono::steady_clock::now();   // when the last answer was found   // how the last key was found: 0 its own walks collided, 1 table entry, 2 an earlier test key's DP
    std::atomic<bool> solved(false), stop(false);
    std::mutex mtx;   // guards index, nrec, fdp, pending, answer, verified

    // DP files from other machines (same curve and table): read-only, followed as they grow.
    // Index values: low 40 bits = record number, high bits = source (0 = own file, i+1 = import i).
    struct Import { std::string path; FILE *f = nullptr; u64 nrec = 0; int dp = 0, restart = 0; bool bad = false; };
    std::vector<Import> imps;
    for (auto &pth : imports) { Import im; im.path = pth; imps.push_back(im); }
    double imported_work = 0;
    const u64 SRC_SHIFT = 40;

    // Precompute table (source TAB_SRC in index values): records in RAM (--table-ram) or in the
    // table file, plus the batch being added. tab_n = records stored.
    const u64 TAB_SRC = (1ull << (63 - SRC_SHIFT)) - 1;   // below the sign bit: insert returns values as long long
    std::vector<TabRec> tab_v, tab_batch;
    std::vector<u64> sessions;
    FILE *ftab = nullptr;
    u64 tab_n = 0, tab_dups = 0, pre_dups = 0;   // tab_dups: repeated entries in the file; pre_dups: skipped this run
    // b width of the target's walks; the CPU solver uses b = 1 so a walk's start is one addition
    const int nbits_b_t = cpu_threads >= 0 ? 1 : tmode ? std::min(16, X.nbits) : X.nbits;
    auto tab_get = [&](u64 i) {
        if (table_ram) return tab_v[i];
        if (i >= tab_n) return tab_batch[i - tab_n];
        TabRec t;
        if (pread(fileno(ftab), &t, sizeof t, (off_t)(sizeof(TabHeader) + i * sizeof(TabRec))) != (ssize_t)sizeof t) {
            fprintf(stderr, "cannot read entry %llu of %s\n", (unsigned long long)i, table_path.c_str()); exit(1);
        }
        return t;
    };
    auto tab_file = [&](const TabRec &t) {
        FileRec f{};
        f.x.x = (u32)t.key; f.x.y = (u32)(t.key >> 32);
        f.session = sessions[t.sess] + (u64)t.gpu * GOLD;
        f.start_gi = t.start_gi; f.dp_gi = t.start_gi + t.len; f.walk = t.walk; f.rc = t.rc;
        return f;
    };
    auto is_tab = [&](u64 v) { return (v >> SRC_SHIFT) == TAB_SRC; };

    // pread leaves the stdio position alone, so this is safe while a file is being read in order
    auto src_fd = [&](u64 src) { return src ? fileno(imps[src - 1].f) : fileno(fdp); };
    auto read_rec = [&](u64 v) {
        FileRec r;
        u64 src = v >> SRC_SHIFT, i = v & ((1ull << SRC_SHIFT) - 1);
        if (src == TAB_SRC) return tab_file(tab_get(i));
        if (!src && in_ram && i < ram_recs.size()) return ram_recs[i];
        long long off = (long long)sizeof(DPHeader) + (long long)i * sizeof(FileRec);
        if (pread(src_fd(src), &r, sizeof r, off) != (ssize_t)sizeof r) {
            fprintf(stderr, "cannot read DP %llu of %s\n", (unsigned long long)i, src ? imps[src - 1].path.c_str() : dpfile); exit(1);
        }
        return r;
    };
    auto same_key = [&](u64 v, u64 k) { return is_tab(v) ? tab_get(v & ((1ull << SRC_SHIFT) - 1)).key == k : DPIndex::key(read_rec(v).x) == k; };
    // Rebuild the index 1.5x larger (or to the budget) by re-reading every stored DP from its file
    auto rebuild_index = [&](size_t nslots) {
        auto t0 = std::chrono::steady_clock::now();
        printf("DP index: %zu of %zu slots used, rebuilding with %zu slots (%.1f GB)...\n", index.used, index.n, nslots, nslots * 8 / 1e9);
        fflush(stdout);
        index.alloc(nslots);
        std::vector<FileRec> buf(1 << 16);
        std::vector<TabRec> tbuf(1 << 16);
        for (size_t ri = 0; ri < index.runs.size(); ri++) {
            const u64 first = index.runs[ri].first_id;
            const u64 last = ri + 1 < index.runs.size() ? index.runs[ri + 1].first_id : index.next_id;
            const u64 sv = index.runs[ri].src_idx, src = sv >> SRC_SHIFT, i0 = sv & ((1ull << SRC_SHIFT) - 1);
            if (src == TAB_SRC || (src == 0 && in_ram)) {   // from RAM, or the table file in chunks
                for (u64 id = first; id < last;) {
                    const u64 i = i0 + (id - first);
                    if (src == 0) { index.place(DPIndex::key(ram_recs[i].x), id); id++; continue; }
                    if (table_ram || i >= tab_n) { index.place(tab_get(i).key, id); id++; continue; }
                    const u64 cnt = std::min<u64>({(u64)tbuf.size(), last - id, tab_n - i});
                    if (pread(fileno(ftab), tbuf.data(), cnt * sizeof(TabRec), (off_t)(sizeof(TabHeader) + i * sizeof(TabRec))) != (ssize_t)(cnt * sizeof(TabRec))) {
                        fprintf(stderr, "cannot re-read %s for the index\n", table_path.c_str()); exit(1);
                    }
                    for (u64 j = 0; j < cnt; j++) index.place(tbuf[j].key, id + j);
                    id += cnt;
                }
                continue;
            }
            for (u64 id = first; id < last;) {
                const u64 cnt = std::min<u64>(buf.size(), last - id);
                const long long off = (long long)sizeof(DPHeader) + (long long)(i0 + (id - first)) * sizeof(FileRec);
                if (pread(src_fd(src), buf.data(), cnt * sizeof(FileRec), off) != (ssize_t)(cnt * sizeof(FileRec))) { fprintf(stderr, "cannot re-read DPs for the index\n"); exit(1); }
                for (u64 j = 0; j < cnt; j++) index.place(DPIndex::key(buf[j].x), id + j);
                id += cnt;
            }
        }
        printf("DP index rebuilt in %.0fs\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        fflush(stdout);
    };
    auto index_insert = [&](u64 k, u64 v) -> long long {
        if (index.full()) rebuild_index(index.n + index.n / 2);
        return index.insert(k, v, same_key);
    };
    auto maskof = [](int bits) -> u32 { return bits >= 32 ? 0xffffffffu : ((1u << bits) - 1); };
    auto src_mask = [&](u64 v) -> u32 { u64 src = v >> SRC_SHIFT; return src && src != TAB_SRC ? maskof(imps[src - 1].dp) : X.dpmask; };
    // Replay one record: a table record started at a*G + 1*G, so its log is a + b (returned as a, b = 0)
    // Keys solved earlier in this process (--random-keys): their walks' DPs have known logs too
    struct Solved { u64 base; Pt q; u128 k; };
    std::vector<Solved> solved_keys;
    auto replay_rec = [&](const FileRec &r, u32 m, bool tab, int restart) {
        for (const Solved &sk : solved_keys) {
            bool mine = false;
            for (size_t di = 0; di < devs.size() && !mine; di++) mine = r.session == sk.base + (u64)di * GOLD;
            if (!tab && mine) {
                Replayed e = replay(X, r, m, sk.q, nbits_b_t, false, restart);
                if (e.ok) { e.a = addm(e.a, mulm(e.b, sk.k, C.n), C.n); e.b = 0; }
                return e;
            }
        }
        if (!tab) return replay(X, r, m, Pt{C.qx, C.qy, false}, nbits_b_t, false, restart);
        Replayed e = replay(X, r, m, G, 1, true, 1);
        if (e.ok) { e.a = addm(e.a, e.b, C.n); e.b = 0; }
        return e;
    };
    // Replay both segments in parallel and solve; returns true when k is found.
    auto src_restart = [&](u64 v) -> int { u64 src = v >> SRC_SHIFT; return src == TAB_SRC ? 1 : src ? imps[src - 1].restart : X.restart; };
    auto resolve = [&](const FileRec &r1, u32 m1, bool t1, int rs1, const FileRec &r2, u32 m2) -> bool {
        if (t1 ? DPIndex::key(r1.x) != DPIndex::key(r2.x) : memcmp(&r1.x, &r2.x, 16) != 0) return false;   // only the fingerprint matched
        if (r1.session == r2.session && r1.walk == r2.walk && r1.rc == r2.rc) return false;   // same DP seen twice
        double len = (double)(r1.dp_gi - r1.start_gi) + (double)(r2.dp_gi - r2.start_gi);
        printf("\n%s Replaying both walks on the CPU (%.3g iterations total)...\n", t1 ? "Hit a table entry!" : "Collision!", len);
        fflush(stdout);
        auto t0 = std::chrono::steady_clock::now();
        Replayed e1, e2;
        std::thread th([&] { e1 = replay_rec(r1, m1, t1, rs1); });
        e2 = replay_rec(r2, m2, false, X.restart);
        th.join();
        printf("Replay took %s\n", dur(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()).c_str());
        if (!e1.ok || !e2.ok) { fprintf(stderr, "warning: replay did not reproduce a DP\n"); return false; }
        u128 k;
        if (try_solve(C, e1, e2, k)) { answer = k; last_hit = t1 ? 1 : e1.b == 0 ? 2 : 0; t_solved = std::chrono::steady_clock::now();
            if (!random_keys) {   // the answer goes out now: the submitter is watching this file
                const std::string kf = std::string(dpfile) + ".key", tmp = kf + ".tmp";
                if (FILE *f = fopen(tmp.c_str(), "w")) { fprintf(f, "%s\n", str(k).c_str()); fclose(f); rename(tmp.c_str(), kf.c_str()); }
            }
            return true; }
        fprintf(stderr, "warning: degenerate collision, continuing\n");
        return false;
    };

    if (!bench && !tmode) {
        fdp = fopen(dpfile, "r+b");
        if (fdp) {
            DPHeader h;
            if (fread(&h, sizeof h, 1, fdp) != 1 || memcmp(&h, &hdr, offsetof(DPHeader, dp)) != 0) {
                fprintf(stderr, "%s is from a different curve, table seed or program version; use another --dpfile\n", dpfile);
                return 1;
            }
            FileRec r;
            while (fread(&r, sizeof r, 1, fdp) == 1) {
                long long old = index_insert(DPIndex::key(r.x), nrec);
                if (old >= 0) pending.push_back({(u64)old, r, X.dpmask});
                if (in_ram) ram_recs.push_back(r);
                nrec++;
            }
            long long want = (long long)sizeof(DPHeader) + (long long)nrec * sizeof(FileRec);
            if (ftruncate(fileno(fdp), want) != 0) { fprintf(stderr, "cannot truncate %s\n", dpfile); return 1; }
            fseeko(fdp, 0, SEEK_END);
            nrec_disk = nrec;
            printf("Resumed %llu distinguished points from %s\n", (unsigned long long)nrec, dpfile);
            for (auto &pr : pending) if (!solved && resolve(read_rec(pr.old), src_mask(pr.old), is_tab(pr.old), src_restart(pr.old), pr.r, pr.mask)) solved = true;
            pending.clear();
        } else {
            fdp = fopen(dpfile, "w+b");
            if (!fdp) { fprintf(stderr, "cannot write %s\n", dpfile); return 1; }
            hdr.dp = dp; hdr.pad = X.restart;
            fwrite(&hdr, sizeof hdr, 1, fdp); fflush(fdp);
        }
    }
    // ---- precompute table: open (and index) or create
    TabHeader thdr{}; memcpy(thdr.magic, "ECTAB01", 8);
    { u128 tc[6] = {C.p, C.a, C.b, C.n, C.gx, C.gy}; memcpy(thdr.curve, tc, sizeof tc); }
    thdr.table_seed = table_seed; thdr.dp = dp; thdr.recsize = sizeof(TabRec);
    const std::string sess_path = table_path + ".sessions";
    if (!table_path.empty()) {
        auto t0 = std::chrono::steady_clock::now();
        ftab = fopen(table_path.c_str(), "r+b");
        if (ftab) {
            TabHeader h;
            if (fread(&h, sizeof h, 1, ftab) != 1 || memcmp(&h, &thdr, sizeof h) != 0) {
                fprintf(stderr, "%s is a table for a different curve, step table or program version\n", table_path.c_str()); return 1;
            }
            if (FILE *sf = fopen(sess_path.c_str(), "r")) {
                char line[64];
                while (fgets(line, sizeof line, sf)) if (line[0] != '\n') sessions.push_back(strtoull(line, 0, 16));
                fclose(sf);
            }
            struct stat st; fstat(fileno(ftab), &st);
            const u64 nfile = ((u64)st.st_size - sizeof(TabHeader)) / sizeof(TabRec);
            printf("Loading table %s: %.3g entries...\n", table_path.c_str(), (double)nfile); fflush(stdout);
            std::vector<TabRec> buf(1 << 16);
            u64 i = 0;
            while (i < nfile) {
                const size_t got = fread(buf.data(), sizeof(TabRec), std::min<u64>(buf.size(), nfile - i), ftab);
                if (!got) break;
                for (size_t j = 0; j < got; j++, i++) {
                    if (buf[j].sess >= sessions.size()) { fprintf(stderr, "%s: entry %llu names a missing session (is %s complete?)\n", table_path.c_str(), (unsigned long long)i, sess_path.c_str()); return 1; }
                    tab_n = i;   // records before this one are readable
                    if (index_insert(buf[j].key, (TAB_SRC << SRC_SHIFT) | i) >= 0) tab_dups++;
                }
                if ((i >> 26) != ((i - got) >> 26)) { printf("  %.3g entries indexed\n", (double)i); fflush(stdout); }
            }
            tab_n = i;
            if (ftruncate(fileno(ftab), (off_t)(sizeof(TabHeader) + tab_n * sizeof(TabRec))) != 0) { fprintf(stderr, "cannot truncate %s\n", table_path.c_str()); return 1; }
            fseeko(ftab, 0, SEEK_END);
            printf("Table loaded in %s: %.4g entries\n", dur(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()).c_str(), (double)(tab_n - tab_dups));
        } else {
            if (!precompute) { fprintf(stderr, "no table at %s: build one with --precompute first\n", table_path.c_str()); return 1; }
            ftab = fopen(table_path.c_str(), "w+b");
            if (!ftab || fwrite(&thdr, sizeof thdr, 1, ftab) != 1 || fflush(ftab) != 0) { fprintf(stderr, "cannot write %s\n", table_path.c_str()); return 1; }
            if (FILE *sf = fopen(sess_path.c_str(), "w")) fclose(sf);
            printf("New table %s\n", table_path.c_str());
        }
        setvbuf(ftab, nullptr, _IOFBF, 1 << 20);
    }
    // this run's precompute walks: a new session, recorded before any entry that uses it
    u64 pre_session = 0; uint16_t pre_sess_idx = 0;
    if (precompute) {
        if (sessions.size() >= 65535) { fprintf(stderr, "the table has 65535 sessions; start a new table\n"); return 1; }
        pre_session = rng() | 1;
        pre_sess_idx = (uint16_t)sessions.size();
        sessions.push_back(pre_session);
        if (!table_path.empty()) {
            FILE *sf = fopen(sess_path.c_str(), "a");
            if (!sf || fprintf(sf, "%016llx\n", (unsigned long long)pre_session) < 0 || fflush(sf) != 0 || fsync(fileno(sf)) != 0) {
                fprintf(stderr, "cannot write %s\n", sess_path.c_str()); return 1;
            }
            fclose(sf);
        }
    }
    // Precompute until this many distinct entries (then stop, or idle while waiting for the key)
    const double tab_limit = table_target;
    auto tab_entries = [&]() { return (double)((table_ram ? (u64)tab_v.size() : tab_n + tab_batch.size()) - tab_dups); };

    // Pull in records appended to the import files since the last call (caller holds mtx or is single-threaded).
    auto poll_imports = [&]() {
        // New *.bin files in --import-dir (e.g. a pull from another cluster started after this run)
        if (!import_dir.empty()) {
            if (DIR *dd = opendir(import_dir.c_str())) {
                while (struct dirent *de = readdir(dd)) {
                    std::string nm = de->d_name;
                    if (nm.size() < 5 || nm.compare(nm.size() - 4, 4, ".bin") != 0) continue;
                    std::string pth = import_dir + "/" + nm;
                    bool have = false;
                    for (auto &im : imps) if (im.path == pth) { have = true; break; }
                    if (have) continue;
                    Import im; im.path = pth; imps.push_back(im);
                    printf("Watching new import file %s\n", pth.c_str()); fflush(stdout);
                }
                closedir(dd);
            }
        }
        for (size_t s_i = 0; s_i < imps.size() && !solved; s_i++) {
            Import &im = imps[s_i];
            if (im.bad) continue;
            if (!im.f) {
                im.f = fopen(im.path.c_str(), "rb");
                if (!im.f) continue;   // not fetched yet
            }
            struct stat stt;
            if (fstat(fileno(im.f), &stt) != 0 || stt.st_size < (off_t)sizeof(DPHeader)) continue;
            if (im.nrec == 0 && !im.dp) {
                DPHeader h;
                fseeko(im.f, 0, SEEK_SET);
                if (fread(&h, sizeof h, 1, im.f) != 1 || memcmp(&h, &hdr, offsetof(DPHeader, dp)) != 0) {
                    fprintf(stderr, "warning: %s is for a different curve, table seed or version - ignoring it\n", im.path.c_str());
                    im.bad = true; continue;
                }
                im.dp = h.dp ? (int)h.dp : dp;
                im.restart = h.pad ? 1 : 0;
                if (im.dp != dp)
                    fprintf(stderr, "warning: %s uses --dp %d, this run uses %d: collisions between the two are found only about half the time\n",
                            im.path.c_str(), im.dp, dp);
            }
            u64 avail = ((u64)stt.st_size - sizeof(DPHeader)) / sizeof(FileRec);
            if (avail <= im.nrec) continue;
            fseeko(im.f, (long long)sizeof(DPHeader) + (long long)im.nrec * sizeof(FileRec), SEEK_SET);
            u64 got = 0;
            FileRec r;
            while (im.nrec < avail && fread(&r, sizeof r, 1, im.f) == 1) {
                long long old = index_insert(DPIndex::key(r.x), ((u64)(s_i + 1) << SRC_SHIFT) | im.nrec);
                if (old >= 0) pending.push_back({(u64)old, r, maskof(im.dp)});
                im.nrec++; got++;
            }
            imported_work += (double)got * pow(2.0, im.dp);
            if (got) { printf("Imported %llu new DPs from %s (%llu total)\n", (unsigned long long)got, im.path.c_str(), (unsigned long long)im.nrec); fflush(stdout); }
            for (auto &pr : pending) if (!solved && resolve(read_rec(pr.old), src_mask(pr.old), is_tab(pr.old), src_restart(pr.old), pr.r, pr.mask)) solved = true;
            pending.clear();
        }
    };
    if (!bench) poll_imports();

    const u64 loaded = nrec;
    const double expected = sqrt(3.14159265358979 * (double)C.n / 4.0);   // negation map: sqrt(pi*n/4)

    // ---- one worker thread per GPU
    const size_t G_N = devs.size();
    std::vector<std::atomic<u64>> dev_steps(G_N), dev_dps(G_N);
    std::vector<double> bench_rate(G_N, 0.0);
    u64 total_walks = 0;
    for (size_t di = 0; di < G_N; di++) { dev_steps[di] = 0; dev_dps[di] = 0; total_walks += (u64)devblocks[di] * threads * K; }
    int verified = 0;
    // Precompute (walks a*G + G, DPs go to the table) until the key arrives, then target phase
    std::atomic<bool> pre_phase(precompute), paused(false);
    std::atomic<int> gen(0);   // bumped when the key arrives: workers restart their walks on it
    std::atomic<int> nready(0);   // GPUs done initializing their walks (bench timing starts after all are)
    auto t_start = std::chrono::steady_clock::now();

    const int ncpu = cpu_threads < 0 ? 0 : cpu_threads > 0 ? cpu_threads : (int)std::max(1u, std::thread::hardware_concurrency());
    // walks per CPU thread: enough to reach the table quickly, few enough that each soon reaches
    // its DP (sized from the table as it is when the key arrives)
    auto cpu_walks_for = [&](double entries) {
        if (cpu_walks) return cpu_walks;
        const double d = pow(2.0, dp), hit = (double)C.n / 2 / std::max(1.0, entries * d);
        return (int)std::max(1.0, std::min(64.0, std::round(sqrt(hit / d) / std::max(1, ncpu))));
    };
    const int cw = ncpu ? cpu_walks_for((double)(tab_n - tab_dups)) : 0;
    auto worker = [&](size_t di) {
        const int d = devs[di], nb = devblocks[di];
        CK(cudaSetDevice(d));
        bool my_pre = pre_phase;
        int my_gen = gen;
        u64 dsession = (my_pre ? pre_session : session) + (u64)di * GOLD;   // distinct walks per GPU
        CK(cudaMemcpyToSymbol(cSeed, &dsession, 8));
        { const int bb = my_pre ? 1 : nbits_b_t; CK(cudaMemcpyToSymbol(cNbitsB, &bb, 4)); }
        const u32 nwalks = (u32)nb * threads * K;
        RTab *dtab; CK(cudaMalloc(&dtab, sizeof(RTab)));
        CK(cudaMemcpy(dtab, htab, sizeof(RTab), cudaMemcpyHostToDevice));
        uint4 *dX, *dTG, *dTQ; u32 *dY; u64 *dCX, *dSG; u32 *dRC; DPRec *dOut; u32 *dCnt;
        const u32 cap = 1u << 18;
        CK(cudaMalloc(&dX, (size_t)nwalks * 16)); CK(cudaMalloc(&dY, (size_t)nwalks * 12));
        CK(cudaMalloc(&dCX, (size_t)nwalks * 8)); CK(cudaMemset(dCX, 0, (size_t)nwalks * 8));
        CK(cudaMalloc(&dSG, (size_t)nwalks * 8)); CK(cudaMemset(dSG, 0, (size_t)nwalks * 8));
        CK(cudaMalloc(&dRC, (size_t)nwalks * 4)); CK(cudaMemset(dRC, 0, (size_t)nwalks * 4));
        CK(cudaMalloc(&dTG, TG.size() * 16)); CK(cudaMalloc(&dTQ, TQ.size() * 16));
        uint4 *dS; CK(cudaMalloc(&dS, (size_t)nwalks * 32));
        CK(cudaMalloc(&dOut, (size_t)cap * sizeof(DPRec))); CK(cudaMalloc(&dCnt, 4));
        CK(cudaMemcpy(dTG, TG.data(), TG.size() * 16, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dTQ, (my_pre ? TG : TQ).data(), TQ.size() * 16, cudaMemcpyHostToDevice));
        CK(cudaMemset(dCnt, 0, 4));
        init_kernel<<<(nwalks + 255) / 256, 256>>>(dX, dY, dTG, dTQ, dS, nwalks);
        CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
        nready++;

        std::vector<DPRec> hOut;
        std::vector<FileRec> frec;
        // launches short enough that their DPs fit the output buffer (about half of it on average)
        const int max_iters = (int)std::max(1.0, std::min((double)(1 << 20), cap * pow(2.0, dp) / (2.0 * nwalks)));
        int iters = std::min(8, max_iters);
        u64 iter_base = 0;
        double b_steps = 0, b_time = 0;
        auto w0 = std::chrono::steady_clock::now();
        while (!stop && !(solved && !random_keys)) {
            if (my_gen != gen && ncpu) break;   // the CPU threads take the key from here
            if (my_gen != gen) {   // the key arrived: restart every walk on it
                std::vector<uint4> tq; u64 base;
                { std::lock_guard<std::mutex> lk(mtx); tq = TQ; my_gen = gen; base = session; }
                my_pre = false;
                dsession = base + (u64)di * GOLD;
                CK(cudaMemcpyToSymbol(cSeed, &dsession, 8));
                CK(cudaMemcpyToSymbol(cNbitsB, &nbits_b_t, 4));
                CK(cudaMemcpy(dTQ, tq.data(), tq.size() * 16, cudaMemcpyHostToDevice));
                CK(cudaMemset(dCX, 0, (size_t)nwalks * 8)); CK(cudaMemset(dSG, 0, (size_t)nwalks * 8));
                CK(cudaMemset(dRC, 0, (size_t)nwalks * 4)); CK(cudaMemset(dCnt, 0, 4));
                iter_base = 0;
                init_kernel<<<(nwalks + 255) / 256, 256>>>(dX, dY, dTG, dTQ, dS, nwalks);
                CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
                continue;
            }
            if (my_pre && paused) { std::this_thread::sleep_for(std::chrono::milliseconds(20)); continue; }
            if (solved) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); continue; }   // next test key coming
            auto l0 = std::chrono::steady_clock::now();
            if (K == 16) launch_walk<16>(nb, threads, dX, dY, dCX, dRC, dSG, dTG, dTQ, dS, dtab, iters, iter_base, dOut, dCnt, cap);
            else if (K == 24) launch_walk<24>(nb, threads, dX, dY, dCX, dRC, dSG, dTG, dTQ, dS, dtab, iters, iter_base, dOut, dCnt, cap);
            else if (K == 32) launch_walk<32>(nb, threads, dX, dY, dCX, dRC, dSG, dTG, dTQ, dS, dtab, iters, iter_base, dOut, dCnt, cap);
            else if (K == 48) launch_walk<48>(nb, threads, dX, dY, dCX, dRC, dSG, dTG, dTQ, dS, dtab, iters, iter_base, dOut, dCnt, cap);
            else if (K == 128) launch_walk<128>(nb, threads, dX, dY, dCX, dRC, dSG, dTG, dTQ, dS, dtab, iters, iter_base, dOut, dCnt, cap);
            else if (K == 256) launch_walk<256>(nb, threads, dX, dY, dCX, dRC, dSG, dTG, dTQ, dS, dtab, iters, iter_base, dOut, dCnt, cap);
            else launch_walk<64>(nb, threads, dX, dY, dCX, dRC, dSG, dTG, dTQ, dS, dtab, iters, iter_base, dOut, dCnt, cap);
            CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
            auto l1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(l1 - l0).count();
            dev_steps[di] += (u64)nwalks * iters;
            iter_base += iters;
            if (std::chrono::duration<double>(l1 - w0).count() > 2) {   // skip warm-up for the benchmark
                b_steps += (double)nwalks * iters; b_time += ms / 1000; bench_rate[di] = b_steps / b_time;
            }
            if (ms < target_ms * 0.5 && iters < (1 << 20)) iters *= 2;
            else if (ms > target_ms * 2 && iters > 1) iters /= 2;
            iters = std::min(iters, max_iters);

            u32 cnt; CK(cudaMemcpy(&cnt, dCnt, 4, cudaMemcpyDeviceToHost));
            if (cnt) {
                if (cnt > cap) { fprintf(stderr, "warning: DP buffer overflow (%u > %u), raise --dp\n", cnt, cap); cnt = cap; }
                hOut.resize(cnt);
                CK(cudaMemcpy(hOut.data(), dOut, (size_t)cnt * sizeof(DPRec), cudaMemcpyDeviceToHost));
                CK(cudaMemset(dCnt, 0, 4));
                frec.resize(cnt);
                for (u32 i = 0; i < cnt; i++) {
                    const DPRec &r = hOut[i];
                    frec[i] = FileRec{r.x, dsession, r.start_gi, r.dp_gi, r.walk, r.rc};
                }
                dev_dps[di] += cnt;
                std::lock_guard<std::mutex> lk(mtx);
                if (my_pre) {   // precompute: new distinct DPs become table entries
                    if (my_gen != gen) continue;   // walks of the old phase: drop
                    for (u32 i = 0; i < cnt; i++) {
                        const DPRec &r = hOut[i];
                        if (verified < verify_dps) {
                            Replayed e = replay_rec(frec[i], X.dpmask, true, 1);
                            Pt Xp = e.ok ? pmul(C, e.a, G) : Pt{0, 0, true};
                            if (!e.ok || Xp.inf || Xp.x != e.x || Xp.y != e.y) { fprintf(stderr, "DP VERIFY FAILED (GPU %d, table)\n", d); exit(1); }
                            if (++verified == verify_dps) printf("Verified %d table entries by CPU replay\n", verified);
                        }
                        if (tab_entries() >= tab_limit || r.dp_gi - r.start_gi > 0xffffffffull) continue;
                        TabRec t{DPIndex::key(r.x), r.start_gi, (u32)(r.dp_gi - r.start_gi), r.walk, r.rc, pre_sess_idx, (uint16_t)di};
                        std::vector<TabRec> &dst = table_ram ? tab_v : tab_batch;
                        const u64 pos = table_ram ? tab_v.size() : tab_n + tab_batch.size();
                        dst.push_back(t);
                        if (index_insert(t.key, (TAB_SRC << SRC_SHIFT) | pos) >= 0) { dst.pop_back(); pre_dups++; }
                    }
                    if (table_ram) tab_n = tab_v.size();
                    else if (!tab_batch.empty()) {
                        if (fwrite(tab_batch.data(), sizeof(TabRec), tab_batch.size(), ftab) != tab_batch.size() || fflush(ftab) != 0) {
                            fprintf(stderr, "cannot write %s (%s): the table keeps its %llu entries; free disk space and rerun to continue\n",
                                    table_path.c_str(), strerror(errno), (unsigned long long)tab_n);
                            __fpurge(ftab);
                            if (ftruncate(fileno(ftab), (off_t)(sizeof(TabHeader) + tab_n * sizeof(TabRec))) != 0) {}
                            _exit(1);
                        }
                        tab_n += tab_batch.size();
                        tab_batch.clear();
                    }
                    continue;
                }
                if (my_gen != gen) continue;
                if (!bench) {
                    if (in_ram) ram_recs.insert(ram_recs.end(), frec.begin(), frec.end());
                    if (!disk_full) {
                        if (fwrite(frec.data(), sizeof(FileRec), cnt, fdp) == cnt && fflush(fdp) == 0) nrec_disk += cnt;
                        else {
                            const int err = errno;
                            __fpurge(fdp);   // never flush the rest of the failed batch later
                            // drop any partial record so the file stays a clean prefix of the run
                            if (ftruncate(fileno(fdp), (off_t)(sizeof(DPHeader) + nrec_disk * sizeof(FileRec))) != 0) {}
                            if (!in_ram) {
                                fprintf(stderr, "cannot write %s after %llu DPs (%s): free disk space or raise --dp, then rerun to resume\n",
                                        dpfile, (unsigned long long)nrec_disk, strerror(err));
                                exit(1);
                            }
                            disk_full = true;
                            printf("warning: cannot write %s after %llu DPs (%s); continuing from RAM, the file stops growing\n",
                                   dpfile, (unsigned long long)nrec_disk, strerror(err));
                            fflush(stdout);
                        }
                    }
                }
                for (u32 i = 0; i < cnt; i++) {
                    if (verified < verify_dps) {
                        Replayed e = replay(X, frec[i], X.dpmask, Q, nbits_b_t, false, X.restart);
                        Pt Xp = e.ok ? padd(C, pmul(C, e.a, G), pmul(C, e.b, Q)) : Pt{0, 0, true};
                        if (!e.ok || Xp.inf || Xp.x != e.x || Xp.y != e.y) { fprintf(stderr, "DP VERIFY FAILED (GPU %d)\n", d); exit(1); }
                        if (++verified == verify_dps) printf("Verified %d DPs by CPU replay\n", verified);
                    }
                    if (bench) continue;
                    long long old = index_insert(DPIndex::key(frec[i].x), nrec + i);
                    if (old >= 0) pending.push_back({(u64)old, frec[i], X.dpmask});
                }
                if (!bench) nrec += cnt;
                for (auto &pr : pending) if (!solved && resolve(read_rec(pr.old), src_mask(pr.old), is_tab(pr.old), src_restart(pr.old), pr.r, pr.mask)) solved = true;
                pending.clear();
            }
        }
    };

    // ---- CPU walks (--cpu): a few walks per core, the same iteration as the GPU's (so they meet
    // the table's walks), batched inversion across a thread's walks. For small curves this beats
    // the GPUs: a solve there is short, and a GPU's ~10^6 slow walks each have to reach a DP.
    std::atomic<u64> cpu_steps(0);
    auto cpu_worker = [&](int tid) {
        const HF &F = X.F;
        const u128 am = mont(C.a), Exm = from4(X.Ex), Eym = from4(X.Ey);
        const HP Gm{mont(C.gx), mont(C.gy), false}, Dm{from4(Dx4), from4(Dy4), false};
        int W = cw;
        struct CWk { u128 x, y; HP s; u64 gi, sg, cx; u32 w, rc, t; bool esc; };
        std::vector<CWk> wk(64);
        std::vector<u128> pre(64), rxs(64), rys(64);
        std::vector<FileRec> found;
        int my_gen = -1;
        u64 my_base = 0;
        uint4 n4 = to4(C.n); u32 n[4] = {n4.x, n4.y, n4.z, n4.w};
        auto canon = [&](CWk &k) { k.x = k.s.x; k.y = k.s.y; if (k.y & 1) k.y = F.p - k.y; };
        while (!stop && !(solved && !random_keys)) {
            if (my_gen != gen || pre_phase) {
                if (pre_phase || solved) { std::this_thread::sleep_for(std::chrono::microseconds(50)); continue; }
                u64 base; HP Qm;
                { std::lock_guard<std::mutex> lk(mtx); my_gen = gen; base = session; Qm = HP{mont(C.qx), mont(C.qy), false}; W = cpu_walks_for(tab_entries()); }
                my_base = base;
                for (int i = 0; i < W; i++) {   // start = a*G + 1*Q, as replay derives it
                    CWk &k = wk[i];
                    k.w = (u32)(tid * W + i);
                    u32 sa[4], sb[4];
                    seed_scalars(base, k.w, 0, n, X.nbits, 1, sa, sb);
                    const u128 a = (u128)sa[0] | ((u128)sa[1] << 32) | ((u128)sa[2] << 64) | ((u128)sa[3] << 96);
                    k.s = hpadd(F, am, hpmul(F, am, a, Gm), Qm);
                    canon(k); k.gi = 0; k.sg = 0; k.cx = 0; k.rc = 0; k.t = 0; k.esc = false;
                }
                continue;
            }
            if (solved) { std::this_thread::sleep_for(std::chrono::microseconds(50)); continue; }
            for (int it = 0; it < 64; it++) {
                u128 acc = F.one;
                for (int i = 0; i < W; i++) {
                    CWk &k = wk[i];
                    if (k.esc) { rxs[i] = Exm; rys[i] = Eym; }
                    else { const u32 j = ((u32)k.x + k.t) & (R_COUNT - 1); rxs[i] = from4(X.tab->x[j]); rys[i] = from4(X.tab->y[j]); }
                    pre[i] = acc;
                    acc = hmul(F, acc, hsub(F, rxs[i], k.x));
                }
                u128 inv = hinv(F, acc);
                for (int i = W - 1; i >= 0; i--) {
                    CWk &k = wk[i];
                    const u128 dx = hsub(F, rxs[i], k.x);
                    const u128 dinv = hmul(F, inv, pre[i]);
                    inv = hmul(F, inv, dx);
                    const u128 lam = hmul(F, hsub(F, rys[i], k.y), dinv);
                    const u128 x3 = hsub(F, hsub(F, hmul(F, lam, lam), k.x), rxs[i]);
                    const u64 gi = k.gi++;
                    const u32 j = ((u32)k.x + k.t) & (R_COUNT - 1);
                    if (!k.esc && k.t < TMAX && ((u32)x3 & (R_COUNT - 1)) == j) { k.t++; continue; }
                    u128 y3 = hsub(F, hmul(F, lam, hsub(F, k.x, x3)), k.y);
                    if (y3 & 1) y3 = F.p - y3;
                    k.t = 0; k.esc = false;
                    if (((u32)(x3 >> 32) & X.dpmask) == 0) {
                        found.push_back(FileRec{to4(x3), my_base, k.sg, gi, k.w, k.rc});
                        k.s = hpadd(F, am, k.s, Dm); canon(k);
                        k.rc++; k.sg = gi + 1; k.cx = 0;
                        continue;
                    }
                    const u32 phase = (u32)gi & (ALPHA - 1);
                    if (phase == 0) k.cx = (u64)x3;
                    else if (phase <= BETA && k.cx == (u64)x3) k.esc = true;
                    k.x = x3; k.y = y3;
                }
            }
            cpu_steps += (u64)W * 64;
            if (!found.empty()) {
                std::lock_guard<std::mutex> lk(mtx);
                if (my_gen == gen && !solved) {
                    for (const FileRec &r : found) {
                        ram_recs.push_back(r);
                        long long old = index_insert(DPIndex::key(r.x), nrec);
                        if (old >= 0) pending.push_back({(u64)old, r, X.dpmask});
                        nrec++;
                    }
                    for (auto &pr : pending) if (!solved && resolve(read_rec(pr.old), src_mask(pr.old), is_tab(pr.old), src_restart(pr.old), pr.r, pr.mask)) solved = true;
                    pending.clear();
                }
                found.clear();
            }
        }
    };

    bool stopped = false, pause_said = false;
    auto t_key = std::chrono::steady_clock::now();   // when the target phase began
    // Expected iterations to solve with the table as it is: walk onto a table path
    // (curve/2 / (entries * 2^dp)), then every walk's run to its next DP (walks * 2^dp).
    auto table_work = [&](double entries) {
        const double d = pow(2.0, dp);
        return (double)C.n / 2 / std::max(1.0, entries * d) + (double)total_walks * d;
    };
    if (!solved) {
        printf("Walks: %llu over %zu GPU(s) (K=%d), DP bits: %d\n", (unsigned long long)total_walks, G_N, K, dp);
        if (precompute)
            printf("Precomputing%s%s. Ctrl-C stops%s.\n\n", wait_key.empty() ? "" : " until the key appears in ", wait_key.c_str(),
                   table_ram ? "" : "; the table is saved as it grows");
        else if (tmode)
            printf("Solving with the table: ~2^%.2f iterations expected (without it: ~2^%.2f)\n\n",
                   log2(table_work((double)(tab_n - tab_dups))), log2(expected));
        else printf("Expected work (negation map): ~2^%.2f iterations\n\n", log2(expected));
        fflush(stdout);
        if (!bench) signal(SIGINT, on_sigint);
        std::vector<std::thread> threads_v;
        if (!ncpu || precompute) for (size_t di = 0; di < G_N; di++) threads_v.emplace_back(worker, di);
        if (ncpu) {
            printf("CPU solver: %d threads x %d walks%s\n", ncpu, cw, precompute ? " (set again from the table when the key arrives)" : ""); fflush(stdout);
            for (int t = 0; t < ncpu; t++) threads_v.emplace_back(cpu_worker, t);
        }
        auto tlast = std::chrono::steady_clock::now(), tlast_imp = tlast;
        auto t_bench = tlast;
        bool bench_started = false;
        int rk_done = 0, rk_tab = 0;
        std::vector<double> rk_times;
        while (true) {
            if (solved && random_keys) {   // record this test key, then hand out the next one
                const double dt = std::chrono::duration<double>(t_solved - t_key).count();
                std::lock_guard<std::mutex> lk(mtx);
                const bool ok = answer == C.k_known;
                rk_done++; rk_times.push_back(dt); rk_tab += last_hit == 1;
                printf("key %d/%d: %s in %s (%s)\n", rk_done, random_keys, ok ? "solved" : "WRONG ANSWER", dur(dt).c_str(),
                       last_hit == 1 ? "table hit" : last_hit == 2 ? "hit a DP of an earlier test key" : "collision between its own walks");
                fflush(stdout);
                if (!ok) { fprintf(stderr, "wrong answer: got %s, expected %s\n", str(answer).c_str(), str(C.k_known).c_str()); return 1; }
                solved_keys.push_back({session, Q, answer});
                if (rk_done == random_keys) break;
                C.k_known = rand_key();
                Q = pmul(C, C.k_known, G); C.qx = Q.x; C.qy = Q.y;
                Pt q = Q;
                for (int i = 0; i < X.nbits; i++) { TQ[2 * i] = to4(mont(q.x)); TQ[2 * i + 1] = to4(mont(q.y)); q = padd(C, q, q); }
                session = rng();
                gen++;
                t_key = std::chrono::steady_clock::now();
                solved = false;
                continue;
            }
            if (solved) break;
            const bool waiting = pre_phase && !wait_key.empty();
            std::this_thread::sleep_for(std::chrono::microseconds(waiting || tmode ? 1000 : 200000));
            auto now = std::chrono::steady_clock::now();
            double el = std::chrono::duration<double>(now - t_start).count();
            if (g_sigint) { stopped = true; break; }
            if (waiting) {   // the key: "qx qy" in decimal, written to a temporary name and renamed
                std::ifstream kf(wait_key);
                std::string sx, sy;
                if (kf && (kf >> sx >> sy)) {
                    Pt nq{parse_u128(sx), parse_u128(sy), false};
                    if (!on_curve(C, nq)) { fprintf(stderr, "the key in %s is not on the curve\n", wait_key.c_str()); stopped = true; break; }
                    t_key = now;
                    {
                        std::lock_guard<std::mutex> lk(mtx);
                        C.qx = nq.x; C.qy = nq.y; Q = nq; C.has_k = false;
                        Pt q = Q;
                        for (int i = 0; i < X.nbits; i++) { TQ[2 * i] = to4(mont(q.x)); TQ[2 * i + 1] = to4(mont(q.y)); q = padd(C, q, q); }
                        pre_phase = false; paused = false; gen++;
                    }
                    printf("\nKey received: Q = (%s, %s)\nTable: %.4g entries; solving, ~2^%.2f iterations expected\n",
                           sx.c_str(), sy.c_str(), tab_entries(), log2(table_work(tab_entries())));
                    fflush(stdout);
                    continue;
                }
            }
            if (pre_phase && !paused) {
                double have; { std::lock_guard<std::mutex> lk(mtx); have = tab_entries(); }
                if (have >= tab_limit) {
                    if (wait_key.empty()) { printf("\nThe table is full (%.4g entries)\n", have); stopped = true; break; }
                    paused = true;
                    if (!pause_said) {
                        u64 steps = cpu_steps; for (size_t di = 0; di < G_N; di++) steps += dev_steps[di];
                        const double w = table_work(have), rate = steps / std::max(el, 1e-9);
                        printf("\nThe table is full: %.4g entries (100%% of the target), a solve: ~2^%.2f it, ~%s. "
                               "The GPUs idle until the key arrives.\n", have, log2(w), dur(w / std::max(rate, 1.0)).c_str());
                        fflush(stdout); pause_said = true;
                    }
                }
            }
            if (bench && !bench_started && nready == (int)G_N) { bench_started = true; t_bench = now; }
            if (bench && bench_started && std::chrono::duration<double>(now - t_bench).count() > bench) {
                stop = true;
                for (auto &t : threads_v) t.join();
                double rate = 0;
                for (size_t di = 0; di < G_N; di++) {
                    printf("bench: GPU %d  %.4e iterations/s\n", devs[di], bench_rate[di]);
                    rate += bench_rate[di];
                }
                printf("bench: total %.4e iterations/s (%.4e effective steps/s with negation map), K=%d\n", rate, rate * sqrt(2.0), K);
                printf("expected time for this curve: %.1f days\n", expected / rate / 86400.0);
                // for run.sh's auto-tuner: expected solve time including the detection delay
                printf("tune: K=%d bps=%d walks=%llu dp=%d rate=%.6e total_s=%.6e\n", K, bps, (unsigned long long)total_walks, dp, rate,
                       (expected + (double)total_walks * pow(2.0, dp)) / std::max(rate, 1.0));
                return 0;
            }
            if (!bench && (!imps.empty() || !import_dir.empty()) && std::chrono::duration<double>(now - tlast_imp).count() > 30) {
                tlast_imp = now;
                std::lock_guard<std::mutex> lk(mtx);
                poll_imports();
            }
            if (!bench && tmode && std::chrono::duration<double>(now - tlast).count() > 5) {
                tlast = now;
                u64 steps = cpu_steps; for (size_t di = 0; di < G_N; di++) steps += dev_steps[di];
                const double rate = steps / el;
                if (pre_phase && paused) {
                    // table full: nothing changes until the key arrives, so no status lines
                } else if (pre_phase) {
                    double have; u64 dups; { std::lock_guard<std::mutex> lk(mtx); have = tab_entries(); dups = pre_dups; }
                    const double w = table_work(have);
                    printf("[%8.0fs] %.3e it/s | table %.4g entries (%.1f%% of the target), %llu repeats skipped | a solve now: ~2^%.2f it, ~%s\n",
                           el, rate, have, 100.0 * have / tab_limit, (unsigned long long)dups, log2(w),
                           dur(w / std::max(rate, 1.0)).c_str());
                } else {
                    u64 dps = 0; for (size_t di = 0; di < G_N; di++) dps += dev_dps[di];
                    printf("[%8.1fs since the key] %.3e it/s | %llu DPs\n",
                           std::chrono::duration<double>(now - t_key).count(), rate, (unsigned long long)dps);
                }
                fflush(stdout);
            }
            if (!bench && !tmode && std::chrono::duration<double>(now - tlast).count() > 5) {
                tlast = now;
                u64 steps = 0, dps = 0;
                for (size_t di = 0; di < G_N; di++) { steps += dev_steps[di]; dps += dev_dps[di]; }
                double rate = steps / el;
                double total = steps + (double)loaded * pow(2.0, dp);
                { std::lock_guard<std::mutex> lk(mtx); total += imported_work; }
                u64 stored; { std::lock_guard<std::mutex> lk(mtx); stored = nrec; }
                printf("[%8.0fs] %.3e it/s | 2^%.2f it | %llu DPs (%llu stored) | %.4f%% of expected | ETA(expected) %.1f days\n",
                       el, rate, log2(std::max(total, 1.0)), (unsigned long long)dps, (unsigned long long)stored, 100.0 * total / expected,
                       std::max(0.0, expected - total) / std::max(rate, 1.0) / 86400.0);
                fflush(stdout);
            }
        }
        stop = true;
        for (auto &t : threads_v) t.join();
        if (random_keys && rk_done == random_keys) {
            std::vector<double> v = rk_times; std::sort(v.begin(), v.end());
            double sum = 0; for (double x : v) sum += x;
            printf("\n%d random keys, all correct: average %s, median %s, fastest %s, slowest %s; %d by table hits\n",
                   rk_done, dur(sum / rk_done).c_str(), dur(v[v.size() / 2]).c_str(), dur(v.front()).c_str(), dur(v.back()).c_str(), rk_tab);
            return 0;
        }
    }
    if (fdp) fclose(fdp);
    if (ftab) fclose(ftab);
    if (stopped && !solved) {
        if (precompute) {
            printf("\nStopped. Table: %.4g entries (%llu repeats skipped this run)", tab_entries(), (unsigned long long)pre_dups);
            if (!table_path.empty()) printf(", saved in %s (run again to add more)", table_path.c_str());
            printf("\n");
            return wait_key.empty() ? 0 : 1;
        }
        printf("\nStopped.\n");
        return 130;
    }
    if (tmode) printf("\nSolved %s after the key%s\n", dur(std::chrono::duration<double>(t_solved - t_key).count()).c_str(),
                      precompute ? " arrived" : " was loaded");

    printf("\n*** SOLVED ***\nk = %s\n", str(answer).c_str());
    Pt chk = pmul(C, answer, G);
    printf("check k*G == Q: %s\n", (chk.x == C.qx && chk.y == C.qy) ? "yes" : "NO");
    if (C.has_k) printf("expected k = %s (%s)\n", str(C.k_known).c_str(), C.k_known == answer ? "match" : "MISMATCH");
    std::string keyfile = std::string(dpfile) + ".key";
    if (FILE *kf = fopen(keyfile.c_str(), "w")) {
        fprintf(kf, "%s\n", str(answer).c_str()); fclose(kf);
        printf("private key saved to %s\n", keyfile.c_str());
    }
    return 0;
}
