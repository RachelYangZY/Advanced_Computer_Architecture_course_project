/*
 * Optimized non-GEMM kernels for B5: TRANSPOSE, SLICE, MEAN, SOFTMAX and the int8 lookup-table ops
 * (GELU, RSQRT). Link-time overrides of the weak reference kernels in ops_ref.c; anything they do
 * not handle goes to the *_ref version. Bit-exact with the reference kernels
 * (tools/eval/ng_selftest.c compares them on random inputs; the full model checks all logits).
 *
 *   TRANSPOSE, SLICE: both are a gather with per-dimension input strides. Adjacent dimensions that
 *     are contiguous in the input are merged and size-1 dimensions dropped, so the kernel copies
 *     whole rows (64-byte head rows for the attention transposes, the whole 37,824-byte block for
 *     the q/k/v slices) with 8-byte words instead of walking a 5-D index per byte.
 *   MEAN: the model only reduces the innermost axis (per-token LayerNorm statistics); with
 *     -DGEMM_XQMAC8 a row of 8-byte words is summed with xqmac8 against 0x0101..01.
 *   SOFTMAX: same float32 emulation as op_softmax_i8 in ops_ref.c, restructured:
 *     - the sequential float32 sum runs in 64-bit fixed point (sum * 2^55, see smx_row_sum): each
 *       step adds a precomputed term (with a sticky bit) and rounds to 24 significant bits with a
 *       branch-free round-to-nearest-even; float-by-float only while the sum is still tiny;
 *     - the output q(d) depends on the row only through d = row_max - x and the row's 1/sum, and is
 *       non-increasing in d (the table is non-increasing, every rounding step is monotone), so each
 *       row builds q(d) for d <= row_max - row_min, stopping at the first q = 0;
 *     - rows longer than 255, tables above 1.0 or non-monotone tables use the reference kernel.
 *   LUT: unrolled by four, table pointer pre-biased by 128.
 */
#include <stdint.h>

#include "ops_ref.h"
#include "tflite_math.h"
#ifdef GEMM_XQMAC8
#include "xinsn.h"
#endif

#ifndef NG_NAME
#define NG_NAME(x) x
#endif

typedef uint64_t __attribute__((may_alias)) u64a;

/* ---- gather (TRANSPOSE, SLICE) ---- */

static void copy_bytes(int8_t *dst, const int8_t *src, int32_t n)
{
    if ((((uintptr_t)dst | (uintptr_t)src) & 7) == 0) {
        u64a *d = (u64a *)dst;
        const u64a *s = (const u64a *)src;
        int32_t w = n >> 3;
        for (int32_t i = 0; i < w; i++) d[i] = s[i];
        dst += (int64_t)w * 8;
        src += (int64_t)w * 8;
        n &= 7;
    }
    for (int32_t i = 0; i < n; i++) dst[i] = src[i];
}

static void gather_row(int8_t *dst, const int8_t *src, int32_t n, int64_t s)
{
    if (s == 1) {
        copy_bytes(dst, src, n);
        return;
    }
    int32_t i = 0;
    for (; i + 4 <= n; i += 4) {
        int8_t a = src[0], b = src[s], c = src[2 * s], d = src[3 * s];
        dst[i] = a; dst[i + 1] = b; dst[i + 2] = c; dst[i + 3] = d;
        src += 4 * s;
    }
    for (; i < n; i++) {
        dst[i] = *src;
        src += s;
    }
}

/* out (contiguous, shape[]) = in[sum idx[d] * stride[d]] */
static void gather(int rank, const int32_t *shape, const int32_t *stride, const int8_t *in, int8_t *out)
{
    int32_t shp[EW_MAX_RANK], str[EW_MAX_RANK];
    int n = 0;
    for (int d = 0; d < rank; d++) {
        if (shape[d] == 1) continue;
        if (n > 0 && str[n - 1] == stride[d] * shape[d]) {
            shp[n - 1] *= shape[d];
            str[n - 1] = stride[d];
        } else {
            shp[n] = shape[d];
            str[n] = stride[d];
            n++;
        }
    }
    if (n == 0) {
        out[0] = in[0];
        return;
    }
    const int32_t inner = shp[n - 1];
    const int64_t si = str[n - 1];
    int32_t rows = 1;
    for (int d = 0; d < n - 1; d++) rows *= shp[d];
    int32_t idx[EW_MAX_RANK] = {0};
    int64_t off = 0;
    for (int32_t r = 0; r < rows; r++) {
        gather_row(out, in + off, inner, si);
        out += inner;
        for (int d = n - 2; d >= 0; d--) {
            idx[d]++;
            off += str[d];
            if (idx[d] < shp[d]) break;
            off -= (int64_t)str[d] * shp[d];
            idx[d] = 0;
        }
    }
}

void NG_NAME(op_transpose_i8)(const transpose_params_t *p, const int8_t *in, int8_t *out)
{
    gather(p->rank, p->shape, p->stride, in, out);
}

void NG_NAME(op_slice_i8)(const slice_params_t *p, const int8_t *in, int8_t *out)
{
    int32_t in_stride[EW_MAX_RANK];
    int64_t acc = 1, off = 0;
    for (int d = p->rank - 1; d >= 0; d--) {
        in_stride[d] = (int32_t)acc;
        acc *= p->in_shape[d];
    }
    for (int d = 0; d < p->rank; d++) off += (int64_t)p->begin[d] * in_stride[d];
    gather(p->rank, p->size, in_stride, in + off, out);
}

/* ---- MEAN ---- */

static int32_t row_sum(const int8_t *x, int32_t n)
{
    int32_t s = 0, i = 0;
#ifdef GEMM_XQMAC8
    if ((((uintptr_t)x) & 7) == 0) {
        const u64a *w = (const u64a *)x;
        const int32_t nw = n >> 3;
        int64_t t = 0;
        for (int32_t k = 0; k < nw; k++) t += xdot8(w[k], 0x0101010101010101ull);
        s = (int32_t)t;
        i = nw * 8;
    }
#endif
    for (; i < n; i++) s += x[i];
    return s;
}

void NG_NAME(op_mean_i8)(const mean_params_t *p, const int8_t *in, int8_t *out)
{
    /* handled: (non-unit) kept axes all before (non-unit) reduced axes, i.e. rows x contiguous cols */
    int32_t rows = 1, cols = 1, seen_reduce = 0;
    for (int d = 0; d < p->rank; d++) {
        if (p->in_shape[d] == 1) continue;
        if (p->reduce[d]) {
            seen_reduce = 1;
            cols *= p->in_shape[d];
        } else if (seen_reduce) {
            op_mean_i8_ref(p, in, out);
            return;
        } else {
            rows *= p->in_shape[d];
        }
    }
    if (cols != p->count) {
        op_mean_i8_ref(p, in, out);
        return;
    }
    for (int32_t i = 0; i < rows; i++) {
        int32_t centered = row_sum(in + (int64_t)i * cols, cols) - p->zp_in * p->count;
        int32_t v;
        if (p->single_round) {
            int s = 31 - p->shift;
            int64_t prod = (int64_t)centered * p->mult;
            int64_t half = 1LL << (s - 1);
            v = (int32_t)(prod >= 0 ? (prod + half) >> s : -((-prod + half) >> s));
        } else {
            v = tfl_mul_qm(centered, p->mult, p->shift);
        }
        out[i] = tfl_clamp_i8(v + p->zp_out, -128, 127);
    }
}

/* ---- LUT ops ---- */

void NG_NAME(op_lut_i8)(const int8_t *lut256, const int8_t *in, int8_t *out, int32_t n)
{
    const int8_t *t = lut256 + 128;
    int32_t i = 0;
    for (; i + 4 <= n; i += 4) {
        int8_t a = in[i], b = in[i + 1], c = in[i + 2], d = in[i + 3];
        out[i] = t[a]; out[i + 1] = t[b]; out[i + 2] = t[c]; out[i + 3] = t[d];
    }
    for (; i < n; i++) out[i] = t[in[i]];
}

/* ---- SOFTMAX ---- */

/* float32 helpers, identical to the ones in ops_ref.c */
typedef struct { uint64_t m; int32_t e; } sf_t;

static int sf_bitlen(uint64_t m)
{
    int n = 0;
    if (m >> 32) { n += 32; m >>= 32; }
    if (m >> 16) { n += 16; m >>= 16; }
    if (m >> 8) { n += 8; m >>= 8; }
    if (m >> 4) { n += 4; m >>= 4; }
    if (m >> 2) { n += 2; m >>= 2; }
    if (m >> 1) { n += 1; m >>= 1; }
    return n + (int)m;
}

static sf_t sf_from_bits(uint32_t u)
{
    uint32_t ex = (u >> 23) & 0xff, fr = u & 0x7fffff;
    sf_t r;
    if (ex == 0) { r.m = fr; r.e = -149; }
    else { r.m = fr | (1u << 23); r.e = (int32_t)ex - 150; }
    return r;
}

static sf_t sf_round(uint64_t m, int32_t e)
{
    sf_t z = {0, 0};
    if (m == 0) return z;
    int nb = sf_bitlen(m);
    int32_t lsb = e + (nb > 24 ? nb - 24 : 0);
    if (lsb < -149) lsb = -149;
    int32_t sh = lsb - e;
    sf_t r;
    r.e = lsb;
    if (sh <= 0) { r.m = m << (-sh); return r; }
    if (sh > 64) return z;
    uint64_t q, rem, half;
    if (sh == 64) { q = 0; rem = m; half = 1ULL << 63; }
    else { q = m >> sh; rem = m & ((1ULL << sh) - 1); half = 1ULL << (sh - 1); }
    if (rem > half || (rem == half && (q & 1))) q++;
    r.m = q;
    return r;
}

static sf_t sf_mul(sf_t a, sf_t b)
{
    sf_t z = {0, 0};
    if (a.m == 0 || b.m == 0) return z;
    return sf_round(a.m * b.m, a.e + b.e);
}

static sf_t sf_recip(sf_t x)
{
    uint64_t n = 1ULL << 60;
    uint64_t q = n / x.m;
    if (n % x.m) q |= 1;
    return sf_round(q, -x.e - 60);
}

/*
 * Sequential float32 sum in fixed point. Z = sum * 2^ZFRAC exactly; Z and the normalization limit stay
 * below 2^63 for sums below 2^8, i.e. rows of at most 255 terms <= 1.0. A term is V[d] = table[d] * 2^ZFRAC, truncated with a sticky
 * bit if it has bits below 2^-ZFRAC. Each step adds V[d] and rounds Z to 24 significant bits (round to
 * nearest even at bit position zp = E + ZFRAC, where sum = S * 2^E, S in [2^23, 2^24)). The rounded sums
 * are multiples of 2^zp, so the sum stays exact, and with zp >= 2 the sticky bit lies below the rounding
 * bit and does not change the rounding. Terms below half an ulp of the sum round away by themselves.
 * Until the sum reaches 2^(ZMINP - ZFRAC + 23) (zp >= ZMINP) the float-by-float path is used.
 */
#define ZFRAC 55
#define ZMINP 2

static uint64_t smx_v[256];
static uint32_t smx_m[256];
static int32_t smx_e[256];
static int8_t smx_lut[256];

/* sum += m * 2^e (float32 add of non-negative values; m in [2^23, 2^24) or 0); S, E as above */
static void smx_add_slow(uint64_t *Sp, int32_t *Ep, uint64_t vm, int32_t ve)
{
    uint64_t S = *Sp;
    int32_t E = *Ep;
    if (vm == 0) return;
    if (S == 0) { *Sp = vm; *Ep = ve; return; }
    int32_t ta = E + 24, tb = ve + 24;
    if (ta - tb > 30) return;
    if (tb - ta > 30) { *Sp = vm; *Ep = ve; return; }
    int32_t emin = E < ve ? E : ve;
    uint64_t T = (S << (E - emin)) + (vm << (ve - emin));
    int32_t tt = (ta > tb ? ta : tb) - emin;
    int32_t sh = tt - 24 + (T >> tt ? 1 : 0);
    if (sh > 0) {
        uint64_t q = T >> sh, rem = T & ((1ULL << sh) - 1), half = 1ULL << (sh - 1);
        if (rem > half || (rem == half && (q & 1))) q++;
        T = q;
    }
    S = T;
    E = emin + sh;
    if (S >> 24) { S >>= 1; E++; }
    *Sp = S;
    *Ep = E;
}

/* Split the exponent table (mantissa, exponent, fixed-point term). 0: table not usable here. */
static int smx_setup(const uint32_t *tab, int32_t cols)
{
    if (cols > 255 || tab[0] > 0x3f800000u) return 0;   /* fixed-point range: <= 255 terms <= 1.0 */
    for (int32_t d = 0; d < 256; d++) {
        uint32_t u = tab[d];
        if (d && u > tab[d - 1]) return 0;   /* the q(d) table needs a non-increasing table */
        uint32_t m = u ? ((u & 0x7fffffu) | 0x800000u) : 0;
        int32_t e = (int32_t)(u >> 23) - 150, s = e + ZFRAC;
        smx_m[d] = m;
        smx_e[d] = e;
        if (s >= 0) smx_v[d] = (uint64_t)m << s;
        else if (s > -64) smx_v[d] = ((uint64_t)m >> -s) | ((m & ((1ULL << -s) - 1)) != 0);
        else smx_v[d] = m != 0;
    }
    return 1;
}

/* float32 sum of table[mx - x[j]], j = 0 .. cols-1, in order */
static sf_t smx_row_sum(const int8_t *x, int32_t cols, int32_t mx)
{
    /* float-by-float until the sum is large enough for the fixed-point path */
    uint64_t S = 0;
    int32_t E = 0, j = 0;
    while (j < cols && (S == 0 || E + ZFRAC < ZMINP)) {
        const int32_t d = mx - x[j++];
        smx_add_slow(&S, &E, smx_m[d], smx_e[d]);
    }
    if (j < cols) {
        int32_t zb = E + ZFRAC;                      /* rounding bit position */
        uint64_t Z = S << zb;
        uint64_t lim = 1ULL << (zb + 24);            /* Z >= lim: one more significant bit */
        uint64_t hm1 = (1ULL << (zb - 1)) - 1, keep = ~((1ULL << zb) - 1);
        const uint64_t *V = smx_v + mx;              /* V[-x] = smx_v[mx - x] */
        for (; j < cols; j++) {
            uint64_t t = Z + V[-x[j]];
            if (t >= lim) {
                do { zb++; lim <<= 1; } while (t >= lim);
                hm1 = (1ULL << (zb - 1)) - 1;
                keep = ~((1ULL << zb) - 1);
            }
            Z = (t + hm1 + ((t >> zb) & 1)) & keep;
        }
        if (Z >= lim) zb++;
        S = Z >> zb;
        E = zb - ZFRAC;
    }
    sf_t sum = {S, E};
    return sum;
}

#ifdef XINSN_HOST
/* self-test hook: the row sum alone (returns 0 if the table is not usable) */
int ng_softmax_row_sum(const uint32_t *tab, const int8_t *x, int32_t cols, uint64_t *S, int32_t *E)
{
    if (!smx_setup(tab, cols)) return 0;
    int32_t mx = -128;
    for (int32_t j = 0; j < cols; j++) if (x[j] > mx) mx = x[j];
    sf_t s = smx_row_sum(x, cols, mx);
    *S = s.m;
    *E = s.e;
    return 1;
}
#endif

void NG_NAME(op_softmax_i8)(const softmax_params_t *p, const int8_t *in, int8_t *out)
{
    if (!smx_setup(p->exp_f32, p->cols)) {
        op_softmax_i8_ref(p, in, out);
        return;
    }
    const sf_t scale = sf_from_bits(p->out_scale_bits);
    const int32_t cols = p->cols, zp = p->zp_out;
    const int8_t zq = tfl_clamp_i8(zp, -128, 127);

    for (int32_t r = 0; r < p->rows; r++) {
        const int8_t *x = in + (int64_t)r * cols;
        int8_t *y = out + (int64_t)r * cols;
        int32_t mx = -128, mn = 127;
        for (int32_t j = 0; j < cols; j++) {
            int32_t v = x[j];
            if (v > mx) mx = v;
            if (v < mn) mn = v;
        }

        sf_t sum = smx_row_sum(x, cols, mx);
        sf_t inv = sf_recip(sf_mul(sum, scale));
        if (inv.m >> 24) { inv.m >>= 1; inv.e++; }

        /* q(d) for d = 0 .. dz-1, only up to the row's range; q(d) = 0 for d >= dz */
        const int32_t dmax = mx - mn;
        int32_t dz = dmax + 1;
        for (int32_t d = 0; d <= dmax; d++) {
            int32_t q = 0;
            if (smx_m[d]) {
                uint64_t M = (uint64_t)smx_m[d] * inv.m;   /* [2^46, 2^48) */
                int32_t ep = smx_e[d] + inv.e;
                int32_t sh = 23 + (int32_t)(M >> 47);
                uint64_t P = M >> sh, rem = M & ((1ULL << sh) - 1), half = 1ULL << (sh - 1);
                if (rem > half || (rem == half && (P & 1))) P++;
                ep += sh;
                int32_t k = ep + 25;
                if (k > 36) q = 1000;
                else {
                    uint64_t X = k >= 0 ? (P << k) : (-k >= 64 ? 0 : (P >> -k));
                    q = (int32_t)((X + (1ULL << 24)) >> 25);
                    if (q > 1000) q = 1000;
                }
            }
            if (q == 0) { dz = d; break; }
            smx_lut[d] = tfl_clamp_i8(q + zp, -128, 127);
        }

        for (int32_t j = 0; j < cols; j++) {
            const int32_t d = mx - x[j];
            y[j] = d < dz ? smx_lut[d] : zq;
        }
    }
}
