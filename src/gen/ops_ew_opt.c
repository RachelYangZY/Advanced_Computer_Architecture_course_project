/*
 * Optimized ADD / SUB / MUL / SQUARED_DIFFERENCE (link-time overrides of the weak reference
 * kernels in ops_ref.c; B1, X1MAC and X1 link this file, B0 does not).
 *
 * Bit-exact with the reference kernels. Changes against ew_run() in ops_ref.c:
 *   1. The innermost axis is a plain loop (no per-element multi-dimensional index walk and no
 *      function pointer call).
 *   2. Shift directions are decided once per call, not once per element.
 *   3. ADD / SUB / SQUARED_DIFFERENCE rescale each int8 input with a fixed function of that
 *      input, so the two input rescalings come from 256-entry tables built once per call.
 *      Only the output requantization remains per element (1 instead of 3).
 *   4. -DUSE_XREQUANT (B5): the output requantization is one xrequant (mode 2, half-away, the
 *      same as tfl_mul_qm + zero point + int8 saturation), and an operand that is broadcast along
 *      the innermost axis (stride 0) is read once per row instead of once per element.
 */
#include <stdint.h>

#include "ops_ref.h"
#include "tflite_math.h"
#ifdef USE_XREQUANT
#include "xinsn.h"
#endif

#define EW_LUT_MIN 512 /* below this many elements building the tables costs more than it saves */

enum { K_ADD, K_SUB, K_MUL, K_SQ };

static int32_t lut_a[256], lut_b[256];

static inline int32_t qm(int32_t x, int32_t mult, int left, int right)
{
    return tfl_rdivpot(tfl_srdhm((int32_t)((uint32_t)x << left), mult), right);
}

static inline int32_t combine(int kind, int32_t sa, int32_t sb)
{
    if (kind == K_ADD) return sa + sb;
    if (kind == K_SUB) return sa - sb;
    int32_t d = sa - sb;
    return d * d;
}

#ifdef USE_XREQUANT
/* One innermost row with xrequant output. full = activation range is the whole int8 range, so the
 * saturation inside xrequant is the only clamp needed. */
static inline __attribute__((always_inline))
void ew_row_xrq(int kind, int use_lut, const int8_t *pa, const int8_t *pb, int8_t *po, int32_t inner,
                int64_t sai, int64_t sbi, int32_t zp_a, int32_t zp_b, uint64_t rq, int full,
                int32_t amin, int32_t amax, const ew_params_t *p, int lsh, int la, int ra, int lb, int rb)
{
    if (kind == K_MUL) {
        if (sbi == 0) {
            const int32_t bv = (int32_t)*pb - zp_b;
            for (int32_t j = 0; j < inner; j++) {
                int32_t r = xrq(((int32_t)*pa - zp_a) * bv, rq);
                po[j] = full ? (int8_t)r : tfl_clamp_i8(r, amin, amax);
                pa += sai;
            }
        } else {
            for (int32_t j = 0; j < inner; j++) {
                int32_t r = xrq(((int32_t)*pa - zp_a) * ((int32_t)*pb - zp_b), rq);
                po[j] = full ? (int8_t)r : tfl_clamp_i8(r, amin, amax);
                pa += sai;
                pb += sbi;
            }
        }
    } else if (use_lut) {
        const int32_t *ta = lut_a + 128, *tb = lut_b + 128;
        if (sbi == 0) {
            const int32_t sb = tb[*pb];
            for (int32_t j = 0; j < inner; j++) {
                int32_t r = xrq(combine(kind, ta[*pa], sb), rq);
                po[j] = full ? (int8_t)r : tfl_clamp_i8(r, amin, amax);
                pa += sai;
            }
        } else {
            for (int32_t j = 0; j < inner; j++) {
                int32_t r = xrq(combine(kind, ta[*pa], tb[*pb]), rq);
                po[j] = full ? (int8_t)r : tfl_clamp_i8(r, amin, amax);
                pa += sai;
                pb += sbi;
            }
        }
    } else {
        for (int32_t j = 0; j < inner; j++) {
            int32_t sa = qm(((int32_t)*pa - zp_a) * (1 << lsh), p->mult_a, la, ra);
            int32_t sb = qm(((int32_t)*pb - zp_b) * (1 << lsh), p->mult_b, lb, rb);
            int32_t r = xrq(combine(kind, sa, sb), rq);
            po[j] = full ? (int8_t)r : tfl_clamp_i8(r, amin, amax);
            pa += sai;
            pb += sbi;
        }
    }
}
#endif

static inline __attribute__((always_inline))
void ew_fast(const ew_params_t *p, const int8_t *a, const int8_t *b, int8_t *out, int kind)
{
    const int rank = p->rank;
    int32_t total = 1;
    for (int d = 0; d < rank; d++) {
        total *= p->shape[d];
    }
    const int32_t inner = p->shape[rank - 1];
    const int64_t sai = p->stride_a[rank - 1], sbi = p->stride_b[rank - 1];

    const int lsh = p->left_shift;
    const int la = p->shift_a > 0 ? p->shift_a : 0, ra = p->shift_a > 0 ? 0 : -p->shift_a;
    const int lb = p->shift_b > 0 ? p->shift_b : 0, rb = p->shift_b > 0 ? 0 : -p->shift_b;
    const int lo = p->shift_out > 0 ? p->shift_out : 0, ro = p->shift_out > 0 ? 0 : -p->shift_out;
    const int lm = p->shift > 0 ? p->shift : 0, rm = p->shift > 0 ? 0 : -p->shift;
    const int32_t zp_a = p->zp_a, zp_b = p->zp_b, zp_out = p->zp_out;
    const int32_t amin = p->act_min, amax = p->act_max;
    const int use_lut = kind != K_MUL && total >= EW_LUT_MIN;
#ifdef USE_XREQUANT
    const uint64_t rq = kind == K_MUL ? xrq_pack(p->mult, p->shift, zp_out, 2)
                                      : xrq_pack(p->mult_out, p->shift_out, zp_out, 2);
    const int full = amin <= -128 && amax >= 127;
    (void)lo; (void)ro; (void)lm; (void)rm;
#endif

    if (use_lut) {
        for (int32_t v = -128; v < 128; v++) {
            lut_a[v + 128] = qm((v - zp_a) * (1 << lsh), p->mult_a, la, ra);
            lut_b[v + 128] = qm((v - zp_b) * (1 << lsh), p->mult_b, lb, rb);
        }
    }

    int32_t idx[EW_MAX_RANK] = {0};
    int64_t oa = 0, ob = 0;
    for (int32_t n = 0; n < total; n += inner) {
        const int8_t *pa = a + oa, *pb = b + ob;
        int8_t *po = out + n;
#ifdef USE_XREQUANT
        if (full) {
            ew_row_xrq(kind, use_lut, pa, pb, po, inner, sai, sbi, zp_a, zp_b, rq, 1, amin, amax, p, lsh, la, ra, lb, rb);
        } else {
            ew_row_xrq(kind, use_lut, pa, pb, po, inner, sai, sbi, zp_a, zp_b, rq, 0, amin, amax, p, lsh, la, ra, lb, rb);
        }
#else
        if (kind == K_MUL) {
            for (int32_t j = 0; j < inner; j++) {
                int32_t prod = ((int32_t)*pa - zp_a) * ((int32_t)*pb - zp_b);
                *po++ = tfl_clamp_i8(qm(prod, p->mult, lm, rm) + zp_out, amin, amax);
                pa += sai;
                pb += sbi;
            }
        } else if (use_lut) {
            for (int32_t j = 0; j < inner; j++) {
                int32_t s = combine(kind, lut_a[*pa + 128], lut_b[*pb + 128]);
                *po++ = tfl_clamp_i8(qm(s, p->mult_out, lo, ro) + zp_out, amin, amax);
                pa += sai;
                pb += sbi;
            }
        } else {
            for (int32_t j = 0; j < inner; j++) {
                int32_t sa = qm(((int32_t)*pa - zp_a) * (1 << lsh), p->mult_a, la, ra);
                int32_t sb = qm(((int32_t)*pb - zp_b) * (1 << lsh), p->mult_b, lb, rb);
                int32_t s = combine(kind, sa, sb);
                *po++ = tfl_clamp_i8(qm(s, p->mult_out, lo, ro) + zp_out, amin, amax);
                pa += sai;
                pb += sbi;
            }
        }
#endif
        for (int d = rank - 2; d >= 0; d--) {
            idx[d]++;
            oa += p->stride_a[d];
            ob += p->stride_b[d];
            if (idx[d] < p->shape[d]) {
                break;
            }
            oa -= (int64_t)p->stride_a[d] * p->shape[d];
            ob -= (int64_t)p->stride_b[d] * p->shape[d];
            idx[d] = 0;
        }
    }
}

void op_add_i8(const ew_params_t *p, const int8_t *a, const int8_t *b, int8_t *out)
{
    ew_fast(p, a, b, out, K_ADD);
}

void op_sub_i8(const ew_params_t *p, const int8_t *a, const int8_t *b, int8_t *out)
{
    ew_fast(p, a, b, out, K_SUB);
}

void op_mul_i8(const ew_params_t *p, const int8_t *a, const int8_t *b, int8_t *out)
{
    ew_fast(p, a, b, out, K_MUL);
}

void op_sqdiff_i8(const ew_params_t *p, const int8_t *a, const int8_t *b, int8_t *out)
{
    ew_fast(p, a, b, out, K_SQ);
}
