/*
 * Optimized FULLY_CONNECTED / BATCH_MATMUL / CONV_2D kernels (link-time overrides of the weak
 * reference kernels in ops_ref.c; all other ops keep the reference implementation).
 *
 *   B1: this file as is (scalar, register-blocked core, zero points folded out of the inner loop)
 *   X1: -DGEMM_XQMAC8 -DUSE_XREQUANT (xqmac8 dot products, xrequant requantization)
 *       -DGEMM_XQMAC8 alone keeps the exact software requantization (X1 MAC-only variant).
 *
 * Shapes the kernels cannot handle (buffers too small, misaligned or k % 8 != 0 operands on X1)
 * fall back to the *_ref kernels.
 */
#include <stdint.h>

#include "gemm_core.h"
#include "ops_ref.h"
#include "tflite_math.h"

#define GEMM_MAX_N 1024
#define PATCH_MAX 1024
#define BMM_MAX_B (48 * 1024)

#ifdef GEMM_XQMAC8
#define KPAD(k) (((k) + 7) & ~7)
#define ALIGNED8(ptr) ((((uintptr_t)(ptr)) & 7) == 0)
#else
#define KPAD(k) (k)
#define ALIGNED8(ptr) 1
#endif

static int32_t acc_buf[2][GEMM_MAX_N];
static int32_t col_sum[GEMM_MAX_N];
static uint64_t bt_words[BMM_MAX_B / 8];
static uint64_t row_words[2][PATCH_MAX / 8];
#ifdef GEMM_TILE
#define CONV_COLS_MAX (160 * 1024)
static uint64_t conv_cols[CONV_COLS_MAX / 8];
#endif
#ifdef GEMM_XACC
#ifdef BMM_XACC
/* rows 4 KB + 64 B apart: at exactly 4 KB (one D-cache way) all four rows map to the same sets and evict weights */
#define ACC_X4_STRIDE (GEMM_MAX_N + 16)
#else
#define ACC_X4_STRIDE GEMM_MAX_N
#endif
static int32_t acc_x4[4][ACC_X4_STRIDE];
static int32_t *const acc_rows[4] = {acc_x4[0], acc_x4[1], acc_x4[2], acc_x4[3]};
#endif
#ifdef BMM_XACC
#if !defined(GEMM_XACC) || !defined(USE_XREQUANT) || !defined(GEMM_TILE)
#error "BMM_XACC needs GEMM_XACC, USE_XREQUANT and GEMM_TILE"
#endif
static uint64_t row_words4[4][PATCH_MAX / 8];
#endif

#ifdef USE_XREQUANT
/*
 * xrequant rd, rs1, rs2 (see src/kernels/xrequant_ref.h): rs1 = accumulator, rs2 = packed
 * {mode, TFLite shift, zero point, multiplier}; srdhm + rounding shift + zp + saturation in one
 * instruction, rd write-only. mode 1 = half-up shift (FC, CONV), mode 2 = half-away (BMM).
 * The packed operands are built once per op call (per output channel for FC/CONV, once for BMM),
 * not once per output element.
 */
static inline int32_t xrequant(int32_t acc, uint64_t rs2)
{
    int64_t r;
    __asm__(".insn r 0x0b, 1, 0x2b, %0, %1, %2" : "=r"(r) : "r"((int64_t)acc), "r"(rs2));
    return (int32_t)r;
}

static inline uint64_t rq_pack(int32_t mult, int32_t shift, int32_t zp, uint32_t mode)
{
    uint32_t ctrl = (mode << 16) | (((uint32_t)shift & 0xff) << 8) | ((uint32_t)zp & 0xff);
    return ((uint64_t)ctrl << 32) | (uint32_t)mult;
}

static uint64_t rq_words[GEMM_MAX_N];

static void rq_pack_channels(const int32_t *mult, const int32_t *shift, int32_t n, int32_t zp)
{
    for (int32_t c = 0; c < n; c++) rq_words[c] = rq_pack(mult[c], shift[c], zp, 1);
}

#define RQ_PREP_UP(mult, shift, n, zp) rq_pack_channels((mult), (shift), (n), (zp))
#define RQ_UP(acc, c, mult, shift, zp, lo, hi) tfl_clamp_i8(xrequant((acc), rq_words[(c)]), (lo), (hi))
#define RQ_PREP_BMM(p) const uint64_t rq_bmm = rq_pack((p)->mult, (p)->shift, (p)->zp_out, 2)
#define RQ_GEMM(acc, p, lo, hi) tfl_clamp_i8(xrequant((acc), rq_bmm), (lo), (hi))
/* xrequant saturates to [-128, 127], so a full-range activation clamp is a no-op and can be skipped */
#define RQ_FULL_RANGE(lo, hi) ((lo) == -128 && (hi) == 127)
#else
#define RQ_PREP_UP(mult, shift, n, zp) ((void)0)
#define RQ_UP(acc, c, mult, shift, zp, lo, hi) \
    tfl_clamp_i8(tfl_mul_qm_up((acc), (mult)[(c)], (shift)[(c)]) + (zp), (lo), (hi))
#define RQ_PREP_BMM(p) ((void)0)
#define RQ_GEMM(acc, p, lo, hi) \
    tfl_clamp_i8(tfl_mul_qm((acc), (p)->mult, (p)->shift) + (p)->zp_out, (lo), (hi))
#endif

#ifdef GEMM_TILE
/*
 * rows x n outputs from rows of x and n weight rows (k bytes each), NT output channels at a time:
 * all rows stream past one channel tile while it stays in the D-cache, so each weight is fetched
 * from memory once instead of once per row pair. NT weight rows plus the two activation rows in
 * flight fit in GEMM_TILE_BYTES: half of the 16 KB D-cache, leaving room for outputs and other data
 * (fewest misses in a 4/8/12/14 KB sweep, scripts/run/tile_sweep.sh).
 */
#ifndef GEMM_TILE_BYTES
#define GEMM_TILE_BYTES (8 * 1024)
#endif
static void gemm_rows_tiled(const int8_t *x, int32_t rows, const int8_t *w, int32_t k, int32_t n,
                            const int32_t *bias, const int32_t *mult, const int32_t *shift,
                            int32_t zp, int32_t lo, int32_t hi, int8_t *out)
{
    (void)mult; (void)shift; (void)zp;   /* only the software requantization uses them */
    int32_t nt = (GEMM_TILE_BYTES / k - 2) & ~3;
    if (nt < 4) nt = 4;
    for (int32_t c0 = 0; c0 < n; c0 += nt) {
        const int32_t nc = n - c0 < nt ? n - c0 : nt;
#ifdef GEMM_XACC
        if ((nc & 3) == 0) {
            for (int32_t r = 0; r < rows; r += 4) {
                const int32_t nr = rows - r < 4 ? rows - r : 4;
                const int8_t *xr[4];
                for (int32_t rr = 0; rr < 4; rr++) xr[rr] = x + (int64_t)(rr < nr ? r + rr : r) * k;
                gemm_nt_4rows(xr, w + (int64_t)c0 * k, k, nc, k, acc_rows);
                for (int32_t rr = 0; rr < nr; rr++) {
                    int8_t *o = out + (int64_t)(r + rr) * n + c0;
                    const int32_t *acc = acc_rows[rr];
#ifdef BMM_XACC
                    if (RQ_FULL_RANGE(lo, hi)) {
                        const int32_t *b = bias + c0;
                        const uint64_t *rq = rq_words + c0;
                        for (int32_t c = 0; c < nc; c++) o[c] = (int8_t)xrequant(acc[c] + b[c], rq[c]);
                        continue;
                    }
#endif
                    for (int32_t c = 0; c < nc; c++) {
                        o[c] = RQ_UP(acc[c] + bias[c0 + c], c0 + c, mult, shift, zp, lo, hi);
                    }
                }
            }
            continue;
        }
#endif
        for (int32_t r = 0; r < rows; r += 2) {
            const int8_t *x0 = x + (int64_t)r * k;
            const int8_t *x1 = r + 1 < rows ? x0 + k : 0;
            gemm_nt_rows(x0, x1, w + (int64_t)c0 * k, k, nc, k, acc_buf[0], acc_buf[1]);
            for (int32_t rr = 0; rr < (x1 ? 2 : 1); rr++) {
                int8_t *o = out + (int64_t)(r + rr) * n + c0;
                const int32_t *acc = acc_buf[rr];
                for (int32_t c = 0; c < nc; c++) {
                    o[c] = RQ_UP(acc[c] + bias[c0 + c], c0 + c, mult, shift, zp, lo, hi);
                }
            }
        }
    }
}
#endif

void op_fc_i8(const fc_params_t *p, const int8_t *in, int8_t *out)
{
    const int32_t k = p->k, n = p->n;
    if (n > GEMM_MAX_N || KPAD(k) != k || !ALIGNED8(in) || !ALIGNED8(p->w)) {
        op_fc_i8_ref(p, in, out);
        return;
    }
    RQ_PREP_UP(p->mult, p->shift, n, p->out_zp);
#ifdef GEMM_TILE
    gemm_rows_tiled(in, p->rows, p->w, k, n, p->bias_eff, p->mult, p->shift, p->out_zp, p->act_min, p->act_max, out);
    return;
#endif
    for (int32_t r = 0; r < p->rows; r += 2) {
        const int8_t *x0 = in + (int64_t)r * k;
        const int8_t *x1 = r + 1 < p->rows ? x0 + k : 0;
        gemm_nt_rows(x0, x1, p->w, k, n, k, acc_buf[0], acc_buf[1]);
        for (int32_t rr = 0; rr < (x1 ? 2 : 1); rr++) {
            int8_t *o = out + (int64_t)(r + rr) * n;
            const int32_t *acc = acc_buf[rr];
            for (int32_t c = 0; c < n; c++) {
                o[c] = RQ_UP(acc[c] + p->bias_eff[c], c, p->mult, p->shift, p->out_zp,
                             p->act_min, p->act_max);
            }
        }
    }
}

/* Copy k bytes into dst and zero the padding up to KPAD(k); returns the sum of the k bytes. */
static int32_t pack_row(int8_t *dst, const int8_t *src, int32_t k, int32_t stride)
{
    int32_t s = 0;
    for (int32_t i = 0; i < k; i++) {
        int8_t v = src[(int64_t)i * stride];
        dst[i] = v;
        s += v;
    }
    for (int32_t i = k; i < KPAD(k); i++) {
        dst[i] = 0;
    }
    return s;
}

void op_bmm_i8(const bmm_params_t *p, const int8_t *a, const int8_t *b, int8_t *out)
{
    const int32_t m = p->m, k = p->k, n = p->n, kp = KPAD(k);
    if (p->adj_x || n > GEMM_MAX_N || kp > PATCH_MAX || (int64_t)n * kp > BMM_MAX_B) {
        op_bmm_i8_ref(p, a, b, out);
        return;
    }
    int8_t *bt = (int8_t *)bt_words;
    const int32_t kzz = k * p->zp_a * p->zp_b;
    RQ_PREP_BMM(p);
#ifdef BMM_XACC
    /*
     * 4-row x 4-column accumulator kernel (gemm_nt_4rows). B^T gets zero rows up to a multiple of 4 columns
     * (197 -> 200 for Q.K^T; the extra outputs are not stored). The zero-point terms are folded per column
     * (col_sum[j] = k.zp_a.zp_b - zp_a.colsum_j) and per row, so an output costs two loads, two adds and xrequant.
     */
    const int32_t n4 = (n + 3) & ~3;
    if (n4 <= GEMM_MAX_N && (int64_t)n4 * kp <= BMM_MAX_B) {
        const int full = RQ_FULL_RANGE(p->act_min, p->act_max);
        for (int32_t bi = 0; bi < p->batch; bi++) {
            const int8_t *A = a + (int64_t)bi * m * k;
            const int8_t *B = b + (int64_t)bi * k * n;
            int8_t *O = out + (int64_t)bi * m * n;
            for (int32_t j = 0; j < n; j++) {
                const int8_t *src = p->adj_y ? B + (int64_t)j * k : B + j;
                col_sum[j] = kzz - p->zp_a * pack_row(bt + (int64_t)j * kp, src, k, p->adj_y ? 1 : n);
            }
            for (int32_t i = (int32_t)((int64_t)n * kp / 8); i < (int32_t)((int64_t)n4 * kp / 8); i++) bt_words[i] = 0;
            for (int32_t i = 0; i < m; i += 4) {
                const int32_t nr = m - i < 4 ? m - i : 4;
                const int8_t *x[4];
                int32_t row_term[4];
                for (int32_t rr = 0; rr < nr; rr++) {
                    const int8_t *src = A + (int64_t)(i + rr) * k;
                    int32_t s;
                    if (kp == k && ALIGNED8(src)) {
                        s = 0;
                        for (int32_t t = 0; t < k; t++) s += src[t];
                        x[rr] = src;
                    } else {
                        s = pack_row((int8_t *)row_words4[rr], src, k, 1);
                        x[rr] = (const int8_t *)row_words4[rr];
                    }
                    row_term[rr] = -p->zp_b * s;
                }
                for (int32_t rr = nr; rr < 4; rr++) x[rr] = x[0];
                gemm_nt_4rows(x, bt, kp, n4, kp, acc_rows);
                for (int32_t rr = 0; rr < nr; rr++) {
                    int8_t *o = O + (int64_t)(i + rr) * n;
                    const int32_t *acc = acc_rows[rr];
                    const int32_t rt = row_term[rr];
                    if (full) {
                        for (int32_t j = 0; j < n; j++) o[j] = (int8_t)xrequant(acc[j] + col_sum[j] + rt, rq_bmm);
                    } else {
                        for (int32_t j = 0; j < n; j++) o[j] = RQ_GEMM(acc[j] + col_sum[j] + rt, p, p->act_min, p->act_max);
                    }
                }
            }
        }
        return;
    }
#endif
    for (int32_t bi = 0; bi < p->batch; bi++) {
        const int8_t *A = a + (int64_t)bi * m * k;
        const int8_t *B = b + (int64_t)bi * k * n;
        int8_t *O = out + (int64_t)bi * m * n;
        /* B^T: one contiguous row of kp bytes per output column j */
        for (int32_t j = 0; j < n; j++) {
            const int8_t *src = p->adj_y ? B + (int64_t)j * k : B + j;
            col_sum[j] = pack_row(bt + (int64_t)j * kp, src, k, p->adj_y ? 1 : n);
        }
        for (int32_t i = 0; i < m; i += 2) {
            int32_t nr = i + 1 < m ? 2 : 1;
            const int8_t *x[2];
            int32_t row_sum[2];
            for (int32_t rr = 0; rr < nr; rr++) {
                const int8_t *src = A + (int64_t)(i + rr) * k;
                if (kp == k && ALIGNED8(src)) {
                    int32_t s = 0;
                    for (int32_t t = 0; t < k; t++) s += src[t];
                    x[rr] = src;
                    row_sum[rr] = s;
                } else {
                    x[rr] = (const int8_t *)row_words[rr];
                    row_sum[rr] = pack_row((int8_t *)row_words[rr], src, k, 1);
                }
            }
            gemm_nt_rows(x[0], nr == 2 ? x[1] : 0, bt, kp, n, kp, acc_buf[0], acc_buf[1]);
            for (int32_t rr = 0; rr < nr; rr++) {
                int8_t *o = O + (int64_t)(i + rr) * n;
                const int32_t *acc = acc_buf[rr];
                const int32_t row_term = kzz - p->zp_b * row_sum[rr];
                for (int32_t j = 0; j < n; j++) {
                    int32_t v = acc[j] + row_term - p->zp_a * col_sum[j];
                    o[j] = RQ_GEMM(v, p, p->act_min, p->act_max);
                }
            }
        }
    }
}

/* im2col for one output position; out-of-image taps get in_zp, which the folded bias cancels. */
static void im2col(const conv_params_t *p, const int8_t *in, int32_t oy, int32_t ox, int8_t *dst)
{
    int8_t *d = dst;
    for (int32_t ky = 0; ky < p->k_h; ky++) {
        int32_t iy = oy * p->stride_h - p->pad_top + ky;
        for (int32_t kx = 0; kx < p->k_w; kx++) {
            int32_t ix = ox * p->stride_w - p->pad_left + kx;
            if (iy < 0 || iy >= p->in_h || ix < 0 || ix >= p->in_w) {
                for (int32_t c = 0; c < p->in_c; c++) d[c] = (int8_t)p->in_zp;
            } else {
                const int8_t *s = in + ((int64_t)iy * p->in_w + ix) * p->in_c;
                for (int32_t c = 0; c < p->in_c; c++) d[c] = s[c];
            }
            d += p->in_c;
        }
    }
}

void op_conv2d_i8(const conv_params_t *p, const int8_t *in, int8_t *out)
{
    const int32_t kk = p->k_h * p->k_w * p->in_c, oc = p->out_c;
    if (oc > GEMM_MAX_N || kk > PATCH_MAX || KPAD(kk) != kk || !ALIGNED8(p->w)) {
        op_conv2d_i8_ref(p, in, out);
        return;
    }
    const int32_t npos = p->out_h * p->out_w;
    RQ_PREP_UP(p->mult, p->shift, oc, p->out_zp);
#ifdef GEMM_TILE
    /* im2col of every position once, then the tiled GEMM (re-running im2col per tile would cost more) */
    if ((int64_t)npos * kk <= CONV_COLS_MAX) {
        int8_t *cols = (int8_t *)conv_cols;
        for (int32_t pos = 0; pos < npos; pos++)
            im2col(p, in, pos / p->out_w, pos % p->out_w, cols + (int64_t)pos * kk);
        gemm_rows_tiled(cols, npos, p->w, kk, oc, p->bias_eff, p->mult, p->shift, p->out_zp, p->act_min, p->act_max, out);
        return;
    }
#endif
    for (int32_t pos = 0; pos < npos; pos += 2) {
        int32_t nr = pos + 1 < npos ? 2 : 1;
        for (int32_t rr = 0; rr < nr; rr++) {
            im2col(p, in, (pos + rr) / p->out_w, (pos + rr) % p->out_w, (int8_t *)row_words[rr]);
        }
        gemm_nt_rows((const int8_t *)row_words[0], nr == 2 ? (const int8_t *)row_words[1] : 0,
                     p->w, kk, oc, kk, acc_buf[0], acc_buf[1]);
        for (int32_t rr = 0; rr < nr; rr++) {
            int8_t *o = out + (int64_t)(pos + rr) * oc;
            const int32_t *acc = acc_buf[rr];
            for (int32_t c = 0; c < oc; c++) {
                o[c] = RQ_UP(acc[c] + p->bias_eff[c], c, p->mult, p->shift, p->out_zp,
                             p->act_min, p->act_max);
            }
        }
    }
}
