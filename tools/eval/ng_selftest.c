/*
 * Host self-test for the B5 kernels: every optimized kernel (ops_ng_opt.c, and ops_ew_opt.c with
 * xrequant) against the reference kernel in ops_ref.c on random shapes, parameters and data.
 * The custom instructions run as their C reference models (-DXINSN_HOST). Build and run with
 * scripts/run/ng_selftest.sh.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ops_ref.h"

void op_transpose_i8_opt(const transpose_params_t *p, const int8_t *in, int8_t *out);
void op_slice_i8_opt(const slice_params_t *p, const int8_t *in, int8_t *out);
void op_mean_i8_opt(const mean_params_t *p, const int8_t *in, int8_t *out);
void op_lut_i8_opt(const int8_t *lut256, const int8_t *in, int8_t *out, int32_t n);
void op_softmax_i8_opt(const softmax_params_t *p, const int8_t *in, int8_t *out);
void op_add_i8_opt(const ew_params_t *p, const int8_t *a, const int8_t *b, int8_t *out);
void op_sub_i8_opt(const ew_params_t *p, const int8_t *a, const int8_t *b, int8_t *out);
void op_mul_i8_opt(const ew_params_t *p, const int8_t *a, const int8_t *b, int8_t *out);
void op_sqdiff_i8_opt(const ew_params_t *p, const int8_t *a, const int8_t *b, int8_t *out);

static uint64_t rng = 88172645463325252ULL;
static uint32_t rnd(void)
{
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return (uint32_t)(rng >> 16);
}
static int32_t rr(int32_t lo, int32_t hi) { return lo + (int32_t)(rnd() % (uint32_t)(hi - lo + 1)); }

#define BUF (1 << 20)
static int8_t A[BUF] __attribute__((aligned(8))), B[BUF] __attribute__((aligned(8)));
static int8_t O1[BUF] __attribute__((aligned(8))), O2[BUF] __attribute__((aligned(8)));

static void fill(int8_t *p, int32_t n, int spread)
{
    int base = rr(-128, 127);
    for (int32_t i = 0; i < n; i++) {
        int v = spread >= 256 ? rr(-128, 127) : base + rr(-spread / 2, spread / 2);
        p[i] = (int8_t)(v > 127 ? 127 : v < -128 ? -128 : v);
    }
}

static long fails;
static void check(const char *what, int t, int32_t n)
{
    if (memcmp(O1, O2, (size_t)n)) {
        int32_t i = 0;
        while (O1[i] == O2[i]) i++;
        if (fails < 20) printf("FAIL %s test %d: element %d ref %d opt %d\n", what, t, i, O1[i], O2[i]);
        fails++;
    }
}

static void test_transpose_slice(int iters)
{
    for (int t = 0; t < iters; t++) {
        int rank = rr(1, 5);
        int32_t shape[5], perm[5], st[5], tot = 1;
        for (int d = 0; d < rank; d++) { shape[d] = rnd() % 4 == 0 ? 1 : rr(1, rank > 3 ? 12 : 40); perm[d] = d; }
        if (rnd() % 3 == 0) shape[rank - 1] = 8 * rr(1, 10);
        for (int d = 0; d < rank; d++) tot *= shape[d];
        for (int d = rank - 1; d > 0; d--) { int k = rr(0, d); int x = perm[d]; perm[d] = perm[k]; perm[k] = x; }
        int32_t acc = 1;
        for (int d = rank - 1; d >= 0; d--) { st[d] = acc; acc *= shape[d]; }
        transpose_params_t p = {.rank = rank};
        for (int d = 0; d < rank; d++) { p.shape[d] = shape[perm[d]]; p.stride[d] = st[perm[d]]; }
        fill(A, tot, 256);
        op_transpose_i8(&p, A, O1);
        op_transpose_i8_opt(&p, A, O2);
        check("transpose", t, tot);

        slice_params_t s = {.rank = rank};
        int32_t so = 1;
        for (int d = 0; d < rank; d++) {
            s.in_shape[d] = shape[d];
            s.begin[d] = rnd() % 2 ? 0 : rr(0, shape[d] - 1);
            s.size[d] = rnd() % 2 ? shape[d] - s.begin[d] : rr(1, shape[d] - s.begin[d]);
            so *= s.size[d];
        }
        const int8_t *src = A + (rnd() % 2) * 3;   /* also misaligned sources */
        op_slice_i8(&s, src, O1);
        op_slice_i8_opt(&s, src, O2);
        check("slice", t, so);
    }
}

static void test_mean(int iters)
{
    for (int t = 0; t < iters; t++) {
        mean_params_t p;
        memset(&p, 0, sizeof p);
        int kind = t % 3;
        int32_t rows = rr(1, 200), cols = rnd() % 2 ? 8 * rr(1, 30) : rr(1, 200);
        if (kind == 0) { p.rank = 3; p.in_shape[0] = 1; p.in_shape[1] = rows; p.in_shape[2] = cols; p.reduce[0] = 1; p.reduce[2] = 1; p.count = cols; }
        else if (kind == 1) { p.rank = 2; p.in_shape[0] = rows; p.in_shape[1] = cols; p.reduce[1] = 1; p.count = cols; }
        else { p.rank = 3; p.in_shape[0] = 1; p.in_shape[1] = rows; p.in_shape[2] = cols; p.reduce[1] = 1; p.count = rows; } /* fallback */
        p.zp_in = rr(-128, 127); p.zp_out = rr(-128, 127);
        p.mult = rr(1 << 30, 0x7fffffff); p.shift = rr(-10, 3); p.single_round = rnd() % 2;
        int32_t n = rows * cols, nout = kind == 2 ? cols : rows;
        fill(A, n, 256);
        op_mean_i8(&p, A, O1);
        op_mean_i8_opt(&p, A, O2);
        check("mean", t, nout);
    }
}

static void test_lut(int iters)
{
    static int8_t lut[256];
    for (int t = 0; t < iters; t++) {
        for (int i = 0; i < 256; i++) lut[i] = (int8_t)rnd();
        int32_t n = rr(1, 5000);
        fill(A, n, 256);
        op_lut_i8(lut, A, O1, n);
        op_lut_i8_opt(lut, A, O2, n);
        check("lut", t, n);
    }
}

static void test_softmax(int rows_per)
{
    const float out_scales[] = {1.0f / 256.0f, 1.0f / 128.0f, 0.00390625f};
    static uint32_t bits[256];
    for (int t = 0; t < 40; t++) {
        float s_in = 0.005f + 0.012f * (float)t;
        float out_scale = out_scales[t % 3];
        int denormal = 0;
        for (int v = 0; v < 256; v++) {
            float e = expf(-s_in * (float)v);
            memcpy(&bits[v], &e, 4);
            if (e != 0.0f && e < 1.17549435e-38f) denormal = 1;
        }
        if (denormal) continue;
        uint32_t sbits;
        memcpy(&sbits, &out_scale, 4);
        int cols = t % 2 ? 197 : rr(1, 300);
        softmax_params_t p = {.rows = rows_per, .cols = cols, .exp_f32 = bits, .out_scale_bits = sbits, .zp_out = t % 4 ? -128 : rr(-128, 0)};
        for (int r = 0; r < rows_per; r++) fill(A + (int64_t)r * cols, cols, 1 + (int)(rnd() % 256));
        op_softmax_i8(&p, A, O1);
        op_softmax_i8_opt(&p, A, O2);
        check("softmax", t, rows_per * cols);
    }
}

int ng_softmax_row_sum(const uint32_t *tab, const int8_t *x, int32_t cols, uint64_t *S, int32_t *E);

/* The softmax row sum bit for bit against a native float32 sequential sum (needs -ffp-contract=off
 * and SSE float32 arithmetic, the x86-64 default). Rows of up to 255 terms, every kind of spread. */
static void test_softmax_sum(int rows_per)
{
    static uint32_t bits[256];
    static float tabf[256];
    long bad = 0, n = 0;
    for (int t = 0; t < 60; t++) {
        float s_in = t < 40 ? 0.005f + 0.012f * (float)t : 0.02f + 0.3f * (float)(t - 40);
        int denormal = 0;
        for (int v = 0; v < 256; v++) {
            tabf[v] = expf(-s_in * (float)v);
            memcpy(&bits[v], &tabf[v], 4);
            if (tabf[v] != 0.0f && tabf[v] < 1.17549435e-38f) denormal = 1;
        }
        if (denormal) continue;
        for (int r = 0; r < rows_per; r++) {
            int cols = rr(1, 255);
            int8_t x[256];
            int mode = rr(0, 3);
            for (int j = 0; j < cols; j++) {
                int v = mode == 0 ? rr(-128, 127) : mode == 1 ? 50 + rr(-2, 2) : mode == 2 ? (j == cols - 1 ? 127 : rr(-128, -60)) : rr(-20, 20);
                x[j] = (int8_t)v;
            }
            int mx = -128;
            for (int j = 0; j < cols; j++) if (x[j] > mx) mx = x[j];
            volatile float sum = 0.0f;
            for (int j = 0; j < cols; j++) sum = sum + tabf[mx - x[j]];
            uint64_t S;
            int32_t E;
            if (!ng_softmax_row_sum(bits, x, cols, &S, &E)) continue;
            float got = ldexpf((float)S, E);
            n++;
            if (got != sum) {
                if (bad < 10) printf("FAIL softmax sum s_in %g cols %d: float32 %a kernel %a\n", s_in, cols, sum, got);
                bad++;
            }
        }
    }
    printf("softmax sums: %ld rows, %ld mismatches\n", n, bad);
    fails += bad;
}

static void test_ew(int iters)
{
    for (int t = 0; t < iters; t++) {
        ew_params_t p;
        memset(&p, 0, sizeof p);
        int kind = t % 4;
        int32_t rows = rr(1, 40), cols = rr(1, 300);
        if (rnd() % 2) rows = rr(3, 10), cols = 192;
        p.rank = 3; p.shape[0] = 1; p.shape[1] = rows; p.shape[2] = cols;
        p.stride_a[0] = rows * cols; p.stride_a[1] = cols; p.stride_a[2] = 1;
        int bc = rr(0, 3);   /* b: full, per-row, per-channel, scalar */
        if (bc == 0) { p.stride_b[1] = cols; p.stride_b[2] = 1; }
        else if (bc == 1) { p.stride_b[1] = 1; p.stride_b[2] = 0; }
        else if (bc == 2) { p.stride_b[1] = 0; p.stride_b[2] = 1; }
        p.zp_a = rr(-128, 127); p.zp_b = rr(-128, 127); p.zp_out = rr(-128, 127);
        p.act_min = rnd() % 4 ? -128 : rr(-128, 0);
        p.act_max = rnd() % 4 ? 127 : rr(1, 127);
        p.left_shift = kind == 3 ? 7 : 20;
        p.mult_a = rr(1 << 30, 0x7fffffff); p.mult_b = rr(1 << 30, 0x7fffffff); p.mult_out = rr(1 << 30, 0x7fffffff);
        p.shift_a = rr(-3, 0); p.shift_b = rr(-8, 0); p.shift_out = kind == 3 ? rr(-24, -10) : rr(-22, -15);
        p.mult = rr(1 << 30, 0x7fffffff); p.shift = rr(-12, 0);
        int32_t n = rows * cols;
        fill(A, n, 256);
        fill(B, n, 256);
        if (kind == 0) { op_add_i8(&p, A, B, O1); op_add_i8_opt(&p, A, B, O2); }
        if (kind == 1) { op_sub_i8(&p, A, B, O1); op_sub_i8_opt(&p, A, B, O2); }
        if (kind == 2) { op_mul_i8(&p, A, B, O1); op_mul_i8_opt(&p, A, B, O2); }
        if (kind == 3) { op_sqdiff_i8(&p, A, B, O1); op_sqdiff_i8_opt(&p, A, B, O2); }
        check(kind == 0 ? "add" : kind == 1 ? "sub" : kind == 2 ? "mul" : "sqdiff", t, n);
    }
}

int main(int argc, char **argv)
{
    int scale = argc > 1 ? atoi(argv[1]) : 1;
    test_transpose_slice(20000 * scale);
    test_mean(5000 * scale);
    test_lut(2000 * scale);
    test_ew(4000 * scale);
    test_softmax(500 * scale);
    test_softmax_sum(20000 * scale);
    printf("ng_selftest: %ld failures\n", fails);
    return fails != 0;
}
