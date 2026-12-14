// stage5_fc.c -- one DeiT-Tiny FC operator tile with requantization (block 0 fc1: 8 rows x 192 inner x 8 channels,
// per-channel multiplier and shift, output zero point 7, int8 output), as the generated model computes it.
//
// One binary per configuration (kernel and requantization are chosen at compile time):
//   B1     scalar kernel, software requantization (tfl_mul_qm_up):    no extra flag
//   X1MAC  xqmac8 kernel, software requantization:                     -DGEMM_XQMAC8
//   X1     xqmac8 kernel, xrequant instruction:                        -DGEMM_XQMAC8 -DUSE_XREQUANT
// The int32 accumulators and the int8 outputs are compared with the golden tile from the TFLite-exact model.
// The accumulate step and the requantization step (including packing the xrequant operand words, X1 only) are timed
// separately with mcycle/minstret.  Expected on a correct core:  acc_ok=1 out_ok=1 ... PASS

#include <stdio.h>
#include <stdint.h>
#define DEIT_PACKED_DATA
#include "../workloads/deit_fc1_data.h"
#include "../gen/gemm_core.h"
#include "../gen/tflite_math.h"

#if defined(USE_XREQUANT) && !defined(GEMM_XQMAC8)
#error "USE_XREQUANT needs GEMM_XQMAC8"
#endif

#define ROWS DEIT_ROWS
#define K DEIT_INNER
#define COLS DEIT_COLUMNS

static int32_t acc[ROWS * COLS];
static int8_t out[ROWS * COLS];

static inline uint64_t rd_cycle(void) { uint64_t v; __asm__ volatile("csrr %0, mcycle" : "=r"(v)); return v; }
static inline uint64_t rd_instret(void) { uint64_t v; __asm__ volatile("csrr %0, minstret" : "=r"(v)); return v; }

#ifdef USE_XREQUANT
// Same code as src/gen/ops_opt.c: pack {mode, shift, zero point, multiplier} once per channel, one xrequant per output.
static inline int32_t xrequant(int32_t a, uint64_t rs2)
{
    int64_t r;
    __asm__(".insn r 0x0b, 1, 0x2b, %0, %1, %2" : "=r"(r) : "r"((int64_t)a), "r"(rs2));
    return (int32_t)r;
}
static inline uint64_t rq_pack(int32_t mult, int32_t shift, int32_t zp, uint32_t mode)
{
    uint32_t ctrl = (mode << 16) | (((uint32_t)shift & 0xff) << 8) | ((uint32_t)zp & 0xff);
    return ((uint64_t)ctrl << 32) | (uint32_t)mult;
}
static uint64_t rq_words[COLS];
#define RQ_PREP() for (int c_ = 0; c_ < COLS; c_++) rq_words[c_] = rq_pack(deit_requant_multipliers[c_], deit_requant_shifts[c_], DEIT_REQUANT_ZERO_POINT, 1)
#define RQ(a, c) tfl_clamp_i8(xrequant((a), rq_words[(c)]), -128, 127)
#else
#define RQ_PREP() ((void)0)
#define RQ(a, c) tfl_clamp_i8(tfl_mul_qm_up((a), deit_requant_multipliers[(c)], deit_requant_shifts[(c)]) + DEIT_REQUANT_ZERO_POINT, -128, 127)
#endif

int main(void)
{
    const int8_t *x = (const int8_t *)deit_packed_activations;
    const int8_t *w = (const int8_t *)deit_packed_weights;

    for (int i = 0; i < ROWS * COLS; i++) { acc[i] = 0x5a5a5a5a; out[i] = 0x55; }

    // step 1: int32 accumulators, two rows at a time
    uint64_t c0 = rd_cycle(), i0 = rd_instret();
    for (int r = 0; r < ROWS; r += 2)
        gemm_nt_rows(x + r * K, x + (r + 1) * K, w, K, COLS, K, &acc[r * COLS], &acc[(r + 1) * COLS]);
    uint64_t c1 = rd_cycle(), i1 = rd_instret();

    // step 2: requantize every output (operand packing included for xrequant)
    RQ_PREP();
    for (int r = 0; r < ROWS; r++)
        for (int c = 0; c < COLS; c++) out[r * COLS + c] = RQ(acc[r * COLS + c], c);
    uint64_t c2 = rd_cycle(), i2 = rd_instret();

    int acc_ok = 1, out_ok = 1;
    for (int i = 0; i < ROWS * COLS; i++) {
        if (acc[i] != deit_golden_i32[i]) acc_ok = 0;
        if (out[i] != deit_golden_i8[i]) out_ok = 0;
    }

#if defined(GEMM_LDPI) && defined(USE_XREQUANT)
    const char *name = "X3";
#elif defined(USE_XREQUANT)
    const char *name = "X1";
#elif defined(GEMM_XQMAC8)
    const char *name = "X1MAC";
#else
    const char *name = "B1";
#endif
    printf("%s acc_ok=%d out_ok=%d\n", name, acc_ok, out_ok);
    printf("%s GEMM cycles=%lu instret=%lu\n", name, (unsigned long)(c1 - c0), (unsigned long)(i1 - i0));
    printf("%s REQ  cycles=%lu instret=%lu\n", name, (unsigned long)(c2 - c1), (unsigned long)(i2 - i1));
    printf("%s\n", (acc_ok && out_ok) ? "PASS" : "FAIL");
    return 0;
}
