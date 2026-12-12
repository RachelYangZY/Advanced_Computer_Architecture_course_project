// stage4_tile.c -- one DeiT-Tiny FC1 GEMM tile (8 rows x 192 inner x 8 columns = 12288 MACs) in the core.
//
// Build one binary per configuration (the kernel is chosen at compile time):
//   B1     (scalar, 2x4 register blocking):   no extra flag
//   X1MAC  (xqmac8, same blocking):           -DGEMM_XQMAC8
// Each binary first runs the plain reference loop (B0) and then the optimized kernel from src/gen/gemm_core.h on
// the same tile, checks both against the golden result, and prints cycles and retired instructions of each run.
// Expected output on a correct core:  B0 ok=1 ...  OPT ok=1 ...  PASS
//
// The packed tile arrays are byte-for-byte the row-major activations (rows x 192) and the weights stored one
// column after the other (columns x 192), which is the "NT" layout gemm_nt_rows() expects.

#include <stdio.h>
#include <stdint.h>
#include "../workloads/deit_fc1_tile_packed.h"
#include "../gen/gemm_core.h"

#define ROWS DEIT_FC1_TILE_ROWS
#define K DEIT_FC1_TILE_INNER
#define COLS DEIT_FC1_TILE_COLUMNS

static int32_t out[ROWS * COLS];

static inline uint64_t rd_cycle(void) { uint64_t v; __asm__ volatile("csrr %0, mcycle" : "=r"(v)); return v; }
static inline uint64_t rd_instret(void) { uint64_t v; __asm__ volatile("csrr %0, minstret" : "=r"(v)); return v; }

static int check(void)
{
    for (int i = 0; i < ROWS * COLS; i++)
        if (out[i] != deit_fc1_golden[i]) return 0;
    return 1;
}

static void clear_out(void)
{
    for (int i = 0; i < ROWS * COLS; i++) out[i] = 0x5a5a5a5a;
}

int main(void)
{
    const int8_t *x = (const int8_t *)deit_fc1_packed_activations;
    const int8_t *w = (const int8_t *)deit_fc1_packed_weights;

    // B0: plain triple loop (the reference kernel), on the packed layout.
    clear_out();
    uint64_t c0 = rd_cycle(), i0 = rd_instret();
    for (int r = 0; r < ROWS; r++)
        for (int c = 0; c < COLS; c++) {
            int32_t acc = 0;
            for (int i = 0; i < K; i++) acc += (int32_t)x[r * K + i] * (int32_t)w[c * K + i];
            out[r * COLS + c] = acc;
        }
    uint64_t c1 = rd_cycle(), i1 = rd_instret();
    int ok_b0 = check();

    // Optimized kernel: two rows at a time, all eight columns.
    clear_out();
    uint64_t c2 = rd_cycle(), i2 = rd_instret();
    for (int r = 0; r < ROWS; r += 2)
        gemm_nt_rows(x + r * K, x + (r + 1) * K, w, K, COLS, K, &out[r * COLS], &out[(r + 1) * COLS]);
    uint64_t c3 = rd_cycle(), i3 = rd_instret();
    int ok_opt = check();

#ifdef GEMM_XQMAC8
    const char *name = "X1MAC";
#else
    const char *name = "B1";
#endif
    printf("B0 ok=%d cycles=%lu instret=%lu\n", ok_b0, (unsigned long)(c1 - c0), (unsigned long)(i1 - i0));
    printf("OPT(%s) ok=%d cycles=%lu instret=%lu\n", name, ok_opt, (unsigned long)(c3 - c2), (unsigned long)(i3 - i2));
    printf("%s\n", (ok_b0 && ok_opt) ? "PASS" : "FAIL");
    return 0;
}
