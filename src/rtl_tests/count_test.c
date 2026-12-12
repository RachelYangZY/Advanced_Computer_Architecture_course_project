// count_test.c -- Stage 0 counter test for CV-Wally.
// Reads mcycle / minstret (via rdcycle / rdinstret) around two small loops and
// prints the deltas, so cycles, instructions and CPI can be measured in RTL.
// Region A: integer add loop (cheap instructions).
// Region B: dependent multiply chain (uses the M extension multiplier).
// Region C: independent multiplies (separates multiplier latency from throughput).
// Build with scripts/rtl/build_wally_prog.sh; same startup/linker as examples/C/hello.

#include <stdio.h>
#include <stdint.h>

static inline uint64_t rd_cycle(void) {
    uint64_t v;
    __asm__ volatile("csrr %0, mcycle" : "=r"(v));
    return v;
}

static inline uint64_t rd_instret(void) {
    uint64_t v;
    __asm__ volatile("csrr %0, minstret" : "=r"(v));
    return v;
}

#define N_ADD 20000
#define N_MUL 5000

int main(void) {
    volatile uint64_t sink = 0;
    uint64_t c0, i0, c1, i1, c2, i2, c3, i3;

    // Region A: adds
    c0 = rd_cycle();
    i0 = rd_instret();
    uint64_t s = 0;
    for (int i = 0; i < N_ADD; i++) {
        s += (uint64_t)i;
    }
    sink = s;
    c1 = rd_cycle();
    i1 = rd_instret();

    // Region B: dependent multiply chain, m = m*k + i. k is read from a volatile at
    // run time so the compiler cannot turn the multiply into shifts and adds.
    volatile uint64_t kv = 3;
    uint64_t k = kv;
    uint64_t m = 1;
    for (int i = 1; i <= N_MUL; i++) {
        m = m * k + (uint64_t)i;
    }
    sink = m;
    c2 = rd_cycle();
    i2 = rd_instret();

    // Region C: independent multiplies, t += i*k (no multiply result feeds the next multiply)
    uint64_t t = 0;
    for (int i = 1; i <= N_MUL; i++) {
        t += (uint64_t)i * k;
    }
    sink = t;
    c3 = rd_cycle();
    i3 = rd_instret();

    printf("A_add cycles=%d instret=%d\n\r", (int)(c1 - c0), (int)(i1 - i0));
    printf("B_mul cycles=%d instret=%d\n\r", (int)(c2 - c1), (int)(i2 - i1));
    printf("C_mulindep cycles=%d instret=%d\n\r", (int)(c3 - c2), (int)(i3 - i2));
    printf("N_ADD=%d N_MUL=%d sink=%d\n\r", N_ADD, N_MUL, (int)sink);
    return 0;
}
