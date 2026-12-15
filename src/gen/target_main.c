/*
 * Bare-metal driver for a generated model (Spike / RV64, built with -DMODEL_PROF).
 *
 * Loads the embedded input into the arena, runs model_run(), compares every boundary output with
 * the embedded TFLite golden bytes, and prints one PROF line per op plus a summary over HTIF.
 * Exit code: 0 = all outputs match, 1 = mismatch.
 */
#include <stddef.h>
#include <stdint.h>

#include "model.h"
#include "model_io.h"

volatile uint64_t tohost __attribute__((section(".tohost"), aligned(64)));
volatile uint64_t fromhost __attribute__((section(".tohost"), aligned(64)));

/* gcc may emit calls to these even in freestanding code */
void *memcpy(void *dst, const void *src, size_t n)
{
    uint8_t *d = dst;
    const uint8_t *s = src;
    while (n--) *d++ = *s++;
    return dst;
}

void *memset(void *dst, int v, size_t n)
{
    uint8_t *d = dst;
    while (n--) *d++ = (uint8_t)v;
    return dst;
}

#ifdef WALLY_OUT
/* CV-Wally testbench: a 32-bit `sd` to tohost with bits 63:48 = 0x0101 prints bits 7:0 (testbench.sv
 * HtifPutchar). Nobody clears tohost there, so do not wait. */
static void htif_write(const char *buf, size_t len)
{
    for (size_t i = 0; i < len; i++) {
        uint64_t w = (0x0101ull << 48) | (uint8_t)buf[i];
        __asm__ volatile(".option push\n .option norvc\n sd %0, 0(%1)\n .option pop"
                         : : "r"(w), "r"(&tohost) : "memory");
    }
}
#else
static void htif_write(const char *buf, size_t len)
{
    static volatile uint64_t magic[8] __attribute__((aligned(64)));
    magic[0] = 64; /* SYS_write */
    magic[1] = 1;  /* stdout */
    magic[2] = (uintptr_t)buf;
    magic[3] = len;
    __sync_synchronize();
    tohost = (uintptr_t)magic;
    while (fromhost == 0) {
    }
    fromhost = 0;
}
#endif

static char line[320];
static int line_len;

static void put_s(const char *s)
{
    while (*s && line_len < (int)sizeof line - 1) line[line_len++] = *s++;
}

static void put_u(uint64_t v)
{
    char tmp[24];
    int n = 0;
    do {
        tmp[n++] = (char)('0' + v % 10);
        v /= 10;
    } while (v);
    while (n && line_len < (int)sizeof line - 1) line[line_len++] = tmp[--n];
}

static void put_i(int64_t v)
{
    if (v < 0) {
        put_s("-");
        v = -v;
    }
    put_u((uint64_t)v);
}

static void flush_line(void)
{
    line[line_len++] = '\n';
    htif_write(line, (size_t)line_len);
    line_len = 0;
}

#ifdef MODEL_HEARTBEAT
void model_heartbeat(int op, uint64_t cycle)
{
    put_s("HB op=");
    put_i(op);
    put_s(" mcycle=");
    put_u(cycle);
    flush_line();
}
#endif

static int argmax(const int8_t *v, int n)
{
    int best = 0;
    for (int i = 1; i < n; i++) {
        if (v[i] > v[best]) best = i;
    }
    return best;
}

#ifdef MODEL_HPM
/* mhpmcounterN counts event N only while mhpmeventN != 0 (csrc.sv) */
#define HPM_ON(n) __asm__ volatile("csrw mhpmevent" #n ", %0" : : "r"(1))
static void hpm_enable(void)
{
    HPM_ON(6); HPM_ON(11); HPM_ON(12); HPM_ON(13); HPM_ON(14); HPM_ON(15); HPM_ON(17); HPM_ON(18); HPM_ON(25);
    __asm__ volatile("csrw mcountinhibit, zero");
}
#endif

int main(void)
{
#ifdef MODEL_HPM
    hpm_enable();
#endif
    int8_t *arena = model_arena();
    for (int i = 0; i < model_io_count; i++) {
        const model_io_t *t = &model_io[i];
        if (t->is_input) memcpy(arena + t->offset, t->data, (size_t)t->nbytes);
    }

    model_run();

    for (int i = 0; i < model_op_count; i++) {
        put_s("PROF op=");
        put_i(model_ops[i].idx);
        put_s(" kind=");
        put_s(model_ops[i].kind);
        put_s(" macs=");
        put_i(model_ops[i].macs);
        put_s(" instret=");
        put_u(model_prof_instret[i + 1] - model_prof_instret[i]);
        put_s(" cycles=");
        put_u(model_prof_cycle[i + 1] - model_prof_cycle[i]);
#ifdef MODEL_HPM
        static const char *const hpm_names[MODEL_HPM_N] = MODEL_HPM_NAMES;
        for (int k = 0; k < MODEL_HPM_N; k++) {
            put_s(" ");
            put_s(hpm_names[k]);
            put_s("=");
            put_u(model_prof_hpm[i + 1][k] - model_prof_hpm[i][k]);
        }
#endif
        flush_line();
    }
    put_s("TOTAL instret=");
    put_u(model_prof_instret[model_op_count] - model_prof_instret[0]);
    put_s(" cycles=");
    put_u(model_prof_cycle[model_op_count] - model_prof_cycle[0]);
    flush_line();

    int failed = 0;
    for (int i = 0; i < model_io_count; i++) {
        const model_io_t *t = &model_io[i];
        if (t->is_input) continue;
        const int8_t *got = arena + t->offset;
        int mism = 0, maxd = 0;
        for (int j = 0; j < t->nbytes; j++) {
            int d = got[j] - t->data[j];
            if (d < 0) d = -d;
            if (d) mism++;
            if (d > maxd) maxd = d;
        }
        failed |= mism != 0;
        put_s("CHECK t");
        put_i(t->idx);
        put_s(" n=");
        put_i(t->nbytes);
        put_s(" mismatches=");
        put_i(mism);
        put_s(" max_diff=");
        put_i(maxd);
        put_s(" top1=");
        put_i(argmax(got, t->nbytes));
        put_s(" golden_top1=");
        put_i(argmax(t->data, t->nbytes));
        flush_line();
    }
    put_s(failed ? "RESULT FAIL" : "RESULT PASS");
    flush_line();

    uint64_t code = failed ? 3 : 1;
    __asm__ volatile(".option push\n .option norvc\n sd %0, 0(%1)\n .option pop" : : "r"(code), "r"(&tohost) : "memory");
    for (;;) {
    }
}
