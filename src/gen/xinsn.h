#ifndef XINSN_H
#define XINSN_H

/*
 * Inline wrappers for the custom instructions used by the non-GEMM kernels (ops_ew_opt.c,
 * ops_ng_opt.c). With -DXINSN_HOST they are the C reference models, so the kernels can be
 * self-tested natively on the host (tools/eval/ng_selftest.c).
 *
 *   xrq(acc, rs2)    xrequant: TFLite requantization of acc to int8 (src/kernels/xrequant_ref.h)
 *   xdot8(a, b)      xqmac8: dot product of eight signed int8 lanes
 */

#include <stdint.h>

#ifdef XINSN_HOST
#include "../kernels/xrequant_ref.h"
static inline int32_t xrq(int32_t acc, uint64_t rs2) { return xrequant_reference(acc, rs2); }
static inline int64_t xdot8(uint64_t a, uint64_t b)
{
    int64_t s = 0;
    for (int i = 0; i < 8; i++) s += (int64_t)(int8_t)(a >> (8 * i)) * (int8_t)(b >> (8 * i));
    return s;
}
#else
static inline int32_t xrq(int32_t acc, uint64_t rs2)
{
    int64_t r;
    __asm__(".insn r 0x0b, 1, 0x2b, %0, %1, %2" : "=r"(r) : "r"((int64_t)acc), "r"(rs2));
    return (int32_t)r;
}
static inline int64_t xdot8(uint64_t a, uint64_t b)
{
    int64_t d;
    __asm__(".insn r 0x0b, 0, 0x2b, %0, %1, %2" : "=r"(d) : "r"(a), "r"(b));
    return d;
}
#endif

/* xrequant rs2 operand; mode 1 = round-half-up shift (FC/CONV), mode 2 = round-half-away (BMM, ADD, MUL...). */
static inline uint64_t xrq_pack(int32_t mult, int32_t shift, int32_t zp, uint32_t mode)
{
    uint32_t ctrl = (mode << 16) | (((uint32_t)shift & 0xff) << 8) | ((uint32_t)zp & 0xff);
    return ((uint64_t)ctrl << 32) | (uint32_t)mult;
}

#endif
