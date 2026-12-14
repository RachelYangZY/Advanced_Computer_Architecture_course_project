#ifndef LDPI_H
#define LDPI_H

#include <stdint.h>

/*
 * ldpi rd, imm(rs1)   (custom-1 opcode 0x2b, I-type, funct3 = 3; see docs/EXT_POSTINC.md)
 *   rs1 = rs1 + imm      (imm is a signed 12-bit byte offset)
 *   rd  = mem64[rs1]     (pre-increment: the load address is the updated pointer)
 * rd must differ from rs1 and from x0; the "=&r" early-clobber guarantees that here.
 * The pointer argument is updated in place. To stream words w[0], w[1], ... start the pointer one
 * word before w[0]; the first ldpi with imm = 8 then returns w[0].
 */
#define LDPI(value, ptr, imm) \
    __asm__(".insn i 0x2b, 3, %0, " #imm "(%1)" \
            : "=&r"(value), "+r"(ptr) \
            : "m"(*(const uint64_t *)((const char *)(ptr) + (imm))))

/* Advance the pointer by 8 bytes and load the 64-bit word there. */
static inline uint64_t ldpi8(const uint64_t **pp)
{
    uint64_t v;
    const uint64_t *p = *pp;
    LDPI(v, p, 8);
    *pp = p;
    return v;
}

#endif
