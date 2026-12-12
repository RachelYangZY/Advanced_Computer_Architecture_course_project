// stage1_decode.c -- Stage 1 test: custom-0 decode only.
//
// Four custom-0 instructions are issued, all with .insn:
//   T1: funct7 0x2b, funct3 0  (xqmac8)    -> must decode (Stage 1 stub: rd = rs1 + rs2; Stage 2: real xqmac8)
//   T2: funct7 0x2b, funct3 1  (xrequant)  -> must decode (Stage 1 stub: rd = rs1 << rs2[5:0])
//   T3: funct7 0x2b, funct3 2              -> must trap as an illegal instruction (mcause 2)
//   T4: funct7 0x2a, funct3 0              -> must trap as an illegal instruction (mcause 2)
// A trap handler counts traps, records mcause and skips the 4-byte instruction.
//
// Expected output
//   rv64imc with XQMAC8_SUPPORTED = 1 (Stage 1 stub):  t1=12 t2=640 traps=2 mcause=2 chk=68
//   (a = 5, b = 7: add gives 12, sll gives 5 << 7 = 640)
//   rv64imc after Stage 2 (real xqmac8):               t1=35 t2=640 traps=2 mcause=2 chk=68
//   (xqmac8 of a = 5, b = 7: only lane 0 is nonzero, 5 * 7 = 35)
//   any config with XQMAC8_SUPPORTED = 0, and Spike without the extension:
//                                                      t1=-1 t2=-1 traps=4 mcause=2 chk=68
// (chk checks that ordinary instructions still work.)
// The stub results are replaced by real xqmac8 / xrequant results in later stages.

#include <stdio.h>
#include <stdint.h>

volatile uint64_t g_trap_count = 0;
volatile uint64_t g_mcause = 0;

void my_trap(void);
__asm__(
    ".align 4\n"
    ".globl my_trap\n"
    "my_trap:\n"
    "  csrr t0, mcause\n"
    "  la   t1, g_mcause\n"
    "  sd   t0, 0(t1)\n"
    "  la   t1, g_trap_count\n"
    "  ld   t0, 0(t1)\n"
    "  addi t0, t0, 1\n"
    "  sd   t0, 0(t1)\n"
    "  csrr t0, mepc\n"
    "  addi t0, t0, 4\n"
    "  csrw mepc, t0\n"
    "  mret\n");

int main(void) {
    __asm__ volatile("csrw mtvec, %0" ::"r"(my_trap));

    volatile int64_t va = 5, vb = 7;
    int64_t a = va, b = vb;
    int64_t t1 = -1, t2 = -1, t3 = -1, t4 = -1;

    // t1/t2 keep their initial value (-1) if the instruction traps (rd is not written).
    __asm__ volatile(".insn r 0x0b, 0, 0x2b, %0, %1, %2" : "+r"(t1) : "r"(a), "r"(b) : "t0", "t1", "memory");
    __asm__ volatile(".insn r 0x0b, 1, 0x2b, %0, %1, %2" : "+r"(t2) : "r"(a), "r"(b) : "t0", "t1", "memory");
    // These two must trap.
    __asm__ volatile(".insn r 0x0b, 2, 0x2b, %0, %1, %2" : "+r"(t3) : "r"(a), "r"(b) : "t0", "t1", "memory");
    __asm__ volatile(".insn r 0x0b, 0, 0x2a, %0, %1, %2" : "+r"(t4) : "r"(a), "r"(b) : "t0", "t1", "memory");

    int64_t chk = (a * b) + (a << 3) - b; // 35 + 40 - 7 = 68

    printf("t1=%d t2=%d traps=%d mcause=%d chk=%d\n\r", (int)t1, (int)t2, (int)g_trap_count, (int)g_mcause, (int)chk);
    printf("t3=%d t4=%d (both -1 if they trapped)\n\r", (int)t3, (int)t4);
    return 0;
}
