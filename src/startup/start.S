.section .text.init
.global _start
.type _start, @function
_start:
    la sp, __stack_top
    # Zero .bss: Spike memory starts at zero, CV-Wally RTL memory does not.
    la t0, __bss_start
    la t1, __bss_end
2:
    bgeu t0, t1, 3f
    sd zero, 0(t0)
    addi t0, t0, 8
    j 2b
3:
    call main
1:
    j 1b
