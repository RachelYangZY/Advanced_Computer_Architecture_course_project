# Stage 0: CV-Wally baseline (rv64gc, Synopsys VCS T-2022.06, NTHU ws24)

Programs built in WSL (`scripts/rtl/build_wally_prog.sh`), uploaded to `~/cvw/examples/C/hello/`,
run with `run_vcs run rv64gc <name>` (compile once: `run_vcs compile rv64gc hello`).

## Hello Wally
- Output correct, test reported SUCCESS.
- Simulation time 116070 (clock period 10 time units from `testbench.sv`: `clk=1; #5; clk=0; #5;`) => about 11,600 cycles.
- Run: 1.79 s simulator CPU, 2.50 s wall.

## count_test (`src/rtl_tests/count_test.c`), mcycle/minstret around two loops
| Region | cycles (RTL) | instret (RTL) | CPI | Spike instret |
|---|---|---|---|---|
| A: add loop, 20000 iterations | 40033 | 40007 | 1.0007 | 40007 |
| B: loop with `m*3+i`, 5000 iterations | 30044 | 25007 | 1.20 | 25007 |

- Instruction counts match Spike exactly.
- Region B does NOT exercise the multiplier: the compiler turned `m*3` into `slli` + `add`
  (see `build/wally_progs/count_test.objdump`). The ~1 extra cycle per iteration (5037 extra cycles / 5000 iterations)
  is not yet explained.
- Whole run: simulation time 1,045,690 (about 104,600 cycles, includes UART printing), 18.38 s CPU, 19.0 s wall.

## Instruction timing (`src/rtl_tests/mul_latency.c`, straight-line code, 2nd run reported)
Counters include 2 extra instructions for the counter reads (instret = pattern instructions + 2).

| Region | Pattern | Cycles | Instret | Cycles per pattern instr |
|---|---|---|---|---|
| ADD_DEP | `add x,x,b` (200) | 203 | 202 | about 1.0 |
| ADD_INDEP | `add t,a,b` (200) | 213 | 202 | about 1.05 |
| MUL_DEP | `mul x,x,b` (200) | 417 | 202 | about 2.1 |
| MUL_INDEP | `mul t,a,b` (200) | 222 | 202 | about 1.1 |
| MUL_ADD | `mul`; `add` using its result (200 pairs) | 623 | 403 | about 3.1 per pair |
| MUL_NOP_ADD | `mul`; `nop`; `add` using the mul result (200 triples) | 622 | 603 | about 3.1 per triple |

Reading:
- Dependent adds run at 1 cycle each (forwarding works).
- `mul` is pipelined: independent muls issue about 1 per cycle.
- A `mul` result is usable one cycle late: dependent `mul`->`mul` costs about 2 cycles each, and an `add` right after
  its `mul` loses 1 cycle. One independent instruction in between (the `nop`) hides the stall.
- This explains the count_test Region B result (4 instructions, 5 cycles per iteration).
- Differences of about 10 to 20 cycles between regions (for example ADD_INDEP 213 vs ADD_DEP 203) are not explained
  and are treated as noise at this size.
- Config measured: rv64gc.

## rv64imc baseline (config `rv64imc`, derived from rv32imc; programs built with -march=rv64imc_zicsr -mabi=lp64)
Compile and runs succeeded in VCS (programs in `~/cvw/examples/C/imc`).

count_test (instret equals Spike: 40007, 20010, 10008):
| Region | Cycles | Instret | Cycles per loop iteration | rv64gc cycles |
|---|---|---|---|---|
| A: `addiw` + `bnez`, 20000 iterations | 60008 | 40007 | 3 | 40033 (2 per iteration) |
| B: `mul`,`add`,`addi`,`bne`, 5000 iterations | 30012 | 20010 | 6 | 25047 (5 per iteration) |
| C: `addiw` + `bnez`, 5000 iterations | 15010 | 10008 | 3 | 10046 (2 per iteration) |

mul_latency (instret 202, 202, 202, 202, 403, 603 as on Spike):
| Region | Cycles |
|---|---|
| ADD_DEP | 202 |
| ADD_INDEP | 202 |
| MUL_DEP | 401 |
| MUL_INDEP | 202 |
| MUL_ADD | 603 |
| MUL_NOP_ADD | 603 |

Reading:
- Straight-line timing is exact and repeatable: dependent adds 1 cycle, independent muls 1 per cycle, dependent mul->mul
  2 cycles, `mul` followed by a dependent `add` = 3 cycles per pair (1 stall), one `nop` in between hides the stall.
  Same behavior as rv64gc; the rv64gc noise (213, 222) is gone, so it came from caches / branch predictor on rv64gc.
- The difference from rv64gc is in loops: every taken loop branch costs 1 extra cycle on rv64imc (3 cycles for a 2-instruction
  loop). rv64gc predicts the branch with its gshare predictor and BTB (no penalty). rv64imc uses the static
  (backward-taken) predictor, as in CV-Wally's rv32imc.
- Memory is IROM/DTIM with no caches, so loads and stores have no miss penalty in this baseline.

## Stage 1: decode only (fork branch `stage1-decode`, commit 113c971b1) -- PASS
`src/rtl_tests/stage1_decode.c`, a = 5, b = 7:
| Config | Output |
|---|---|
| rv64imc (XQMAC8_SUPPORTED = 1, stub: funct3 0 = add, funct3 1 = sll) | `t1=12 t2=640 traps=2 mcause=2 chk=68` |
| rv64gc (XQMAC8_SUPPORTED = 0) | `t1=-1 t2=-1 traps=4 mcause=2 chk=68` |
- Both custom instructions decode and write `rd` on rv64imc; funct3 = 2 and funct7 = 0x2a still trap (mcause 2).
- With the switch off, all four trap, as on Spike without the extension.
- Regression: hello, count_test and mul_latency give identical numbers on rv64imc and rv64gc to the runs above
  (for example count_test A 60008 / 40033 cycles, MUL_DEP 401 / 417).
- Note: the first version of the test file gave 48 as the expected xrequant stub value; that was a mistake
  (5 << 7 = 640, not 3 << 4). The hardware was right; the expectation is fixed.

## Simulation speed (rv64gc, VCS)
- Hello: about 11,600 cycles / 1.79 s CPU = about 6,500 cycles/s.
- count_test: about 104,600 cycles / 18.38 s CPU = about 5,700 cycles/s.
- Roughly 6 thousand simulated cycles per second. Startup and UART printing are included in these runs.
