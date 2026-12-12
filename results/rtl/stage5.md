# Stage 5: one FC operator tile with requantization (block 0 fc1, 8 rows x 192 inner x 8 channels)

Test program: `src/rtl_tests/stage5_fc.c`. The tile and golden values come from `src/workloads/deit_fc1_data.h` (int32
accumulators and int8 outputs of the TFLite-exact model; per-channel multiplier and shift, output zero point 7).
Step 1 computes the accumulators with the generated-model kernel (`src/gen/gemm_core.h`, 2x4 blocking); step 2 requantizes
each of the 64 outputs the way `src/gen/ops_opt.c` does (software `tfl_mul_qm_up`, or one `xrequant` per output with the
operand word packed once per channel). The two steps are timed separately (`mcycle`, `minstret`); the xrequant packing
is inside the requantization timing. Built at `-O2`, `-march=rv64imc_zicsr -mabi=lp64`, one binary per configuration:
- B1: no flag. X1MAC: `-DGEMM_XQMAC8`. X1: `-DGEMM_XQMAC8 -DUSE_XREQUANT`.
- Files for the server: `build/wally_progs_imc/stage5_fc_{b1,x1mac,x1}*`.

Scope: a tile with no bias add and no activation clamp beyond int8 saturation. It is one 8 x 8 output tile of an FC op, not the
whole 197 x 768 operator (about 29 M MACs: too slow to simulate in RTL at about 6,000 cycles/s).

## Spike (on Spike mcycle == minstret). All three: `acc_ok=1 out_ok=1 PASS`
| Config | GEMM instr | Requant instr | Total | Requant instr per output | vs B1 total |
|---|---|---|---|---|---|
| B1 | 44,878 | 2,358 | 47,236 | 36.8 | 1.00x |
| X1MAC | 5,128 | 2,358 | 7,486 | 36.8 | 6.31x |
| X1 | 5,086 | 941 | 6,027 | 14.7 (includes 8 operand packs) | 7.84x |

## RTL (VCS, `rv64imc`, ws24, Stage 3 core)
Printed output (all `acc_ok=1 out_ok=1`; the `PASS` line of the X1 run was cut off in the pasted text):
```
B1 GEMM cycles=46447 instret=44878      B1 REQ  cycles=2745 instret=2358
X1MAC GEMM cycles=5353 instret=5128     X1MAC REQ cycles=2745 instret=2358
X1 GEMM cycles=5303 instret=5086        X1 REQ  cycles=1415 instret=941
```
`instret` equals the Spike count in every case.

| Config | GEMM cycles | Requant cycles | Total cycles | Total instr | CPI | Cycle speedup vs B1 | Instr ratio vs B1 |
|---|---|---|---|---|---|---|---|
| B1 | 46,447 | 2,745 | 49,192 | 47,236 | 1.041 | 1.00x | 1.00x |
| X1MAC | 5,353 | 2,745 | 8,098 | 7,486 | 1.082 | 6.07x | 6.31x |
| X1 | 5,303 | 1,415 | 6,718 | 6,027 | 1.115 | 7.32x | 7.84x |

- `xrequant` effect: requantization step 2,745 -> 1,415 cycles (1.94x; the instruction count fell 2.51x), 42.9 -> 22.1 cycles
  per output. X1 over X1MAC: 8,098 -> 6,718 cycles = 1.21x (instructions: 1.24x).
- Requantization share of total cycles: X1MAC 33.9%, X1 21.1%.
- The cycle speedups sit a little below the instruction ratios because the extra cycles per instruction are largest in the
  requantization step: X1 REQ has CPI 1.50 (474 extra cycles on 941 instructions), B1 REQ 1.16, GEMM about 1.04.
- Reading of the X1 requantization loop (`stage5_fc_x1.objdump`, not measured separately): per output it loads the accumulator
  right before `xrequant` (load-use stall), uses the result in the next instruction (1 dependent-use stall, same as `mul`),
  then runs the two compare-and-branch clamps, which are taken forward branches (the static predictor loses a cycle on each),
  plus the loop branch. The clamp is redundant for a plain FC (`xrequant` already saturates to int8) but the model needs it
  for fused activation ranges (`act_min`/`act_max` are runtime values).
- Not done: removing or reordering that clamp. It could cut roughly the 2 branch penalties and a few instructions per output.

**Stage 5 passes** (outputs match golden in RTL; cycles, CPI and speedup recorded).
