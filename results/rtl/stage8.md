# Stage 8 (X3): ldpi pre-increment load, RTL results

Fork branch `stage8-ldpi` (patch: `rtl/patches/stage8-ldpi.patch`), config `rv64imc` (`LDPI_SUPPORTED = 1`), VCS on ws24.
Run recipe: `docs/RTL_STATUS.md` (compile into `wkdir/rv64imc_stage8`, run with `+ElfFile=`).

## Directed test `src/rtl_tests/stage8_ldpi.c`: PASS
```
imm_fail=0 walk_fail=0 ptr_fail=0 use_fail=0 gemm_fail=0
LDPI_X200 cycles=601  LD_ADDI_X200 cycles=402 (400 instr)  LDPI_ADD_X200 cycles=603 (400 instr)
PASS
```
Immediates, streaming walk, pointer reuse at distance 1 to 4, load-use and the 6-stream GEMM-style loop with `xqmac8` are all correct.

### Timing finding: back-to-back `ldpi` on the same pointer costs 3 cycles each
- Spike predicted 202 cycles for 200 `ldpi` (1 per instruction). RTL gives 601: **3 cycles per `ldpi`**, worse than `ld` + `addi` (2 cycles for the pair).
- Cause: the current design does not forward the new pointer. `PtrStallD` stalls Decode for 2 cycles while the previous `ldpi` is in Execute or Memory and the next instruction reads the same `rs1`.
- It does not hurt the GEMM loop, where six different pointers are used and the same pointer is reused six instructions later. It does hurt single-stream loops (leftover channels, softmax, elementwise loops, any `p += 8` walk).
- Fix (next hardware version): forward the pointer (`IFResultM`, then `IFResultW`) into Execute using an `Rs1M`/`Rs1W` match with the `ldpi` flag, and drop `PtrStallD`. The pointer is ready at the end of Execute, so a chained `ldpi` would then take 1 cycle. Cost: two extra forwarding conditions on the operand muxes (timing check needed).

## X4 (`x4-ldpi-fwd`): pointer forwarding, RTL results (VCS, `rv64imc`)
`stage8_ldpi`: PASS, all counters 0 (including test 3b: pointer as second operand, in both operands, with the loaded value, and a chained pair).
```
LDPI_X200 cycles=202   LD_ADDI_X200 cycles=402 (400 instr)   LDPI_ADD_X200 cycles=602 (400 instr)
```
- 200 chained `ldpi`: 601 (X3) -> 202 cycles (X4), 1 cycle each; 2.0x faster than `ld` + `addi` (402).
- `LDPI_ADD` is unchanged (about 3 cycles per pair): the add uses the loaded value, a normal 1-cycle load-use stall, the same as `ld`.

## FC tile `stage5_fc.c` at -O2 (`-DGEMM_XQMAC8 -DUSE_XREQUANT -DGEMM_LDPI`): PASS (`acc_ok=1 out_ok=1`)
| Config | GEMM cycles | GEMM instr | REQ cycles | REQ instr | Total cycles | vs X1 |
|---|---|---|---|---|---|---|
| X1 (Stage 5) | 5,303 | 5,086 | 1,415 | 941 | 6,718 | 1.00x |
| X3/X4 (this run, X4 RTL) | 5,242 | 5,025 | 1,414 | 940 | 6,656 | 1.009x |

- Saves 61 instructions and 61 cycles (no CPI penalty). The gain is small: this tile has fixed K = 192 and its loop is already 24 instructions,
  while the full-model loop (runtime K) is 31 instructions; the full model shows 1.12x on Spike (B2 1,292.7 M -> X3 1,159.4 M instr).
- The GEMM loop uses six different pointers, so X3 and X4 give the same tile result; X4 only matters for single-stream loops.
- An earlier run of this tile built at `-O` (5,152 / 1,386 cycles) is not comparable with X1 and is discarded.
- Area and Fmax of the second write port and the forwarding are not measured yet.

## Synthesis (Design Compiler, SAED32, flattened MAXOPT=1, 550 MHz target = 1.818 ns, `wallypipelinedcore`)
Configs `rv64imc_syn_x1` (xqmac8 + xrequant, `LDPI_SUPPORTED = 0`) and `rv64imc_syn_x4` (same plus ldpi with forwarding, `LDPI_SUPPORTED = 1`); everything else identical.
| Config | Total cell area (um^2) | Critical path (ns) | Slack (ns) | TNS (ns) |
|---|---|---|---|---|
| X1 | 164,746.8 | 1.7887 | 0.000000 (met) | 0 |
| X4 | 173,520.9 | 1.7907 | -0.002488 | -0.0256 |
| difference | +8,774.1 (+5.3%) | +0.002 | | |

- Area cost of ldpi (second register-file write port with its 64-bit write-data path, the extra pipeline bits, forwarding and decode): +8.8k um^2, +5.3% of the core.
  For comparison xrequant costs about 17.2k um^2 (about 10.4% of the core).
- Timing: the critical path is 2 ps longer; X4 misses 550 MHz by 2.5 ps (achievable about 549 MHz, within the run-to-run noise seen in Stage 7). The forwarding change did not create a new long path at this target.
- One target frequency only. Run 500 and 600 MHz to separate noise from a real Fmax change before quoting a clock difference.
- Estimated benefit: instructions on the full model B2 -> X3 = 1.115x (1,292.7 M -> 1,159.4 M), no CPI penalty on the tile, so about 1.10x to 1.12x in cycles (an estimate, not an RTL run of the whole model).
  That is roughly 1.1x for 5.3% area, a better return than xrequant (about 1.09x for 10.4%).

## Open items
1. Synthesis at 500 and 600 MHz for both configs (Fmax noise check).
2. Regression of Stage 1 to 4 tests on this branch.
3. Software that uses `ldpi` in single-stream loops (leftover channels, elementwise, softmax) so X4's forwarding pays off at model level.