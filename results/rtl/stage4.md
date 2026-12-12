# Stage 4: one GEMM tile (DeiT-Tiny FC1 tile, 8 rows x 192 inner x 8 columns = 12,288 MACs)

Test program: `src/rtl_tests/stage4_tile.c`. It runs the plain reference loop (B0) and then the optimized kernel from
`src/gen/gemm_core.h` (the same kernel the generated model uses: 2 rows x 4 channels register blocking) on the same tile,
checks both against the golden result and prints `mcycle` and `minstret` for each run.
Built with `scripts/rtl/build_wally_prog.sh` at `-O2`, `-march=rv64imc_zicsr -mabi=lp64`; B1 with no extra flag,
X1MAC with `EXTRA_CFLAGS=-DGEMM_XQMAC8`. Files for the server: `build/wally_progs_imc/stage4_tile_b1*`, `stage4_tile_x1mac*`.
This tile covers the dot-product core only (no requantization), so it compares B0, B1 and X1MAC, not X1.

## Spike (instruction counts; on Spike mcycle == minstret)
| Kernel | Instructions | vs B0 | vs B1 |
|---|---|---|---|
| B0 reference loop | 86,610 | 1.00x | |
| B1 scalar, 2x4 blocking | 44,895 | 1.93x | 1.00x |
| X1MAC (`xqmac8`) | 5,139 | 16.9x | 8.7x |

All three outputs match the golden tile (`ok=1`, `PASS`).

## RTL (VCS, `rv64imc`, ws24, Stage 3 core: both custom instructions present)
Printed output (both programs print `ok=1`):
```
B0 ok=1 cycles=111331 instret=86610
OPT(B1) ok=1 cycles=46456 instret=44895
B0 ok=1 cycles=111331 instret=86610
OPT(X1MAC) ok=1 cycles=5356 instret=5139
```
`instret` equals the Spike count in every case.

| Kernel | Cycles | Instructions | CPI | Cycle speedup vs B0 | vs B1 |
|---|---|---|---|---|---|
| B0 reference loop | 111,331 | 86,610 | 1.285 | 1.00x | |
| B1 scalar, 2x4 blocking | 46,456 | 44,895 | 1.035 | 2.40x | 1.00x |
| X1MAC (`xqmac8`) | 5,356 | 5,139 | 1.042 | 20.8x | 8.67x |

- Cycle speedup B1 to X1MAC (8.67x) is almost the same as the instruction ratio (8.74x): the instruction-count result
  from Spike carries over to cycles on this core, for this tile.
- Extra cycles over instructions (cycles - instret) and where they come from (Stage 0 timing rules):
  - B0: 24,721. The inner loop has 12,288 iterations (one per MAC): one taken backward branch per iteration (static
    predictor, 1 cycle) plus a `mul` followed by a dependent `add` (1 stall) = 24,576, leaving 145 for the outer loops.
  - B1: 1,561. The inner loop runs 4 row pairs x 2 column groups x 192 = 1,536 iterations, one branch penalty each; the
    register blocking schedules the multiplies so their stalls are hidden. 25 cycles unexplained.
  - X1MAC: 217. The inner loop runs 8 x 24 = 192 iterations (192 branch penalties); `xqmac8` has no stall on dependent
    use (Stage 2). 25 cycles unexplained (the same number as B1, probably fixed loop and call overhead; not checked).
- Scope: dot-product core only (no `xrequant`), one 8 x 192 x 8 tile, no caches (IROM/DTIM), counters read around the
  kernel only. Numbers are for this tile; other shapes (and the requantization step) are Stage 5.

**Stage 4 passes** (output matches golden; cycles, CPI and speedup recorded).
