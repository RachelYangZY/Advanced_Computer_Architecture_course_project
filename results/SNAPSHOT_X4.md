# Snapshot: results through X4 (fallback for the final presentation)

Frozen on 2026-12-15. If later work (whole-model simulation with memory, pipelining) does not work out, this is a complete
measurement -> proposal -> implementation -> evaluation story with real RTL and synthesis numbers. Git tag: `snapshot-x4`
(main repo); fork branches `stage3-xrequant`, `stage8-ldpi` (X3), `x4-ldpi-fwd` (X4, current).

## Version chain (full DeiT-Tiny, Spike instruction counts, all bit-exact, top-1 960/1000 = golden)
| Version | Contents | Instr (M) | Step instr speedup | Step cycle speedup (Stage 6 model) |
|---|---|---:|---|---|
| B0 | reference kernels | 12,705 | 1.00x | 1.00x |
| B1 | optimized scalar GEMM | 6,585 | 1.93x | 2.31x to 2.36x |
| X1MAC | + xqmac8 | 1,846 | 3.57x | 3.25x to 3.55x |
| X1 | + xrequant | 1,696 | 1.09x | 1.07x to 1.08x |
| B2 | + elementwise fast path | 1,293 | 1.31x | 1.29x to 1.34x |
| X3 | + ldpi | 1,159 | 1.12x | up to 1.12x (estimate) |
| X4 | + ldpi pointer forwarding | 1,159 | 1.00x | chained ldpi 601 -> 202 cycles |
Cumulative B0 -> B2: cycles 10.7x to 11.6x (estimate); B0 -> X4 about 12x to 13x (estimate, X3 step is an instruction ratio).

## RTL evidence (VCS, rv64imc)
| Result | Value | File |
|---|---|---|
| xqmac8 unit test | 22,129 cases, 0 mismatches; 1 cycle, no stall | results/rtl/stage2.md |
| FC1 tile (8x192x8 of block 0 FC1), B1 -> X1 | 49,192 -> 6,718 cycles (7.32x) | results/rtl/stage5.md |
| ldpi directed test | all counters 0; 200 chained ldpi: X3 601 cycles, X4 202 cycles (ld+addi: 402) | results/rtl/stage8.md |
| X3/X4 tile at -O2 | 6,656 cycles vs X1 6,718 (1.009x); 61 instr saved | results/rtl/stage8.md |

## Synthesis (Design Compiler, SAED32, core only, flattened MAXOPT=1)
| Item | Area (um^2) | Share | Timing |
|---|---|---|---|
| xqmac8 (hierarchical) | 4,785 | +3.3% | 500 MHz met |
| xrequant (hierarchical) | 17,158 | +11.1% (10.4% of xq core) | no clear change; 600 MHz short by 0.01 ns |
| xqmac8 + xrequant, flattened | +30,000 at 500 MHz | +16% to +22% | base ~573 MHz, xq ~596 MHz (noise) |
| ldpi + forwarding (X4 vs X1, 550 MHz) | +8,774 (164,747 -> 173,521) | +5.3% | slack -2.5 ps (about 549 MHz) |

## Value per area (estimates)
xqmac8 about 3.3x for +3.3%; xrequant about 1.08x for +11.1% (below 1 per area); ldpi up to 1.1x for +5.3%.

## Known limits (state them in the report)
- No whole-model RTL cycles; model-level cycles are an estimate from Spike instruction counts and tile CPIs.
- Memory is ideal (no caches, single-cycle IROM/DTIM); no memory-stall effect measured.
- Fmax from single runs, within noise; X3 alone was never synthesized.
- X4 benefit only shows in single-stream loops, which the software does not use yet (planned B4).
- Stage 1-4 regression on the X4 branch not yet run.

## Where everything lives
results/design_space.md, results/bottlenecks.md, results/model/profile.md, results/rtl/stage{0..8}.md, results/accuracy.md,
docs/EXT_POSTINC.md, rtl/patches/*.patch (stage8-ldpi.patch and x4-ldpi-fwd.patch are cumulative against cvw main).
