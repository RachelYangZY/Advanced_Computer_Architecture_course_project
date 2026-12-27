# Hardware cost with both L1 caches and SAED32 SRAM

Use this comparison for the [final report](report/main.pdf). [VCS](REALISTIC_MEMORY.md) measures cycles. **Design Compiler estimates area and clock period** for a separate synthesis configuration; it never executes the model. The original 550 MHz figure was a timing target, not a universal measured frequency.

## Matched cache-enabled builds

Synopsys DC X-2025.06, topographical, `wallypipelinedcore` in its synthesis wrapper, SAED32 RVT and SRAM at TT 1.05 V, 25 °C. `TECH=saed32psyn FREQ=550 MAXOPT=0 AUTOUNGROUP=0 USESRAM=1`. `compile_ultra` still optimizes logic; the extra flattening and register retiming are disabled. Both 16 KiB, four-way, 64-byte-line L1s and the bus interface are present. The external RAM, testbench and full SoC are not synthesized.

| Report tag | Cell area (µm²) | Non-macro (µm²) | Data path (ns) | Slack (ns) | Estimated MHz |
|---|---:|---:|---:|---:|---:|
| `base_cache_nopt` | 2,652,238 | 241,717 | 2.259513 | −0.468912 | 437.2 |
| `x7_cache_nopt` | 2,693,925 | 283,403 | 2.414760 | −0.634473 | 407.7 |
| `x9_cache_nopt` | 2,700,298 | 289,776 | 2.361074 | −0.569327 | 418.8 |
| `x10_cache_nopt` | 2,701,938 | 291,416 | 2.759482 | −0.964772 | 359.3 |

[Reports](../results/rtl/synth/campaign/) use `qor_<tag>.rep` for `Cell Area`, `Critical Path Length` and `Critical Path Slack`, `area_<tag>.rep` for the component hierarchy, `timing_<tag>.rep` for the limiting path and `fmax_<tag>.rep` for edge-specific periods. Cell area is not routed die area. Negative slack means timing **failed at 550 MHz**, not that the feature failed to synthesize. Take the largest required period over all four edge combinations. E.g. X7 rise-to-rise: 1.818182 − (−0.634473) = 2.452655 ns → 407.7 MHz. The data-path delay alone excludes timing requirements such as setup.

- **Base → X7:** +41,686 µm², 1.57% total or 17.25% excluding SRAM. The delta includes all earlier hardware, not just accumulators.
- **X7 → X9:** +6,373 µm² (0.24% total, 2.25% non-macro). The Dec 28 clean run on `4d48ffa` confirms 528 macros and an [eight-stream `dstream` instance](../results/rtl/synth/campaign/area_x9_cache_nopt.rep) of 8,584 µm². That local figure differs from the net delta because other logic also remaps. The [critical path](../results/rtl/synth/campaign/timing_x9_cache_nopt.rep) runs from fetch spill state through hazard logic to an I-cache tag register, **not** the D-cache prefetcher. The 418.8 MHz result cannot be attributed to prefetching increasing clock speed.
- **X7 → X10:** +8,013 µm², 0.30% total or 2.83% excluding SRAM. Frequency falls 11.9%. The [X10 timing report](../results/rtl/synth/campaign/timing_x10_cache_nopt.rep) runs from IFU spill state through `NextWordSameLineF`, `dual.dualissue`, `DualIssueD` and `PCNextF` to an I-cache tag output register. Base and X7 have the same endpoint family, without the pair decision. The [aligned tile control](EXT_DUAL_ISSUE.md) saves cycles compared with its identical binary on X7 but still loses against stock X7.
- **Time projection:** the B8 cycle estimate on X7 is 749,609,856 vs 15,826,915,199 for B0 on the X4-compatible core. Pairing these estimates with X7 and base clocks gives `(15,826,915,199 / 749,609,856) × (407.7 / 437.2) = 19.69×`. Divide by the cell area ratio for **19.38× per area**. This assumes base-like B0 cycles and fixed memory latency in cycles; it is not post-layout performance.

## What was mapped

Both caches use [data wrappers](../scripts/synth/ram1p1rwbe_64x128.sv) and [tag wrappers](../scripts/synth/ram1p1rwbe_64x44.sv). Each cache has 64 sets. Four ways × four slices × two caches gives 32 data arrays of 64 × 128 bits. Sixteen byte banks per slice implement masked stores using single-port full-word SRAMs. The two caches share the same wrapper design.

- Data: 32 × 16 = 512 `SRAM1RW64x8` macros.
- Tags: each of eight 64 × 44 arrays uses one `SRAM1RW64x32`, one `SRAM1RW64x8` and four synchronous standard-cell bits per set.
- Total: **528** macros, 2,410,521.54 µm². Confirm the SRAM library and macro count in `area`, not just the generic QoR cell count. The remaining cell area includes registers, cache control, datapaths and buffers. Behavioral simulation of cache arrays is not gate-level validation of the SRAM wrappers.

## Controls, exclusions and provenance

| Separate control | Cell area (µm²) | Slack (ns) | MHz | Interpretation |
|---|---:|---:|---:|---|
| `base_nopt` | 137,768 | −0.070047 | 529.6 | No L1, hierarchical, successful Dec 28 retry |
| `x7_nopt` | 173,906 | −0.148346 | 508.5 | No L1, hierarchical |
| `x7_cache_opt` | 2,696,872 | +0.000001 | 550.0 | Both caches, flatten and retime enabled |

Dec 25 base, X7 and X10 cache runs used CV-Wally `0e2a575`. The first no-cache base attempt lacked course parameters. Only the successful retry is reported. The cached optimized X7 meets the requested constraint; it is not a measured absolute upper bound. Do not compare it with hierarchical X10 to isolate the cost of dual issue.

The original cache-off X9 omitted the prefetcher; cache-off X10 tied the issue gate low. Neither is an active-feature measurement. The first Dec 28 attempts to synthesize cached X9 mixed the X10 checkout and X9 source files. Invalid `DSTREAM_SUPPORTED`/`NEXTWORD` elaboration and unresolved references disqualify those results. The clean X9 branch is `4d48ffa`, not an overlay on X10.

The archived campaign used the course setup. The legacy flow emitted `OPT-1406` for a wire-load command unsupported in topographical mode and could issue `UID-109` when trying to inspect a flattened hierarchy. Neither diagnostic proves an SRAM link. The supplied script avoids both commands in the affected modes and checks the mapping explicitly. A successful area report is not timing, design-rule or physical sign-off. The hierarchical cached base/X7/X9/X10 reports list 112/149/121/201 nets with violations, respectively; optimized X7 still has 292 despite meeting setup.

X9 would need 404.8 MHz to break even on execution time against X7 at 407.7 MHz. Using the measured estimates, `(749609856 / 744346665) × (418.8 / 407.7) = 1.0345×` in time and **1.0320×** after total area normalization. At a common clock, the latter ratio is just **1.0047×**. The latter comparison removes the effect of unrelated fetch-path variation; neither addresses the uncached-access limitation or unmeasured traffic.

## Reproduce

From the project root, `python3 -B tools/analysis/check_submission.py` checks the archived comparisons. `python3 -B scripts/synth/test_campaign.py` tests configuration generation and rejection of invalid reports. For new runs, see the [tool and PDK prerequisites](../scripts/synth/README.md). The course `.synopsys_dc.setup` and libraries are not redistributable inputs.

```bash
export SAED32=/path/to/SAED32_EDK
repo=/path/to/local/cvw-fork
setup=/path/to/course/.synopsys_dc.setup
bash scripts/synth/cache.sh x9 "$repo" "$setup" 0   # prepare and dry-run only
for core in base x7 x9 x10; do
  bash scripts/synth/cache.sh "$core" "$repo" "$setup" 0 --run || break
done
# Optional, separate control:
bash scripts/synth/cache.sh x7 "$repo" "$setup" 1 --run
```

Each invocation uses an isolated revision and prints the retained workspace. Check `plan.txt`, `make.log`, both `CACHE_CHECK PASS` messages and `cvw/synthDC/runs/rv64imc_syn_<core>_cache_opt<0|1>/reports/`. Do not overwrite archived measurements with runs from a different corner, target, hierarchy policy or memory configuration.
