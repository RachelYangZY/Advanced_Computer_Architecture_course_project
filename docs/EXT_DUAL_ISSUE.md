# Extension X10: limited dual-issue (`ldpi` ∥ `xqmacc`)

**Result:** enabling pairing saved 200 cycles in a 200-iteration independent loop (1,605 → 1,405, **1.14×**). The dependent loop was unchanged. The aligned `-O2` GEMM schedule improves from 3,998 to 3,354 cycles on X10, but stock X7 takes just 3,199. **No X10 whole-model run or one-block estimate was performed.**

Fork `x10-dual-issue` (`0e2a575`) builds on `x7-xacc`, without X9 prefetch. After B8, the 26-instruction accumulator loop accounts for 47% of instructions in the stem + first block ([analysis](REALISTIC_MEMORY.md#310-bottleneck-analysis-after-b8)). Eight loads per 16 MAC instructions motivate pairing without adding a second D$ port.

## Goal (v1)
In one cycle, when safe, issue **two** instructions in program order:
- **Slot 0:** `ldpi` only (Decode)
- **Slot 1:** `xqmacc`

Otherwise fall back to single-issue. No second D$ port, no `ld`∥`ld`, no out-of-order. ISA unchanged.

Ideal software shape: MAC on **previous** operands while loading the **next** word (same as today's dataflow, scheduled so the independent pair is adjacent).

## Pairing rules (v1) — tests are written against these
A pair `(I0, I1)` is eligible only under the following conditions; otherwise the pipeline follows its normal single-issue, stall or flush path.

1. **Opcodes:** `I0` = `ldpi`; `I1` = `xqmacc` in Fetch. Ordinary `ld`, stores and ALU instructions cannot pair.
2. **In-order:** `I1` is the instruction immediately after `I0` in the fetch stream (no skip).
3. **No RAW into `I1` from `I0`:** `xqmacc`'s `rs1` and `rs2` are not `I0.rd`. (`ldpi` also writes `rs1`; that pointer must not be an `xqmacc` source this cycle — normally true if MAC uses old data regs.)
4. **No write conflict:** `xqmacc` updates an internal accumulator, leaving both XRF writes (rd + pointer) to `ldpi`.
5. **Structural:** only one memory op in the pair. Existing pipeline interlocks still apply.
6. **Control:** neither instruction is a branch/jump/CSR/system/`fence`; `I0` not in a delay/shadow that is being flushed.
7. **Fetch (v1 simplicity):** both instructions are 32-bit (no RVC in the pair), the `xqmacc` is **4-byte aligned** (`PC[1]==0`), the next word after the pair is also 32-bit and in the same I$ line, and the I$ peek is a hit. Otherwise single-issue.
8. **Exceptions:** if `I0` will trap (or is flushed), `I1` must not update accumulators or memory. Precise: commit `I0` then `I1`, or neither when flushed mid-pair.

**Non-goals for v1:** dual-issue of two `xqmacc`, `xqmrd` in either slot, stores in a pair, compressed-only pairs, hits-under-miss beyond today's D$.

## Tests and evidence

### T0. Scope
`DUAL_ISSUE_SUPPORTED` selects pairing in the fork. Spike remains a single-issue functional reference for the unchanged ISA; the same binary need not retire fewer instructions to run in fewer cycles. Only the RTL tests below measure cycle effects. Test-plan entries are not assertions of coverage.

### T1. Functional correctness — directed RTL (`stage10_dual.c`)
`src/rtl_tests/stage10_dual.c` uses hand-scheduled `PAIR_INDEP` / `PAIR_DEP` with `.option norvc`.
Both `results/rtl/runs/stage10_t3_{off,on}.log` runs passed all six checks: independent, dependent,
burst, odd leftover, branch squash (accumulator only) and streaming dot product. The full tile check
is separate (`stage9_dual.c`, T3.4). The original plan below also lists cases not established by these logs.

| ID | Case | What to check | Pass criteria |
|---|---|---|---|
| T1.1 | **Independent pair** | `ldpi` into `v_next`; `xqmacc` using `v_prev,u_prev` | Accumulator and loaded value match C reference; pointer advanced |
| T1.2 | **Dependent pair must NOT dual-issue (or must stall correctly)** | `ldpi v,8(p); xqmacc a,v,u` (MAC needs this load) | Bit-exact vs reference; no use of stale `v`. Cycle count ≥ single-issue dependent path (see T3.2) |
| T1.3 | **Pointer hazard** | `ldpi` updates `p`; next `xqmacc` must not read `p` as rs1/rs2 | If illegal pair attempted, single-issue or stall; result correct |
| T1.4 | **Burst** | 64-word stream with primed operands and a separate second load | Final accumulated dot matches reference |
| T1.5 | **Unpaired leftovers** | Odd-length stream: final lone `ldpi` or lone `xqmacc` | Correct; no spurious MAC or load |
| T1.6 | **`xqmrd` / `xrequant` / `mul` nearby** | Pair, then `xqmrd`; `xrequant` between pairs | Clear-on-read and mul stalls behave as X7 |
| T1.7 | **Branch squash** | Taken branch with `ldpi; xqmacc` in the shadow | Acc unchanged; pointer not checked |
| T1.8 | **Load-use after pair** | Consumer of `ldpi.rd` at distance 1 after a paired issue | Stall/forward as today's load-use; value correct |
| T1.9 | **D$ miss under pair** | Force miss on the `ldpi` of a pair (cold line) | Fill completes; MAC either waits appropriately or was independent and already done — **acc and mem bit-exact** |
| T1.10 | **GEMM tile** | `gemm_nt_4rows` (or dual-issue-scheduled variant) vs C reference | `gemm_fail=0` like stage9 |
| T1.11 | **Regression: stage9 suite** | Run existing `stage9_xacc` binary on X10 core | All fail counts 0 (dual-issue must not break single-issue semantics) |
| T1.12 | **Regression: stage8_ldpi** | Existing ldpi directed tests | PASS |

**Harness:** `rv64imc_mem` + `XACC` + `LDPI` + `DUAL_ISSUE`; same `tohost` / `RESULT` conventions as other rtl_tests.

### T2. Random / fuzz (proposed; no pair-fuzz result)
| ID | Case | Pass criteria |
|---|---|---|
| T2.1 | Random legal sequences of `ldpi`/`ld`/`xqmacc`/`xqmrd`/`addiw` with known reg sets | Acc + XRF + memory match a single-issue functional model after each op (or at end) |
| T2.2 | Random injection of **dependent** pairs | Never wrong result (pairing suppressed or stalled) |
| T2.3 | Seeds: ≥3 seeds × ≥10k ops (scale like `verify_ldpi.sh`) | 0 mismatches |

Functional model: existing Spike X7/X4 ISA (single-issue) is the golden **architectural** state. Dual-issue is a microarch optimization.

### T3. Performance / dual-issue effectiveness (RTL)

**T3.1–2: same hand-scheduled program, warm pass, 200 iterations.** `stage10_dual.c` aligns the
assembly to 64 bytes, disables compressed instructions and repeatedly loads the same word. The 32-bit
nop following the pair satisfies the fetch rule. `mcycle` measures the entire loop, not an isolated pair.

| Loop | Dual off (cycles) | Dual on (cycles) | Cycle speedup | `xqmacc`/cycle, off → on |
|---|---:|---:|---:|---:|
| Independent `ldpi; xqmacc` | 1,605 | 1,405 | 1.14× | 0.125 → 0.142 |
| Dependent `ldpi; xqmacc` | 1,608 | 1,608 | 1.00× | 0.124 → 0.124 |
| MAC-only loop | 809 | 809 | 1.00× | 0.247 → 0.247 |

The independent loop body contains seven instructions: address setup, `ldpi`, `xqmacc`, nop, move,
decrement and branch. The 200-cycle delta is **one cycle saved per iteration**, not 200 cycles total
or 2 IPC. The old target printed by the harness ignores loop overhead. Counting body instructions only,
`7 × 200 / cycles` rises from 0.872 to 0.996 instructions/cycle. This is a throughput proxy, not a
hardware issue count. The dependent loop omits the move; compare on/off *within* each row. Its unchanged
timing is consistent with suppressing dependent pairs but does not quantify load-use stalls.

**T3.3: idealized inner trip.** For 8 loads, 16 MACs and 2 loop instructions, pairing all 8 loads
would reduce 26 single-issue slots to 18 cycles without stalls or extra instructions. No isolated inner-trip
timing was collected.

**T3.4: warm `gemm_nt_4rows`, 4×16×192.** Each tile performs 12,288 MACs, or 1,536 `xqmacc`
instructions across 96 inner iterations. The original comparison (3,199 vs 4,729) changed hardware,
schedule and compiler optimization together. In the Dec 28 controls each row uses the **same binary**
on X7 and X10. All eight runs report seven zero failure counts, `PASS` and simulator success.

| Binary (log suffix) | Eligible / adjacent | X7 cycles | X10 cycles | Saved | X10 `xqmacc`/cycle |
|---|---:|---:|---:|---:|---:|
| Stock `-O2` (`stock`) | 0/1 | 3,199 | 3,199 | 0 | 0.480 |
| Paired `-O` (`dual`) | 6/8 | 5,281 | 4,729 | 552 | 0.325 |
| Paired `-O2` (`dual_o2`) | 0/8 | 4,006 | 4,006 | 0 | 0.383 |
| Paired `-O2 -DGEMM_DUAL_ALIGN` (`align`) | 7/8 | 3,998 | 3,354 | 644 | 0.458 |

Logs: [`results/rtl/runs/control_{x7,x10}_<suffix>.log`](../results/rtl/runs/). The cache testbench
prints a RAM-size warning about unrelated regressions. Some copies also triggered timestamp warnings;
the input memory files are prebuilt, not compiled by VCS. The `.memfile` SHA-256 prefixes in row order
are `191460680bfb`, `3c5f4a3f9868`, `326f4c94dcfd`, `372fe45993da`.

`GEMM_DUAL` primes eight loads, uses two four-pair assembly blocks plus eight solo MACs per intermediate
step, rotates operands, then drains the final 16 MACs. There are 4 × (24 − 1) = 92 pairable iterations.
At `-O`, compressed followers disqualify two pairs. At `-O2`, both groups start two bytes off a word
boundary: the first candidate MAC is at `0x800001d2`. `.option norvc` fixes instruction width, not
placement. Adding `.balign 4` before each group moves that MAC to `0x800001d4`. Only one compressed
follower remains. [Disassembly analysis](../tools/analysis/x10_pairs.py) predicts 6 × 92, 0 and 7 × 92
opportunities, matching the respective cycle differences. This is not a measured issue counter.

The aligned binary saves 16.1% over itself on X7. However the schedule costs 799 cycles over stock
on X7; even 8 × 92 = 736 perfect pairings in that loop would not cover it. The measured net deficit
is 155 cycles (+4.8%). The extra schedule work is measurable; the fraction due to spills is not.

**T3.5: measurement limits.** Rates above use known MAC counts divided by elapsed cycles, a utilization
proxy for a unit capable of one `xqmacc` per cycle. These tests read `mcycle` only. The [required](project-requirements.md)
issued instructions/cycle and stall breakdown need additional instrumentation; neither a pair-fire count
nor precise pipeline stall attribution can be inferred from these timings.

### T4. Whole-model validation (not run)
The 600–670 M cycle band was a planning target only. No X10 model speedup, CPI, timing or speedup/area
is available. A follow-up would validate any rescheduled binary against full-model Spike logits, run the
already passing stock `stage9_xacc` regression, require `RESULT PASS` for `blk_b8` and `head_b8`, then compare
`block_estimate.py` estimates against the same binary on X7.

### T5. Negative / stress (proposed)
| ID | Case | Pass criteria |
|---|---|---|
| T5.1 | RVC instruction adjacent to `xqmacc` | No illegal dual-issue; correct results |
| T5.2 | Interrupt / flush mid-pair (if testable on bare metal) | Acc file matches “I0 committed, I1 not” or both not, per rule 8 |
| T5.3 | Prefetch busy (X9) + dual-issue | If X10 sits on `x9-dstream`: no livelock; stage9/head/blk still PASS |
| T5.4 | Uncached / MMIO load as I0 | Single-issue or safe stall; no MAC commit with wrong ordering |

### T6. Synthesis: matched cached X7 vs X10
**Reject the earlier cache-disabled results.** In `rv64imc_syn_x10` the missing I$ peek tied the issue
gate low. Neither `qor_x10.rep` nor `campaign/qor_x10_nopt.rep` represents an enabled pairer. The old
cache-disabled X9 build omitted the D$ prefetcher entirely. X9 is not the X10 baseline; see
[the campaign log](SYNTH_CACHE_CAMPAIGN.md) for Dec 28 X9 synthesis status.

The Dec 25 campaign used Synopsys DC with SAED32 SRAM, I$ and D$, `MAXOPT=0` (no flatten/retime)
and a 550 MHz target. Reports under `results/rtl/synth/campaign/`: `qor_{x7,x10}_cache_nopt.rep`
for cell area and timing, `fmax_{x7,x10}_cache_nopt.rep` for slack-derived frequency.
`area_x10_cache_nopt.rep` lists `ieu/c/dual.dualissue`, `DualEReg` and `MacAccEReg`. The cost below
is the whole-design delta, not just the area of that submodule.

| Metric | X7 | X10 | Δ |
|---|---:|---:|---:|
| Cell area (µm²) | 2,693,925 | 2,701,938 | +8,013 (+0.30%) |
| SRAM macros (µm²) | 2,410,522 | 2,410,522 | 0 |
| Logic ≈ cell area − macros (µm²) | 283,403 | 291,416 | +8,013 (+2.83%) |
| Leaf cells | 94,054 | 95,851 | +1,797 |
| Sequential cells | 10,251 | 10,384 | +133 |
| Critical path (ns) | 2.415 | 2.759 | +0.345 |
| Slack at 550 MHz (ns) | −0.634 | −0.965 | both miss |
| Fmax (MHz) | 407.7 | 359.3 | −48.4 (−11.9%) |
| Logic levels | 54 | 60 | +6 |

Deltas use unrounded reports. The [critical path](../results/rtl/synth/campaign/timing_x10_cache_nopt.rep)
passes through `NextWordSameLineF`, `dual.dualissue`, `DualIssueD` and `PCNextF` to the I$ tag
register. The cached base is 2,652,238 µm² at 437.2 MHz under the same settings.
The separate optimized X7 (`MAXOPT=1`, 2,696,872 µm² at 550.0 MHz) shows the effect of retiming and
flattening; it is not a matched comparison for X10. See [the full comparison](REALISTIC_MEMORY.md#22-hardware-cost-design-compiler-saed32-rvt-550-mhz-target).

#### Synth failure analysis (why early QoR was unusable)
1. **Wrong DC mode.** `synthDC/Makefile` only passed `-topographical_mode` for `tsmc28psyn`. X10/`saed32psyn` ran plain DC → empty SAED target library → `OPT-1312 No target library` / area **0** (gtech only).
2. **Missing SAED stanza in `.synopsys_dc.setup`.** Upstream setup on the fork had sky130/tsmc only. Course script (`AdvancedCompArch_scripts/scripts/.synopsys_dc.setup`) defines `saed32`/`saed32psyn` (RVT NLDM + milkyway). Restored that file on ws24.
3. **`WALLY` unset** in one nohup launch → `cp /config/...` failed immediately.
4. **Fix:** topo for `saed32psyn`, course SAED setup, `source ws_env.csh`. This fixed mapping, not the missing I$ in the old configuration.

### T7. Cost versus benefit
The matched Fmax estimates require a cycle speedup above `407.7 / 359.3 ≈ 1.135×` to break even in
time. If the T3 off/on cycles are paired with X7/X10 at those clocks, the independent loop projects
to `(1605 / 1405) × (359.3 / 407.7) ≈ 1.007×` time speedup, or about **1.004×** after dividing by the
total cell-area ratio. That is effectively break-even for this hand-scheduled loop, not a model result.
The aligned schedule alone projects to `(3998 / 3354) × (359.3 / 407.7) ≈ 1.05×` over itself on
X7. Against the best X7 tile the ratio is `(3199 / 3354) × (359.3 / 407.7) ≈ 0.84×`.
Keep `GEMM_DUAL` off by default.

## Reproduce
Follow the [build commands](REPRODUCE.md#build-in-core-tests-and-model-segments) and
[VCS `tiles` function](REPRODUCE.md#run-realistic-memory-and-x10) for all four compiled variants
and both cores. The following is an optional shortcut for the original two builds on the course workstation.
`stage9_dual.c` defines `GEMM_DUAL` itself.

```bash
ws() { bash scripts/ws/ws.sh "$@"; }
for p in stage10_dual stage9_xacc stage9_dual; do
  opt=-O
  if [[ $p == stage9_xacc ]]; then opt=-O2; fi
  OPT=$opt bash scripts/rtl/build_wally_prog.sh "src/rtl_tests/$p.c" build/wally_progs_imc rv64imc_zicsr lp64
  ws push "build/wally_progs_imc/$p"{,.memfile,.objdump.addr,.objdump.lab}
done
ws checkout x7-xacc
ws compile rv64imc_mem rv64imc_xacc_f --fast
ws run rv64imc_mem rv64imc_xacc_f stage10_dual stage10_t3_off
ws run rv64imc_mem rv64imc_xacc_f stage9_xacc xacc_stage9_xacc
# Once both finish, fetch their logs before changing the checkout.
ws fetch stage10_t3_off results/rtl/runs
ws fetch xacc_stage9_xacc results/rtl/block
ws checkout x10-dual-issue
ws compile rv64imc_mem rv64imc_mem_x10 --fast
ws run rv64imc_mem rv64imc_mem_x10 stage10_dual stage10_t3_on
ws run rv64imc_mem rv64imc_mem_x10 stage9_dual stage9_dual_x10
# Once both finish:
ws fetch stage10_t3_on results/rtl/runs
ws fetch stage9_dual_x10 results/rtl/runs
```

`ws run` is asynchronous; check `ws status` before fetching. For DC, the workstation must also have
the campaign's cached configurations, SAED libraries and SRAM wrappers. With those in place on the X10
branch, run `ws synth rv64imc_syn_x7_cache 550 synth_x7_cache_nopt 0 1` and, after completion,
`ws synth rv64imc_syn_x10_cache 550 synth_x10_cache_nopt 0 1` (`MAXOPT=0`, `USESRAM=1`).
