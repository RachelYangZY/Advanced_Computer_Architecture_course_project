# Extension X9: multi-stream next-line D-cache prefetch

**Non-blocking prefetch reduced estimated model cycles by 0.7%** (749.6 M → 744.3 M). This is a cycle comparison, not a measured wall-clock or performance/area win. On fork branch `x9-dstream` (`4d48ffa`), `stage9_xacc`, `head_b8` and `blk_b8` passed their reference checks with no `+define+X9CHECK` reports. See [realistic memory §3.11](REALISTIC_MEMORY.md#311-x9-multi-stream-next-line-d-prefetch-hardware).

Motivation: after B8, 17.4% of cycles (131 M) are D-cache miss stalls on sequential streams (§3.10).

## Why
The GEMM inner loop streams eight pointers through weight and activation rows. A miss on line L is almost always followed by a need for line L+1. Prefetching L+1 while the CPU works on L can hide fill latency if the fill does not stall the pipe and does not corrupt the shared AHB/`FetchBuffer` path.

A single next-line tracker thrashes under eight interleaved streams, so the design tracks eight independent streams.

## Behavior
- Demand **load miss** on line L → allocate a stream with next = L+1, pending.
- Demand **load hit** that matches a stream’s next → advance to L+1, pending.
- When the D$ is idle: PROBE reads the tags of one pending address; CHECK decides.
  - Present, or dirty victim: drop (no writeback for prefetch).
  - Clean miss: AHB fill + install, then **RECOVER** (re-read demand `PAdr` for one cycle before `ACCESS`).
- **Non-blocking (default):** the CPU keeps running during the prefetch (`SuppressBusStallForPrefetch`). A demand load/store that arrives mid-prefetch stalls until the prefetch ends and RECOVER re-reads its set.
- **Blocking (`75589f0`, kept for comparison):** `CacheStall` for the whole prefetch. Correct but slower than B8.

## Hardware (`x9-dstream`)
| Piece | Role |
|---|---|
| `src/cache/dstream.sv` | 8-stream table (`Valid`/`Pending`/`NextLine`); registered `IssuedLine` |
| `src/cache/cachefsm.sv` | `PREFETCH_PROBE/CHECK/FETCH/WRITE/RECOVER`; `PrefetchSelAdr` picks the SRAM read set |
| `src/cache/cache.sv` | `EffPAdr = PrefetchSel ? PrefetchAdr : PAdr` |
| `src/lsu/lsu.sv` | BusStall suppress; `CacheableForPrefetchBus`; gate `MemAccessPerformedM` / AHB Flush |
| `src/ebu/buscachefsm.sv` | `BeatCntReset` on Flush; no capture while Flush |
| `testbench/testbench.sv` | `X9CHECK` checkers (debug only, off by default) |

Parameters: `DSTREAM_SUPPORTED=1`, `DSTREAM_STREAMS=8` in the `rv64imc_mem` experiment. The enable bit alone is insufficient: D$ must be present.

### Correctness fixes that were required
1. Register prefetch address at issue (no mid-fill retarget).
2. After install go to RECOVER/ACCESS, not `ADDRESS_SETUP` (`SelFetchBuffer` would return prefetch data).
3. Force AHB cacheable mux while prefetch owns the bus.
4. Ignore `FlushStage` during prefetch FETCH/WRITE; suppress AHB Flush to match; reset beat count on Flush.
5. Do not treat idle-prefetch `BusCommitted` as `MemAccessPerformedM`.
6. One-cycle RECOVER after `PrefetchSel` drops (sync tag RAM otherwise false-hits demand).
7. **CHECK reads NextSet, not the prefetch set** (`4d48ffa`). The tag/data SRAMs answer one cycle after they are addressed. CHECK used to keep the prefetch set on the address, so a load/store that entered M during CHECK got the prefetch set's tags. When CHECK then skipped (line present or dirty victim) straight back to ACCESS, that access false-missed on a line that was resident and dirty, and the fill made a second, stale copy in another way. In blk_b8 this hit a stack line: a saved return address read back wrong, the program jumped to 0, and the watchdog fired (the old "livelock"). CHECK only needs the PROBE read, and FETCH re-reads the prefetch set before WRITE, so CHECK now reads the next instruction's set.

### Debug checkers (`+define+X9CHECK`)
Every D$/I$ line fill is compared with the RAM. Every D$ install is checked for overwriting a dirty line that was not written back, and for duplicating a line already valid in another way. Every lookup is checked for hitting two ways. Every committed cacheable load is compared with a shadow memory of committed stores. Uncached accesses during a prefetch and LSU-over-IFU arbitration events are also reported. These found fix 7 (a duplicate-line report, then a 140-cycle trace).

## Software
None. B8 binaries run unchanged.

## Results (RTL, realistic memory)
| Config | stage9 | head_b8 cycles | blk_b8 cycles | Whole-model estimate | vs B8 |
|---|---|---:|---:|---:|---:|
| B8 on X7 (`rv64imc_xacc_f`) | PASS | 3,689,053 | 79,902,351 | 749.6 M | 1.00x |
| X9 blocking (`75589f0`) | PASS | 3,763,725 | 82,239,968 | 771.1 M | 0.97x |
| X9 non-blocking (`4d48ffa`) | PASS | 3,669,610 | 79,057,294 | **744.3 M** | **1.007x** |

| One-block estimate | B8 | X9 blocking | X9 non-blocking |
|---|---:|---:|---:|
| D$ misses (dcm) | 2.66 M | 1.64 M | 1.76 M |
| D$ stall cycles (dcs) | 130.8 M | 152.3 M | 125.5 M |

Blocking reduces demand misses but makes the pipe wait for every prefetch fill, so stalls rise. Non-blocking cuts demand misses by about 34%, yet D$ stall cycles fall only 4%. The shared fill path explains why fewer misses need not translate into proportional savings: a demand access arriving during an 8-beat fill (about 37 cycles) can wait even if it eventually hits. These counters do not identify how often that happens.

### Measurement limits and hardware cost
- **Coverage proxy:** `1 − dcm_prefetch / dcm_B8` measures net demand-miss reduction. It is not a count of useful prefetched lines; eviction and timing can change the set of misses.
- **Accuracy and additional traffic:** the saved `MODEL_HPM` logs do not count issued prefetch fills, first demand uses of prefetched lines, or total bus beats. The [project requirements](project-requirements.md) call for these metrics; neither useful fills / issued fills nor extra traffic relative to B8 can be recovered from `dcm` and `dcs` alone.
- **Synthesis:** reject the cache-disabled `rv64imc_syn_x9` result (`results/rtl/synth/qor_x9.rep`): the D$ and therefore the prefetcher were **omitted**. The [clean Dec 28 cached run](SYNTH_CACHE_CAMPAIGN.md) maps 528 SRAM macros and `stream.dstream` with eight streams. X9 uses 2,700,298 µm² (+0.24% vs X7) with −0.569 ns slack at 550 MHz, or 418.8 MHz estimated. The critical path is in instruction fetch; one compile cannot show that prefetch improves frequency. The equal-clock performance/area gain is just 0.47%.

### Reproduce from local logs
`blk_b8` includes the stem and block 0. The estimator counts the stem once, block 0 twelve times and the head once. The `_x9nb` logs are the corrected non-blocking runs; the older `_x9` logs are not inputs. See [RTL setup](REALISTIC_MEMORY.md#5-reproducing) to rerun the binaries.

```bash
d=results/rtl/block
python3 tools/analysis/block_estimate.py \
  B8="$d/xacc_blk_b8.log,$d/xacc_head_b8.log" \
  blocking="$d/dstream_blk_b8_blk.log,$d/dstream_head_b8_blk.log" \
  nonblocking="$d/dstream_blk_b8_x9nb.log,$d/dstream_head_b8_x9nb.log"
```

## Residual
- Uncached loads/stores issued while a prefetch is fetching are not held back (`SuppressBusStallForPrefetch` only checks cacheable requests). B8 never does this, but it should be fixed before general use.
- To gain more: prefetch further ahead (L+2…), or let demand hits proceed during a fill.
