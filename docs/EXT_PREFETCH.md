# Extension X9: multi-stream next-line D-cache prefetch

Status: **RTL complete and verified on fork branch `x9-dstream` (`4d48ffa`).** Non-blocking prefetch (the CPU keeps running during a fill) is bit-exact on `stage9_xacc`, head_b8 and blk_b8, with the testbench checkers (`+define+X9CHECK`) reporting nothing. Whole-model estimate **744.3 M cycles**, the new peak, but only 0.7% better than B8 (749.6 M). See `docs/REALISTIC_MEMORY.md` §3.11.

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

Parameters: `DSTREAM_SUPPORTED` (1 in `rv64imc_mem`, `rv64imc_syn_x9`), `DSTREAM_STREAMS=8`.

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

Blocking cuts misses but the pipe waits for every prefetch fill, including useless ones, so stalls rise. Non-blocking hides part of the latency (stalls −4%). Most of the miss reduction does not turn into saved cycles: the 8-beat fill (about 37 cycles) takes longer than the loop takes to reach line L+1, so the demand load usually waits on the in-flight prefetch instead of a fresh miss.

Synthesis (`rv64imc_syn_x9`, SAED32, 550 MHz, no caches): area **180,773 um²** (same as X7 within rounding), critical path **1.788 ns**, slack ~0. Reports: `results/rtl/synth/qor_x9.rep`. Synthesized from the blocking version; fix 7 only changes the cache's address-select terms.

## Residual
- Uncached loads/stores issued while a prefetch is fetching are not held back (`SuppressBusStallForPrefetch` only checks cacheable requests). B8 never does this, but it should be fixed before general use.
- To gain more: prefetch further ahead (L+2…), or let demand hits proceed during a fill.
