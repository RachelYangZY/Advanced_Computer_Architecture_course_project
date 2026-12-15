# RTL status and workflow (reconstructed Nov 28, 2026)

Rebuilt from git history, `results/rtl/*.md`, `rtl/patches/*`, the PowerShell history and the course EDA tutorial
after an earlier chat was lost. Statements marked (unchecked) were not verified.

## Where things live
| What | Where |
|---|---|
| Main repo (software, Spike, kernels, RTL patches, results) | `RachelYangZY/Advanced_Computer_Architecture_course_project` (local copy on this PC; 7 commits unpushed at the time of writing) |
| CV-Wally fork | `github.com/RachelYangZY/cvw`: branches `main`, `rv64imc-config`, `stage1-decode`, `stage2-xqmac8`, `stage3-xrequant` |
| Same RTL as patch files | `rtl/patches/stage{1,2,3}-*.patch` (copy inside the main repo) |
| Unit testbenches and vectors | `rtl/tb/*.sv`, `rtl/vectors/*.hex` (vectors generated from the C oracles by `tests/gen_*_vectors.c`) |
| In-core RTL tests | `src/rtl_tests/*.c` (count_test, mul_latency, stage1_decode, stage2_xqmac8, stage3_xrequant) |
| Remote simulation workspace | NTHU EE workstation `ws24`, user `ee645519`, reached through jump host `bigbird.ee.nthu.edu.tw:11922`; `~/cvw` (fork checkout), `~/xq_tb` (unit testbenches) |
| EDA flow docs and scripts | `C:\Users\ryang\Downloads\AdvancedCompArch_scripts\scripts` (course-provided: VCS, Design Compiler, RTL Architect, SAED32 setups) |

## Per-program workflow (what the history shows)
1. Write the C program in `src/rtl_tests/`.
2. In WSL: `scripts/rtl/build_wally_prog.sh <src.c> <outdir> <march> <mabi>` (uses CV-Wally's `crt.S`, `test.ld`, `syscalls.c`).
   It produces `<name>`, `.memfile`, `.objdump`, `.objdump.addr`, `.objdump.lab`. rv64gc programs go to `build/wally_progs`,
   rv64imc programs (`-march=rv64imc_zicsr -mabi=lp64`) to `build/wally_progs_imc`. The server has no RISC-V toolchain, so programs are built locally.
3. `scp -o ProxyJump=ee645519@bigbird.ee.nthu.edu.tw:11922 <files> ee645519@ws24:~/cvw/examples/C/{hello|imc}/`.
4. On ws24, in `~/cvw`: `python3 sim/vcs/run_vcs compile <config> <name>` once, then `run_vcs run <config> <name> ...` (see the EDA tutorial, section 2).
   Config is `rv64imc` or `rv64gc`.
   **Exact commands that work (used for Stage 4)**: compile into a per-stage work dir, then run with an explicit ELF.
   The program output goes to the UART log file, not the terminal. `run_vcs run <config> <name>` without `--args` fails with "No ELF files to run".
   ```
   export WALLY=~/cvw
   python3 $WALLY/sim/vcs/run_vcs compile rv64imc stage4_tile_b1 --wkdir $WALLY/sim/vcs/wkdir/rv64imc_stage4
   $WALLY/sim/vcs/run_vcs run rv64imc stage4_tile_b1 --wkdir $WALLY/sim/vcs/wkdir/rv64imc_stage4 --args "+ElfFile=$WALLY/examples/C/imc/stage4_tile_b1 +UART_LOG=1 +UART_LOG_FILE=$WALLY/examples/C/imc/uart_b1.log"
   cat $WALLY/examples/C/imc/uart_b1.log
   ```
   Use a new `--wkdir` per RTL branch (the compile bakes in the RTL), for example `rv64imc_stage8`.
5. Unit testbenches: copy `*_tb.sv` and `*_vectors.hex` to `~/xq_tb` and, in that folder on ws24, run for example (xrequant):
   `vcs -sverilog -full64 ~/cvw/src/generic/flop/flopenrc.sv ~/cvw/src/mdu/xrequant.sv xrequant_tb.sv -o simv_rq`
   then `./simv_rq +VEC=xrequant_vectors.hex`. The xqmac8 one is analogous (its source is `src/ieu/xqmac8.sv`; exact file list (unchecked)).
6. Copy the printed results into `results/rtl/stageN.md`, commit and push.

RTL changes: edit the fork on a stage branch, `git diff` against main into `rtl/patches/`, and record the commit hash in the results file.

## Stage results
| Stage | Result | Key numbers |
|---|---|---|
| 0 baseline | done | rv64gc Hello Wally OK; about 6,000 simulated cycles/s (VCS); counters match Spike instret; `mul` result usable 1 cycle late, independent muls 1/cycle |
| 0 `rv64imc` config | done | derived from `rv32imc` by `scripts/rtl/make_rv64imc_config.sh`; static branch predictor, so each taken loop branch costs 1 extra cycle (2-instr loop: 3 cycles, rv64gc: 2) |
| 1 decode only | pass | custom-0 `0x0b`, funct7 `0x2b`, funct3 0/1 decode and write `rd`; others trap (mcause 2); switch `XQMAC8_SUPPORTED` |
| 2 `xqmac8` | pass | unit TB 22,129 cases 0 mismatches; in-core 2000 random + forwarding tests; 1 cycle per instruction, no stall on dependent use (single-cycle in Execute) |
| 3 `xrequant` | pass | unit TB 35,920 cases 0 mismatches; in-core tests pass; Execute/Memory split in the MDU, independent 1 cycle, dependent chain 2 cycles, like `mul` |

Spec change made in between (commit `d7141ab`): `xrequant` lost its operand traps and mode 0; the pilot tile workloads and goldens were moved to
TFLite mode 1 (details in `DESIGN.md`, not re-read here).

## Remaining work
- Stage 4: one GEMM tile on B1 vs X1 in RTL (workloads `src/workloads/deit_*`, scripts `scripts/run/run_deit_*`; the tile workloads were migrated in `d7141ab`, a build and run on rv64imc is not recorded).
- Stage 5: one full FC op with `xrequant` in the loop.
- Stage 6: whole-model cycle estimate from Spike instruction counts and RTL cycles per instruction type.
- Stage 7: synthesis of baseline vs modified core (Design Compiler or RTL Architect, SAED32).
- Housekeeping: push the 7 local commits; refresh `README.md`/`EXPERIMENTS.md` numbers; decide about uncommitted `docs/presentation/*` and `mt_*.png`.
- Open: the Xqmac extension tests in the requirements ("directed and randomized verification") are covered for the datapath by the unit testbenches; the final report should say so.
