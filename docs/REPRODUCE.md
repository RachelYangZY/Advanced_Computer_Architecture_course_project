# Reproducing the DeiT-Tiny experiments

Run from the project root in **Bash on Linux** (reference: Ubuntu 24.04 under WSL2, Python 3.12.3). Use a path without spaces, LF line endings and `bash scripts/…` because the scripts need not be executable. Keep each section's variables in the same shell. Use a disposable clone for new runs: several wrappers replace tracked logs, tables, manifests or plots.

- **Review the submission:** [recompute the results](#saved-logs) with Python alone. No model download, image, compiler or simulator required.
- **Run software:** [generate the C model](#model-conversion) → [host checks](#host-verification) → [Spike](#spike-and-the-custom-isa). [Checkpoint export](#optional-checkpoint-export) and [ImageNet evaluation](#optional-accuracy-sweep) are independent of timing.
- **Run hardware:** [CV-Wally and VCS](#cv-wally-and-vcs). Unit and directed tests do not need ImageNet or an inference image. Block runs need the reference tensors and Spike. [Synthesis](#synthesis) is separate.

## Saved logs

Quick check (Python 3.8+, standard library only):

```bash
python3 -B tools/analysis/check_submission.py
```

This checks all 10 Spike profiles, exact golden comparisons in 22 RTL segments, arithmetic and load verification summaries, X10 paired controls and the cached DC reports. It rejects missing operations, inconsistent totals and incomplete checks. The following commands give more detail.

These commands print to stdout. The first script sums the `PROF` records, reports output checks, and breaks down dynamic instructions by operator and section. The second tests the one-block approximation against **full Spike runs**. Read its `instret` rows; Spike's `cycles` are not hardware timing.

```bash
profiles=()
for c in B0 B1 X1MAC X1 B2 X3 B5 B6 X7 B8; do
  profiles+=("$c=results/model/$c.log")
done
python3 tools/analysis/model_profile.py "${profiles[@]}"
python3 tools/analysis/block_estimate.py --validate "${profiles[@]}"
```

For RTL, `blk` covers ops `[0,60)` and `head` covers `[632,648)`. For each counter use ops 0–7 once, **ops 8–59 twelve times**, then ops 632–647 once. Do not multiply the stem by 12. The head starts with its own golden input. This is not a continuous 12-block simulation; block data and cache state can vary. For example, the B8 Spike instruction estimate is 0.373% below the full run; that does not bound RTL cycle error.

```bash
r=results/rtl/block
pairs=()
for c in b0 b1 x1 b2 x3 b5 b6; do
  pairs+=("${c^^}=$r/mem_blk_$c.log,$r/mem_head_$c.log")
done
for c in x7 b8; do
  pairs+=("${c^^}=$r/xacc_blk_$c.log,$r/xacc_head_$c.log")
done
pairs+=("X9blocking=$r/dstream_blk_b8_blk.log,$r/dstream_head_b8_blk.log"
        "X9=$r/dstream_blk_b8_x9nb.log,$r/dstream_head_b8_x9nb.log")
python3 tools/analysis/block_estimate.py "${pairs[@]}"
python3 tools/analysis/op_misses.py B8="$r/xacc_blk_b8.log" X9="$r/dstream_blk_b8_x9nb.log"
```

Expected estimated cycles: B0 **15,826,915,199**; B8 **749,609,856** (CPI 1.444); blocking X9 **771,096,761**; non-blocking X9 **744,346,665** (CPI 1.433). The successful non-blocking logs end in `_x9nb.log`, **not** `_x9.log`. Check `CHECK … mismatches=0` and `RESULT PASS` in each input log; the estimator checks coverage, not correctness. The [PC histogram summary](../results/model/instr_mix.md) and [accuracy table](../results/accuracy.md) are saved, but their raw histograms, ELFs and per-image arrays are not.

For [X10](EXT_DUAL_ISSUE.md), inspect the directed tests separately. The 200 independent pairs take 1,605 cycles with pairing off and 1,405 with it on. Dependent pairs take 1,608 cycles either way. These are warm microbenchmarks, not inference results.

```bash
grep -E '(_fail=|warm cycles:|SUCCESS!)' results/rtl/runs/stage10_t3_{off,on}.log \
  results/rtl/block/xacc_stage9_xacc.log results/rtl/runs/stage9_dual_x10.log
```

## Model conversion

**No simulator is involved here.** Start with the committed `deit_tiny_w8a8_pilot.tflite`. `model.tflite` is an upstream FP32 model; `deit_tiny_fp32.tflite` is the exported FP32 reference. `deit_tiny_w8a8_cal300.tflite` is an alternate calibration, not the default of the converter, tensor dumper or accuracy sweep.

```bash
sudo apt-get install build-essential git python3-virtualenv
bash scripts/setup/setup_host_venv.sh
source "$HOME/aca-venv/bin/activate"
m=models/deit_tiny_patch16_224
echo "d7c2cba3f8f5758e1680dda194e3471790b3b1bf64f83ce30ad7d9922089de26  $m/deit_tiny_w8a8_pilot.tflite" | sha256sum -c -
python tools/tflite2c/gen_model.py --ops 0:648 --out build/gen_target
```

The setup script installs NumPy 2.1.3, `ai-edge-litert` 2.2.0, Matplotlib 3.11.2, the `tflite` 2.18.0 schema and Pillow 12.3.0. The last command needs **no image**: it emits the static weights, graph, arena plan and host harness. Ranges are end-exclusive. See [generator details](GENERATOR.md).

### Embed a test input and golden outputs

`dump_ref_tensors.py` reads **`models/deit_tiny_patch16_224/sample.png`**, which is deliberately excluded from Git. Supply an authorized copy there for a like-for-like run (local reference SHA-256 `0ef0c3f7caa3ad4ec92dc8968f9ac0e81ede5b4805aae89648a4c7c4236768df`). For a smoke test, use any RGB PNG or create a deterministic substitute below. Different pixels can change logits, instruction counts and cache behavior. Do not compare a substitute run directly to the saved totals.

```bash
source "$HOME/aca-venv/bin/activate"
python - <<'PY'
from pathlib import Path
from PIL import Image
p = Path("models/deit_tiny_patch16_224/sample.png")
if not p.exists():
    Image.new("RGB", (224, 224), (128, 128, 128)).save(p)
PY
python tools/tflite2c/dump_ref_tensors.py build/ref
python tools/tflite2c/gen_model.py --ops 0:648 --out build/gen_target --ref build/ref
sha256sum build/ref/t0.bin build/ref/t776.bin
```

This runs the **host LiteRT interpreter** without default delegates, saves readable INT8 tensors and emits `model_io.c` with embedded inputs and expected outputs. For the original input the two hashes start with `2ff2b1b71819` and `2880683f9bf2` respectively. Re-dump explicitly after changing the image: wrappers reuse `build/ref/t0.bin` if present. `--model` changes only the generator; changing models also requires matching reference tensors, graph indices and lookup tables.

### Optional checkpoint export

Skip this if using the supplied model. The [exporter](../tools/model/export_deit_w8a8.py) constructs a timm DeiT-Tiny from `source_model.safetensors`, exports FP32 via LiteRT Torch, and applies `static_wi8_ai8()` **only if** `--calibration-dir` is provided. Use an isolated CPU environment and write under `build/` to avoid replacing the supplied files:

```bash
/usr/bin/python3 -m virtualenv "$HOME/aca-export"
(
  source "$HOME/aca-export/bin/activate"
  python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 torchvision==0.26.0
  python -m pip install timm==1.0.30 safetensors==0.8.0 Pillow==12.3.0 numpy==2.5.3 \
    litert-torch==0.9.4 ai-edge-quantizer==0.9.0 ai-edge-litert==2.2.0
  m=models/deit_tiny_patch16_224
  python tools/model/export_deit_w8a8.py --checkpoint "$m/source_model.safetensors" \
    --sample-image "$m/sample.png" --calibration-dir "$m" \
    --fp32-export build/export/fp32.tflite --w8a8-export build/export/pilot.tflite \
    --json build/export/metadata.json
)
```

The [pilot metadata](../models/deit_tiny_patch16_224/export_pilot_report.json) uses the model directory with just the original `sample.png` as calibration imagery. Every supported image in that directory is used. A new calibration or toolchain can produce different bytes; use the checked-in pilot for comparisons. For a separate 300-image experiment, fetch the disjoint subset below and substitute `--calibration-dir data/imagenet_calib` and distinct output names.

## Host verification

The first two checks need only host GCC. The last two require the conversion environment and image above.

```bash
mkdir -p build/host
gcc -std=c11 -O2 -Wall -Wextra -Isrc/kernels src/kernels/xqmac8.c tests/test_xqmac8.c -o build/host/test_xqmac8
build/host/test_xqmac8
bash scripts/run/ng_selftest.sh
bash scripts/run/gen_check.sh 0:648
HOST_EXTRA=src/gen/ops_opt.c bash scripts/run/gen_check.sh 0:648
```

`gen_check.sh` tests first without buffer reuse (intermediate tensors), then with reuse (boundary outputs). Look for `PASS` in both. `ok~(approx)` marks a tolerated difference, not exact agreement: for marked tensors at most 0.01% of elements may differ by one. The target's final logit check is exact. Use `REF_VARIANT=flip` or `invert` for additional images.

## Spike and the custom ISA

Reference: `riscv64-unknown-elf-gcc` 13.2.0, binutils 2.42, Spike 1.1.1-dev. Use fresh source/install directories. The following matches the local Spike revision and its three built-in device registration edits; these edits are **not** performed by the extension installer.

```bash
sudo apt-get install build-essential git device-tree-compiler libboost-regex-dev libboost-system-dev \
  gcc-riscv64-unknown-elf binutils-riscv64-unknown-elf
git clone https://github.com/riscv-software-src/riscv-isa-sim.git "$HOME/riscv-isa-sim"
(
  cd "$HOME/riscv-isa-sim" || exit 1
  git switch --detach 19609434bb3d83448eec8796e8f0367c868efbda
  sed -i 's/^REGISTER_DEVICE(/REGISTER_BUILTIN_DEVICE(/' riscv/aplic.cc riscv/imsic.cc
  mkdir -p build && cd build
  ../configure --prefix="$HOME/riscv"
  make -j4 && make install
)
bash scripts/setup/install_xqmac8_spike.sh
export PATH="$HOME/riscv/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/riscv:$HOME/riscv/lib:${LD_LIBRARY_PATH:-}"
```

The installer modifies `customext` in the configured source tree (`SPIKE_ROOT` overrides this path), builds `libcustomext.so` and copies it to **`~/riscv/`**. The wrappers expect **`~/riscv/bin/spike`**. A single `--extension=xqmac8` registers `xqmac8`, `xrequant`, `ldpi`, `xqmacc` and `xqmrd`. Run one hart. No patched assembler is needed; the kernels use `.insn`.

### Directed and randomized checks

```bash
bash scripts/run/verify_isa.sh 1 2 3
bash scripts/run/verify_ldpi.sh 1 2 3
```

No model required. The first also checks the host requantization oracle. Expect `failures=0` and `RESULT PASS` per seed: [647,312 checks](../results/isa_verify.log) for the two arithmetic instructions and [100,520](../results/ldpi_verify.log) for `ldpi`. `ISA_VERIFY_N` and `LDPI_VERIFY_N` override random counts.

### Build, run and profile the full model

After embedding I/O, **build without simulation** and then run one ELF:

```bash
cfgs=(B0 B1 X1MAC X1 B2 X3 B5 B6 X7 B8)
bash scripts/build/build_model.sh build/gen_target build/model_target "${cfgs[@]}"
export LD_LIBRARY_PATH="$HOME/riscv:$HOME/riscv/lib:${LD_LIBRARY_PATH:-}"
"$HOME/riscv/bin/spike" --isa=RV64IMC --extension=xqmac8 build/model_target/B8/model.elf
```

With the documented versions, a clean checkout using the **gray image** above returned `TOTAL instret=523670479`, `top1=78`, `mismatches=0`, `RESULT PASS` on B8. The **original** input instead returned `521223023`, `top1=960` and zero mismatches. If Spike hangs on a custom opcode, first check that the current shell has the `LD_LIBRARY_PATH` shown above: another installed extension can have the same name.

`build_model.sh` uses `-O2 -march=rv64imc_zicsr -mabi=lp64 -mcmodel=medany`, `-DMODEL_PROF`, freestanding startup and `src/startup/gen.ld`. Use a fresh object directory when changing `OPT` or `EXTRA_CFLAGS`: common objects are cached by timestamp. Omit the extension for B0, B1 and the optional software-only B1EW.

- B0 uses `ops_ref.c`; B1 adds blocked scalar `ops_opt.c`. X1MAC adds `GEMM_XQMAC8`; X1 also defines `USE_XREQUANT`.
- B2 adds `ops_ew_opt.c`; X3 adds `GEMM_LDPI`. X4 is forwarding hardware running X3 software. B5 adds `ops_ng_opt.c` and hardware requantization for elementwise ops.
- B6 adds `GEMM_TILE` (default 8 KiB, override `TILE_BYTES`). X7 adds `GEMM_XACC`; B8 adds `BMM_XACC`. X9 and X10 are **RTL variants**, not `build_model.sh` arguments.

For the automated sweep, the first command regenerates, rebuilds and runs all listed versions. It writes `results/model/<CFG>.log` and `profile.md`; the explicit list includes later configurations omitted by default.

```bash
bash scripts/run/run_model.sh 0:648 B0 B1 X1MAC X1 B2 X3 B5 B6 X7 B8
bash scripts/run/instr_mix.sh B0 B1 X1 X1MAC
bash scripts/run/op_mix.sh
```

Check each log for 648 `PROF` lines, `CHECK t776 n=1000 mismatches=0`, `RESULT PASS` and `exit=0`. The [profile](../results/model/profile.md) uses operation boundaries; [instruction mix](../results/model/instr_mix.md) uses `spike -g`, disassembly and ELF section sizes, so includes driver code. The mix wrapper enables the extension **only for X1-prefixed names**. For later versions run directly, for example:

```bash
elf=build/model_target/B8/model.elf
"$HOME/riscv/bin/spike" -g --isa=RV64IMC --extension=xqmac8 "$elf" 2>build/B8.hist
python3 tools/analysis/instr_mix.py "B8=$elf:build/B8.hist"
```

For B8 use the class counts: `ldpi` is counted as a load, and the summary's “custom %” includes only `xqmac8` and `xrequant`, not `xqmacc`/`xqmrd`. `op_mix.sh` differences prefix histograms for ops 0–59 of B0/B1/X1 and updates `op_mix.json` and figures. Run it with matching full-model logs and ELFs.

## Optional accuracy sweep

This needs authorized [ImageNet-1k](https://huggingface.co/datasets/ILSVRC/imagenet-1k) access, accepted terms and network access. Only `labels.csv` files are included. The fetcher rewrites them: check that the streamed order still matches the tracked manifests. Alternatively supply the listed 224×224 RGB PNGs directly. Use the full `build/gen_target` from conversion; `prep`, `host` and `report` do **not** need Spike or `sample.png`.

```bash
source "$HOME/aca-venv/bin/activate"
python -m pip install datasets==4.8.5 huggingface_hub==1.33.0
hf auth login
python tools/eval/fetch_imagenet_subset.py 1000 data/imagenet_val_subset 0
git diff -- data/imagenet_val_subset/labels.csv
python tools/eval/accuracy_sweep.py prep 1000
python tools/eval/accuracy_sweep.py host 1000
python tools/eval/accuracy_sweep.py report 1000
```

`prep` computes FP32 and W8A8 LiteRT predictions; `host` compares B0 and B1 against W8A8. `report` rewrites `results/accuracy.md`. Use a fresh `ACC_DIR` under `build/` for a new experiment (export it before all steps); executables and optional `spike.json` are reused. To reproduce the extra 100-image Spike rows after the full build above, or fetch calibration images separately:

```bash
python tools/eval/accuracy_sweep.py spike 100   # B1, X1MAC, X1 vs host B0
python tools/eval/accuracy_sweep.py report 1000
python tools/eval/fetch_imagenet_subset.py 300 data/imagenet_calib 1000
```

## CV-Wally and VCS

Use a **dedicated, full clone** of the [modified fork](https://github.com/RachelYangZY/cvw). The local `rtl/patches/` alone cannot reconstruct the later cores. Set `WALLY` explicitly: the program and block builders have different defaults. The directed builder resets `PATH` to the fork's `bin`, `/usr/bin`, `/bin`, `~/riscv/bin` and reads headers from `/usr/include/newlib`. For simulation, load your site's licensed **Synopsys VCS** environment (saved logs: T-2022.06_Full64). No workstation alias or private wrapper is needed.

```bash
sudo apt-get install git make python3 libnewlib-dev gcc-riscv64-unknown-elf binutils-riscv64-unknown-elf
export WALLY="$HOME/cvw-fork"
git clone https://github.com/RachelYangZY/cvw.git "$WALLY"
git -C "$WALLY" switch --detach 71c34cd1c
export PATH="$WALLY/bin:$HOME/riscv/bin:$PATH"
```

### Standalone RTL units

Use the committed [oracle vectors](../rtl/vectors/) with the fork's arithmetic units. No program build required.

```bash
root=$PWD
mkdir -p build/vcs-unit
(
  cd build/vcs-unit || exit 1
  vcs -sverilog -full64 "$WALLY/src/ieu/xqmac8.sv" "$root/rtl/tb/xqmac8_tb.sv" -o sim_mac
  ./sim_mac "+VEC=$root/rtl/vectors/xqmac8_vectors.hex"
  vcs -sverilog -full64 "$WALLY/src/generic/flop/flopenrc.sv" "$WALLY/src/mdu/xrequant.sv" \
    "$root/rtl/tb/xrequant_tb.sv" -o sim_rq
  ./sim_rq "+VEC=$root/rtl/vectors/xrequant_vectors.hex"
)
```

Look for nonzero case counts, zero mismatches and `PASS` ([MAC](../results/rtl/stage2.md), [requantization](../results/rtl/stage3.md)). The benches call `$finish` even on mismatches.

### Build in-core tests and model segments

The directed programs use the fork's `examples/C/common` startup, linker and syscalls. Explicitly override the default `rv64gc/lp64d`:

```bash
prog=build/wally_progs_imc
for t in stage2_xqmac8 stage3_xrequant stage8_ldpi stage9_xacc; do
  OPT=-O2 bash scripts/rtl/build_wally_prog.sh "src/rtl_tests/$t.c" "$prog" rv64imc_zicsr lp64
done
for t in stage10_dual stage9_dual; do
  OPT=-O bash scripts/rtl/build_wally_prog.sh "src/rtl_tests/$t.c" "$prog" rv64imc_zicsr lp64
done
OPT=-O2 bash scripts/rtl/build_wally_prog.sh src/rtl_tests/stage9_dual.c build/pair-O2 rv64imc_zicsr lp64
OPT=-O2 EXTRA_CFLAGS=-DGEMM_DUAL_ALIGN bash scripts/rtl/build_wally_prog.sh \
  src/rtl_tests/stage9_dual.c build/pair-align rv64imc_zicsr lp64
python3 tools/analysis/x10_pairs.py "$prog/stage9_xacc.objdump" "$prog/stage9_dual.objdump" \
  build/pair-O2/stage9_dual.objdump build/pair-align/stage9_dual.objdump
for c in b1 x1mac x1; do
  flags=
  case "$c" in
    x1mac) flags=-DGEMM_XQMAC8 ;;
    x1) flags="-DGEMM_XQMAC8 -DUSE_XREQUANT" ;;
  esac
  OPT=-O2 EXTRA_CFLAGS="$flags" bash scripts/rtl/build_wally_prog.sh \
    src/rtl_tests/stage5_fc.c "build/fc_$c" rv64imc_zicsr lp64
done
```

The three FC binaries measure GEMM and requantization separately. Divide each phase's instructions and cycles by 64 outputs. Require `acc_ok=1 out_ok=1`. For the [historical tile results](../results/rtl/stage5.md) run on the stage-three core with `rv64imc`, **not** the cache-enabled `rv64imc_mem` below. Run this section on the VCS machine with all three `build/fc_*` directories available:

```bash
(
  set -eo pipefail
  git -C "$WALLY" switch --detach d53ef6a84
  wk="$WALLY/sim/vcs/wkdir/aca_fc_local"
  python3 "$WALLY/sim/vcs/run_vcs" compile rv64imc none --wkdir "$wk"
  for c in b1 x1mac x1; do
    python3 "$WALLY/sim/vcs/run_vcs" run rv64imc stage5_fc --wkdir "$wk" \
      --args "+ElfFile=$PWD/build/fc_$c/stage5_fc" 2>&1 | tee "build/fc_$c/vcs.log"
    grep -q 'acc_ok=1 out_ok=1' "build/fc_$c/vcs.log"
    grep -q 'SUCCESS!' "build/fc_$c/vcs.log"
  done
)
git -C "$WALLY" switch --detach 71c34cd1c
```

For the realistic-memory study, first prepare `build/ref` and install Spike plus its extension. This builder **also runs Spike** for the matching instruction references. It does **not** launch VCS.

```bash
bash scripts/rtl/build_block_wally.sh B0 B1 X1 B2 X3 B5 B6 X7 B8
bash scripts/run/hot_paths.sh B6 X7 B8
CFG=B6 bash scripts/run/tile_sweep.sh 4096 8192 12288 14336
```

Check `results/rtl/block/spike_{blk,head}_<CFG>.log` for `RESULT PASS`; the builder tolerates failed Spike processes. `hot_paths.sh` and `tile_sweep.sh` are optional Spike analyses; the latter uses `--dc=64:4:64`, not RTL timing. The RTL programs in `build/wally_model/` use `-DWALLY_OUT -DMODEL_HPM`. If building and simulating on different machines, preserve each program's **ELF plus `.memfile`, `.objdump.addr`, `.objdump.lab`** in the same relative directory. Set `WALLY` to the simulator's own fork clone and run from the project root there.

### Run realistic memory and X10

The fork's `rv64imc_mem` uses separate 16 KiB, four-way I/D caches with 64-byte lines, 16 MiB RAM and a 64-bit AHB bus. Default first-beat latency is 30 cycles, then one cycle per beat. Do not override `RAM_LAT` for these comparisons. The helpers below compile once per revision and run foreground simulations. Keep the same Bash session; compile and run each group before switching revisions.

```bash
set -eo pipefail
out="$PWD/build/vcs-runs"
mkdir -p "$out"
core() {
  local rev=$1
  shift
  git -C "$WALLY" switch --detach "$rev" || return 1
  wk="$WALLY/sim/vcs/wkdir/aca_$rev"
  python3 "$WALLY/sim/vcs/run_vcs" compile rv64imc_mem none --wkdir "$wk" --fast "$@"
}
run() {
  local elf="$PWD/build/$1/$2" log="$out/$3.log"
  python3 "$WALLY/sim/vcs/run_vcs" run rv64imc_mem "$2" --wkdir "$wk" \
    --args "+ElfFile=$elf" 2>&1 | tee "$log" || return 1
  grep -q 'SUCCESS!' "$log" && grep -q 'PASS' "$log"
}
segments() {
  run wally_model "blk_$1" "$2_blk_$1${3:-}" &&
  run wally_model "head_$1" "$2_head_$1${3:-}"
}
tiles() {
  run wally_progs_imc stage9_xacc "control_${1}_stock"
  run wally_progs_imc stage9_dual "control_${1}_dual"
  run pair-O2 stage9_dual "control_${1}_dual_o2"
  run pair-align stage9_dual "control_${1}_align"
}
```

Run the short directed tests before committing to long block simulations. Stop if a compile or test fails. The stored logs contain a time-zero RAM-range warning about other regression suites; still require the program checks and simulator success. A complete B0 block run can take hours.

```bash
# mem-base: all these software versions use the same X4-capable core.
core 46b7358ea
for t in stage2_xqmac8 stage3_xrequant stage8_ldpi; do run wally_progs_imc "$t" "mem_$t"; done
for c in b1 x1mac x1; do run "fc_$c" stage5_fc "mem_fc_$c"; done
for c in b0 b1 x1 b2 x3 b5 b6; do segments "$c" mem; done

# x7-xacc: accumulator test, pair-test baseline, X7 and B8 binaries.
core 71c34cd1c
tiles x7
run wally_progs_imc stage10_dual pair_x7
segments x7 xacc
segments b8 xacc

# x9-dstream: identical B8 binaries, first blocking, then non-blocking.
core 75589f09b
segments b8 dstream _blk
core 4d48ffad6 --define +define+X9CHECK
run wally_progs_imc stage9_xacc dstream_nb_stage9
segments b8 dstream _x9nb

# x10-dual-issue: built on X7, not on X9.
core 0e2a5754e
run wally_progs_imc stage10_dual pair_x10
tiles x10
```

Repeat the [saved-log RTL commands](#saved-logs) with `r=build/vcs-runs` instead of `r=results/rtl/block`. Look for 60 and 16 `PROF` rows respectively, exact boundary checks and no [X9 checker](EXT_PREFETCH.md) errors. For X10 compare `pair_x7` with `pair_x10` for the **same** independent/dependent instruction stream. `stage9_dual.c` enables `GEMM_DUAL` internally.

`tiles` holds the executable fixed across the two processors. Compare `grep -E 'gemm_fail=|warm cycles:' "$out"/control_*.log` with [the eight saved controls](EXT_DUAL_ISSUE.md#t3-performance--dual-issue-effectiveness-rtl). For `-O2`, stock takes 3,199 cycles on each core, unaligned 4,006 on each and aligned 3,998 → 3,354. Different toolchains can change placement; check the disassembly before interpreting cycle differences. Do not extrapolate these timings to the model.

For a **new** X10 model estimate, with X10 still compiled, run `segments b8 dual` and then `python3 tools/analysis/block_estimate.py "X10=$out/dual_blk_b8.log,$out/dual_head_b8.log"`. No such pair is included in the submitted results.

## Synthesis

See the [DC/SAED campaign](SYNTH_CACHE_CAMPAIGN.md), [isolated build scripts](../scripts/synth/), [saved reports](../results/rtl/synth/) and [paper](report/main.pdf) ([source](report/main.tex)). Synthesis requires licensed tools, technology libraries and site-specific setup. A cache-disabled build cannot establish prefetch area or timing for the simulated cache-enabled system. Neither Spike nor VCS cycle counts establish maximum clock frequency.
