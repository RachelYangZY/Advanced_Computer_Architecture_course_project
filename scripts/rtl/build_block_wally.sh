#!/usr/bin/env bash
# One-block RTL method: build the two programs whose RTL cycle counts give the whole-model estimate
# (tools/analysis/block_estimate.py: stem + 12 x block 0 + head).
# usage: scripts/rtl/build_block_wally.sh <cfg>...      (cfg as in build_model.sh: B0 B1 X1 B2 X3 B5 ...)
# Output: build/wally_model/{blk,head}_<cfg>{,.memfile,.objdump.addr,.objdump.lab}
#   blk  = ops 0:60  (stem + transformer block 0),  head = ops 632:648 (final LayerNorm + classifier)
#   Built with -DWALLY_OUT (testbench HTIF putchar) and -DMODEL_HPM (per-op CV-Wally event counters;
#   needs config rv64imc_mem). Each program checks its boundary outputs against the TFLite golden bytes.
#   Also runs the same programs on Spike (no WALLY_OUT/MODEL_HPM): results/rtl/block/spike_{blk,head}_<cfg>.log,
#   the instruction-count reference for the RTL runs (per-op instret must match).
set -euo pipefail
cd "$(dirname "$0")/../.."
[ $# -gt 0 ] || { echo "usage: $0 <cfg>..."; exit 1; }
source ~/aca-venv/bin/activate
WALLY=${WALLY:-$HOME/cvw-fork}
export PATH=$WALLY/bin:$HOME/riscv/bin:$PATH
export LD_LIBRARY_PATH="$HOME/riscv:$HOME/riscv/lib:${LD_LIBRARY_PATH:-}"
OUT=build/wally_model
mkdir -p "$OUT" results/rtl/block
for part in blk:0:60 head:632:648; do
    IFS=: read -r name start end <<< "$part"
    gen=build/gen_$name
    python tools/tflite2c/gen_model.py --ops "$start:$end" --out "$gen" --ref build/ref > /dev/null
    EXTRA_CFLAGS="-DWALLY_OUT -DMODEL_HPM" bash scripts/build/build_model.sh "$gen" "build/${name}_wally_obj" "$@" > /dev/null
    bash scripts/build/build_model.sh "$gen" "build/${name}_spike_obj" "$@" > /dev/null
    for cfg in "$@"; do
        elf="$OUT/${name}_${cfg,,}"
        cp "build/${name}_wally_obj/$cfg/model.elf" "$elf"
        python3 "$WALLY/bin/elf2hex" "$elf" "$elf.memfile"
        extractFunctionRadix.sh "$elf" > /dev/null
        ext=(); case "$cfg" in X*|B[2-9]) ext=(--extension=xqmac8) ;; esac
        spike --isa=RV64IMC "${ext[@]}" "build/${name}_spike_obj/$cfg/model.elf" > "results/rtl/block/spike_${name}_$cfg.log" 2>&1 || true
        echo "$name $cfg: $(stat -c %s "$elf") bytes, Spike $(grep -E '^(TOTAL|RESULT)' "results/rtl/block/spike_${name}_$cfg.log" | tr '\n' ' ')"
    done
done
