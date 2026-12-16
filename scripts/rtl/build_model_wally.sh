#!/usr/bin/env bash
# Build the whole generated model for CV-Wally RTL simulation (one ELF per kernel configuration).
# usage: [SPIKE=1] scripts/rtl/build_model_wally.sh <cfg>...   (cfg as in build_model.sh: B0 B1 X1MAC X1 B2 X3 ...)
# Output: build/wally_model/model_<cfg>{,.memfile,.objdump.addr,.objdump.lab}
#   Same sources and flags as the Spike build plus
#     -DWALLY_OUT          print through the testbench HTIF putchar (testbench.sv HtifPutchar)
#     -DMODEL_HEARTBEAT=54 one "HB op=<i> mcycle=<n>" progress line every 54 ops; its cost is removed from the marks
#   The program checks every boundary output against the embedded TFLite golden bytes itself (CHECK lines).
#   SPIKE=1 also builds the same model without WALLY_OUT and runs it on Spike: results/rtl/model/spike_<cfg>.log
#   is the instruction-count reference for the RTL run (per-op instret must match exactly).
#   Needs build/gen_target (scripts/run/run_model.sh generates it) and a cvw checkout for elf2hex and
#   extractFunctionRadix.sh (WALLY, default ~/cvw-fork).
set -euo pipefail
cd "$(dirname "$0")/../.."
[ $# -gt 0 ] || { echo "usage: $0 <cfg>..."; exit 1; }
WALLY=${WALLY:-$HOME/cvw-fork}
export PATH=$WALLY/bin:$HOME/riscv/bin:$PATH
export LD_LIBRARY_PATH="$HOME/riscv:$HOME/riscv/lib:${LD_LIBRARY_PATH:-}"
OUT=build/wally_model
HB="-DMODEL_HEARTBEAT=54"
EXTRA_CFLAGS="-DWALLY_OUT $HB" bash scripts/build/build_model.sh build/gen_target build/model_wally_obj "$@"
mkdir -p "$OUT"
for cfg in "$@"; do
    elf="$OUT/model_${cfg,,}"
    cp "build/model_wally_obj/$cfg/model.elf" "$elf"
    python3 "$WALLY/bin/elf2hex" "$elf" "$elf.memfile"
    extractFunctionRadix.sh "$elf" > /dev/null
    ls -l "$elf" | awk '{print $5, $9}'
done
if [ "${SPIKE:-0}" = 1 ]; then
    EXTRA_CFLAGS="$HB" bash scripts/build/build_model.sh build/gen_target build/model_spikehb_obj "$@"
    mkdir -p results/rtl/model
    for cfg in "$@"; do
        ext=(); case "$cfg" in X*|B[2-9]) ext=(--extension=xqmac8) ;; esac
        "$HOME/riscv/bin/spike" --isa=RV64IMC "${ext[@]}" "build/model_spikehb_obj/$cfg/model.elf" > "results/rtl/model/spike_$cfg.log" 2>&1 || true
        grep -E "^(TOTAL|RESULT)" "results/rtl/model/spike_$cfg.log"
    done
fi
