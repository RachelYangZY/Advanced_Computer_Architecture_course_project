#!/usr/bin/env bash
# D-cache misses of the stem + block 0 program (ops 0:60) under Spike's cache model (16 KB, 4-way, 64-byte lines,
# the rv64imc_mem D-cache geometry; Spike's replacement policy differs from Wally's, so use it to compare variants).
# usage: [CFG=X7] scripts/run/tile_sweep.sh [tile bytes...]   (B5, then CFG (default B6) at each GEMM_TILE_BYTES;
#                                                               default 12288)
set -euo pipefail
cd "$(dirname "$0")/../.."
source ~/aca-venv/bin/activate
export LD_LIBRARY_PATH="$HOME/riscv:$HOME/riscv/lib:${LD_LIBRARY_PATH:-}"
gen=build/gen_blk
[ -f "$gen/model.c" ] || python tools/tflite2c/gen_model.py --ops 0:60 --out "$gen" --ref build/ref > /dev/null
run() {   # name cfg
    bash scripts/build/build_model.sh "$gen" "build/sweep_$1" "$2" > /dev/null 2>&1
    "$HOME/riscv/bin/spike" --isa=RV64IMC --extension=xqmac8 --dc=64:4:64 "build/sweep_$1/$2/model.elf" > "build/sweep_$1.log" 2>&1 || true
    echo "$1: $(grep -E '^(TOTAL|RESULT)' "build/sweep_$1.log" | tr '\n' ' ') $(grep -E 'D\$ (Read|Write) Misses|D\$ Bytes Read' "build/sweep_$1.log" | tr -s ' ' | tr '\n' ' ')"
}
run B5 B5
cfg=${CFG:-B6}
for t in "${@:-12288}"; do TILE_BYTES=$t run "${cfg}_$t" "$cfg"; done
