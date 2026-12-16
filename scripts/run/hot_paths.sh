#!/usr/bin/env bash
# Hot functions and loops of the stem + block 0 program (Spike PC histogram) for one or more configs.
# usage: scripts/run/hot_paths.sh <cfg>...     (needs scripts/rtl/build_block_wally.sh <cfg> first)
# Output: results/rtl/block/hot_<cfg>.md
set -euo pipefail
cd "$(dirname "$0")/../.."
export LD_LIBRARY_PATH="$HOME/riscv:$HOME/riscv/lib:${LD_LIBRARY_PATH:-}"
for cfg in "$@"; do
    elf=build/blk_spike_obj/$cfg/model.elf
    riscv64-unknown-elf-objdump -d "$elf" > "${elf%.elf}.dis"
    "$HOME/riscv/bin/spike" -g --isa=RV64IMC --extension=xqmac8 "$elf" > /dev/null 2> "build/hist_blk_$cfg.txt" || true
    python3 tools/analysis/hot_paths.py "$elf" "build/hist_blk_$cfg.txt" 8 > "results/rtl/block/hot_$cfg.md"
    echo "results/rtl/block/hot_$cfg.md"
done
