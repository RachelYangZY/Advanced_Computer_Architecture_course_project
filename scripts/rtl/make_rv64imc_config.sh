#!/bin/bash
# Create rtl/config/rv64imc/config.vh from CV-Wally's rv32imc config.
# rv32imc is the microcontroller template (IMC + Zicsr + Zicntr/Zihpm, IROM/DTIM, static branch predictor, no FPU/VM).
# Changes for RV64 follow the difference between CV-Wally's own rv32i and rv64i configs:
#   XLEN 64, 64-bit RESET_VECTOR, flop-based register file, no TLB entries.
# Usage: scripts/rtl/make_rv64imc_config.sh   (WALLY = cvw checkout, default ~/cvw-peek)
set -e
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
WALLY=${WALLY:-$HOME/cvw-peek}
OUT=$ROOT/rtl/config/rv64imc
mkdir -p "$OUT"
sed \
  -e "s/^localparam XLEN = 32'd32;/localparam XLEN = 32'd64;/" \
  -e "s/^localparam logic \[63:0\] RESET_VECTOR = 64'h80000000;/localparam logic [63:0] RESET_VECTOR = 64'h0000000080000000;/" \
  -e "s/^\(localparam logic LATCH_BASED_REGISTERFILE = \)1;/\10;/" \
  -e "s/^\(localparam ITLB_ENTRIES = 32'd\)32;/\10;/" \
  -e "s/^\(localparam DTLB_ENTRIES = 32'd\)32;/\10;/" \
  "$WALLY/config/rv32imc/config.vh" > "$OUT/config.vh"
echo "--- diff rv32imc -> rv64imc"
diff "$WALLY/config/rv32imc/config.vh" "$OUT/config.vh" || true
