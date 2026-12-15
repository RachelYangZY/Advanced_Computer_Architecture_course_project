#!/bin/bash
# Build the Stage 8 (X3, ldpi) RTL test programs for CV-Wally rv64imc.
# stage8_ldpi : directed ldpi test
# stage5_fc   : FC tile built as X3 (xqmac8 + xrequant + ldpi), in its own folder so the X1 build is kept
# Usage (from repo root): WALLY=~/cvw-fork scripts/rtl/build_stage8.sh
set -e
cd "$(dirname "$0")/../.."
export WALLY=${WALLY:-$HOME/cvw-fork}   # any cvw checkout (crt.S, linker script)
export OPT=-O2                           # same optimization level as the Stage 5 X1 baseline
bash scripts/rtl/build_wally_prog.sh src/rtl_tests/stage8_ldpi.c build/wally_progs_imc rv64imc_zicsr lp64
EXTRA_CFLAGS="-DGEMM_XQMAC8 -DUSE_XREQUANT -DGEMM_LDPI" \
  bash scripts/rtl/build_wally_prog.sh src/rtl_tests/stage5_fc.c build/wally_progs_x3 rv64imc_zicsr lp64
ls build/wally_progs_imc | grep stage8
ls build/wally_progs_x3

# Copy the X3 FC tile into the folder of the other tests under its own name
for s in "" .memfile .objdump .objdump.addr .objdump.lab; do cp build/wally_progs_x3/stage5_fc$s build/wally_progs_imc/stage5_fc_x3$s; done
# ISA-level check on Spike
SPIKE=$HOME/riscv/bin/spike; export LD_LIBRARY_PATH=$HOME/riscv:$HOME/riscv/lib:${LD_LIBRARY_PATH:-}
timeout 120 $SPIKE --isa=RV64IMC_zicsr --extension=xqmac8 build/wally_progs_imc/stage8_ldpi | head -5
timeout 120 $SPIKE --isa=RV64IMC_zicsr --extension=xqmac8 build/wally_progs_x3/stage5_fc | head -5
