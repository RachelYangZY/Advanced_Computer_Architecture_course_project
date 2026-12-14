#!/bin/bash
# Build the Stage 8 (X3, ldpi) RTL test programs for CV-Wally rv64imc.
# stage8_ldpi : directed ldpi test
# stage5_fc   : FC tile built as X3 (xqmac8 + xrequant + ldpi), in its own folder so the X1 build is kept
# Usage (from repo root): WALLY=~/cvw-fork scripts/rtl/build_stage8.sh
set -e
cd "$(dirname "$0")/../.."
export WALLY=${WALLY:-$HOME/cvw-fork}
bash scripts/rtl/build_wally_prog.sh src/rtl_tests/stage8_ldpi.c build/wally_progs_imc rv64imc_zicsr lp64
EXTRA_CFLAGS="-DGEMM_XQMAC8 -DUSE_XREQUANT -DGEMM_LDPI" \
  bash scripts/rtl/build_wally_prog.sh src/rtl_tests/stage5_fc.c build/wally_progs_x3 rv64imc_zicsr lp64
ls build/wally_progs_imc | grep stage8
ls build/wally_progs_x3
