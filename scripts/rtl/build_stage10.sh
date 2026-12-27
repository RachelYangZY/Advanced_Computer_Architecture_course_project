#!/bin/bash
# Build the X10 dual-issue directed test (hand-scheduled pairs only).
set -euo pipefail
cd "$(dirname "$0")/../.."
export WALLY=${WALLY:-$HOME/cvw-peek}
OPT=-O EXTRA_CFLAGS= bash scripts/rtl/build_wally_prog.sh \
  src/rtl_tests/stage10_dual.c build/wally_progs_imc rv64imc_zicsr lp64
ls -l build/wally_progs_imc/stage10_dual*
