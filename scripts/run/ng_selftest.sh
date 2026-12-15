#!/usr/bin/env bash
# Host self-test of the B5 kernels against the reference kernels (tools/eval/ng_selftest.c).
# usage: scripts/run/ng_selftest.sh [scale=1]
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p build/host
g="gcc -O2 -ffp-contract=off -Wall -Wextra -Isrc/gen -DXINSN_HOST -DGEMM_XQMAC8 -DUSE_XREQUANT"
$g -c src/gen/ops_ref.c -o build/host/ops_ref.o
$g '-DNG_NAME(x)=x##_opt' -c src/gen/ops_ng_opt.c -o build/host/ops_ng_opt.o
$g -Dop_add_i8=op_add_i8_opt -Dop_sub_i8=op_sub_i8_opt -Dop_mul_i8=op_mul_i8_opt -Dop_sqdiff_i8=op_sqdiff_i8_opt \
    -c src/gen/ops_ew_opt.c -o build/host/ops_ew_opt.o
$g tools/eval/ng_selftest.c build/host/ops_ref.o build/host/ops_ng_opt.o build/host/ops_ew_opt.o -lm -o build/host/ng_selftest
./build/host/ng_selftest "${1:-1}"
