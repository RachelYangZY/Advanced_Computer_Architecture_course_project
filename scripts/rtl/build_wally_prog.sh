#!/bin/bash
# Build a bare-metal C program for CV-Wally (same startup/linker as examples/C/hello)
# and generate the files the VCS flow needs:
#   <name>  <name>.memfile  <name>.objdump  <name>.objdump.addr  <name>.objdump.lab
#
# Usage: scripts/rtl/build_wally_prog.sh <src.c> [outdir] [march] [mabi]
#   WALLY   path to a cvw checkout (default ~/cvw-peek)
#   OPT     optimization flag (default -O); EXTRA_CFLAGS extra compiler flags, for example -DGEMM_XQMAC8
# Needs libnewlib-dev for the C headers (compiler is told to use /usr/include/newlib).
# No -lm: the Ubuntu riscv64 toolchain has no libm, and these programs do not use it.
set -e
SRC=${1:?usage: build_wally_prog.sh <src.c> [outdir] [march] [mabi]}
OUT=${2:-build/wally_progs}
MARCH=${3:-rv64gc}
MABI=${4:-lp64d}
WALLY=${WALLY:-$HOME/cvw-peek}
COMMON=$WALLY/examples/C/common
NAME=$(basename "$SRC" .c)

export PATH=$WALLY/bin:/usr/bin:/bin:$HOME/riscv/bin
export C_INCLUDE_PATH=/usr/include/newlib

mkdir -p "$OUT"
riscv64-unknown-elf-gcc -o "$OUT/$NAME" -gdwarf-2 ${OPT:--O} ${EXTRA_CFLAGS:-} \
  -march=$MARCH -mabi=$MABI -mcmodel=medany \
  -nostdlib -static -fno-tree-loop-distribute-patterns \
  -T$COMMON/test.ld -I$COMMON \
  "$SRC" $COMMON/crt.S $COMMON/syscalls.c
riscv64-unknown-elf-objdump -S -d "$OUT/$NAME" > "$OUT/$NAME.objdump"
python3 $WALLY/bin/elf2hex "$OUT/$NAME" "$OUT/$NAME.memfile"
extractFunctionRadix.sh "$OUT/$NAME"
ls -l "$OUT/$NAME"*
