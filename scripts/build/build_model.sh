#!/usr/bin/env bash
# Build a generated model (gen_model.py --ref ...) for Spike with one kernel library.
# usage: build_model.sh <gen_dir> <out_dir> <B0|B1|X1MAC|X1|B2|X3|B5|B6|X7|B8|B1EW>...
#   Versions form one chain; B# = software change, X# = hardware change, each includes the one before.
#   B0    reference kernels (src/gen/ops_ref.c), TFLite-exact
#   B1    + optimized scalar FC/BMM/CONV (src/gen/ops_opt.c)
#   X1    B1 + xqmac8 dot products and xrequant requantization (X1MAC: xqmac8 only, exact software requantization)
#   B2    X1 + software elementwise fast path (src/gen/ops_ew_opt.c); same hardware as X1
#   X3    B2 + ldpi pointer-update loads in the GEMM loop (docs/EXT_POSTINC.md); also the software for X4
#   B5    X3/X4 + non-GEMM kernels (src/gen/ops_ng_opt.c: TRANSPOSE/SLICE row copies, MEAN with xqmac8,
#         SOFTMAX restructure, LUT unroll) and xrequant in the elementwise kernels; runs on X4 hardware
#   B6    B5 + D-cache tiling of FULLY_CONNECTED/CONV_2D over output channels (ops_opt.c GEMM_TILE;
#         TILE_BYTES=<n> overrides the 8 KB tile budget)
#   X7    B6 + xqmacc/xqmrd internal accumulators, 4-row x 4-channel GEMM tile (docs/EXT_XACC.md)
#   B8    X7 + BATCH_MATMUL on the accumulator kernel, folded zero-point terms, and no clamp after xrequant
#         when the activation range is the full int8 range (ops_opt.c BMM_XACC); runs on X7 hardware
#   B1EW  B1 + the elementwise fast path (side measurement: best software-only baseline, not part of the chain)
# OPT (default -O2) sets the optimization level for every configuration; EXTRA_CFLAGS is added to every compile
# (-DWALLY_OUT: print through the CV-Wally testbench HTIF putchar instead of Spike syscalls).
set -eu

gen_dir="$(realpath "${1:?usage: build_model.sh <gen_dir> <out_dir> <cfg>...}")"
out_dir="${2:?out_dir}"
shift 2
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
opt="${OPT:--O2}"
mkdir -p "$out_dir/common"
out_dir="$(realpath "$out_dir")"

cc() {
    riscv64-unknown-elf-gcc -march=rv64imc_zicsr -mabi=lp64 -mcmodel=medany \
        -ffreestanding -nostdlib -nostartfiles -fno-tree-loop-distribute-patterns \
        "$opt" ${EXTRA_CFLAGS:-} -Wall -Wextra -Werror -I"$project_root/src/gen" -I"$gen_dir" "$@"
}

# Configuration-independent objects: weights (~6 MB of constants), model, embedded I/O, driver.
for src in "$gen_dir/weights.c" "$gen_dir/model.c" "$gen_dir/model_io.c" "$project_root/src/gen/target_main.c"; do
    obj="$out_dir/common/$(basename "${src%.c}").o"
    if [ ! -f "$obj" ] || [ "$src" -nt "$obj" ]; then
        cc -DMODEL_PROF -c "$src" -o "$obj"
    fi
done
cc -c "$project_root/src/startup/start.S" -o "$out_dir/common/start.o"

for cfg in "$@"; do
    d="$out_dir/$cfg"
    mkdir -p "$d"
    cc -c "$project_root/src/gen/ops_ref.c" -o "$d/ops_ref.o"
    objs=("$d/ops_ref.o")
    case "$cfg" in B1EW|B2|X3) cc -c "$project_root/src/gen/ops_ew_opt.c" -o "$d/ops_ew_opt.o"; objs+=("$d/ops_ew_opt.o") ;; esac
    case "$cfg" in B5|B6|X7|B8)
        cc -DUSE_XREQUANT -c "$project_root/src/gen/ops_ew_opt.c" -o "$d/ops_ew_opt.o"
        cc -DGEMM_XQMAC8 -c "$project_root/src/gen/ops_ng_opt.c" -o "$d/ops_ng_opt.o"
        objs+=("$d/ops_ew_opt.o" "$d/ops_ng_opt.o") ;;
    esac
    case "$cfg" in
        B0) ;;
        B1|B1EW) cc -c "$project_root/src/gen/ops_opt.c" -o "$d/ops_opt.o"; objs+=("$d/ops_opt.o") ;;
        X1|B2) cc -DGEMM_XQMAC8 -DUSE_XREQUANT -c "$project_root/src/gen/ops_opt.c" -o "$d/ops_opt.o"; objs+=("$d/ops_opt.o") ;;
        X3|B5) cc -DGEMM_XQMAC8 -DUSE_XREQUANT -DGEMM_LDPI -c "$project_root/src/gen/ops_opt.c" -o "$d/ops_opt.o"; objs+=("$d/ops_opt.o") ;;
        B6) cc -DGEMM_XQMAC8 -DUSE_XREQUANT -DGEMM_LDPI -DGEMM_TILE ${TILE_BYTES:+-DGEMM_TILE_BYTES=$TILE_BYTES} \
               -c "$project_root/src/gen/ops_opt.c" -o "$d/ops_opt.o"; objs+=("$d/ops_opt.o") ;;
        X7) cc -DGEMM_XQMAC8 -DUSE_XREQUANT -DGEMM_LDPI -DGEMM_TILE -DGEMM_XACC ${TILE_BYTES:+-DGEMM_TILE_BYTES=$TILE_BYTES} \
               -c "$project_root/src/gen/ops_opt.c" -o "$d/ops_opt.o"; objs+=("$d/ops_opt.o") ;;
        B8) cc -DGEMM_XQMAC8 -DUSE_XREQUANT -DGEMM_LDPI -DGEMM_TILE -DGEMM_XACC -DBMM_XACC \
               ${TILE_BYTES:+-DGEMM_TILE_BYTES=$TILE_BYTES} -c "$project_root/src/gen/ops_opt.c" -o "$d/ops_opt.o"
            objs+=("$d/ops_opt.o") ;;
        X1MAC) cc -DGEMM_XQMAC8 -c "$project_root/src/gen/ops_opt.c" -o "$d/ops_opt.o"; objs+=("$d/ops_opt.o") ;;
        *) echo "unknown config $cfg" >&2; exit 2 ;;
    esac
    riscv64-unknown-elf-gcc -march=rv64imc_zicsr -mabi=lp64 -mcmodel=medany -nostdlib -nostartfiles \
        -Wl,-T,"$project_root/src/startup/gen.ld" \
        "$out_dir/common/start.o" "$out_dir/common/target_main.o" "$out_dir/common/model.o" \
        "$out_dir/common/model_io.o" "$out_dir/common/weights.o" "${objs[@]}" -o "$d/model.elf"
    riscv64-unknown-elf-objdump -d "$d/model.elf" > "$d/model.dis"
    echo "== $cfg: $(riscv64-unknown-elf-size "$d/model.elf" | tail -1)"
done
