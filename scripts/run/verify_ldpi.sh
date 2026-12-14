#!/usr/bin/env bash
# Directed + randomized verification of ldpi on Spike (src/workloads/ldpi_verify_main.c).
# usage: scripts/run/verify_ldpi.sh [SEED ...]     (default seeds: 1 2 3; LDPI_VERIFY_N sets iterations)
# Needs the Spike extension installed (scripts/setup/install_xqmac8_spike.sh).
set -euo pipefail
cd "$(dirname "$0")/../.."
spike_bin="${HOME}/riscv/bin/spike"
export LD_LIBRARY_PATH="${HOME}/riscv:${HOME}/riscv/lib:${LD_LIBRARY_PATH:-}"
out=build/ldpi_verify
mkdir -p "$out" results
seeds=("$@")
[ "${#seeds[@]}" -eq 0 ] && seeds=(1 2 3)
riscv64-unknown-elf-gcc -march=rv64imc -mabi=lp64 -mcmodel=medany -nostdlib -nostartfiles -c \
    src/startup/start.S -o "$out/start.o"
rc=0
: > results/ldpi_verify.log
for seed in "${seeds[@]}"; do
    riscv64-unknown-elf-gcc -march=rv64imc -mabi=lp64 -mcmodel=medany -ffreestanding -nostdlib \
        -nostartfiles -O2 -Wall -Wextra -Werror -DLDPI_VERIFY_SEED="$seed" \
        ${LDPI_VERIFY_N:+-DLDPI_VERIFY_N=$LDPI_VERIFY_N} \
        -Isrc/gen -Isrc/kernels -Wl,-T,src/startup/gen.ld \
        "$out/start.o" src/workloads/ldpi_verify_main.c -o "$out/ldpi_verify_$seed.elf"
    set +e
    "$spike_bin" --isa=RV64IMC --extension=xqmac8 "$out/ldpi_verify_$seed.elf" | tee -a results/ldpi_verify.log
    [ "${PIPESTATUS[0]}" -eq 0 ] || rc=1
    set -e
done
exit $rc
