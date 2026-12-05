#!/bin/bash
# Runs tile_probe.c on spike. Needs rvm_runtime.h, rvm_gemm_fast.h (current ones) and tile_probe.c in this directory.
set -euo pipefail
cd "$(dirname "$0")"; HERE=$PWD
R="${R:-$HOME/test/riscv-dnn}"
CL="${CL:-$HOME/test/llvm-project/build/bin/clang}"
SPIKE="${SPIKE:-$HOME/test/spike-install/bin/spike}"
BIN="$(dirname "$CL")"
OUT="$HERE/tile_probe_build"; mkdir -p "$OUT"
BASE="--target=riscv64-unknown-elf -march=rv64gv0p10zfh0p1 -menable-experimental-extensions \
   -mabi=lp64d -mcmodel=medany -static -O2 -ffast-math -fno-common -fno-builtin-printf -std=gnu99 \
   -I/usr/include/newlib -I$R/include -I$R/include/matrix -I$R/include/common -I$R/src -I$HERE"
$CL $BASE -c "$R/include/common/crt.S"      -o "$OUT/crt.o"
$CL $BASE -c "$R/include/common/syscalls.c" -o "$OUT/sc.o"
$CL $BASE -c tile_probe.c -o "$OUT/tile_probe.o"
$CL --target=riscv64-unknown-elf -march=rv64gv0p10zfh0p1 -menable-experimental-extensions \
    -static -nostdlib -fuse-ld=lld -T "$R/include/common/test.ld" "$OUT/tile_probe.o" "$OUT/crt.o" "$OUT/sc.o" -o "$OUT/tile_probe.elf"
$SPIKE -p1 --isa=rv64gcv_zfh_zvfh_matrix "$OUT/tile_probe.elf"
