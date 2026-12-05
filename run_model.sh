#!/bin/bash
# Generic MLIR -> C -> RISC-V matrix ELF -> spike -> logit check, for any model made by generate_models.py.
#   ./run_model.sh MODEL [spike|host]
#   MODEL = resnet101 | vit_b16 | whisper_tiny | moonshine_tiny   (needs MODEL.mlir, input_MODEL.bin, ref_MODEL.bin [, ids_MODEL.bin] in $DATA)
# Env:  DATA=dir with those files (default .)     TRACE=1|0 (default 1: instruction histogram; 0: fast run, no trace)
#       BUILD=dir to build in (default ./build_MODEL)
#       ACT=0 keeps transformer activations fp32 (default: fp16 between GEMMs, --act-fp16)
#       VEC=0 turns off the RVV elementwise/softmax kernels (transformers)
#       FLAGS="..." overrides the lower_to_c.py flags      R, CL, SPIKE as in build_and_run.sh
#       host mode: gcc build of the same model.c (EMU_FP16=1 also emulates the fp16 matrix unit's rounding) -- no spike needed
set -euo pipefail
cd "$(dirname "$0")"; HERE=$PWD
M="${1:?usage: run_model.sh MODEL [spike|host]}"; MODE="${2:-spike}"
DATA="$(realpath "${DATA:-.}")"
R="${R:-$HOME/test/riscv-dnn}"
CL="${CL:-$HOME/test/llvm-project/build/bin/clang}"
SPIKE="${SPIKE:-$HOME/test/spike-install/bin/spike}"
OUT="${BUILD:-$HERE/build_$M}"; mkdir -p "$OUT"

case "$M" in
  resnet101) DEF="--fp16-weights --fold-pad --fuse-bn --fold-pool --nhwc-fp16 --fuse-epilogue --fuse-pool-bn" ;;
  *)         DEF="--fp16-weights --fold-pad --fuse-bn --fold-pool --f64-to-f32"
             [ "${VEC:-1}" = "1" ] && DEF="$DEF --vectorize"         # VEC=0: scalar elementwise/softmax loops (old behaviour)
             [ "${ACT:-1}" = "1" ] && DEF="$DEF --act-fp16" ;;       # ACT=0: keep activations fp32 between GEMMs
esac
RVVF=""; [ "${VEC:-1}" = "1" ] && [ "$M" != "resnet101" ] && RVVF="-DRVM_USE_RVV=1"
# faster GEMM kernel (rvm_gemm_fast.h): transformer models only, never for the ResNets; FASTGEMM=0 turns it off
[ "${FASTGEMM:-1}" = "1" ] && [ "$M" != "resnet101" ] && RVVF="$RVVF -DRVM_GEMM_FAST"
FLAGS="${FLAGS:-$DEF}"

IN=(--input in0.bin); cp "$DATA/input_$M.bin" "$OUT/in0.bin"
if [ -f "$DATA/ids_$M.bin" ]; then cp "$DATA/ids_$M.bin" "$OUT/in1.bin"; IN+=(--input in1.bin); fi
python3 lower_to_c.py "$DATA/$M.mlir" "$OUT" "${IN[@]}" $FLAGS

if [ "$MODE" = "host" ]; then
  EMU=""; [ "${EMU_FP16:-1}" = "1" ] && EMU="-DEMU_FP16_IN -DEMU_FP16_OUT"
  gcc -DHOST $EMU -O2 -I"$HERE" -I"$OUT" -o "$OUT/host" "$OUT/model.c" -lm
  "$OUT/host" > "$OUT/run_stdout.log"
  python3 compare_logits.py "$OUT/run_stdout.log" "$DATA/ref_$M.bin"
  exit 0
fi

F="--target=riscv64-unknown-elf -march=rv64gv0p10zfh0p1 -menable-experimental-extensions \
   -mabi=lp64d -mcmodel=medany -static -O2 -ffast-math $RVVF -fno-common -fno-builtin-printf -std=gnu99 -g \
   -I/usr/include/newlib -I$R/include -I$R/include/matrix -I$R/include/common -I$R/src -I$HERE -I$OUT"
$CL $F -c "$OUT/model.c"                 -o "$OUT/model.o"
$CL $F -c "$R/include/common/crt.S"      -o "$OUT/crt.o"
$CL $F -c "$R/include/common/syscalls.c" -o "$OUT/sc.o"
$CL --target=riscv64-unknown-elf -march=rv64gv0p10zfh0p1 -menable-experimental-extensions \
    -static -nostdlib -fuse-ld=lld -T "$R/include/common/test.ld" \
    "$OUT/model.o" "$OUT/crt.o" "$OUT/sc.o" -o "$OUT/$M.elf"
ls -lh "$OUT/$M.elf"

TRACE="${TRACE:-1}"
ISA=rv64gcv_zfh_zvfh_matrix
set +e
if [ "$TRACE" = "1" ]; then
  $SPIKE -p1 --isa=$ISA -l "$OUT/$M.elf" 2>&1 >"$OUT/run_stdout.log" \
   | awk '{for(i=1;i<=NF;i++) if($i ~ /^\(0x/){m=$(i+1); gsub(/"/,"",m); c[m]++; break}} END{for(k in c) print c[k],k}' \
   | sort -rn > "$OUT/mnemonic_histogram.txt"
  echo "spike exit code: ${PIPESTATUS[0]}"
else
  time $SPIKE -p1 --isa=$ISA "$OUT/$M.elf" > "$OUT/run_stdout.log"
  echo "spike exit code: $?"
fi
set -e
python3 compare_logits.py "$OUT/run_stdout.log" "$DATA/ref_$M.bin"
if [ "$TRACE" = "1" ]; then
  echo "total instructions: $(awk '{s+=$1} END{print s}' "$OUT/mnemonic_histogram.txt")"
  echo "== matrix instructions =="
  grep -E "^[0-9]+ (mset|ml[a-z]*e[0-9]+\.|ms[a-z]*e[0-9]+\.|mf)" "$OUT/mnemonic_histogram.txt" || echo "none found"
  echo "== top 15 mnemonics =="; head -15 "$OUT/mnemonic_histogram.txt"
fi
