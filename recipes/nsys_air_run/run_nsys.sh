#!/usr/bin/env bash
# Capture an Nsight Systems timeline of a short training run and copy the report to a UC volume.
set -euo pipefail
OUT_DIR="${1:-/Volumes/main/cv_gpu_opt/gpu_opt_artifacts/nsys}"
export PYTHONPATH="$CODE_SOURCE_PATH/src:${PYTHONPATH:-}"

NSYS="$(command -v nsys || true)"
if [ -z "$NSYS" ]; then
  # Option A: rootless install - download NVIDIA's nsight-systems-cli .deb and extract it under /tmp.
  NSYS="$(python -c 'from gpu_opt.probe import install_nsight; b, log = install_nsight("nsys"); print(b or "")')"
fi
[ -n "$NSYS" ] || { echo "nsys not available"; exit 1; }
"$NSYS" --version

REP="/tmp/gpu_opt_train_$(date +%Y%m%d_%H%M%S)"
# cuda,nvtx,osrt = CUDA API/kernels/memcpy + NVTX ranges + OS runtime calls.
# HW counter sampling (--gpu-metrics-devices) is NOT available (ERR_NVGPUCTRPERM), so it is omitted.
"$NSYS" profile -t cuda,nvtx,osrt --sample=none --cpuctxsw=none --force-overwrite=true -o "$REP" \
  python "$CODE_SOURCE_PATH/recipes/nsys_air_run/train_small.py"

mkdir -p "$OUT_DIR"
cp "$REP".nsys-rep "$OUT_DIR"/
echo "Wrote $OUT_DIR/$(basename "$REP").nsys-rep -> download it and open in the Nsight Systems GUI"
