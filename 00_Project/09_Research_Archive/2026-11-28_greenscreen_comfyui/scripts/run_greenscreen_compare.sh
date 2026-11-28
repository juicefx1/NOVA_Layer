#!/bin/bash
# Green-screen clips: BiRefNet HR-2K, screen preset — default ONNX (CPU, 1280) vs ComfyUI (MPS, 1280).
# Needs ComfyUI (juicefx) running with --gpu-only and the NovaBiRefNetResolution node installed.
cd "$(dirname "$0")/../02_Source" || exit 1
source .venv/bin/activate
G=../06_Test/reports/greenscreen
LOG="../Claude outputs/greenscreen_compare.log"
: > "$LOG"
for spec in fighter:90-119 presenter:100-129; do
  IFS=: read name range <<< "$spec"
  echo "== $name ComfyUI 1280" | tee -a "$LOG"
  NOVA_BIREFNET_RUNTIME=comfyui NOVA_COMFYUI_BIREFNET_SIZE=1280 \
  NOVA_COMFYUI_BIREFNET_MODEL=birefnet_hr2k_matting_normfold.safetensors \
    python tools/comfyui_matting_benchmark.py render --runtime comfyui --preset screen \
      --frames $G/$name/frames --masks $G/$name/masks --out $G/$name/comfy_hr2k_1280 \
      --range $range 2>&1 | tail -3 | tee -a "$LOG"
  echo "== $name ONNX default (HR-2K 1280, CPU)" | tee -a "$LOG"
  env -u NOVA_BIREFNET_RUNTIME \
    python tools/comfyui_matting_benchmark.py render --runtime onnx --preset screen \
      --frames $G/$name/frames --masks $G/$name/masks --out $G/$name/onnx_hr2k \
      --range $range 2>&1 | tail -3 | tee -a "$LOG"
done
echo "DONE" | tee -a "$LOG"
