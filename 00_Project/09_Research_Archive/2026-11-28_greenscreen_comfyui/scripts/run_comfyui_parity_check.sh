#!/bin/bash
# End-to-end check of the ComfyUI "parity" profile (1280, 16-bit masks, NOVA resampling) through
# NOVA's real backend on both green-screen clips. ~5 min. Compare with the relay results.
cd "$(dirname "$0")/../02_Source" || exit 1
source .venv/bin/activate
G=../06_Test/reports/greenscreen
LOG="../Claude outputs/comfyui_parity_check.log"
: > "$LOG"
export NOVA_BIREFNET_RUNTIME=comfyui NOVA_COMFYUI_BIREFNET_SIZE=1280 NOVA_COMFYUI_MASK_BITS=16 \
  NOVA_COMFYUI_BIREFNET_RESAMPLE=nova NOVA_COMFYUI_BIREFNET_MODEL=birefnet_hr2k_matting_normfold.safetensors
for spec in fighter:90-119 presenter:100-129; do
  IFS=: read name range <<< "$spec"
  echo "== $name ComfyUI parity profile" | tee -a "$LOG"
  python tools/comfyui_matting_benchmark.py render --runtime comfyui --preset screen \
    --frames $G/$name/frames --masks $G/$name/masks --out $G/$name/comfy_parity \
    --range $range 2>&1 | tail -2 | tee -a "$LOG"
done
echo "DONE" | tee -a "$LOG"
