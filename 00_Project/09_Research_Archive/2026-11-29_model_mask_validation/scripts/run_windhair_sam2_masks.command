#!/bin/bash
# Double-click (Finder): SAM 2.1 Tiny and Small tracking on the wind-hair benchmark (masks only, ~2 min).
cd "$(dirname "$0")/../02_Source" || exit 1
source .venv/bin/activate
unset NOVA_BIREFNET_RUNTIME NOVA_TRACKER
B=../06_Test/benchmarks/kb_101_012_windhair
LOG="../Claude outputs/windhair_sam2_masks.log"
: > "$LOG"
for model in tiny small; do
  export NOVA_SAM2_CHECKPOINT="$(cd .. && pwd)/03_AI/models/sam2.1_hiera_${model}.pt"
  echo "== SAM 2.1 $model" | tee -a "$LOG"
  python tools/comfyui_matting_benchmark.py track --tracker sam2 \
    --frames $B/frames --masks $B/masks --truth $B/keyer \
    --out $B/sam2${model:0:1}_masks --range 120-143 --master 120 --rows 45:1030 2>&1 | tail -3 | tee -a "$LOG"
done
echo "DONE" | tee -a "$LOG"
echo "Finished. You can close this window."
