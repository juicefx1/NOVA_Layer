#!/bin/bash
# Fairness check: SAM 2.1 Small (instead of Tiny) tracking + HR-2K final alpha on both benchmarks.
cd "$(dirname "$0")/../02_Source" || exit 1
source .venv/bin/activate
unset NOVA_BIREFNET_RUNTIME NOVA_TRACKER
export NOVA_SAM2_CHECKPOINT="$(cd .. && pwd)/03_AI/models/sam2.1_hiera_small.pt"
B=../06_Test/benchmarks
LOG="../Claude outputs/sam2_small_compare.log"
: > "$LOG"
for spec in short_hair:100-121:100:101-121 long_hair:180-203:180:181-203; do
  IFS=: read name range master rrange <<< "$spec"
  echo "== track $name (SAM 2.1 Small)" | tee -a "$LOG"
  python tools/comfyui_matting_benchmark.py track --tracker sam2 \
    --frames $B/$name/frames --masks $B/$name/masks --truth $B/$name/keyer \
    --out $B/$name/sam2s_masks --range $range --master $master --rows 45:1030 2>&1 | tail -1 | tee -a "$LOG"
  python tools/comfyui_matting_benchmark.py render --runtime onnx \
    --frames $B/$name/frames --masks $B/$name/sam2s_masks \
    --out $B/$name/hr2k_from_sam2s_masks --range $rrange 2>&1 | tail -1 | tee -a "$LOG"
  python tools/comfyui_matting_benchmark.py score --truth $B/$name/keyer --masks $B/$name/masks \
    --detail $B/$name/hr2k_from_sam2_masks --detail $B/$name/hr2k_from_sam2s_masks \
    --detail $B/$name/hr2k_from_sam3_chunk7_masks --range $rrange --rows 45:1030 2>&1 | tee -a "$LOG"
done
echo "DONE" | tee -a "$LOG"
