#!/bin/bash
# SAM 2.1 tracking on the two keyed benchmarks (same setup as the SAM 3.1 ComfyUI test).
cd "$(dirname "$0")/../02_Source" || exit 1
source .venv/bin/activate
B=../06_Test/benchmarks
LOG="../Claude outputs/sam2_compare.log"
: > "$LOG"
for spec in short_hair:100-121:100 long_hair:180-203:180; do
  IFS=: read name range master <<< "$spec"
  echo "== $name" | tee -a "$LOG"
  python tools/comfyui_matting_benchmark.py track --tracker sam2 \
    --frames $B/$name/frames --masks $B/$name/masks --truth $B/$name/keyer \
    --out $B/$name/sam2_masks --range $range --master $master --rows 45:1030 2>&1 | tee -a "$LOG"
done
echo "DONE" | tee -a "$LOG"
