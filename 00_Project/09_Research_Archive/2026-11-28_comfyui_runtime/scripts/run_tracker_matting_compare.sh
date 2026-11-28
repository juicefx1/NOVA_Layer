#!/bin/bash
# Final-alpha comparison: BiRefNet HR-2K (ONNX, hair preset) driven by SAM 2.1 vs SAM 3.1 masks.
cd "$(dirname "$0")/../02_Source" || exit 1
source .venv/bin/activate
unset NOVA_BIREFNET_RUNTIME
B=../06_Test/benchmarks
LOG="../Claude outputs/tracker_matting_compare.log"
: > "$LOG"
for spec in short_hair:101-121 long_hair:181-203; do
  IFS=: read name range <<< "$spec"
  for tr in sam2_masks sam3_chunk7_masks; do
    echo "== render $name from $tr" | tee -a "$LOG"
    python tools/comfyui_matting_benchmark.py render --runtime onnx \
      --frames $B/$name/frames --masks $B/$name/$tr \
      --out $B/$name/hr2k_from_$tr --range $range 2>&1 | tail -1 | tee -a "$LOG"
  done
  echo "== score $name" | tee -a "$LOG"
  python tools/comfyui_matting_benchmark.py score --truth $B/$name/keyer --masks $B/$name/masks \
    --detail $B/$name/hr2k --detail $B/$name/hr2k_from_sam2_masks \
    --detail $B/$name/hr2k_from_sam3_chunk7_masks --range $range --rows 45:1030 2>&1 | tee -a "$LOG"
done
echo "DONE" | tee -a "$LOG"
