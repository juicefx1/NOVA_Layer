#!/bin/bash
# Double-click (Finder): SAM 2.1 Small tracking on nine benchmark clips (masks only), then the
# shape-change signal of rule v5 measured on ideal, tracker-like and SAM masks. ~10-15 min.
cd "$(dirname "$0")/../02_Source" || exit 1
source .venv/bin/activate
unset NOVA_BIREFNET_RUNTIME NOVA_TRACKER
export NOVA_SAM2_CHECKPOINT="$(cd .. && pwd)/03_AI/models/sam2.1_hiera_small.pt"
B=../06_Test/benchmarks
LOG="../Claude outputs/sam2_shape_check.log"
: > "$LOG"
for spec in kb_102_013_man:60 kb_101_056_flyaway:20 short_hair:101 long_hair:181 kb_101_012_windhair:120 \
            kb_107_012_field:12 kb_102_008_messy:8 kb_116_028_longback:10 kb_102_014_green:10; do
  n=${spec%%:*}; a=${spec##*:}; b=$((a+11))
  echo "== $n $a-$b" | tee -a "$LOG"
  python tools/comfyui_matting_benchmark.py track --tracker sam2 \
    --frames $B/$n/frames --masks $B/$n/masks --truth $B/$n/keyer \
    --out $B/$n/sam2s_shape_masks --range $a-$b --master $a --rows 45:1030 2>&1 | tail -2 | tee -a "$LOG"
done
python - <<'PY' 2>&1 | tee -a "$LOG"
import sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, "tools")
from research_fusion_benchmark import index, load_alpha
from nova_layer.app.shot_analysis import analyze_shot
B = Path("../06_Test/benchmarks")
print("clip                   ideal   tracker-like  SAM 2.1 Small   (rule v5: >= 0.035 -> 48 px)")
for spec in ["kb_102_013_man:60", "kb_101_056_flyaway:20", "short_hair:101", "long_hair:181",
             "kb_101_012_windhair:120", "kb_107_012_field:12", "kb_102_008_messy:8",
             "kb_116_028_longback:10", "kb_102_014_green:10"]:
    n, a = spec.split(":"); a = int(a); ks = list(range(a, a + 12))
    F = index(B / n / "frames")
    row = f"{n:22s}"
    for sub in ("masks", "masks_model", "sam2s_shape_masks"):
        d = B / n / sub
        if not d.exists():
            row += f"{'-':>12}"; continue
        M = index(d)
        s = [(np.asarray(Image.open(F[k]).convert("RGB")), load_alpha(M[k]) > 0.5) for k in ks if k in M and k in F]
        f = analyze_shot(s, [k for k in ks if k in M and k in F])
        row += f"{f.deformation:12.3f}"
    print(row)
PY
echo "DONE" | tee -a "$LOG"
echo "Finished. You can close this window."
