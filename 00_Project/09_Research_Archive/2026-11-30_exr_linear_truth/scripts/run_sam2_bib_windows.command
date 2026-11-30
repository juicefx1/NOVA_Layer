#!/bin/bash
# Double-click (Finder): SAM 2.1 Small tracking on 4 windows of BIB_101_051 0410 / 0480 (camera-original linear keys)
# (threshold check for shot rule v5), then shape change on ideal vs SAM masks. ~3-5 min.
cd "$(dirname "$0")/../02_Source" || exit 1
source .venv/bin/activate
unset NOVA_BIREFNET_RUNTIME NOVA_TRACKER
export NOVA_SAM2_CHECKPOINT="$(cd .. && pwd)/03_AI/models/sam2.1_hiera_small.pt"
B=../06_Test/benchmarks
LOG="../Claude outputs/sam2_bib_windows.log"
: > "$LOG"
SPECS="kbb_051_0410:1001 kbb_051_0410b:1035 kbb_051_0480:1001 kbb_051_0480b:1050"
for spec in $SPECS; do
  n=${spec%%:*}; a=${spec##*:}; b=$((a+11))
  echo "== $n $a-$b" | tee -a "$LOG"
  python tools/comfyui_matting_benchmark.py track --tracker sam2 \
    --frames $B/$n/frames --masks $B/$n/masks --truth $B/$n/keyer \
    --out $B/$n/sam2s_shape_masks --range $a-$b --master $a --rows 45:1030 2>&1 | tail -2 | tee -a "$LOG"
done
SPECS="kbb_051_0410:1001 kbb_051_0410b:1035 kbb_051_0480:1001 kbb_051_0480b:1050"
import os, sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, "tools")
from research_fusion_benchmark import index, load_alpha
from nova_layer.app.shot_analysis import analyze_shot
B = Path("../06_Test/benchmarks")
print("clip                   ideal   SAM 2.1 Small")
for spec in os.environ["SPECS"].split():
    n, a = spec.split(":"); a = int(a); ks = list(range(a, a + 12))
    F = index(B / n / "frames"); row = f"{n:22s}"
    for sub in ("masks", "sam2s_shape_masks"):
        M = index(B / n / sub)
        s = [(np.asarray(Image.open(F[k]).convert("RGB")), load_alpha(M[k]) > 0.5) for k in ks if k in M and k in F]
        row += f"{analyze_shot(s, [k for k in ks if k in M and k in F]).deformation:12.3f}"
    print(row)
PY
echo "DONE" | tee -a "$LOG"
echo "Finished. You can close this window."
