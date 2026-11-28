"""Normal-map checks: per-frame validity inside the subject and frame-to-frame angular change.
Input: OpenGL-encoded normal PNGs (R=x, G=+y up, B=z), subject mask from benchmark keyer>0.5."""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path.home()/"mnt/NOVA_Layer/02_Source/tools"))
from research_fusion_benchmark import index, load_alpha
T = Path.home()/"mnt/juicefx/ComfyUI/temp"
mapping = json.loads(Path(sys.argv[1]).read_text())   # {"short_hair_100": "ComfyUI_temp_x.png", ...}
def dec(p):
    a = np.asarray(Image.open(T/p).convert("RGB"), np.float32)/255*2-1
    n = np.linalg.norm(a, axis=2, keepdims=True); return a/np.maximum(n,1e-6)
for bench in ("short_hair", "long_hair"):
    keys = sorted(k for k in mapping if k.startswith(bench))
    d = Path.home()/"mnt/NOVA_Layer/06_Test/benchmarks"/bench
    prev = None; angs = []; facing = []
    for k in keys:
        n = int(k.split("_")[-1]); N = dec(mapping[k]); m = load_alpha(index(d/"keyer")[n]) > 0.5
        if N.shape[:2] != m.shape: N = np.asarray(Image.fromarray(((N+1)/2*255).astype(np.uint8)).resize(m.shape[::-1])) / 255*2-1
        facing.append(float((N[...,2][m] > 0).mean()))
        if prev is not None:
            both = m & pm
            cos = np.clip((N*prev).sum(2)[both], -1, 1); angs.append(float(np.degrees(np.arccos(cos)).mean()))
        prev, pm = N, m
    print(bench, "frames", len(keys), "| share of subject pixels facing camera %.3f" % np.mean(facing),
          "| mean frame-to-frame angle change %.2f deg (median of frames %.2f)" % (np.mean(angs), np.median(angs)))
