"""Per-person merge variants on the crowd benchmark (kr_101_004_sc_a, vendor roto).

Variants from existing renders only (no new inference):
  g8      group mask, 8 px (research model_s8 / app app_g8)
  pp      per-person merge (research model_pp8 / app app_pp8)
  fill    pp, plus the group matte where no part covers the selection (group mask minus parts + 8 px)
  clip    pp limited to the group mask + 8 px (removes halo beyond the selection)
  fillclip both
  union   max(g8, pp)
Research rows use the tracked part masks (kr_101_004_sc_a_oNN/sam2s_shape_masks); app rows have no
saved part masks, so coverage is approximated by pp alpha > 0.05 (+8 px).
Metrics: edge MAE (+/-24 px band of the roto, valid only, rows 45:1030), full-frame MAE (same rows,
valid only), missed subject px (roto > 0.5, alpha < 0.5) and extra px (roto < 0.5, alpha > 0.5).
Usage: gap_fill_study.py [GROUP [FIRST LAST]]"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, maximum_filter, minimum_filter

ROOT = Path(__file__).resolve().parents[4]


def load_alpha(path):  # as tools/research_fusion_benchmark.py (no nova_layer import: runs on py3.10)
    a = np.asarray(Image.open(path))
    if a.ndim == 3:
        a = a[..., 3] if a.shape[2] == 4 else a[..., 0]
    return a.astype(np.float32) / (65535.0 if a.dtype == np.uint16 else 255.0)


def index(folder):
    found = {}
    for path in sorted(folder.glob("*.png")):
        nums = re.findall(r"\d+", path.stem)
        if nums:
            found[int(nums[-1])] = path
    return found


def edge_band(mask, radius=24):  # square (2r+1)^2 window, same as research.fusion.max_filter
    size = 2 * radius + 1
    return maximum_filter(mask, size, mode="nearest") & ~minimum_filter(mask, size, mode="nearest")


B = ROOT / "06_Test/benchmarks"
NAME = sys.argv[1] if len(sys.argv) > 1 else "kr_101_004_sc_a"
G = B / NAME
first, last = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (1041, 1051)
D8 = np.ones((17, 17), bool)
truth, valid, smask, group = (index(G / d) for d in ("keyer", "valid", "masks", "sam2s_shape_masks"))
parts = [index(p / "sam2s_shape_masks") for p in sorted(B.glob(f"{NAME}_o*"))]


def variants(g, p, gm, cover):
    unc = gm & ~binary_dilation(cover, D8)
    near = binary_dilation(gm, D8)
    fill = np.where(unc, np.maximum(p, g), p)
    return {"g8": g, "pp": p, "fill": fill, "clip": p * near, "fillclip": fill * near,
            "union": np.maximum(g, p)}


acc: dict[str, dict[str, list[float]]] = {}
for n in range(first, last + 1):
    t = load_alpha(truth[n]); v = load_alpha(valid[n]) > 0.5
    rows = np.zeros_like(v); rows[45:1030] = True; v &= rows
    band = edge_band(load_alpha(smask[n]) > 0.5) & v
    gm = load_alpha(group[n]) > 0.5
    rc = np.zeros_like(gm)
    for part in parts:
        if n in part:
            rc |= load_alpha(part[n]) > 0.5
    sets = {}
    for k, a in variants(load_alpha(G / "model_s8" / f"frame_{n:06d}.png"),
                         load_alpha(G / "model_pp8" / f"frame_{n:06d}.png"), gm, rc).items():
        sets["research_" + k] = a
    has_app = (G / "app_pp8" / f"frame_{n:06d}.png").exists()
    ap = load_alpha(G / "app_pp8" / f"frame_{n:06d}.png") if has_app else None
    for k, a in ({} if ap is None else variants(load_alpha(G / "app_g8" / f"frame_{n:06d}.png"), ap, gm, ap > 0.05)).items():
        sets["app_" + k] = a
    for k, a in sets.items():
        e = np.abs(a - t)
        r = acc.setdefault(k, {"edge": [], "full": [], "missed": [], "extra": []})
        r["edge"].append(float(e[band].mean())); r["full"].append(float(e[v].mean()))
        r["missed"].append(float(((t > 0.5) & (a < 0.5) & v).sum()))
        r["extra"].append(float(((t < 0.5) & (a > 0.5) & v).sum()))
out = {k: {m: round(float(np.mean(x)), 4 if m in ("edge", "full") else 0) for m, x in r.items()}
       for k, r in acc.items()}
for k, r in out.items():
    print(f"{k:18s} edge {r['edge']:.4f}  full {r['full']:.4f}  missed {r['missed']:7.0f}  extra {r['extra']:7.0f}")
(ROOT / f"Claude outputs/gap_fill_study_{NAME}.json").write_text(json.dumps(out, indent=1))
