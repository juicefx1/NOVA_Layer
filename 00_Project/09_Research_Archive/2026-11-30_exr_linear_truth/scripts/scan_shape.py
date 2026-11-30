"""Scan a screen shot for 12-frame windows by shape change of the key mask (ideal mask), to pick
new benchmark ranges near the rule v5 threshold. Usage: scan_shape.py MOVIE SCREEN BOX FIRST COUNT
Prints per-window mean shape change (1 - IoU of consecutive centre-aligned masks)."""
import importlib.util
import sys
import tempfile
from pathlib import Path

import numpy as np

T = Path.home() / "mnt/NOVA_Layer/02_Source/tools/build_keyed_benchmark.py"
spec = importlib.util.spec_from_file_location("kb", T)
kb = importlib.util.module_from_spec(spec); spec.loader.exec_module(kb)
movie, screen, box, first, count = sys.argv[1], sys.argv[2], tuple(int(v) for v in sys.argv[3].split(",")), int(sys.argv[4]), int(sys.argv[5])
deform, prev, area = [], None, []
with tempfile.TemporaryDirectory() as tmp:
    for n, p in enumerate(kb.extract_frames(Path(movie), first, count, Path(tmp))):
        try:
            r = kb.key_frame(kb.load_rgb(p), screen, box, (40, 1035), prev)
        except SystemExit:
            deform.append(np.nan); prev = None; area.append(0); continue
        m = r["mask"]; area.append(int(m.sum()))
        if prev is not None:
            ys, xs = np.nonzero(m); pys, pxs = np.nonzero(prev)
            c = np.roll(np.roll(prev, int(round(ys.mean() - pys.mean())), 0), int(round(xs.mean() - pxs.mean())), 1)
            deform.append(1 - (m & c).sum() / max((m | c).sum(), 1))
        else:
            deform.append(np.nan)
        prev = m
d = np.array(deform)
for s in range(0, count - 11, 6):
    w = d[s + 1:s + 12]
    print(f"{first + s:4d}-{first + s + 11:4d}  shape {np.nanmean(w):.3f}  area {np.mean(area[s:s + 12]) / 1e3:.0f}k")
