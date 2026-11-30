"""Merge per-object 8 px alphas (kr_..._oNN/model_p8) into the group (max) -> GROUP/model_pp8.
Usage: merge_people.py GROUP FIRST LAST"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

B = Path.home() / "mnt/NOVA_Layer/06_Test/benchmarks"
group, first, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
objs = sorted(p for p in B.glob(f"{group}_o*") if (p / "model_p8").is_dir())
out = B / group / "model_pp8"; out.mkdir(exist_ok=True)
for n in range(first, last + 1):
    acc = None
    for o in objs:
        f = o / "model_p8" / f"frame_{n:06d}.png"
        if f.exists():
            a = np.asarray(Image.open(f))
            acc = a if acc is None else np.maximum(acc, a)
    Image.fromarray(acc if acc is not None else np.zeros((1080, 1920), np.uint8)).save(out / f"frame_{n:06d}.png")
print(group, len(objs), "objects merged")
