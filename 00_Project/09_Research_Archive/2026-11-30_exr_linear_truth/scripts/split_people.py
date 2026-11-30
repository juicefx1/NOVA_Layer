"""Split a group roto (one mask over several people) into per-person initial masks for tracking:
SAM 3.1 text detection ("person:40", individual masks) on the master frame; keep instances that lie
mostly inside the group mask (>= 60 % of their area, >= 3000 px); clip each to the group mask and
make them disjoint (smaller instance on top). Parts of the group that no person instance covers
(carried bags, a person the detector missed) become extra objects: connected components >= 3000 px. Usage: split_people.py BENCH MASTER DET_PREFIX"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

B = Path.home() / "mnt/NOVA_Layer/06_Test/benchmarks"
DET = Path.home() / "mnt/juicefx/ComfyUI/temp/sam3_det"
bench, master, prefix = sys.argv[1], int(sys.argv[2]), sys.argv[3]
group = cv2.imread(str(B / bench / "masks" / f"mask_{master:04d}.png"), 0) > 0
people = []
for f in sorted(DET.glob(f"{prefix}_p*.png")):
    m = np.asarray(Image.open(f)) > 32768
    area = int(m.sum())
    if area < 3000:
        continue
    inside = float((m & group).sum()) / area
    if inside >= 0.6:
        people.append((m & group, f.name, inside, area))
owner = np.full(group.shape, -1, np.int32)
order = sorted(range(len(people)), key=lambda i: -people[i][0].sum())
for i in order:  # small instances on top of large ones (a child in front of an adult)
    owner[people[i][0]] = i
leftover = cv2.morphologyEx((group & (owner < 0)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
count, labels, stats, _ = cv2.connectedComponentsWithStats(leftover, connectivity=8)
for c in range(1, count):
    if stats[c, cv2.CC_STAT_AREA] >= 3000:
        owner[labels == c] = len(people)
        people.append((labels == c, "leftover", 1.0, int(stats[c, cv2.CC_STAT_AREA])))
out = B / bench / "people"; out.mkdir(exist_ok=True)
covered = owner >= 0
for i, (m, name, inside, area) in enumerate(people):
    Image.fromarray(((owner == i) * 255).astype(np.uint8)).save(out / f"person_{i:02d}.png")
print(bench, "people", len(people), "group coverage", round(float((covered & group).sum() / group.sum()), 3))
vis = cv2.imread(str(B / bench / "frames" / f"frame_{master:04d}.png"))
rng = np.random.default_rng(1)
for i in range(len(people)):
    vis[owner == i] = (0.4 * vis[owner == i] + 0.6 * rng.integers(60, 255, 3)).astype(np.uint8)
vis[group & ~covered] = (0.5 * vis[group & ~covered] + [0, 0, 120]).astype(np.uint8)
cv2.imwrite(str(Path.home() / f"mnt/NOVA_Layer/06_Test/reports/people_{bench}.jpg"), cv2.resize(vis, None, fx=0.4, fy=0.4))
