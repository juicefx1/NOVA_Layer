"""Pop-free keyframe workflow (keys every K frames; one pooled model trained on all key frames,
same features / sampling / valid-truth filter as fh_keyframes.py).
  pall : the pooled model predicts EVERY frame, key frames included (no pasted key)
  ease : pall + the key correction (key - prediction at the key) carried to neighbouring frames
         with DIS optical flow (on the plate) and faded linearly to zero at the next/previous key;
         at a key the output equals the key
Writes all frames of the run: fh_np_pall<K>_<run>, fh_np_ease<K>_<run>.
Usage: fh_nopop.py RUN K"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path.home() / "mnt/NOVA_Layer/02_Source/tools"))
from fh_features import RUNS, B  # noqa: E402
from research_fusion_benchmark import index, load_alpha  # noqa: E402

run, K = sys.argv[1], int(sys.argv[2])
clip, a, b, mdir, d8, d48 = RUNS[run]
CACHE = Path.home() / "fhc"
rng = np.random.default_rng(0)
V = index(B / clip / "valid") if (B / clip / "valid").exists() else None
T, F, A8 = index(B / clip / "keyer"), index(B / clip / "frames"), index(B / clip / d8)
keys = list(range(a, b + 1, K))
cap = max(10000, 40000 // len(keys))
Xs, ys, ws = [], [], []
for k in keys:
    d = np.load(CACHE / f"{run}_{k}.npz")
    X, t = d["X"].astype(np.float32), d["t"].astype(np.float32)
    w = int(d["shape"][1])
    use = ((d["idx"] // w) >= 45) & ((d["idx"] // w) < 1030)
    if V:
        use &= load_alpha(V[k]).reshape(-1)[d["idx"]] > 0.5
    X, t = X[use], t[use]
    inter = (np.abs(X[:, 2]) > 0.05) | ((X[:, 1] > 0.02) & (X[:, 1] < 0.98)) | ((X[:, 0] > 0.02) & (X[:, 0] < 0.98))
    i1, i0 = np.flatnonzero(inter), np.flatnonzero(~inter)
    n1, n0 = min(cap, len(i1)), min(cap, len(i0))
    pick = np.concatenate([rng.choice(i1, n1, replace=False), rng.choice(i0, n0, replace=False)])
    Xs.append(X[pick]); ys.append(t[pick])
    ws.append(np.concatenate([np.full(n1, len(i1) / max(n1, 1)), np.full(n0, len(i0) / max(n0, 1))]))
model = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.08, max_leaf_nodes=63,
                                      min_samples_leaf=80, l2_regularization=1.0, random_state=0)
model.fit(np.concatenate(Xs), np.concatenate(ys), sample_weight=np.concatenate(ws))

pred = {}
for k in range(a, b + 1):
    d = np.load(CACHE / f"{run}_{k}.npz")
    a8 = load_alpha(A8[k]).astype(np.float32)
    flat = a8.reshape(-1).copy()
    flat[d["idx"]] = np.clip(model.predict(d["X"].astype(np.float32)), 0, 1)
    pred[k] = flat.reshape(a8.shape)
corr = {k: load_alpha(T[k]).astype(np.float32) - pred[k] for k in keys}
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
gray = {k: cv2.cvtColor(np.asarray(Image.open(F[k]).convert("RGB")), cv2.COLOR_RGB2GRAY) for k in range(a, b + 1)}
h, w = pred[a].shape
gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))


def carried(key, k):
    """The key's correction moved to frame k: chain flows k -> ... -> key one frame at a time."""
    mx, my = gx.copy(), gy.copy()
    step = 1 if key > k else -1
    for j in range(k, key, step):
        fl = dis.calc(gray[j], gray[j + step], None)
        fx = cv2.remap(fl[..., 0], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        fy = cv2.remap(fl[..., 1], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mx, my = mx + fx, my + fy
    return cv2.remap(corr[key], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


outp, oute = B / clip / f"fh_np_pall{K}_{run}", B / clip / f"fh_np_ease{K}_{run}"
outp.mkdir(exist_ok=True); oute.mkdir(exist_ok=True)
save = lambda arr, p: Image.fromarray((np.clip(arr, 0, 1) * 65535 + 0.5).astype(np.uint16)).save(p)
for k in range(a, b + 1):
    save(pred[k], outp / f"frame_{k:06d}.png")
    prev = max(x for x in keys if x <= k)
    nxt = [x for x in keys if x > k]
    if k == prev:
        e = pred[k] + corr[k]
    else:
        span = (nxt[0] - prev) if nxt else K
        e = pred[k] + (1 - (k - prev) / span) * carried(prev, k)
        if nxt:
            e += (1 - (nxt[0] - k) / span) * carried(nxt[0], k)
    save(e, oute / f"frame_{k:06d}.png")
print(run, "K", K, "keys", keys)
