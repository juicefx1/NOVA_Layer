"""Keyed benchmark from BIB camera originals (ARRI ALEXA 35, ACES linear EXR 5592x1920, blue screen).
Converted AP0 -> AP1 (ACEScg). A 16:9 crop (3413x1920, centred on the subject in the first frame) is resized to 1920x1080 (area) and
exposure-normalised (median luma 0.10). Key in linear light (build_keyed_benchmark.key_frame); foreground
unmixed and despilled along the screen colour; composited in linear light over the CG station
(LIE_101_004_0020 bgA, no people), encoded with LogC3 as a flat log-like plate. Truth = linear key alpha.
Usage: build_bib_benchmark_v2.py SHOT OUT FIRST COUNT [CG_FIRST] [BOX x0,y0,x1,y1] [SCREEN blue|green] [PLATE main1/v001]
v2 (2026-12-01): screen colour and plate folder are arguments (v1 was blue-only, main1/v001); the subject
centre, the vignette flattening and the key all use build_keyed_benchmark.screen_signal for that screen."""
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import Imath
import numpy as np
import OpenEXR
from PIL import Image

T = Path.home() / "mnt/NOVA_Layer/02_Source/tools/build_keyed_benchmark.py"
spec = importlib.util.spec_from_file_location("kb", T); kb = importlib.util.module_from_spec(spec); spec.loader.exec_module(kb)
shot, out, first, count = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
cg_first = int(sys.argv[5]) if len(sys.argv) > 5 else 1001
# subject box in the 1920x1080 crop: keeps the lens vignette corners (dark, not screen) out of the
# subject component, which would otherwise be the largest "opaque" region
box = tuple(int(v) for v in sys.argv[6].split(",")) if len(sys.argv) > 6 and sys.argv[6] != "-" else (360, 0, 1560, 1080)
SCREEN = sys.argv[7] if len(sys.argv) > 7 else "blue"
PLATE = sys.argv[8] if len(sys.argv) > 8 else "main1/v001"
SRC = Path.home() / f"mnt/Matte_data/{shot}/plates/{PLATE}/{shot}_{PLATE.replace('/', '_')}.%04d.exr"
CG = Path.home() / "mnt/Matte_data/LIE_101_004_0020/lighting/images/bgA/v001/LIE_101_004_0020_bgA_filtered.%04d.exr"
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
# ACES2065-1 (AP0) -> ACEScg (AP1): AP0 primaries are so wide that a blue screen is nearly neutral in
# AP0 RGB and the colour-difference key inverts; the key and composite run in AP1.
AP0_TO_AP1 = np.array([[1.4514393161, -0.2365107469, -0.2149285693],
                       [-0.0765537734, 1.1762296998, -0.0996759264],
                       [0.0083161484, -0.0060324498, 0.9977163014]], np.float32)


def load(path, chans):
    e = OpenEXR.InputFile(str(path)); w = e.header()["dataWindow"]
    W, H = w.max.x - w.min.x + 1, w.max.y - w.min.y + 1
    return np.dstack([np.frombuffer(e.channel(c, Imath.PixelType(Imath.PixelType.FLOAT)), np.float32).reshape(H, W) for c in chans])


def cg(n):
    rgb = cv2.resize(load(str(CG) % n, ("Ci.r", "Ci.g", "Ci.b")), (1920, 1080), interpolation=cv2.INTER_AREA)
    return np.maximum(rgb * (0.10 / max(float(np.median(rgb @ LUMA)), 1e-4)), 0)


# crop centre from the first frame: non-blue (subject) pixels' median x
full = load(str(SRC) % first, "RGB") @ AP0_TO_AP1.T
small = cv2.resize(full, (full.shape[1] // 8, full.shape[0] // 8), interpolation=cv2.INTER_AREA)
sc = 2 if SCREEN == "blue" else 1  # screen channel; subject = not dominated by it (v1 rule, any screen)
others = [c for c in range(3) if c != sc]
subject = (small[..., sc] < 1.4 * small[..., others].max(axis=2)) & (small @ LUMA > np.percentile(small @ LUMA, 20))
cx = int(np.median(np.nonzero(subject)[1]) * 8) if subject.any() else full.shape[1] // 2
cw = round(full.shape[0] * 16 / 9); x0 = int(np.clip(cx - cw // 2, 0, full.shape[1] - cw))
scale = None
# a long window is built in parts (one VM call each): later parts reuse the first part's crop and exposure
import os  # noqa: E402
if os.environ.get("KBB_X0"): x0 = int(os.environ["KBB_X0"])
if os.environ.get("KBB_SCALE"): scale = float(os.environ["KBB_SCALE"])
for sub in ("frames", "keyer", "masks", "valid", "plate"):
    (out / sub).mkdir(parents=True, exist_ok=True)
previous, stats = None, []
for i in range(count):
    n = first + i
    lin = cv2.resize(np.maximum(load(str(SRC) % n, "RGB")[:, x0:x0 + cw] @ AP0_TO_AP1.T, 0), (1920, 1080),
                     interpolation=cv2.INTER_AREA)
    if scale is None:
        scale = 0.10 / max(float(np.median(lin @ LUMA)), 1e-5)
    lin = lin * scale
    # the lens vignette darkens the screen towards the edges far more than the keyer's global
    # screen level allows; key on a copy flattened by a smooth gain (alpha is unchanged by a smooth
    # multiplicative gain, which scales the pixel and its clean plate alike)
    sig = kb.screen_signal(lin, SCREEN)
    scr = (sig > 0.25 * np.percentile(sig, 90)).astype(np.float32)
    illum, wgt = kb.blur_mean(sig[..., None], scr, 120.0)  # the screen signal itself, not luma
    il = np.where(wgt > 1e-3, illum[..., 0], np.nan)
    il = np.where(np.isfinite(il), il, np.nanmedian(il))
    gain = (np.nanmedian(il[scr > 0]) / np.maximum(il, 1e-4)).astype(np.float32)[..., None]
    r = kb.key_frame(lin * gain, SCREEN, box, (0, 1080), previous, foreground_signal=bool(os.environ.get("KBB_FGSIG")))
    previous = r["mask"]
    a3 = r["key"][..., None]
    clean = r["clean"] / gain
    fg = kb.despill_along_screen(np.maximum((lin - (1 - a3) * clean) / np.maximum(a3, 0.02), 0), clean, r["key"])
    swap = r["screen_backed"][..., None]
    comp = np.where(swap, a3 * fg + (1 - a3) * cg(cg_first + i), lin)
    enc = lambda x: np.round(np.clip(kb.linear_to_logc3(x), 0, 1) * 255).astype(np.uint8)  # noqa: E731
    sv = lambda arr, d, name: Image.fromarray(arr).save(out / d / name, compress_level=1)  # noqa: E731
    sv(enc(comp), "frames", f"frame_{n:04d}.png"); sv(enc(lin), "plate", f"frame_{n:04d}.png")
    sv(np.round(r["alpha"] * 255).astype(np.uint8), "keyer", f"frame_{n:06d}.png")
    sv((r["mask"] * 255).astype(np.uint8), "masks", f"mask_{n:04d}.png")
    sv((r["valid"] * 255).astype(np.uint8), "valid", f"valid_{n:04d}.png")
    stats.append({"frame": n, "key_noise_bg_fg_low_high": [round(float(v), 4) for v in r["noise"]],
                  "soft_px": int(((r["alpha"] > 0.05) & (r["alpha"] < 0.95)).sum())})
json.dump({"shot": shot, "first": first, "count": count, "crop_x0": x0, "crop_w": cw, "exposure_scale": scale,
           "box": box, "background": "CG LIE_101_004_0020 bgA", "background_first": cg_first, "screen": SCREEN, "plate": PLATE,
           "method": "linear-light colour-difference key on the ACES linear camera original; unmixed + despilled "
                     "foreground over CG in linear light; LogC3-encoded frames", "frames": stats},
          open(out / ("benchmark.json" if not os.environ.get("KBB_PART") else f"benchmark_part{os.environ['KBB_PART']}.json"), "w"), indent=1)
print(out.name, count, "frames, crop x0", x0, "scale", round(scale, 3))
