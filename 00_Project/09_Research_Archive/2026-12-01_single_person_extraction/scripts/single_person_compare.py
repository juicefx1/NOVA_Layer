"""One person, no matte: click + SAM 2.1 tracking vs person detection + re-detection checks (Mac).

Benchmarks (built by build_gift_0211_benchmark.py / build_gift_0140_hero.py):
  kg_101_045_0211       361 frames, artist cutout truth on 72 frames -> mask IoU + 8 px matte scores
  kg_101_045_0140_hero  233 frames, loose HERO matte -> identity only (does the track stay on him?)
Methods (same click for all: the centroid of the truth / HERO core on the first frame):
  click    SAM 2.1 image mask from the click, tracked with SAM 2.1 Small (the app today)
  det      SAM 3.1 person detection on the first frame, the instance under the click, tracked the same
  app      the product wrapper IdentityRecheckPropagation (identity_recheck_v1): whole range in one
           SAM 2 call, overlap-only matching, every K frames
  memory   ablation of correct: the same propagate_with_corrections path, no re-detection
  correct  det, tracked once per chunk with SAM 2 memory kept; every K frames detect again and, where
           the track no longer matches its detection (IoU < REDO), add the detection as a SAM 2
           correction keyframe and track the chunk again (METHODS=correct)
  verify   det, plus every K frames: detect people again, match the tracked person (IoU with the track,
           DINOv2 appearance vs the first frame, colour histogram); if the track drifted from its
           detection (IoU < REDO) or was lost, restart tracking from the matched detection
Tracking runs in chunks of CHUNK frames (memory); each chunk starts from the last mask of the one before.
Matting (0211 only): BiRefNet HR-2K via the ComfyUI fast runtime, recipe birefnet_onnx 8 px, on the
truth frames, plus the truth mask itself as an upper bound ("truth").
Writes <bench>/<method>_masks, <bench>/<method>_m8, and Claude outputs/single_person_compare.json."""
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "02_Source/src"))
from nova_layer.adapters.capabilities.comfyui_sam3_detect import ComfyUISam3PersonDetector  # noqa: E402
from nova_layer.app.alpha_extraction import recipe_options  # noqa: E402
from nova_layer.app.alpha_extraction import create_matting_engine  # noqa: E402,I001
from nova_layer.app.capability_selection import (  # noqa: E402
    select_interactive_segmentation,
    select_temporal_propagation,
)
from nova_layer.app.inference_runtime import apply_matting_runtime  # noqa: E402
from nova_layer.app.video_extraction_service import (  # noqa: E402
    FrameExtractionInput,
    VideoExtractionService,
)
from nova_layer.domain.models import AlphaExtractionRecipe, GuidancePoint  # noqa: E402
from nova_layer.ports.capabilities import VideoFrame  # noqa: E402

BENCH = ROOT / "06_Test/benchmarks"
OUT = ROOT / "Claude outputs/single_person_compare.json"
K, CHUNK, REDO = int(os.environ.get("K", 24)), 90, 0.85
METHODS = [m for m in os.environ.get("METHODS", "click,det,verify").split(",") if m]
ONLY = os.environ.get("BENCHES", "kg_101_045_0211,kg_101_045_0140_hero").split(",")
report = json.loads(OUT.read_text()) if OUT.exists() else {}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def save():
    OUT.write_text(json.dumps(report, indent=1, default=float))


def png(path):
    return np.asarray(Image.open(path).convert("L"))


# ---------------------------------------------------------------- appearance (DINOv2 + colour)
_dino = None


def dino():
    global _dino
    if _dino is None:
        import torch
        from transformers import AutoModel
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        model = AutoModel.from_pretrained(str(ROOT / "03_AI/models/reid/dinov2-base")).to(dev).eval()
        _dino = (model, dev, torch)
    return _dino


def embed(rgb, mask):
    model, dev, torch = dino()
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    pad = int(0.1 * max(y1 - y0, x1 - x0))
    y0, x0 = max(0, y0 - pad), max(0, x0 - pad)
    y1, x1 = min(rgb.shape[0], y1 + pad), min(rgb.shape[1], x1 + pad)
    crop = cv2.resize(rgb[y0:y1, x0:x1], (224, 224), interpolation=cv2.INTER_AREA)
    m = cv2.resize(mask[y0:y1, x0:x1].astype(np.uint8), (16, 16), interpolation=cv2.INTER_AREA) > 0
    x = (crop.astype(np.float32) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    t = torch.from_numpy(x.transpose(2, 0, 1)[None].astype(np.float32)).to(dev)
    with torch.no_grad():
        tok = model(pixel_values=t).last_hidden_state[0, 1:].reshape(16, 16, -1).cpu().numpy()
    v = tok[m].mean(0) if m.any() else tok.reshape(256, -1).mean(0)
    return v / np.linalg.norm(v)


def hist(rgb, mask):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    h = cv2.calcHist([lab], [1, 2], mask.astype(np.uint8), [16, 16], [0, 256, 0, 256]).ravel()
    return h / max(h.sum(), 1)


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


# ---------------------------------------------------------------- tracking
seg = select_interactive_segmentation().capability
tracker = select_temporal_propagation().capability
detector = ComfyUISam3PersonDetector()
detector.ensure_ready()


def propagate(frames, start, seed, stop):
    """Track seed from frame `start` forward to `stop` (inclusive) in chunks; returns {n: mask}."""
    out = {start: seed}
    numbers = [n for n in sorted(frames) if start <= n <= stop]
    i = 0
    while i < len(numbers) - 1:
        chunk = numbers[i:i + CHUNK]
        m0 = out[chunk[0]]
        res = tracker.propagate(
            master_frame=chunk[0], target_frames=chunk[1:],
            reference_mask=f"sp_{chunk[0]}", reference_mask_data=np.where(m0, 255, 0).astype(np.uint8),
            frames=[VideoFrame(n, frames[n]()) for n in chunk],
        )
        for r in res:
            out[int(r.frame_number)] = np.asarray(r.mask) > 127
        i += CHUNK - 1
    return out


def match(rgb, tracked, dets, ref_e):
    """The detection that is the tracked person: most overlap with the track among those that look
    like the first frame's person (DINOv2 cos > 0.6); if none overlaps (track lost), the most
    similar detection with cos > 0.75. Returns (mask, info) or (None, info)."""
    ranked = sorted(((iou(d, tracked), i) for i, d in enumerate(dets)), reverse=True)
    for o, i in ranked[:3]:
        if o < 0.05:
            break
        cos = float(embed(rgb, dets[i]) @ ref_e)
        if cos > 0.6:
            return dets[i], {"iou": round(o, 3), "cos": round(cos, 3)}
    best, best_cos = None, 0.75
    for d in dets:
        cos = float(embed(rgb, d) @ ref_e)
        if cos > best_cos:
            best, best_cos = d, cos
    return best, {"iou": 0.0 if best is None else round(iou(best, tracked), 3),
                  "cos": round(best_cos, 3) if best is not None else None, "lost": True}


def track_with_corrections(frames, numbers, read, rgb0, seed, detect=True):
    """SAM 2 keeps its memory: each CHUNK is tracked once; at every K-th frame in it the person is
    detected again and, where the track no longer matches its detection (IoU < REDO), that detection
    is added as a correction keyframe and the chunk is tracked once more with all its corrections."""
    ref_e = embed(rgb0, seed)
    masks, events = {numbers[0]: seed}, []
    i = 0
    while i < len(numbers) - 1:
        chunk = numbers[i:i + CHUNK]
        m0 = masks[chunk[0]]
        vframes = [VideoFrame(n, frames[n]()) for n in chunk]

        def run(corr, chunk=chunk, m0=m0, vframes=vframes):
            res = tracker.propagate_with_corrections(
                master_frame=chunk[0], target_frames=chunk[1:], reference_mask=f"sc_{chunk[0]}",
                reference_mask_data=np.where(m0, 255, 0).astype(np.uint8), frames=vframes,
                correction_masks={k: np.where(v, 255, 0).astype(np.uint8) for k, v in corr.items()})
            return {int(r.frame_number): np.asarray(r.mask) > 127 for r in res}

        first = run({})
        corr = {}
        for n in (chunk[K::K] if detect else []):  # detect=False: "memory" ablation
            t0 = time.time()
            rgb = vframes[chunk.index(n)].image
            try:
                dets = detector.detect_people(rgb)
            except Exception as exc:
                log("detect failed", n, exc)
                dets = []
            t1 = time.time()
            best, info = match(rgb, first[n], dets, ref_e)
            fix = best is not None and info["iou"] < REDO
            if fix:
                corr[n] = best
            events.append({"frame": n, "detections": len(dets), **info, "correction": bool(fix),
                           "detect_s": round(t1 - t0, 1), "match_s": round(time.time() - t1, 1)})
        masks.update(run(corr) if corr else first)
        i += CHUNK - 1
    for e in events:
        e["restart"] = e["correction"]
    return masks, events


def pick(instances, click):
    x, y = click
    under = [m for m in instances if m[y, x]]
    return min(under, key=lambda m: m.sum()) if under else None


def run_bench(name, numbers, read, click):
    frames = {n: (lambda n=n: read(n)) for n in numbers}
    first = numbers[0]
    rgb0 = read(first)
    h, w = rgb0.shape[:2]
    res = {}
    click_mask = np.asarray(seg.predict(
        frame_number=first, image=rgb0, width=w, height=h,
        points=[GuidancePoint(x=click[0] / w, y=click[1] / h, polarity="positive")],
        bounding_region=None).mask) > 127
    dets0 = detector.detect_people(rgb0)
    det_mask = pick(dets0, click)
    log(name, "detections on first frame:", len(dets0), "click mask px", int(click_mask.sum()),
        "det px", None if det_mask is None else int(det_mask.sum()))
    if det_mask is None:
        det_mask = click_mask
    for method in METHODS:
        t0 = time.time()
        events = []
        if method == "click":
            masks = propagate(frames, first, click_mask, numbers[-1])
        elif method == "det":
            masks = propagate(frames, first, det_mask, numbers[-1])
        elif method == "correct":
            masks, events = track_with_corrections(frames, numbers, read, rgb0, det_mask)
        elif method.startswith("app"):  # product wrapper, one call over the range; appN = at most N corrections
            from nova_layer.adapters.capabilities.identity_recheck_propagation import (
                IdentityRecheckPropagation,
            )
            base = getattr(tracker, "base", tracker)  # never wrap twice (NOVA_IDENTITY_RECHECK=on)
            fast = ComfyUISam3PersonDetector(refine_iterations=0)  # as the product (§12)
            cap = int(method[3:] or 0)
            res_app = IdentityRecheckPropagation(base, fast, every=K, max_corrections=cap).propagate(
                master_frame=first, target_frames=numbers[1:], reference_mask="app",
                reference_mask_data=np.where(det_mask, 255, 0).astype(np.uint8),
                frames=[VideoFrame(n, frames[n]()) for n in numbers])
            masks = {first: det_mask} | {int(r.frame_number): np.asarray(r.mask) > 127 for r in res_app}
            st = res_app[0].provenance.settings
            events = [{"frame": e.split(":")[0], "overlap": e.split(":")[1], "restart": e.endswith("*")}
                      for e in str(st["identity_recheck_log"]).split() if not e.startswith("kept:")]
            if cap:
                events.append({"frame": "kept", "overlap": str(st["identity_recheck_log"]).split("kept:")[-1]
                               if "kept:" in str(st["identity_recheck_log"]) else "all", "restart": False})
        elif method == "memory":  # same tracker path as correct, never detects again (ablation)
            masks, events = track_with_corrections(frames, numbers, read, rgb0, det_mask, detect=False)
        else:
            ref_e, ref_h = embed(rgb0, det_mask), hist(rgb0, det_mask)
            masks, start, seed = {}, first, det_mask
            while True:
                stop = min(start + K, numbers[-1])
                part = propagate(frames, start, seed, stop)
                masks.update(part)
                if stop >= numbers[-1]:
                    break
                rgb = read(stop)
                tracked = masks[stop]
                try:
                    dets = detector.detect_people(rgb)
                except Exception as exc:  # no person found counts as no detections
                    log("detect failed", stop, exc)
                    dets = []
                best, best_s, info = None, -1.0, {}
                for d in dets:
                    o = iou(d, tracked)
                    if o < 0.05 and tracked.sum() > 500:
                        cos = float(embed(rgb, d) @ ref_e)
                        if cos < 0.6:
                            continue
                    else:
                        cos = float(embed(rgb, d) @ ref_e)
                    hs = float(np.minimum(hist(rgb, d), ref_h).sum())
                    s = 0.5 * o + 0.3 * cos + 0.2 * hs
                    if s > best_s:
                        best, best_s, info = d, s, {"iou": round(o, 3), "cos": round(cos, 3), "hist": round(hs, 3)}
                redo = best is not None and (info["iou"] < REDO or tracked.sum() < 500)
                events.append({"frame": stop, "detections": len(dets), **info, "restart": bool(redo)})
                seed = best if redo else tracked
                if redo:
                    masks[stop] = best
                start = stop
        d = BENCH / name / f"{method}_masks"
        d.mkdir(exist_ok=True)
        for n, m in masks.items():
            Image.fromarray(np.where(m, 255, 0).astype(np.uint8)).save(d / f"frame_{n:04d}.png")
        res[method] = {"seconds": round(time.time() - t0, 1), "events": events}
        log(name, method, "tracked", len(masks), "frames in", res[method]["seconds"], "s;",
            sum(e["restart"] for e in events), "restarts")
    return res


def bench_0211(name="kg_101_045_0211"):
    """Any benchmark with frames/ (every frame) and keyer/ (truth frames): track from the first
    frame (click = truth centroid there, or on the first truth frame), matte the truth frames."""
    B = BENCH / name
    truth = {int(p.stem[-6:]): p for p in (B / "keyer").glob("*.png")}
    frames_all = sorted(int(p.stem[-4:]) for p in (B / "frames").glob("*.png"))
    t0 = png(truth[min(truth)]) > 127
    ys, xs = np.nonzero(t0)
    click = (int(np.median(xs)), int(np.percentile(ys, 40)))
    numbers = [n for n in frames_all if n >= min(truth)]
    read = lambda n: np.asarray(Image.open(B / "frames" / f"frame_{n:04d}.png").convert("RGB"))  # noqa: E731
    r = report.setdefault(name, {})
    r["click"] = click
    r.setdefault("tracking", {}).update(run_bench(name, numbers, read, click))
    save()
    if os.environ.get("SKIP_MATTE"):  # tracking only; masks are scored offline against the cutout
        return
    # matting at the truth frames
    apply_matting_runtime("comfyui_fast")
    service = VideoExtractionService(create_matting_engine("birefnet_onnx"))
    opts = recipe_options(AlphaExtractionRecipe(mode="birefnet_onnx", matting_unknown_radius=8))
    vdir = {int(p.stem[-4:]): p for p in (B / "valid").glob("*.png")}
    scores = r.setdefault("scores", {})
    for method in ["truth"] + METHODS:
        md = B / f"{method}_m8"
        md.mkdir(exist_ok=True)
        acc = {"mask_iou": [], "edge": [], "full": [], "missed": [], "extra": []}
        t1 = time.time()
        for n in sorted(truth):
            valid = (png(vdir[n]) > 127) if n in vdir else np.ones((1080, 1920), bool)
            valid[:45] = False
            valid[1030:] = False
            if not valid.any():
                continue
            t = png(truth[n]).astype(np.float32) / 255
            tm = t > 0.5
            mask = tm if method == "truth" else png(B / f"{method}_masks" / f"frame_{n:04d}.png") > 127
            f = md / f"frame_{n:06d}.png"
            if f.exists():
                a = png(f).astype(np.float32) / 255
            elif not mask.any():
                a = np.zeros_like(t)
                Image.fromarray(np.zeros(t.shape, np.uint8)).save(f)
            else:
                o = service.extract_frame(FrameExtractionInput(n, read(n), np.where(mask, 255, 0).astype(np.uint8)),
                                          should_cancel=lambda: False, provider_options=opts)
                Image.fromarray(o.rgba[..., 3]).save(f)
                a = o.rgba[..., 3].astype(np.float32) / 255
            k = np.ones((49, 49), np.uint8)
            band = (cv2.dilate(tm.astype(np.uint8), k) > 0) & ~(cv2.erode(tm.astype(np.uint8), k) > 0) & valid
            e = np.abs(a - t)
            acc["mask_iou"].append(iou(mask & valid, tm & valid))
            acc["edge"].append(float(e[band].mean()))
            acc["full"].append(float(e[valid].mean()))
            acc["missed"].append(float((tm & (a < 0.5) & valid).sum()))
            acc["extra"].append(float((~tm & (a > 0.5) & valid).sum()))
        scores[method] = {k2: round(float(np.mean(v)), 4) for k2, v in acc.items()}
        scores[method]["worst_mask_iou"] = round(float(np.min(acc["mask_iou"])), 4)
        scores[method]["per_frame_mask_iou"] = [round(x, 3) for x in acc["mask_iou"]]
        log(name, method, "matted in", round(time.time() - t1), "s", {k2: v for k2, v in scores[method].items() if k2 != "per_frame_mask_iou"})
        r["scores"] = scores
        save()


def bench_0140():
    name = "kg_101_045_0140_hero"
    B = BENCH / name
    numbers = list(range(130, 363))
    core0 = cv2.erode((png(B / "hero/hero_0130.png") > 127).astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
    ys, xs = np.nonzero(core0)
    click = (int(np.median(xs)), int(np.percentile(ys, 30)))  # on the jacket
    read = lambda n: np.asarray(Image.open(B / "frames" / f"frame_{n:04d}.png").convert("RGB"))  # noqa: E731
    r = report.setdefault(name, {})
    r["click"] = click
    r.setdefault("tracking", {}).update(run_bench(name, numbers, read, click))
    ident = r.setdefault("identity", {})
    for method in METHODS:
        inside, cover, off = [], [], []
        for n in numbers:
            hero = png(B / f"hero/hero_{n:04d}.png") > 127
            near = cv2.dilate(hero.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
            core = cv2.erode(hero.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
            m = png(B / f"{method}_masks/frame_{n:04d}.png") > 127
            s_in = float((m & near).sum() / m.sum()) if m.any() else 0.0
            s_cov = float((m & core).sum() / max(core.sum(), 1))
            inside.append(s_in); cover.append(s_cov)
            if s_in < 0.5 or s_cov < 0.5:
                off.append(n)
        ident[method] = {"inside_mean": round(float(np.mean(inside)), 3), "cover_mean": round(float(np.mean(cover)), 3),
                         "frames_off_target": len(off), "first_off": off[:10]}
        log(name, method, ident[method])
    r["identity"] = ident
    save()


for extra in ONLY:
    if extra.startswith(("kr_", "kbb_", "ka_")) or (extra.startswith("kg_") and extra != "kg_101_045_0140_hero"):
        bench_0211(extra)
if "kg_101_045_0140_hero" in ONLY:
    bench_0140()
log("ALL DONE")
