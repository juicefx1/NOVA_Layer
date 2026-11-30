"""Check, render, track and score NOVA work run through ComfyUI (BiRefNet matting, SAM 3).

Run on the machine that runs ComfyUI (Mac: ComfyUI Desktop, MPS; PC: CUDA). Commands:

    # 1. Is ComfyUI reachable, are the core nodes there, which BiRefNet weights?
    python tools/comfyui_matting_benchmark.py probe

    # 2. Render the hair-preset matte for a benchmark with one runtime
    python tools/comfyui_matting_benchmark.py render --runtime comfyui \
        --frames ../06_Test/benchmarks/short_hair/frames \
        --masks ../06_Test/benchmarks/short_hair/masks \
        --out ../06_Test/benchmarks/short_hair/comfy_birefnet --range 100-121

    # 2b. Track a mask with SAM 3 (ComfyUI) from one master frame; IoU vs ground truth
    python tools/comfyui_matting_benchmark.py track \
        --frames ../06_Test/benchmarks/short_hair/frames \
        --masks ../06_Test/benchmarks/short_hair/masks \
        --truth ../06_Test/benchmarks/short_hair/keyer \
        --out ../06_Test/benchmarks/short_hair/sam3_masks --range 100-121 --master 100

    # 3. Score one or more rendered folders against the keyed ground truth
    python tools/comfyui_matting_benchmark.py score \
        --truth ../06_Test/benchmarks/short_hair/keyer \
        --masks ../06_Test/benchmarks/short_hair/masks \
        --detail ../06_Test/benchmarks/short_hair/hr2k \
        --detail ../06_Test/benchmarks/short_hair/comfy_birefnet \
        --range 100-121 --rows 45:1030

``render`` uses the real app path (hair preset recipe → recipe_options → matting engine),
so the only difference between two renders is the runtime chosen with --runtime.
Scores: inside a +/-24 px band around the mask edge, MAE, share of errors > 0.3 and
temporal dtSSD (same definitions as research_fusion_benchmark.py).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from research_fusion_benchmark import edge_band, index, load_alpha  # noqa: E402

from nova_layer.adapters.comfyui.client import ComfyUIClient, ComfyUIError  # noqa: E402
from nova_layer.adapters.comfyui.workflows import (  # noqa: E402
    BIREFNET_MODEL_FOLDER,
    REQUIRED_BIREFNET_NODES,
)


def _frame_range(text: str) -> range:
    first, last = (int(v) for v in text.split("-"))
    return range(first, last + 1)


def probe(_args: argparse.Namespace) -> int:
    client = ComfyUIClient()
    print(f"ComfyUI URL: {client.base_url}")
    try:
        stats = client.system_stats()
    except ComfyUIError as exc:
        print(f"  NOT REACHABLE: {exc.message}")
        print("  Start ComfyUI Desktop (or set NOVA_COMFYUI_URL) and run again.")
        return 1
    system = stats.get("system", {})
    print(f"  version {system.get('comfyui_version')}  python {system.get('python_version')}")
    for device in stats.get("devices", []):
        print(f"  device {device.get('type')} {device.get('name')} "
              f"vram {int(device.get('vram_total', 0)) // 2**20} MB")
    ok = True
    for node in REQUIRED_BIREFNET_NODES + ("SAM3_Detect", "SAM3_VideoTrack", "SAM3_TrackToMask"):
        present = client.has_node(node)
        ok &= present or node.startswith("SAM3")
        print(f"  node {node:28s} {'ok' if present else 'MISSING'}")
    sam3 = [m for m in client.list_models("checkpoints") if "sam3" in m.lower()]
    print(f"  models/checkpoints (SAM 3): {', '.join(sam3) or 'NONE (tracking unavailable)'}")
    models = client.list_models(BIREFNET_MODEL_FOLDER)
    print(f"  models/{BIREFNET_MODEL_FOLDER}: {', '.join(models) or 'NONE'}")
    if not models:
        print("  -> put a BiRefNet .safetensors there (05_Documents/User/COMFYUI_INTEGRATION.md)")
        ok = False
    print("READY" if ok else "NOT READY")
    return 0 if ok else 1


def render(args: argparse.Namespace) -> int:
    os.environ["NOVA_BIREFNET_RUNTIME"] = args.runtime
    from nova_layer.app.alpha_extraction import recipe_options
    from nova_layer.app.alpha_presets import apply_alpha_preset
    from nova_layer.domain.models import AlphaExtractionRecipe
    from nova_layer.object_workflow.adapters.local_matting_extraction import (
        LocalMattingExtractionEngine,
    )
    from nova_layer.object_workflow.domain.binary_mask import BinaryMask
    from nova_layer.object_workflow.ports.precision_extraction import (
        PrecisionExtractionRequest,
        PrecisionExtractionSuccess,
    )

    recipe = apply_alpha_preset(
        AlphaExtractionRecipe(mode="birefnet_onnx"), args.preset, hr_model=True
    )
    options = recipe_options(recipe)
    frames, masks = index(args.frames), index(args.masks)
    args.out.mkdir(parents=True, exist_ok=True)
    engine = LocalMattingExtractionEngine(matting_backend="birefnet_onnx")
    timings: list[float] = []
    meta: dict[str, object] = {}
    try:
        for number in _frame_range(args.range):
            rgb = np.asarray(Image.open(frames[number]).convert("RGB"))
            mask = (load_alpha(masks[number]) > 0.5).astype(np.uint8) * 255
            height, width = mask.shape
            started = time.perf_counter()
            outcome = engine.extract(PrecisionExtractionRequest(
                request_id=f"bench-{number}", source_width=width, source_height=height,
                source_rgb=np.ascontiguousarray(rgb).tobytes(),
                mask=BinaryMask.from_pixels(width, height, mask.tobytes()),
                provider_options=options,
            ))
            if not isinstance(outcome, PrecisionExtractionSuccess):
                print(f"frame {number}: {outcome.error_code}: {outcome.message}")
                return 1
            timings.append(time.perf_counter() - started)
            rgba = np.frombuffer(outcome.image.data, np.uint8).reshape(height, width, 4)
            Image.fromarray(rgba[:, :, 3]).save(args.out / f"frame_{number:06d}.png")
            meta = outcome.diagnostics
            print(f"frame {number}: {timings[-1]:.2f} s")
    finally:
        engine.shutdown()
    report = {
        "runtime": args.runtime,
        "preset": args.preset,
        "frames": args.range,
        "seconds_per_frame_mean": round(float(np.mean(timings)), 3),
        "seconds_first_frame": round(timings[0], 3),
        "seconds_per_frame_after_first": (
            round(float(np.mean(timings[1:])), 3) if len(timings) > 1 else None
        ),
        "diagnostics_last_frame": meta,
    }
    (args.out / "render_report.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in report.items() if k != "diagnostics_last_frame"}))
    return 0


def track(args: argparse.Namespace) -> int:
    from nova_layer.ports.capabilities import VideoFrame

    frames, masks = index(args.frames), index(args.masks)
    truth = index(args.truth) if args.truth else {}
    numbers = list(_frame_range(args.range))
    video = [
        VideoFrame(frame_number=n, image=np.asarray(Image.open(frames[n]).convert("RGB")))
        for n in numbers
    ]
    master = (load_alpha(masks[args.master]) > 0.5).astype(np.uint8) * 255
    if args.tracker == "sam2":
        os.environ.pop("NOVA_TRACKER", None)
        from nova_layer.app.capability_selection import select_temporal_propagation

        selection = select_temporal_propagation()
        if not selection.mode.startswith("sam2_video_"):
            print(f"SAM 2 is not ready: {selection.message}")
            return 1
        capability = selection.capability
        print(selection.message)
    else:
        from nova_layer.adapters.capabilities.comfyui_sam3_video import (
            ComfyUISam3PropagationCapability,
        )

        capability = ComfyUISam3PropagationCapability()
    started = time.perf_counter()
    results = capability.propagate(
        master_frame=args.master, target_frames=numbers,
        reference_mask=f"masks/frame_{args.master:06d}.png",
        reference_mask_data=master, frames=video,
    )
    elapsed = time.perf_counter() - started
    args.out.mkdir(parents=True, exist_ok=True)
    ious: list[float] = []
    for result in results:
        Image.fromarray(result.mask).save(args.out / f"frame_{result.frame_number:06d}.png")
        line = f"frame {result.frame_number}: confidence {result.confidence:.3f}"
        if result.frame_number in truth:
            g = load_alpha(truth[result.frame_number]) > 0.5
            p = result.mask > 0
            if args.rows:
                top, bottom = (int(v) for v in args.rows.split(":"))
                g[:top] = p[:top] = False
                g[bottom:] = p[bottom:] = False
            union = int((g | p).sum())
            iou = float((g & p).sum() / union) if union else 1.0
            ious.append(iou)
            line += f"  IoU {iou:.4f}"
        print(line)
    report = {
        "tracker": args.tracker,
        "checkpoint": results[0].provenance.model_identifier if results else None,
        "device": results[0].provenance.device if results else None,
        "frames": len(numbers),
        "seconds_total": round(elapsed, 3),
        "seconds_per_frame": round(elapsed / max(1, len(results)), 3),
        "mean_iou_vs_truth": round(float(np.mean(ious)), 5) if ious else None,
        "min_iou_vs_truth": round(float(np.min(ious)), 5) if ious else None,
    }
    (args.out / "track_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))
    return 0


def score(args: argparse.Namespace) -> int:
    truth, masks = index(args.truth), index(args.masks)
    valid = index(args.valid) if args.valid else {}
    print(f"{'source':40s}{'MAE':>8s}{'gross':>8s}{'dtSSD':>8s}")
    for folder in args.detail:
        detail = index(folder)
        mae: list[float] = []
        gross: list[float] = []
        dt: list[float] = []
        previous = previous_truth = None
        for number in _frame_range(args.range):
            if number not in truth or number not in detail:
                # gaps (e.g. benchmarks keyed from an EXR sequence with missing frames): skip,
                # and do not measure temporal change across the gap
                previous = previous_truth = None
                continue
            g = load_alpha(truth[number])
            band = edge_band(load_alpha(masks[number]) > 0.5)
            if args.rows:
                top, bottom = (int(v) for v in args.rows.split(":"))
                band[:top] = False
                band[bottom:] = False
            if valid:  # tools/build_keyed_benchmark.py: only screen-backed edges are scored
                band &= load_alpha(valid[number]) > 0.5
            d = load_alpha(detail[number])
            error = np.abs(d - g)[band]
            mae.append(float(error.mean()))
            gross.append(float((error > 0.3).mean()))
            if previous is not None and previous_truth is not None:
                change = d - previous - (g - previous_truth)
                dt.append(float(np.sqrt((change[band] ** 2).mean())))
            previous, previous_truth = d, g
        label = str(folder)[-40:]
        print(f"{label:40s}{np.mean(mae):8.4f}{100 * np.mean(gross):7.2f}%"
              f"{np.mean(dt) if dt else float('nan'):8.4f}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("probe", help="check the ComfyUI server, nodes and models")
    r = sub.add_parser("render", help="render benchmark alphas with one runtime")
    r.add_argument("--runtime", choices=("onnx", "comfyui"), required=True)
    r.add_argument("--frames", type=Path, required=True)
    r.add_argument("--masks", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--range", required=True, help="first-last frame number, e.g. 100-121")
    r.add_argument("--preset", default="hair",
                   choices=("hair", "screen", "motion", "flying_hair", "default"))
    t = sub.add_parser("track", help="SAM 3 (ComfyUI) or SAM 2.1 tracking from one master mask")
    t.add_argument("--tracker", choices=("comfyui_sam3", "sam2"), default="comfyui_sam3")
    t.add_argument("--rows", default="", help="score only rows start:end")
    t.add_argument("--frames", type=Path, required=True)
    t.add_argument("--masks", type=Path, required=True, help="folder holding the master mask")
    t.add_argument("--truth", type=Path, help="optional ground truth alpha for IoU (> 0.5)")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--range", required=True)
    t.add_argument("--master", type=int, required=True, help="master frame number")
    s = sub.add_parser("score", help="score rendered alphas against ground truth")
    s.add_argument("--truth", type=Path, required=True)
    s.add_argument("--masks", type=Path, required=True)
    s.add_argument("--detail", type=Path, action="append", required=True)
    s.add_argument("--range", required=True)
    s.add_argument("--rows", default="", help="score only rows start:end")
    s.add_argument("--valid", type=Path, help="folder of validity masks (score where white)")
    args = parser.parse_args()
    return {"probe": probe, "render": render, "track": track, "score": score}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
