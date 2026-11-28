"""Score research-prior fusion against a keyed ground truth (research only).

Build the benchmark by keying a green-screen plate, compositing the despilled subject
over a real plate (the key alpha is then exact ground truth), rendering NOVA's detail
matte and a prior (e.g. MatAnyone 2) on the composite, and running:

    python tools/research_fusion_benchmark.py --truth key/ --masks masks/ \
        --detail render_hair/ --prior matanyone2_pha/ --frames 100-121

Reports, inside a +/-24 px band around each mask edge: mean absolute error, share of
gross errors (> 0.3) and temporal dtSSD, for detail, prior and each fusion mode.
Files are matched by the frame number in their names.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from nova_layer.research.fusion import FUSION_MODES, fuse_prior_detail, max_filter


def load_alpha(path: Path) -> NDArray[np.float32]:
    array = np.asarray(Image.open(path))
    if array.ndim == 3:
        array = array[..., 3] if array.shape[2] == 4 else array[..., 0]
    scale = 65535.0 if array.dtype == np.uint16 else 255.0  # 16-bit (e.g. nova-temporal-smooth)
    return array.astype(np.float32) / scale


def index(folder: Path) -> dict[int, Path]:
    found: dict[int, Path] = {}
    for path in sorted(folder.glob("*.png")):
        numbers = re.findall(r"\d+", path.stem)
        if numbers:
            found[int(numbers[-1])] = path
    return found


def edge_band(mask: NDArray[np.bool_], radius: int = 24) -> NDArray[np.bool_]:
    inside = mask.astype(np.float32)
    outer = max_filter(inside, radius) > 0.5
    inner = -max_filter(-inside, radius) > 0.5
    return outer & ~inner


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("truth", "masks", "detail", "prior"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--frames", required=True, help="first-last, e.g. 100-121")
    parser.add_argument("--rows", default="",
                        help="score only rows start:end (exclude burned-in slates)")
    parser.add_argument("--prior-offset", type=int, default=0,
                        help="subtract from frame numbers to find prior files (0000.png...)")
    args = parser.parse_args()
    first, last = (int(v) for v in args.frames.split("-"))
    truth, masks, detail, prior = (index(p) for p in (args.truth, args.masks,
                                                       args.detail, args.prior))
    sources = ["detail", "prior", *(m for m in FUSION_MODES
                                    if m not in {"detail_only", "prior_only"})]
    mae: dict[str, list[float]] = {s: [] for s in sources}
    gross: dict[str, list[float]] = {s: [] for s in sources}
    dt: dict[str, list[float]] = {s: [] for s in sources}
    previous: dict[str, NDArray[np.float32]] = {}
    previous_truth: NDArray[np.float32] | None = None
    for number in range(first, last + 1):
        g = load_alpha(truth[number])
        band = edge_band(load_alpha(masks[number]) > 0.5)
        if args.rows:
            top, bottom = (int(v) for v in args.rows.split(":"))
            band[:top] = False
            band[bottom:] = False
        d = load_alpha(detail[number])
        p = load_alpha(prior[number - args.prior_offset])
        current = {"detail": d, "prior": p}
        for mode in sources[2:]:
            current[mode] = fuse_prior_detail(p, d, mode=mode)  # type: ignore[arg-type]
        for name, alpha in current.items():
            error = np.abs(alpha - g)[band]
            mae[name].append(float(error.mean()))
            gross[name].append(float((error > 0.3).mean()))
            if previous_truth is not None:
                change = alpha - previous[name] - (g - previous_truth)
                dt[name].append(float(np.sqrt((change[band] ** 2).mean())))
        previous, previous_truth = current, g
    print(f"{'source':14s}{'MAE':>8s}{'gross':>8s}{'dtSSD':>8s}")
    for name in sources:
        print(f"{name:14s}{np.mean(mae[name]):8.4f}{100 * np.mean(gross[name]):7.2f}%"
              f"{np.mean(dt[name]) if dt[name] else float('nan'):8.4f}")


if __name__ == "__main__":
    main()
