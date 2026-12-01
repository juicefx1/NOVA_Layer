"""Learn a shot's edge from one corrected frame and apply it to the rest (``nova-shot-learn``).

The artist fixes one (or a few) frames precisely — in Nuke or anywhere — and saves the alpha. NOVA
learns, for this shot only, how its matte's edge differs from the artist's (gradient boosting on
pixels within ``band`` px of the matte edge, truth-free features: matte value and neighbourhood,
signed distance to the edge, Lab colour, texture, gradient, colour-unmix alpha from nearby
foreground / background colours), then corrects the edge band of every other frame. Pixels away from
the edge are left as they are; reference frames are output as given.

Measured (archive 2026-12-01_shot_db): 23 windows, one truth frame per window, edge-band MAE 0.0849
-> 0.0652 (-23 %), better on 22 of 23. Learning from other shots instead does not work yet.
Frames far from the reference may change look (light, pose); give a reference every ~15-20 frames on
long shots. Needs scikit-learn (``pip install "nova-layer[learn]"``).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

ALGORITHM = "nova_shot_edge_learning_v1"
FEATURES = ("alpha", "sdist", "mean9", "std9", "mean25", "std25", "lum", "L", "a", "b", "tex",
            "grad", "alpha_c", "fb_sep", "dist_f", "dist_b")


def _cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "nova-shot-learn needs OpenCV (pip install opencv-contrib-python)"
        ) from exc
    return cv2


def _regressor() -> Any:
    try:
        from sklearn.ensemble import HistGradientBoostingRegressor
    except ImportError as exc:
        raise RuntimeError(
            'nova-shot-learn needs scikit-learn: pip install "nova-layer[learn]"'
        ) from exc
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, max_leaf_nodes=31,
                                         min_samples_leaf=200, l2_regularization=1.0)


def edge_band(
    alpha: NDArray[np.float32], band: int
) -> tuple[NDArray[np.bool_], NDArray[np.float32]]:
    """(pixels within ``band`` px of the alpha's 0.5 edge, signed distance: + inside)."""
    cv2 = _cv2()
    hard = (alpha > 0.5).astype(np.uint8)
    inside = cv2.distanceTransform(hard, cv2.DIST_L2, 5)
    outside = cv2.distanceTransform(1 - hard, cv2.DIST_L2, 5)
    signed = np.where(hard > 0, inside, -outside).astype(np.float32)
    return np.abs(signed) <= band, signed


def features(rgb: NDArray[np.uint8], alpha: NDArray[np.float32], signed: NDArray[np.float32],
             where: NDArray[np.bool_]) -> NDArray[np.float32]:
    """Feature rows (len(FEATURES) columns) for the pixels in ``where``."""
    cv2 = _cv2()
    img = rgb[..., :3].astype(np.float32) / 255
    ys, xs = np.nonzero(where)

    def box(a: NDArray[np.float32], k: int) -> NDArray[np.float32]:
        return np.asarray(cv2.blur(a, (k, k)), np.float32)

    lum: NDArray[np.float32] = (img @ np.array([0.2126, 0.7152, 0.0722], np.float32)).astype(
        np.float32)
    lab = cv2.cvtColor(rgb[..., :3].astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32) / 255
    mean9, mean25 = box(alpha, 9), box(alpha, 25)
    std9 = np.sqrt(np.maximum(box(alpha * alpha, 9) - mean9 ** 2, 0))
    std25 = np.sqrt(np.maximum(box(alpha * alpha, 25) - mean25 ** 2, 0))
    tex = np.sqrt(np.maximum(box(lum * lum, 7) - box(lum, 7) ** 2, 0))
    grad = np.hypot(cv2.Sobel(lum, cv2.CV_32F, 1, 0), cv2.Sobel(lum, cv2.CV_32F, 0, 1))
    fg = (alpha > 0.95).astype(np.float32)
    bg = (alpha < 0.05).astype(np.float32)
    k = (51, 51)
    fgc = cv2.blur(img * fg[..., None], k) / (cv2.blur(fg, k)[..., None] + 1e-4)
    bgc = cv2.blur(img * bg[..., None], k) / (cv2.blur(bg, k)[..., None] + 1e-4)
    pix, fp, bp = img[ys, xs], fgc[ys, xs], bgc[ys, xs]
    fb = fp - bp
    sep = np.linalg.norm(fb, axis=1)
    unmix = np.clip(np.sum((pix - bp) * fb, axis=1) / (sep ** 2 + 1e-4), -0.5, 1.5)
    return np.stack([
        alpha[ys, xs], signed[ys, xs], mean9[ys, xs], std9[ys, xs], mean25[ys, xs], std25[ys, xs],
        lum[ys, xs], lab[ys, xs, 0], lab[ys, xs, 1], lab[ys, xs, 2], tex[ys, xs], grad[ys, xs],
        unmix, sep, np.linalg.norm(pix - fp, axis=1), np.linalg.norm(pix - bp, axis=1),
    ], axis=1).astype(np.float32)


class ShotEdgeModel:
    """Edge correction learned from reference frames of one shot."""

    def __init__(self, band: int = 24, max_samples: int = 120_000, seed: int = 0) -> None:
        self.band = band
        self.max_samples = max_samples
        self.seed = seed
        self.model: Any = None
        self.trained_on: list[int] = []

    def fit(self, references: Sequence[tuple[int, NDArray[np.uint8], NDArray[np.float32],
                                             NDArray[np.float32]]]) -> ShotEdgeModel:
        """references: (frame, rgb, matte alpha 0..1, corrected alpha 0..1)."""
        rows, targets = [], []
        for frame, rgb, alpha, corrected in references:
            where, signed = edge_band(alpha, self.band)
            rows.append(features(rgb, alpha, signed, where))
            targets.append((corrected - alpha)[where])
            self.trained_on.append(int(frame))
        x, y = np.vstack(rows), np.concatenate(targets)
        if len(y) > self.max_samples:
            pick = np.random.default_rng(self.seed).choice(len(y), self.max_samples, replace=False)
            x, y = x[pick], y[pick]
        if len(y) < 1000:
            raise ValueError("the reference frames hold too little edge to learn from")
        self.model = _regressor().fit(x, y)
        return self

    def apply(self, rgb: NDArray[np.uint8], alpha: NDArray[np.float32]) -> NDArray[np.float32]:
        if self.model is None:
            raise RuntimeError("fit the model on reference frames first")
        where, signed = edge_band(alpha, self.band)
        out = alpha.copy()
        if where.any():
            delta = self.model.predict(features(rgb, alpha, signed, where))
            out[where] = np.clip(alpha[where] + delta, 0.0, 1.0)
        return out


def _index(folder: Path) -> dict[int, Path]:
    found: dict[int, Path] = {}
    for path in sorted(folder.glob("*.png")):
        numbers = re.findall(r"\d+", path.stem)
        if numbers:
            found[int(numbers[-1])] = path
    return found


def _alpha(path: Path) -> NDArray[np.float32]:
    from PIL import Image

    with Image.open(path) as im:
        a = np.asarray(im)
    if a.ndim == 3:
        a = a[..., 3] if a.shape[2] == 4 else a[..., 0]
    scale = 65535.0 if a.dtype == np.uint16 else 255.0
    return (a.astype(np.float32) / scale).astype(np.float32)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="nova-shot-learn",
        description="Correct a matte sequence's edges from one or a few artist-corrected frames.",
    )
    parser.add_argument("--frames", type=Path, required=True, help="plate frames (PNG, numbered)")
    parser.add_argument("--matte", type=Path, required=True,
                        help="NOVA matte sequence (grey or RGBA PNG, numbered like the frames)")
    parser.add_argument("--reference", type=Path, required=True,
                        help="corrected alpha for one or more frames (PNG, same numbering)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--band", type=int, default=24, help="edge band in px (default 24)")
    args = parser.parse_args(argv)
    from PIL import Image

    frames, mattes, refs = _index(args.frames), _index(args.matte), _index(args.reference)
    missing = sorted(set(mattes) - set(frames))
    if missing:
        parser.error(f"no plate frame for matte frames {missing[:5]}")
    usable = sorted(set(refs) & set(mattes))
    if not usable:
        parser.error("no reference frame matches a matte frame number")

    def rgb(n: int) -> NDArray[np.uint8]:
        return np.asarray(Image.open(frames[n]).convert("RGB"))

    model = ShotEdgeModel(band=args.band).fit(
        [(n, rgb(n), _alpha(mattes[n]), _alpha(refs[n])) for n in usable])
    args.out.mkdir(parents=True, exist_ok=True)
    for n in sorted(mattes):
        alpha = _alpha(refs[n]) if n in refs else model.apply(rgb(n), _alpha(mattes[n]))
        with Image.open(mattes[n]) as src:
            original = np.asarray(src)
        value = np.round(alpha * 255).astype(np.uint8)
        if original.ndim == 3 and original.shape[2] == 4:
            out = original.copy()
            out[..., 3] = value
            Image.fromarray(out).save(args.out / mattes[n].name)
        else:
            Image.fromarray(value).save(args.out / mattes[n].name)
    report = {"algorithm": ALGORITHM, "band": args.band, "references": usable,
              "frames": len(mattes), "features": list(FEATURES)}
    (args.out / "shot_learning.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"{args.out}: {len(mattes)} frames, learned from {usable}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
