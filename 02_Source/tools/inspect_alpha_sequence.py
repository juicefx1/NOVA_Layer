"""Read-only QC of an existing grayscale alpha PNG sequence.

Metrics locate review candidates; they do not establish a ground-truth matte.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def inspect(directory: Path) -> dict:
    files = sorted(directory.glob("alpha_*.png"))
    if not files:
        raise ValueError("No alpha_*.png frames found")
    expected = list(range(len(files)))
    if [int(path.stem.split("_")[-1]) for path in files] != expected:
        raise ValueError("Frames must be numbered without gaps from zero")
    rows = []
    previous = None
    shape = None
    for index, path in enumerate(files):
        alpha = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if alpha is None or alpha.ndim != 2 or alpha.dtype != np.uint8:
            raise ValueError(f"Expected 8-bit grayscale PNG: {path.name}")
        if shape is None:
            shape = alpha.shape
        if alpha.shape != shape:
            raise ValueError(f"Frame dimensions changed: {path.name}")
        foreground = (alpha >= 128).astype(np.uint8)
        count, _, stats, _ = cv2.connectedComponentsWithStats(foreground, 8)
        islands = stats[1:count, cv2.CC_STAT_AREA]
        small = islands[islands <= 100]
        row = {
            "frame": index,
            "soft_fraction": round(float(np.mean((alpha > 0) & (alpha < 255))), 6),
            "opaque_fraction": round(float(np.mean(alpha == 255)), 6),
            "small_island_count": int(len(small)),
            "small_island_pixels": int(small.sum()),
            "frame_difference_mean": None if previous is None else round(
                float(np.mean(np.abs(alpha.astype(np.int16) - previous.astype(np.int16)))) / 255, 6
            ),
        }
        rows.append(row)
        previous = alpha
    provenance_path = directory.parent / (directory.name.removesuffix("_PNG") + "_validation.json")
    provenance = None
    if provenance_path.is_file():
        source_info = json.loads(provenance_path.read_text(encoding="utf-8"))
        provenance = {
            "method": source_info.get("method"),
            "alpha_rule": source_info.get("alpha_rule"),
            "recorded_original": source_info.get("original"),
            "recorded_original_exists": Path(source_info.get("original", "")).is_file(),
        }
    return {
        "source": str(directory.resolve()),
        "provenance": provenance,
        "frame_count": len(rows),
        "width": shape[1],
        "height": shape[0],
        "metric_notes": {
            "small_island_count": "White components of at most 100 pixels at alpha >= 128; these are review candidates, not proof of object-mask error.",
            "frame_difference_mean": "Adjacent alpha change; includes actual object motion, not just flicker.",
            "soft_fraction": "Pixels between 0 and 255; a higher value is not automatically better or worse.",
        },
        "highest_small_island_frames": [r["frame"] for r in sorted(rows, key=lambda r: r["small_island_count"], reverse=True)[:10]],
        "highest_change_frames": [r["frame"] for r in sorted(rows[1:], key=lambda r: r["frame_difference_mean"], reverse=True)[:10]],
        "frames": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = inspect(args.directory)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("frame_count", "width", "height", "highest_small_island_frames", "highest_change_frames")}, indent=2))


if __name__ == "__main__":
    main()
