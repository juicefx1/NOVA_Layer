"""Run VideoMaMa or GVM on a NOVA ground-truth benchmark folder (research only).

Benchmark folder layout (as shipped in 06_Test/benchmarks/<name>/):

    frames/frame_NNNN.png   composite RGB
    masks/mask_NNNN.png     selection mask (stand-in for SAM 2)
    keyer/frame_NNNNNN.png  ground-truth alpha
    hr2k/frame_NNNNNN.png   NOVA BiRefNet HR-2K alpha (detail matte)
    ma2_720/frame_NNNNNN.png  MatAnyone 2 alpha (prior)

Needs NOVA_ENABLE_RESEARCH_MODELS=1 and the model's environment variables (see
nova_layer/research/external_runner.py), on a CUDA GPU. Writes <folder>/<model>/ and
prints the command that scores it:

    python tools/research_external_benchmark.py 06_Test/benchmarks/long_hair videomama
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from nova_layer.research.external_runner import run_clip  # noqa: E402


def frame_numbers(folder: Path) -> list[int]:
    numbers = []
    for path in folder.glob("frame_*.png"):
        match = re.search(r"(\d+)$", path.stem)
        if match:
            numbers.append(int(match.group(1)))
    return sorted(numbers)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("model", choices=("videomama", "gvm"))
    args = parser.parse_args()
    root = args.benchmark
    numbers = frame_numbers(root / "frames")
    if not numbers:
        raise SystemExit(f"no frames in {root / 'frames'}")

    def read_frame(number: int) -> np.ndarray:
        return np.asarray(Image.open(root / "frames" / f"frame_{number:04d}.png").convert("RGB"))

    def read_mask(number: int) -> np.ndarray:
        return np.asarray(Image.open(root / "masks" / f"mask_{number:04d}.png").convert("L")) > 127

    work = root / f"_{args.model}_work"
    started = time.perf_counter()
    alphas = run_clip(args.model, numbers, read_frame, read_mask, work)
    seconds = time.perf_counter() - started
    output = root / args.model
    output.mkdir(exist_ok=True)
    for number, path in alphas.items():
        shutil.copyfile(path, output / f"frame_{number:06d}.png")
    print(f"{args.model}: {len(numbers)} frames in {seconds:.0f} s "
          f"({seconds / len(numbers):.1f} s/frame) -> {output}")
    print("Score (prior = this model, detail = HR-2K):")
    print(f"  python tools/research_fusion_benchmark.py --truth {root}/keyer "
          f"--masks {root}/masks --detail {root}/hr2k --prior {output} "
          f"--frames {numbers[0]}-{numbers[-1]} --rows 45:1030")


if __name__ == "__main__":
    main()
