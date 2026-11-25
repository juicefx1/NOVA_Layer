"""Run VideoMaMa or GVM as their own processes and collect per-frame alphas.

Both are Stable-Video-Diffusion based and need a CUDA GPU (the RTX 3090 Ti class), their
own Python environment and weights from Hugging Face, so NOVA never imports them. The
user points NOVA at a checkout and interpreter:

    NOVA_VIDEOMAMA_REPO, NOVA_VIDEOMAMA_PYTHON, NOVA_VIDEOMAMA_BASE_MODEL,
    NOVA_VIDEOMAMA_UNET
    NOVA_GVM_REPO, NOVA_GVM_PYTHON, NOVA_GVM_WEIGHTS

``run_clip`` writes the clip (and, for VideoMaMa, NOVA's masks) to a work folder,
invokes the model's own inference script, and returns ``{frame_number: alpha_png}``
for ``FolderPrior``. VideoMaMa reads a fixed window of frames per "video" folder, so
long clips are split into windows with a small overlap that is cross-faded.
"""
from __future__ import annotations

import os
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from nova_layer.research.licensing import require_research_model
from nova_layer.research.video_prior import PriorUnavailable

FrameSource = Callable[[int], NDArray[np.uint8]]
MaskSource = Callable[[int], NDArray[np.bool_]]
Runner = Callable[[Sequence[str], Path], None]

VIDEOMAMA_WINDOW = 16
VIDEOMAMA_OVERLAP = 4


@dataclass(frozen=True)
class ExternalModelConfig:
    model_id: str
    repo: Path
    python: str
    weights: dict[str, Path]


def _env_path(name: str, environ: dict[str, str]) -> Path:
    value = environ.get(name)
    if not value:
        raise PriorUnavailable(f"set {name} to use this research model")
    return Path(value)


def load_config(model_id: str, environ: dict[str, str] | None = None) -> ExternalModelConfig:
    env = dict(os.environ if environ is None else environ)
    require_research_model(model_id, env)
    if model_id == "videomama":
        repo = _env_path("NOVA_VIDEOMAMA_REPO", env)
        weights = {
            "base": _env_path("NOVA_VIDEOMAMA_BASE_MODEL", env),
            "unet": _env_path("NOVA_VIDEOMAMA_UNET", env),
        }
        python = env.get("NOVA_VIDEOMAMA_PYTHON", "python")
    elif model_id == "gvm":
        repo = _env_path("NOVA_GVM_REPO", env)
        weights = {"weights": _env_path("NOVA_GVM_WEIGHTS", env)}
        python = env.get("NOVA_GVM_PYTHON", "python")
    else:
        raise ValueError(f"{model_id!r} is not an external research model")
    return ExternalModelConfig(model_id, repo, python, weights)


def windows(count: int, size: int = VIDEOMAMA_WINDOW,
            overlap: int = VIDEOMAMA_OVERLAP) -> list[tuple[int, int]]:
    """[start, end) index windows of ``size`` covering ``count`` frames with overlap."""
    if count <= 0:
        return []
    if count <= size:
        return [(0, count)]
    step = size - overlap
    starts = list(range(0, count - size + 1, step))
    if starts[-1] + size < count:
        starts.append(count - size)
    return [(s, s + size) for s in starts]


def _save_png(path: Path, array: NDArray[np.uint8]) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


def _load_alpha(path: Path) -> NDArray[np.float32]:
    from PIL import Image

    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.float32) / 255.0


def _default_runner(command: Sequence[str], cwd: Path) -> None:  # pragma: no cover
    completed = subprocess.run(list(command), cwd=cwd, capture_output=True, text=True)
    if completed.returncode != 0:
        tail = (completed.stderr or completed.stdout)[-2000:]
        raise PriorUnavailable(f"external model failed ({completed.returncode}): {tail}")


def videomama_command(config: ExternalModelConfig, images: Path, masks: Path,
                      output: Path, num_frames: int) -> list[str]:
    return [
        config.python, str(config.repo / "inference_onestep_folder.py"),
        "--base_model_path", str(config.weights["base"]),
        "--unet_checkpoint_path", str(config.weights["unet"]),
        "--image_root_path", str(images), "--mask_root_path", str(masks),
        "--output_dir", str(output), "--num_frames", str(num_frames),
    ]


def gvm_command(config: ExternalModelConfig, video: Path, output: Path) -> list[str]:
    weights = str(config.weights["weights"])
    return [
        config.python, str(config.repo / "demo.py"),
        "--model_base", weights, "--unet_base", f"{weights}/unet",
        "--lora_base", f"{weights}/unet", "--mode", "matte",
        "--num_frames_per_batch", "8", "--num_interp_frames", "1",
        "--num_overlap_frames", "1", "--denoise_steps", "1",
        "--decode_chunk_size", "8", "--max_resolution", "960",
        "--pretrain_type", "svd", "--seed", "0",
        "--data_dir", str(video), "--output_dir", str(output),
    ]


def run_clip(
    model_id: str,
    frame_numbers: Sequence[int],
    read_frame: FrameSource,
    read_mask: MaskSource,
    work_dir: Path,
    *,
    environ: dict[str, str] | None = None,
    runner: Runner | None = None,
) -> dict[int, Path]:
    config = load_config(model_id, environ)
    run = runner or _default_runner
    work_dir.mkdir(parents=True, exist_ok=True)
    if model_id == "videomama":
        return _run_videomama(config, list(frame_numbers), read_frame, read_mask, work_dir, run)
    return _run_gvm(config, list(frame_numbers), read_frame, read_mask, work_dir, run)


def _run_videomama(config: ExternalModelConfig, numbers: list[int], read_frame: FrameSource,
                   read_mask: MaskSource, work: Path, run: Runner) -> dict[int, Path]:
    images, masks, output = work / "images", work / "masks", work / "output"
    spans = windows(len(numbers))
    for index, (start, end) in enumerate(spans):
        name = f"w{index:04d}"
        for local, position in enumerate(range(start, end)):
            number = numbers[position]
            _save_png(images / name / f"frame_{local:04d}.png", read_frame(number))
            mask = read_mask(number).astype(np.uint8) * 255
            _save_png(masks / name / f"frame_{local:04d}.png", mask)
    size = min(VIDEOMAMA_WINDOW, len(numbers))
    run(videomama_command(config, images, masks, output, size), config.repo)
    # Cross-fade overlapping windows so a window boundary does not pop.
    total: dict[int, NDArray[np.float32]] = {}
    weight: dict[int, float] = {}
    for index, (start, end) in enumerate(spans):
        folder = output / "results" / f"w{index:04d}"
        for local, position in enumerate(range(start, end)):
            path = folder / f"frame_{local:04d}.png"
            if not path.is_file():
                raise PriorUnavailable(f"VideoMaMa wrote no {path.name} for window {index}")
            edge = min(local + 1, end - start - local)
            w = float(min(edge, VIDEOMAMA_OVERLAP + 1))
            alpha = _resize_to(_load_alpha(path), read_mask(numbers[position]).shape)
            total[position] = total.get(position, 0.0) + w * alpha
            weight[position] = weight.get(position, 0.0) + w
    return _write_alphas(work / "alpha", numbers, total, weight)


def _run_gvm(config: ExternalModelConfig, numbers: list[int], read_frame: FrameSource,
             read_mask: MaskSource, work: Path, run: Runner) -> dict[int, Path]:
    import cv2  # type: ignore[import-untyped,unused-ignore]  # optional dependency

    video = work / "clip.mp4"
    first = read_frame(numbers[0])
    height, width = first.shape[:2]
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter.fourcc(*"mp4v"), 24.0, (width, height))
    try:
        for number in numbers:
            writer.write(cv2.cvtColor(read_frame(number), cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    output = work / "output"
    run(gvm_command(config, video, output), config.repo)
    capture = cv2.VideoCapture(str(output / "clip.mp4"))
    total: dict[int, NDArray[np.float32]] = {}
    try:
        for position in range(len(numbers)):
            ok, frame = capture.read()
            if not ok:
                raise PriorUnavailable(f"GVM output ended at frame {position}")
            # GVM matte people in the whole frame; keep the selected subject's region.
            alpha = _resize_to(frame[..., 1].astype(np.float32) / 255.0, (height, width))
            total[position] = alpha
    finally:
        capture.release()
    return _write_alphas(work / "alpha", numbers, total, dict.fromkeys(total, 1.0))


def _resize_to(alpha: NDArray[np.float32], shape: tuple[int, ...]) -> NDArray[np.float32]:
    if alpha.shape == tuple(shape[:2]):
        return alpha
    from PIL import Image

    height, width = shape[:2]
    image = Image.fromarray(alpha.astype(np.float32), mode="F")
    return np.asarray(image.resize((width, height), Image.Resampling.BILINEAR), dtype=np.float32)


def _write_alphas(folder: Path, numbers: list[int], total: dict[int, NDArray[np.float32]],
                  weight: dict[int, float]) -> dict[int, Path]:
    result: dict[int, Path] = {}
    for position, number in enumerate(numbers):
        alpha = np.clip(total[position] / max(weight[position], 1e-6), 0.0, 1.0)
        path = folder / f"alpha_{number:06d}.png"
        _save_png(path, np.rint(alpha * 255.0).astype(np.uint8))
        result[number] = path
    return result
