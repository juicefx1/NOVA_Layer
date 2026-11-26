"""Object-aware alpha priors from research video-matting models.

A prior is fed frames strictly in order and returns, per frame, an HxW float32 alpha
that follows the *selected object* through time. ``nova_layer.research.fusion`` then
combines it with NOVA's own edge matte. Two kinds exist:

* ``MatAnyone2Prior`` runs MatAnyone 2 in-process, one frame at a time, so memory stays
  flat however long the clip is (its own CLI loads the whole clip and ran out of
  memory at 22 frames of 1080p on a 7 GB machine).
* ``FolderPrior`` serves alphas an external runner already wrote (VideoMaMa and GVM
  are diffusion models that run as their own CUDA processes; see ``external_runner``).
"""
from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from nova_layer.research.licensing import require_research_model

MATANYONE2_CHECKPOINT_ENV = "NOVA_MATANYONE2_CHECKPOINT"
MATANYONE2_FILENAME = "matanyone2.pth"
MATANYONE2_MAX_SIZE_ENV = "NOVA_MATANYONE2_MAX_SIZE"


class PriorUnavailable(RuntimeError):
    """The prior's package, weights or device is missing."""


class VideoAlphaPrior(Protocol):
    model_id: str

    def push(
        self, frame_number: int, rgb: NDArray[np.uint8], mask: NDArray[np.bool_],
    ) -> NDArray[np.float32]: ...

    def metadata(self) -> dict[str, Any]: ...

    def close(self) -> None: ...


def default_models_dir() -> Path:
    return Path(os.environ.get("NOVA_MODELS_DIR", Path.home() / ".nova_layer" / "models"))


def find_matanyone2_checkpoint() -> Path:
    explicit = os.environ.get(MATANYONE2_CHECKPOINT_ENV)
    candidates = [Path(explicit)] if explicit else []
    candidates.append(default_models_dir() / "research" / MATANYONE2_FILENAME)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise PriorUnavailable(
        "MatAnyone 2 weights not found; download matanyone2.pth from "
        "https://github.com/pq-yang/MatAnyone2/releases and place it at "
        f"{candidates[-1]} (or set {MATANYONE2_CHECKPOINT_ENV})."
    )


def close_mask(mask: NDArray[np.bool_], radius: int) -> NDArray[np.bool_]:
    """Dilate-then-erode, as MatAnyone's reference inference prepares its first mask."""
    from nova_layer.object_workflow.adapters.trimap import (
        morphological_dilate,
        morphological_erode,
    )
    if radius <= 0:
        return mask
    return morphological_erode(morphological_dilate(mask, radius), radius)


class MatAnyone2Prior:
    """Streaming MatAnyone 2: anchor on the first mask, then propagate frame by frame.

    ``reanchor_every`` > 0 re-encodes NOVA's (SAM 2) mask every N frames, which pins
    long shots to the user's selection at the cost of a hard-mask frame each time.
    A gap in frame numbers restarts propagation from the new frame's mask.
    """

    model_id = "matanyone2"

    def __init__(
        self,
        checkpoint: Path | None = None,
        *,
        device: str | None = None,
        warmup: int = 10,
        mask_close_radius: int = 5,
        reanchor_every: int = 0,
        max_internal_size: int | None = None,
        core_factory: Callable[[Path, str], Any] | None = None,
    ) -> None:
        require_research_model(self.model_id)
        self._checkpoint = checkpoint
        self._device_name = device
        self.warmup = int(warmup)
        self.mask_close_radius = int(mask_close_radius)
        self.reanchor_every = int(reanchor_every)
        # Short side MatAnyone 2 works at (alpha is returned at frame size); <= 0 means
        # full resolution. Default 720 (env NOVA_MATANYONE2_MAX_SIZE): on the keyed
        # benchmark 720 beat full 1080p (edge MAE 0.033 vs 0.039, dtSSD 0.058 vs 0.069)
        # at 1.7 GB instead of ~6 GB RAM and 3.6 vs 8 s/frame on CPU.
        if max_internal_size is None:
            max_internal_size = int(os.environ.get(MATANYONE2_MAX_SIZE_ENV, "720") or 720)
        self.max_internal_size = int(max_internal_size)
        self._core_factory = core_factory
        self._core: Any = None
        self._torch: Any = None
        self._last_frame: int | None = None
        self._since_anchor = 0
        self._anchors: list[int] = []

    # -- model loading -------------------------------------------------------------
    def _load(self) -> None:
        if self._core is not None:
            return
        try:
            import torch  # type: ignore[import-not-found,unused-ignore]
        except ImportError as exc:  # pragma: no cover - depends on install
            raise PriorUnavailable("MatAnyone 2 needs PyTorch ([matting-cuda] extra)") from exc
        self._torch = torch
        from nova_layer.adapters.capabilities.torch_device import resolve_torch_device

        if self._device_name is None:
            resolved = resolve_torch_device(torch)
            self._device_name = resolved.name if resolved is not None else "cpu"
        device = self._device_name
        checkpoint = self._checkpoint or find_matanyone2_checkpoint()
        self._checkpoint = checkpoint
        if self._core_factory is not None:
            self._core = self._core_factory(checkpoint, device)
        else:
            self._core = _default_core_factory(checkpoint, device)

    def _new_core(self) -> None:
        # InferenceCore keeps per-clip memory; a fresh one starts a new propagation.
        self._core = None
        self._load()

    # -- streaming -----------------------------------------------------------------
    def push(
        self, frame_number: int, rgb: NDArray[np.uint8], mask: NDArray[np.bool_],
    ) -> NDArray[np.float32]:
        if rgb.ndim != 3 or rgb.shape[2] != 3 or mask.shape != rgb.shape[:2]:
            raise ValueError("rgb must be HxWx3 and mask HxW of the same size")
        self._load()
        torch = self._torch
        full_shape = mask.shape
        rgb, mask = self._downscale(rgb, mask)
        contiguous = self._last_frame is not None and frame_number == self._last_frame + 1
        anchor_due = self.reanchor_every > 0 and self._since_anchor >= self.reanchor_every
        with torch.inference_mode():
            image = torch.from_numpy(np.array(rgb, dtype=np.uint8, copy=True)).permute(2, 0, 1)
            image = (image.float() / 255.0).to(self._device_name)
            if not contiguous or anchor_due:
                if not contiguous:
                    self._new_core()
                prepared = close_mask(mask.astype(bool), self.mask_close_radius)
                anchor = torch.from_numpy(prepared.astype(np.float32) * 255.0)
                core = self._core
                core.step(image, anchor.to(self._device_name), objects=[1])
                prob = core.step(image, first_frame_pred=True)
                if not contiguous:
                    for _ in range(self.warmup):
                        prob = core.step(image, first_frame_pred=True)
                self._since_anchor = 0
                self._anchors.append(int(frame_number))
            else:
                prob = self._core.step(image)
            alpha = self._core.output_prob_to_mask(prob)
            result: NDArray[np.float32] = np.asarray(
                alpha.float().clamp(0, 1).cpu().numpy(), dtype=np.float32,
            )
        self._last_frame = int(frame_number)
        self._since_anchor += 1
        if result.shape != mask.shape:
            raise PriorUnavailable(f"MatAnyone 2 returned {result.shape}, expected {mask.shape}")
        if result.shape != full_shape:
            result = _resize_float(result, full_shape)
        return result

    def _downscale(
        self, rgb: NDArray[np.uint8], mask: NDArray[np.bool_],
    ) -> tuple[NDArray[np.uint8], NDArray[np.bool_]]:
        # Done here rather than via upstream max_internal_size, whose mask resize
        # expects an (objects, H, W) tensor.
        height, width = mask.shape
        short = min(height, width)
        if self.max_internal_size <= 0 or short <= self.max_internal_size:
            return rgb, mask
        from PIL import Image

        scale = self.max_internal_size / short
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        small_rgb = np.asarray(Image.fromarray(rgb).resize(size, Image.Resampling.BILINEAR))
        small_mask = np.asarray(
            Image.fromarray(mask.astype(np.uint8) * 255).resize(size, Image.Resampling.NEAREST)
        ) > 127
        return small_rgb, small_mask

    def metadata(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "device": self._device_name,
            "warmup": self.warmup,
            "mask_close_radius": self.mask_close_radius,
            "reanchor_every": self.reanchor_every,
            "max_internal_size": self.max_internal_size,
            "anchor_frames": list(self._anchors),
            "checkpoint_name": self._checkpoint.name if self._checkpoint else None,
        }

    def close(self) -> None:
        self._core = None
        torch = self._torch
        if torch is not None and getattr(torch, "cuda", None) and torch.cuda.is_available():
            torch.cuda.empty_cache()


def _default_core_factory(checkpoint: Path, device: str) -> Any:  # pragma: no cover
    try:
        from hydra.core.global_hydra import (  # type: ignore[import-not-found,unused-ignore]
            GlobalHydra,
        )
        from matanyone2.inference.inference_core import (  # type: ignore[import-not-found,unused-ignore]
            InferenceCore,
        )
        from matanyone2.utils.get_default_model import (  # type: ignore[import-not-found,unused-ignore]
            get_matanyone2_model,
        )
    except ImportError as exc:
        raise PriorUnavailable(
            "MatAnyone 2 package not installed: pip install "
            "git+https://github.com/pq-yang/MatAnyone2 (research use only)"
        ) from exc
    GlobalHydra.instance().clear()  # get_matanyone2_model initialises Hydra each call
    network = get_matanyone2_model(str(checkpoint), device)
    return InferenceCore(network, cfg=network.cfg)


def _resize_float(alpha: NDArray[np.float32], shape: tuple[int, ...]) -> NDArray[np.float32]:
    from PIL import Image

    height, width = shape[:2]
    image = Image.fromarray(np.ascontiguousarray(alpha, dtype=np.float32), mode="F")
    resized = image.resize((width, height), Image.Resampling.BILINEAR)
    return np.clip(np.asarray(resized, dtype=np.float32), 0.0, 1.0)


class FolderPrior:
    """Alphas written by an external runner, one PNG per frame number."""

    def __init__(
        self, model_id: str, alphas: dict[int, Path], *, restrict_radius: int = 0,
    ) -> None:
        require_research_model(model_id)
        self.model_id = model_id
        self._alphas = dict(alphas)
        # GVM mattes every person in frame; keep only what lies near the selection.
        self.restrict_radius = int(restrict_radius)

    def push(
        self, frame_number: int, rgb: NDArray[np.uint8], mask: NDArray[np.bool_],
    ) -> NDArray[np.float32]:
        from PIL import Image

        path = self._alphas.get(int(frame_number))
        if path is None:
            raise PriorUnavailable(f"{self.model_id} produced no alpha for frame {frame_number}")
        with Image.open(path) as image:
            grey = image.convert("L")
            height, width = mask.shape
            if grey.size != (width, height):
                grey = grey.resize((width, height), Image.Resampling.BILINEAR)
            alpha = np.asarray(grey, dtype=np.float32) / 255.0
        if self.restrict_radius > 0:
            from nova_layer.research.fusion import prior_reach

            alpha = alpha * prior_reach(mask.astype(np.float32), self.restrict_radius)
        return alpha.astype(np.float32)

    def metadata(self) -> dict[str, Any]:
        return {"model_id": self.model_id, "frames": len(self._alphas),
                "restrict_radius": self.restrict_radius}

    def close(self) -> None:
        self._alphas.clear()
