"""Research-only matting models: licence records and the opt-in switch.

Every model here forbids commercial use. They are off unless the environment sets
``NOVA_ENABLE_RESEARCH_MODELS=1`` and each render that uses one records the licence in
its provenance, so a research render can never pass silently into delivery.
"""
from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

RESEARCH_ENV = "NOVA_ENABLE_RESEARCH_MODELS"


class ResearchModelDisabled(RuntimeError):
    """Raised when a research model is requested without the opt-in switch."""


@dataclass(frozen=True)
class ResearchModel:
    model_id: str
    name: str
    licence: str
    source_url: str
    weights: str
    runtime: str
    commercial_use: bool = False


RESEARCH_MODELS: dict[str, ResearchModel] = {
    "matanyone2": ResearchModel(
        "matanyone2", "MatAnyone 2", "S-Lab License 1.0 (non-commercial)",
        "https://github.com/pq-yang/MatAnyone2",
        "GitHub release v1.0.0 matanyone2.pth", "in-process torch (CPU/MPS/CUDA)",
    ),
    "videomama": ResearchModel(
        "videomama", "VideoMaMa", "CC BY-NC 4.0 code; Stability AI Community weights",
        "https://github.com/cvlab-kaist/VideoMaMa",
        "Hugging Face SammyLim/VideoMaMa + stable-video-diffusion-img2vid-xt",
        "external CUDA runner (diffusion; 24 GB GPU class)",
    ),
    "gvm": ResearchModel(
        "gvm", "Generative Video Matting (GVM)", "BSD-2-Clause, academic use only",
        "https://github.com/aim-uofa/GVM", "Hugging Face geyongtao/gvm",
        "external CUDA runner (diffusion; human subjects)",
    ),
    "zim": ResearchModel(
        "zim", "ZIM (Zero-shot Image Matting)", "CC BY-NC 4.0",
        "https://github.com/naver-ai/ZIM", "Hugging Face naver-iv/zim-anything-vitl (ONNX)",
        "in-process ONNX Runtime",
    ),
}


def research_models_enabled(environ: Mapping[str, str] | None = None) -> bool:
    value = (os.environ if environ is None else environ).get(RESEARCH_ENV, "")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def require_research_model(
    model_id: str, environ: Mapping[str, str] | None = None,
) -> ResearchModel:
    model = RESEARCH_MODELS.get(model_id)
    if model is None:
        raise ValueError(f"unknown research model: {model_id!r}")
    if not research_models_enabled(environ):
        raise ResearchModelDisabled(
            f"{model.name} is licensed for non-commercial research only ({model.licence}). "
            f"Set {RESEARCH_ENV}=1 to enable it for personal research renders."
        )
    return model


def research_provenance(model_id: str) -> dict[str, Any]:
    """Licence facts written into every render diagnostics block that used the model."""
    record = asdict(RESEARCH_MODELS[model_id])
    record["research_only"] = True
    return record
