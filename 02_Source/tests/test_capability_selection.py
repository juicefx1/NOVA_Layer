import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from nova_layer.adapters.capabilities.mock import (
    MockSegmentationCapability,
)
from nova_layer.adapters.capabilities.validated_skeleton import (
    ValidatedSkeletonTrackingCapability,
)
from nova_layer.adapters.capabilities.validated_skeleton_detection import (
    ValidatedSkeletonDetectionCapability,
)
from nova_layer.app import capability_selection
from nova_layer.app.capability_selection import (
    sam2_model_config_for_checkpoint,
    select_interactive_segmentation,
    select_skeleton_detection,
    select_skeleton_tracking,
    select_temporal_propagation,
)


@pytest.mark.parametrize(
    ("filename", "config"),
    [
        ("sam2.1_hiera_tiny.pt", "configs/sam2.1/sam2.1_hiera_t.yaml"),
        ("sam2.1_hiera_small.pt", "configs/sam2.1/sam2.1_hiera_s.yaml"),
        ("sam2.1_hiera_base_plus.pt", "configs/sam2.1/sam2.1_hiera_b+.yaml"),
        ("sam2.1_hiera_large.pt", "configs/sam2.1/sam2.1_hiera_l.yaml"),
    ],
)
def test_sam2_checkpoint_selects_matching_model_config(
    filename: str, config: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("NOVA_SAM2_MODEL_CONFIG", raising=False)
    assert sam2_model_config_for_checkpoint(Path(filename)) == config


def test_unknown_sam2_checkpoint_requires_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NOVA_SAM2_MODEL_CONFIG", raising=False)
    with pytest.raises(ValueError, match="NOVA_SAM2_MODEL_CONFIG"):
        sam2_model_config_for_checkpoint(Path("custom_weights.pt"))
    monkeypatch.setenv("NOVA_SAM2_MODEL_CONFIG", "configs/custom/model.yaml")
    assert sam2_model_config_for_checkpoint(Path("custom_weights.pt")) == (
        "configs/custom/model.yaml"
    )


def test_large_checkpoint_config_applies_to_image_and_video(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    checkpoint = tmp_path / "sam2.1_hiera_large.pt"
    checkpoint.touch()
    monkeypatch.setenv("NOVA_AI_MODE", "auto")
    monkeypatch.setenv("NOVA_SAM2_CHECKPOINT", str(checkpoint))
    monkeypatch.delenv("NOVA_SAM2_MODEL_CONFIG", raising=False)
    torch_stub = SimpleNamespace(
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True))
    )
    monkeypatch.setattr(
        capability_selection.importlib,
        "import_module",
        lambda name: torch_stub if name == "torch" else None,
    )
    monkeypatch.setattr(capability_selection.importlib.util, "find_spec", lambda name: object())

    image = select_interactive_segmentation()
    video = select_temporal_propagation()

    assert image.mode == "sam2_mps"
    assert video.mode == "sam2_video_mps"
    assert image.capability.model_config == "configs/sam2.1/sam2.1_hiera_l.yaml"
    assert video.capability.model_config == "configs/sam2.1/sam2.1_hiera_l.yaml"
    assert "Tiny" not in image.message


def test_unknown_checkpoint_does_not_select_wrong_sam2_architecture(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    checkpoint = tmp_path / "custom_weights.pt"
    checkpoint.touch()
    monkeypatch.setenv("NOVA_SAM2_CHECKPOINT", str(checkpoint))
    monkeypatch.delenv("NOVA_SAM2_MODEL_CONFIG", raising=False)
    monkeypatch.setenv("NOVA_AI_MODE", "auto")

    image = select_interactive_segmentation()
    video = select_temporal_propagation()

    assert image.mode == "mock"
    assert video.mode == "mock"
    assert "NOVA_SAM2_MODEL_CONFIG" in image.message
    assert "NOVA_SAM2_MODEL_CONFIG" in video.message

    monkeypatch.setenv("NOVA_AI_MODE", "sam2")
    with pytest.raises(RuntimeError, match="NOVA_SAM2_MODEL_CONFIG"):
        select_interactive_segmentation()
    with pytest.raises(RuntimeError, match="NOVA_SAM2_MODEL_CONFIG"):
        select_temporal_propagation()


def test_explicit_mock_mode_never_loads_optional_model(monkeypatch: object) -> None:
    monkeypatch.setenv("NOVA_AI_MODE", "mock")  # type: ignore[attr-defined]

    selection = select_interactive_segmentation()

    assert selection.mode == "mock"
    assert isinstance(selection.capability, MockSegmentationCapability)
    assert select_temporal_propagation().mode == "mock"
    assert select_skeleton_tracking().mode == "mock"
    assert select_skeleton_detection().mode == "mock"


def test_missing_checkpoint_falls_back_safely(monkeypatch: object, tmp_path: Path) -> None:
    monkeypatch.setenv("NOVA_AI_MODE", "auto")  # type: ignore[attr-defined]
    monkeypatch.setenv("NOVA_SAM2_CHECKPOINT", str(tmp_path / "missing.pt"))  # type: ignore[attr-defined]

    selection = select_interactive_segmentation()

    assert selection.mode == "mock"
    assert "checkpoint" in selection.message


def test_external_skeleton_adapter_is_loaded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    module_path = tmp_path / "test_pose_adapter.py"
    module_path.write_text(
        "from nova_layer.adapters.capabilities.mock import MockSkeletonTrackingCapability\n"
        "def create():\n"
        "    return MockSkeletonTrackingCapability()\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("NOVA_AI_MODE", "auto")
    monkeypatch.setenv("NOVA_SKELETON_ADAPTER", "test_pose_adapter:create")

    selection = select_skeleton_tracking()

    assert selection.mode == "external"
    assert isinstance(selection.capability, ValidatedSkeletonTrackingCapability)
    sys.modules.pop("test_pose_adapter", None)


def test_invalid_explicit_skeleton_adapter_fails_clearly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NOVA_AI_MODE", "skeleton")
    monkeypatch.setenv("NOVA_SKELETON_ADAPTER", "missing_adapter:create")

    with pytest.raises(RuntimeError, match="could not be loaded"):
        select_skeleton_tracking()


def test_external_skeleton_detector_is_loaded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NOVA_AI_MODE", "auto")
    monkeypatch.setenv(
        "NOVA_SKELETON_DETECTOR",
        "nova_layer.adapters.capabilities.mock:MockSkeletonDetectionCapability",
    )

    selection = select_skeleton_detection()

    assert selection.mode == "external"
    assert isinstance(selection.capability, ValidatedSkeletonDetectionCapability)


def test_local_depth_pose_bridge_is_selected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NOVA_AI_MODE", "auto")
    monkeypatch.delenv("NOVA_SKELETON_DETECTOR", raising=False)
    monkeypatch.setenv("NOVA_DEPTH_POSE_BRIDGE_URL", "http://127.0.0.1:3456/api/nova/depth-pose")

    selection = select_skeleton_detection()

    assert selection.mode == "browser_bridge"
    assert isinstance(selection.capability, ValidatedSkeletonDetectionCapability)
    assert selection.adapter_spec == "http://127.0.0.1:3456/api/nova/depth-pose"


def test_remote_depth_pose_bridge_falls_back_safely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NOVA_AI_MODE", "auto")
    monkeypatch.delenv("NOVA_SKELETON_DETECTOR", raising=False)
    monkeypatch.setenv("NOVA_DEPTH_POSE_BRIDGE_URL", "https://example.com/depth-pose")

    selection = select_skeleton_detection()

    assert selection.mode == "mock"
    assert "local HTTP address" in selection.message
