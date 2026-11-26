"""Research-only matting priors: licence gate, fusion, streaming priors, clip service."""

from __future__ import annotations

from pathlib import Path
from threading import Event
from typing import Any

import numpy as np
import pytest
from PIL import Image

from nova_layer.app.alpha_clip_service import AlphaClipRequest, extract_alpha_clip
from nova_layer.app.alpha_extraction import recipe_options
from nova_layer.app.video_extraction_service import (
    FrameExtractionInput,
    FrameExtractionOutput,
    VideoExtractionError,
)
from nova_layer.domain.models import AlphaExtractionRecipe
from nova_layer.research import clip_prior, external_runner
from nova_layer.research.fusion import fuse_prior_detail, max_filter, prior_reach
from nova_layer.research.licensing import (
    RESEARCH_ENV,
    RESEARCH_MODELS,
    ResearchModelDisabled,
    require_research_model,
    research_models_enabled,
    research_provenance,
)
from nova_layer.research.video_prior import FolderPrior, MatAnyone2Prior, PriorUnavailable
from nova_layer.research.zim_prior import ZimPrior, mask_box, preprocess_shape


@pytest.fixture
def research_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(RESEARCH_ENV, "1")


# -- licensing ---------------------------------------------------------------------
def test_research_models_are_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(RESEARCH_ENV, raising=False)
    assert not research_models_enabled()
    for model_id in RESEARCH_MODELS:
        with pytest.raises(ResearchModelDisabled, match="non-commercial"):
            require_research_model(model_id)


def test_every_research_model_is_marked_non_commercial(research_on: None) -> None:
    assert set(RESEARCH_MODELS) == {"matanyone2", "videomama", "gvm", "zim"}
    for model_id in RESEARCH_MODELS:
        assert require_research_model(model_id).commercial_use is False
        record = research_provenance(model_id)
        assert record["research_only"] is True and record["commercial_use"] is False
    with pytest.raises(ValueError):
        require_research_model("sam3")


# -- fusion ------------------------------------------------------------------------
def test_max_filter_matches_brute_force() -> None:
    rng = np.random.default_rng(3)
    image = rng.random((9, 11)).astype(np.float32)
    radius = 2
    padded = np.pad(image, radius, mode="edge")
    expected = np.array([[padded[y:y + 5, x:x + 5].max() for x in range(11)] for y in range(9)])
    np.testing.assert_allclose(max_filter(image, radius), expected)


def leak_scene() -> tuple[np.ndarray, np.ndarray]:
    """Prior: subject square. Detail: subject plus a far leak and a thin near strand."""
    prior = np.zeros((60, 80), np.float32)
    prior[20:40, 10:30] = 1.0
    detail = prior.copy()
    detail[20:40, 60:75] = 0.8  # lookalike neighbour, far from the subject
    detail[18:20, 15:25] = 0.6  # strand just outside the prior's edge
    return prior, detail


def test_gate_removes_far_leak_and_keeps_near_detail() -> None:
    prior, detail = leak_scene()
    fused = fuse_prior_detail(prior, detail, mode="gate", gate_radius=3)
    assert fused[25:35, 62:73].max() == 0.0
    assert fused[18:20, 15:25].min() > 0.5
    np.testing.assert_allclose(fused[22:38, 12:28], 1.0)


def test_gate_fill_adds_confident_prior_the_detail_missed() -> None:
    prior, detail = leak_scene()
    prior[40:44, 10:30] = 1.0  # a hair whip the detail pass never saw
    fused = fuse_prior_detail(prior, detail, mode="gate_fill")
    np.testing.assert_allclose(fused[40:44, 12:28], 1.0)
    assert fused[25:35, 62:73].max() == 0.0
    soft = prior.copy()
    soft[40:44, 10:30] = 0.4  # unsure prior adds nothing
    assert fuse_prior_detail(soft, detail, mode="gate_fill")[41, 20] < 0.4


def test_fringe_gate_keeps_sparse_wisps_but_not_opaque_blobs() -> None:
    prior = np.zeros((80, 120), np.float32)
    prior[20:60, 10:50] = 1.0
    detail = prior.copy()
    detail[20:60, 50:62:3] = 0.5  # sparse wisps reaching 12 px past the edge
    detail[20:60, 90:115] = 0.9  # opaque lookalike neighbour
    blob = detail.copy()
    blob[20:60, 54:90] = 0.9  # wide opaque blob touching the subject
    fused = fuse_prior_detail(prior, detail, mode="fringe_gate")
    assert fused[40, 59] > 0.4  # wisp kept beyond the tight gate
    assert fused[40, 100] == 0.0
    assert fuse_prior_detail(prior, blob, mode="fringe_gate")[40, 62] < 0.1
    assert fuse_prior_detail(prior, detail, mode="gate")[40, 59] == 0.0


def test_veto_keeps_strands_and_gaps_but_removes_opaque_blob() -> None:
    prior = np.zeros((140, 260), np.float32)
    prior[20:120, 10:60] = 1.0
    prior[20:120, 60:90] = 1.0  # prior wrongly fills the gap between strands
    detail = np.zeros_like(prior)
    detail[20:120, 10:60] = 1.0
    detail[20:120, 60:90:4] = 0.7  # strands with background gaps
    detail[20:120, 140:250] = 0.9  # opaque lookalike away from the subject
    fused = fuse_prior_detail(prior, detail)  # default veto
    np.testing.assert_allclose(fused[20:120, 60:90], detail[20:120, 60:90])  # never adds
    assert fused[70, 195] == 0.0
    assert np.all(fused <= detail + 1e-6)


def test_identity_modes_and_validation() -> None:
    prior, detail = leak_scene()
    np.testing.assert_array_equal(fuse_prior_detail(prior, detail, mode="prior_only"), prior)
    np.testing.assert_array_equal(fuse_prior_detail(prior, detail, mode="detail_only"), detail)
    for mode in ("lowhigh", "lowhigh_gate"):
        fused = fuse_prior_detail(prior, detail, mode=mode)
        assert fused.dtype == np.float32 and 0.0 <= fused.min() and fused.max() <= 1.0
    with pytest.raises(ValueError):
        fuse_prior_detail(prior, detail[:-1])
    with pytest.raises(ValueError):
        fuse_prior_detail(prior, detail, mode="average")  # type: ignore[arg-type]


def test_prior_reach_is_zero_far_from_object() -> None:
    prior, _ = leak_scene()
    reach = prior_reach(prior, 3)
    assert reach[30, 20] == 1.0 and reach[30, 70] == 0.0


# -- MatAnyone 2 streaming ---------------------------------------------------------
class FakeTensor:
    def __init__(self, array: np.ndarray) -> None:
        self.array = np.asarray(array)

    def permute(self, *axes: int) -> FakeTensor:
        return FakeTensor(self.array.transpose(axes))

    def float(self) -> FakeTensor:
        return FakeTensor(self.array.astype(np.float32))

    def __truediv__(self, value: float) -> FakeTensor:
        return FakeTensor(self.array / value)

    def to(self, _device: str) -> FakeTensor:
        return self

    def clamp(self, low: float, high: float) -> FakeTensor:
        return FakeTensor(np.clip(self.array, low, high))

    def cpu(self) -> FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self.array


class FakeTorch:
    class _Mode:
        def __enter__(self) -> None: ...

        def __exit__(self, *args: Any) -> None: ...

    cuda = None

    def inference_mode(self) -> FakeTorch._Mode:
        return self._Mode()

    def from_numpy(self, array: np.ndarray) -> FakeTensor:
        return FakeTensor(array)


class FakeCore:
    """Records calls; the alpha is the image's red channel."""

    def __init__(self, log: list[tuple[str, Any]]) -> None:
        self.log = log

    def step(self, image: FakeTensor, mask: FakeTensor | None = None, *,
             objects: list[int] | None = None, first_frame_pred: bool = False) -> FakeTensor:
        kind = "anchor" if mask is not None else ("first" if first_frame_pred else "track")
        self.log.append((kind, None if mask is None else mask.array.max()))
        return FakeTensor(image.array[0])

    def output_prob_to_mask(self, prob: FakeTensor) -> FakeTensor:
        return prob


def fake_matanyone(monkeypatch: pytest.MonkeyPatch, **kwargs: Any) -> tuple[Any, list]:
    log: list[tuple[str, Any]] = []
    cores: list[FakeCore] = []

    def factory(_checkpoint: Path, _device: str) -> FakeCore:
        cores.append(FakeCore(log))
        return cores[-1]

    prior = MatAnyone2Prior(Path("weights.pth"), device="cpu", core_factory=factory, **kwargs)
    monkeypatch.setattr(prior, "_load", lambda: _load_fake(prior, factory))
    return prior, log


def _load_fake(prior: MatAnyone2Prior, factory: Any) -> None:
    prior._torch = FakeTorch()
    if prior._core is None:
        prior._core = factory(Path("weights.pth"), "cpu")


def frame(value: int) -> tuple[np.ndarray, np.ndarray]:
    rgb = np.full((6, 8, 3), value, np.uint8)
    mask = np.zeros((6, 8), bool)
    mask[1:5, 2:6] = True
    return rgb, mask


def test_matanyone2_anchors_once_then_tracks(research_on: None,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    prior, log = fake_matanyone(monkeypatch, warmup=2)
    alphas = [prior.push(n, *frame(51 * (n - 9))) for n in (10, 11, 12)]
    kinds = [kind for kind, _ in log]
    assert kinds == ["anchor", "first", "first", "first", "track", "track"]
    assert log[0][1] == 255.0  # NOVA mask is handed over as 0/255, like the reference CLI
    np.testing.assert_allclose(alphas[2], 0.6, atol=1e-6)
    assert prior.metadata()["anchor_frames"] == [10]


def test_matanyone2_restarts_on_gap_and_reanchors(research_on: None,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    prior, log = fake_matanyone(monkeypatch, warmup=0, reanchor_every=2)
    for number in (1, 2, 3, 7):
        prior.push(number, *frame(100))
    assert prior.metadata()["anchor_frames"] == [1, 3, 7]
    assert [kind for kind, _ in log].count("track") == 1


def test_matanyone2_max_internal_size_downscales_and_restores(
        research_on: None, monkeypatch: pytest.MonkeyPatch) -> None:
    prior, log = fake_matanyone(monkeypatch, warmup=0, max_internal_size=3)
    rgb, mask = frame(102)
    alpha = prior.push(1, rgb, mask)  # 6x8 frame worked at 3x4
    assert alpha.shape == (6, 8)
    np.testing.assert_allclose(alpha, 0.4, atol=1e-5)
    assert prior.metadata()["max_internal_size"] == 3


def test_matanyone2_requires_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(RESEARCH_ENV, raising=False)
    with pytest.raises(ResearchModelDisabled):
        MatAnyone2Prior()


def test_matanyone2_reports_missing_weights(research_on: None, tmp_path: Path,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    from nova_layer.research.video_prior import find_matanyone2_checkpoint

    monkeypatch.setenv("NOVA_MODELS_DIR", str(tmp_path))
    monkeypatch.delenv("NOVA_MATANYONE2_CHECKPOINT", raising=False)
    with pytest.raises(PriorUnavailable, match="matanyone2.pth"):
        find_matanyone2_checkpoint()
    weights = tmp_path / "research" / "matanyone2.pth"
    weights.parent.mkdir()
    weights.write_bytes(b"x")
    assert find_matanyone2_checkpoint() == weights


# -- folder prior and external runners -------------------------------------------
def test_folder_prior_resizes_and_restricts(research_on: None, tmp_path: Path) -> None:
    path = tmp_path / "a.png"
    Image.fromarray(np.full((3, 4), 255, np.uint8)).save(path)
    mask = np.zeros((30, 40), bool)
    mask[10:20, 2:10] = True
    prior = FolderPrior("gvm", {5: path}, restrict_radius=2)
    alpha = prior.push(5, np.zeros((30, 40, 3), np.uint8), mask)
    assert alpha.shape == (30, 40)
    assert alpha[15, 5] == 1.0 and alpha[15, 35] == 0.0
    with pytest.raises(PriorUnavailable):
        prior.push(6, np.zeros((30, 40, 3), np.uint8), mask)


def test_windows_cover_clip_with_overlap() -> None:
    assert external_runner.windows(10) == [(0, 10)]
    spans = external_runner.windows(40)
    assert spans[0] == (0, 16) and spans[-1][1] == 40
    covered = set()
    for start, end in spans:
        assert end - start == 16
        covered.update(range(start, end))
    assert covered == set(range(40))


def test_videomama_runner_round_trip(research_on: None, tmp_path: Path,
                                     monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("NOVA_VIDEOMAMA_REPO", "NOVA_VIDEOMAMA_BASE_MODEL", "NOVA_VIDEOMAMA_UNET"):
        monkeypatch.setenv(key, str(tmp_path / key))
    commands: list[list[str]] = []

    def runner(command: list[str], _cwd: Path) -> None:
        commands.append(list(command))
        images = Path(command[command.index("--image_root_path") + 1])
        output = Path(command[command.index("--output_dir") + 1])
        for window in sorted(images.iterdir()):
            for source in sorted(window.iterdir()):
                value = np.asarray(Image.open(source))[0, 0, 0]
                target = output / "results" / window.name / source.name
                target.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.full((4, 6), value, np.uint8)).save(target)

    numbers = list(range(100, 120))
    alphas = external_runner.run_clip(
        "videomama", numbers,
        read_frame=lambda n: np.full((8, 12, 3), n, np.uint8),
        read_mask=lambda n: np.ones((8, 12), bool),
        work_dir=tmp_path / "work", runner=runner,
    )
    assert len(commands) == 1 and commands[0][commands[0].index("--num_frames") + 1] == "16"
    assert sorted(alphas) == numbers
    for number in (100, 106, 113, 119):  # overlap frames blend identical values
        alpha = np.asarray(Image.open(alphas[number]))
        assert alpha.shape == (8, 12) and int(alpha[0, 0]) == number


def test_external_runner_requires_paths(research_on: None,
                                        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NOVA_GVM_REPO", raising=False)
    with pytest.raises(PriorUnavailable, match="NOVA_GVM_REPO"):
        external_runner.load_config("gvm")


# -- ZIM --------------------------------------------------------------------------
class FakeSession:
    def __init__(self, name: str, calls: list[dict[str, np.ndarray]]) -> None:
        self.name = name
        self.calls = calls

    def run(self, _outputs: Any, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.calls.append(inputs)
        if self.name == "encoder.onnx":
            return [np.zeros((1, 256, 64, 64), np.float32)] + [np.zeros((1, 8, 8, 8))] * 3
        logits = np.full((1, 4, 256, 256), -20.0, np.float32)
        logits[0, 0, 64:192, 64:192] = 20.0
        return [logits, np.zeros((1, 4), np.float32)]


def test_zim_prompts_with_mask_box(research_on: None, tmp_path: Path) -> None:
    calls: list[dict[str, np.ndarray]] = []
    prior = ZimPrior(tmp_path, session_factory=lambda p: FakeSession(p.name, calls),
                     box_margin=0.0)
    mask = np.zeros((200, 400), bool)
    mask[50:150, 100:300] = True
    alpha = prior.push(1, np.zeros((200, 400, 3), np.uint8), mask)
    assert calls[0]["image"].shape == (1, 3, 1024, 1024)
    decoder = calls[1]
    assert preprocess_shape(200, 400) == (512, 1024)
    np.testing.assert_allclose(decoder["point_coords"], [[[256, 128], [765.44, 381.44]]],
                               atol=0.5)
    assert decoder["point_labels"].tolist() == [[2.0, 3.0]]
    assert decoder["attn_mask"][0, 8:24, 16:48].min() == 1.0
    assert alpha.shape == (200, 400) and alpha[150, 200] > 0.99 and alpha[5, 5] < 0.01
    assert mask_box(np.zeros((4, 4), bool)) is None


# -- clip service -----------------------------------------------------------------
H, W = 120, 220


class LeakyExtractor:
    """Detail matte: the subject plus a lookalike leak on the right."""

    def extract_frame(self, item: FrameExtractionInput, *, should_cancel: Any = None,
                      provider_options: dict[str, Any] | None = None) -> FrameExtractionOutput:
        assert provider_options == recipe_options(
            AlphaExtractionRecipe(mode="color_affinity", research_prior="matanyone2"))
        rgba = np.zeros((H, W, 4), np.uint8)
        rgba[..., 3][20:100, 5:40] = 255
        rgba[..., 3][20:100, 100:210] = 230
        return FrameExtractionOutput(
            item.frame_number, rgba,
            {"algorithm": "test", "provider_id": "test.leak", "provider_version": "1",
             "letterbox_bars": {"top": 0, "bottom": 0, "left": 0, "right": 0}},
        )


class SubjectPrior:
    model_id = "matanyone2"

    def __init__(self) -> None:
        self.pushed: list[int] = []
        self.closed = False

    def push(self, number: int, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        assert mask.dtype == bool and mask.shape == (H, W)
        self.pushed.append(number)
        alpha = np.zeros((H, W), np.float32)
        alpha[20:100, 5:40] = 1.0
        return alpha

    def metadata(self) -> dict[str, Any]:
        return {"model_id": self.model_id}

    def close(self) -> None:
        self.closed = True


def run_clip(prior_setting: str) -> tuple[Any, dict[int, np.ndarray]]:
    staged: dict[int, np.ndarray] = {}

    def stage(output: FrameExtractionOutput) -> str:
        staged[output.frame_number] = output.rgba.copy()
        return f"frame_{output.frame_number:06d}.png"

    recipe = AlphaExtractionRecipe(mode="color_affinity", research_prior=prior_setting)
    request = AlphaClipRequest(3, 5, tuple((n, f"mask{n}") for n in (3, 4, 5)), recipe)
    result = extract_alpha_clip(
        request, LeakyExtractor(),
        read_frame=lambda _: np.full((H, W, 3), 90, np.uint8),
        read_mask=lambda _: np.full((H, W), 255, np.uint8),
        stage_frame=stage, should_cancel=Event().is_set, report_progress=lambda *_: None,
    )
    return result, staged


def test_clip_service_refuses_research_prior_without_opt_in(
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(RESEARCH_ENV, raising=False)
    with pytest.raises(VideoExtractionError) as info:
        run_clip("matanyone2")
    assert info.value.code == "RESEARCH_MODEL_DISABLED"


def test_clip_service_fuses_prior_and_records_licence(
        research_on: None, monkeypatch: pytest.MonkeyPatch) -> None:
    prior = SubjectPrior()
    monkeypatch.setattr(clip_prior, "create_research_prior", lambda *a, **k: prior)
    result, staged = run_clip("matanyone2")
    assert prior.pushed == [3, 4, 5] and prior.closed
    for alpha in (staged[n][..., 3] for n in (3, 4, 5)):
        assert alpha[60, 20] == 255 and alpha[60, 160] == 0
    info = result.diagnostics["research_prior"]
    assert info["model_id"] == "matanyone2" and info["commercial_use"] is False
    assert info["fusion"]["mode"] == "veto"
    assert result.alpha_extraction.recipe.research_prior == "matanyone2"


def test_research_prior_is_not_a_provider_option() -> None:
    options = recipe_options(AlphaExtractionRecipe(mode="birefnet_onnx", research_prior="zim"))
    assert "research_prior" not in options["extraction_settings"]
