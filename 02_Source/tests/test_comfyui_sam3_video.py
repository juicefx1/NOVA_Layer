"""SAM 3 video tracking through ComfyUI (fake server, no network)."""

from __future__ import annotations

import io
import json
from urllib import parse

import numpy as np
import pytest
from PIL import Image
from test_comfyui_birefnet import FakeComfyUI, _client

from nova_layer.adapters.capabilities.comfyui_sam3_video import (
    ComfyUISam3PropagationCapability,
    ComfyUISam3UnavailableError,
    assign_keyframes,
    choose_sam3_checkpoint,
    chunk_path,
    probe_comfyui_sam3,
    selected_tracker,
)
from nova_layer.adapters.comfyui.client import HttpResponse
from nova_layer.adapters.comfyui.workflows import sam3_track_graph
from nova_layer.app.capability_selection import select_temporal_propagation
from nova_layer.ports.capabilities import VideoFrame

SAM3_NODES = {
    "LoadImage", "LoadImageMask", "CheckpointLoaderSimple", "BatchImagesNode",
    "SAM3_VideoTrack", "SAM3_TrackToMask", "MaskToImage", "PreviewImage",
}
H, W = 24, 32


class FakeSam3(FakeComfyUI):
    """Tracks 'the object' as the red pixels of each uploaded frame, in graph order."""

    def __init__(self, checkpoints: list[str] | None = None, **kwargs) -> None:
        super().__init__(nodes=SAM3_NODES, **kwargs)
        default = ["sam3.1_multiplex_fp16.safetensors"]
        self.checkpoints = default if checkpoints is None else checkpoints
        self.runs: list[dict[str, object]] = []

    def __call__(self, method, url, *, body, headers, timeout):
        path = parse.urlsplit(url).path
        if path == "/models/checkpoints":
            return HttpResponse(200, json.dumps(self.checkpoints).encode())
        if path == "/prompt":
            graph = json.loads(body)["prompt"]
            frames = [
                graph[f"f{i}"]["inputs"]["image"].split("/")[-1]
                for i in range(sum(1 for k in graph if k.startswith("f")))
            ]
            seed_name = graph["mask"]["inputs"]["image"].split("/")[-1]
            seed = np.asarray(Image.open(io.BytesIO(self.uploads[seed_name])).convert("L")) > 127
            self.runs.append({"graph": graph, "frames": frames, "seed": seed})
        if path.startswith("/history/"):
            prompt_id = path.rsplit("/", 1)[1]
            run = self.runs[int(prompt_id[1:]) - 1]
            images = [
                {"filename": f"{int(prompt_id[1:])}_{j}.png", "subfolder": "", "type": "temp"}
                for j in range(len(run["frames"]))
            ]
            body = {prompt_id: {"status": {"status_str": "success", "completed": True},
                                "outputs": {"out": {"images": images}}}}
            return HttpResponse(200, json.dumps(body).encode())
        if path == "/view":
            name = parse.parse_qs(parse.urlsplit(url).query)["filename"][0]
            run_no, j = (int(v) for v in name[:-4].split("_"))
            frame_png = self.uploads[self.runs[run_no - 1]["frames"][j]]
            red = np.asarray(Image.open(io.BytesIO(frame_png)).convert("RGB"))[..., 0] > 127
            out = io.BytesIO()
            Image.fromarray(np.where(red, 255, 0).astype(np.uint8)).save(out, format="PNG")
            return HttpResponse(200, out.getvalue())
        return super().__call__(method, url, body=body, headers=headers, timeout=timeout)


def _frames(count: int, first: int = 100) -> list[VideoFrame]:
    frames = []
    for i in range(count):
        image = np.zeros((H, W, 3), dtype=np.uint8)
        image[6:18, 2 + i:12 + i, 0] = 255  # object moves right one pixel per frame
        frames.append(VideoFrame(frame_number=first + i, image=image))
    return frames


def _mask(frame: VideoFrame) -> np.ndarray:
    return np.where(frame.image[..., 0] > 127, 255, 0).astype(np.uint8)


def _capability(fake: FakeSam3, **kwargs) -> ComfyUISam3PropagationCapability:
    return ComfyUISam3PropagationCapability(client=_client(fake), environ={}, **kwargs)


def test_helpers_split_work_by_keyframe_and_chunk():
    assert assign_keyframes(10, [3]) == {3: (0, 9)}
    assert assign_keyframes(10, [2, 7]) == {2: (0, 4), 7: (5, 9)}
    assert chunk_path([5], 4) == []
    assert chunk_path([5, 6, 7, 8, 9, 10, 11], 3) == [[5, 6, 7], [7, 8, 9], [9, 10, 11]]
    assert chunk_path([5, 4, 3], 48) == [[5, 4, 3]]
    assert choose_sam3_checkpoint(["sd15.safetensors"]) is None
    assert choose_sam3_checkpoint(
        ["sam3_fp16.safetensors", "sam3.1_multiplex_fp16.safetensors", "flux.safetensors"]
    ) == "sam3.1_multiplex_fp16.safetensors"


def test_graph_batches_frames_in_order_with_nested_batch_nodes():
    names = [f"nova_layer/f{i}.png" for i in range(120)]
    graph = sam3_track_graph(names, "nova_layer/seed.png", "sam3.1.safetensors")
    level0 = sorted(k for k in graph if k.startswith("b0_"))
    assert level0 == ["b0_0", "b0_1", "b0_2"]
    assert graph["b0_0"]["inputs"]["images.image0"] == ["f0", 0]
    assert graph["b0_2"]["inputs"]["images.image19"] == ["f119", 0]
    assert graph["track"]["inputs"]["images"] == ["b1_0", 0]
    assert list(graph["b1_0"]["inputs"].values()) == [["b0_0", 0], ["b0_1", 0], ["b0_2", 0]]
    assert graph["track"]["inputs"]["initial_mask"] == ["mask", 0]
    assert graph["mask"]["inputs"]["channel"] == "red"
    single = sam3_track_graph(["a.png"], "s.png", "c")
    assert single["track"]["inputs"]["images"] == ["f0", 0]


def test_propagates_both_directions_from_master():
    frames = _frames(7)
    fake = FakeSam3()
    capability = _capability(fake)
    results = capability.propagate(
        master_frame=103, target_frames=[100, 106], reference_mask="masks/frame_000103.png",
        reference_mask_data=_mask(frames[3]), frames=frames,
    )
    assert [r.frame_number for r in results] == [100, 101, 102, 104, 105, 106]
    for result in results:
        np.testing.assert_array_equal(result.mask, _mask(frames[result.frame_number - 100]))
        assert result.provenance.adapter == "comfyui_sam3_video"
        assert result.provenance.model_identifier == "sam3.1_multiplex_fp16.safetensors"
        assert result.provenance.device == "mps"
        assert result.provenance.settings["confidence_source"] == "soft_mask"
        assert 0.0 <= result.confidence <= 1.0
    assert [r.is_validation_target for r in results] == [True, False, False, False, False, True]
    # Forward pass 103..106, backward pass 103..100 (reversed order), seeded with the master.
    assert len(fake.runs) == 2
    forward, backward = (run["frames"] for run in fake.runs)
    assert len(forward) == 4 and len(backward) == 4
    np.testing.assert_array_equal(fake.runs[0]["seed"], _mask(frames[3]) > 0)


def test_long_passes_are_chunked_and_restarts_recorded():
    frames = _frames(8)
    fake = FakeSam3()
    results = _capability(fake, chunk_frames=3).propagate(
        master_frame=100, target_frames=[], reference_mask="m",
        reference_mask_data=_mask(frames[0]), frames=frames,
    )
    assert [r.frame_number for r in results] == list(range(101, 108))
    assert [len(run["frames"]) for run in fake.runs] == [3, 3, 3, 2]
    # Each chunk is seeded with the previous chunk's last mask.
    np.testing.assert_array_equal(fake.runs[1]["seed"], _mask(frames[2]) > 0)
    restarted = [r.frame_number for r in results if r.provenance.settings["chunk_restart"]]
    assert restarted == [103, 105, 107]


def test_correction_keyframes_reseed_their_own_span():
    frames = _frames(10)
    fake = FakeSam3()
    correction = _mask(frames[7])
    results = _capability(fake).propagate_with_corrections(
        master_frame=102, target_frames=[], reference_mask="m",
        reference_mask_data=_mask(frames[2]), frames=frames,
        correction_masks={107: correction},
    )
    assert [r.frame_number for r in results] == [100, 101, 103, 104, 105, 106, 108, 109]
    seeds = [run["seed"] for run in fake.runs]
    assert sum(np.array_equal(seed, correction > 0) for seed in seeds) == 2  # fwd + back
    lengths = sorted(len(run["frames"]) for run in fake.runs)
    assert lengths == [3, 3, 3, 3]  # 102→104, 102→100, 107→109, 107→105


def test_validation_matches_sam2_contract():
    frames = _frames(4)
    capability = _capability(FakeSam3())
    with pytest.raises(ValueError, match="continuous"):
        capability.propagate(master_frame=100, target_frames=[], reference_mask="m",
                             reference_mask_data=_mask(frames[0]),
                             frames=[frames[0], frames[2]])
    with pytest.raises(ValueError, match="master"):
        capability.propagate(master_frame=150, target_frames=[], reference_mask="m",
                             reference_mask_data=_mask(frames[0]), frames=frames)


def test_unavailable_server_nodes_or_checkpoint_are_explicit_errors():
    assert not probe_comfyui_sam3(client=_client(FakeSam3(checkpoints=[])), environ={})[0]
    fake = FakeSam3()
    fake.nodes = SAM3_NODES - {"SAM3_VideoTrack"}
    ok, message = probe_comfyui_sam3(client=_client(fake), environ={})
    assert not ok and "SAM3_VideoTrack" in message
    ok, message = probe_comfyui_sam3(client=_client(FakeSam3()), environ={})
    assert ok and "sam3.1_multiplex_fp16.safetensors on mps" in message
    with pytest.raises(ComfyUISam3UnavailableError):
        ComfyUISam3PropagationCapability(
            client=_client(FakeSam3()), environ={"NOVA_COMFYUI_SAM3_CHECKPOINT": "x.safetensors"}
        ).ensure_ready()
    with pytest.raises(ValueError):
        ComfyUISam3PropagationCapability(environ={"NOVA_COMFYUI_SAM3_CHUNK": "1"})


def test_tracker_selection_is_explicit(monkeypatch):
    assert selected_tracker({}) == "sam2"
    assert selected_tracker({"NOVA_TRACKER": "ComfyUI_SAM3"}) == "comfyui_sam3"
    with pytest.raises(ValueError):
        selected_tracker({"NOVA_TRACKER": "sam4"})
    monkeypatch.setenv("NOVA_TRACKER", "comfyui_sam3")
    monkeypatch.setenv("NOVA_COMFYUI_URL", "http://127.0.0.1:9")
    with pytest.raises(RuntimeError, match="explicitly requested"):
        select_temporal_propagation()
