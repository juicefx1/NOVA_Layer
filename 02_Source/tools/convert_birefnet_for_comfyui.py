"""Convert BiRefNet matting weights for ComfyUI's core BiRefNet node (RemoveBackground).

ComfyUI (v0.34+) feeds BiRefNet raw 0..1 RGB (comfy/background_removal/birefnet.json: mean 0,
std 1, fixed 1024 input). The original BiRefNet weights expect ImageNet-normalised input, so
this tool folds the normalisation into the input convolutions:

- backbone patch embedding (4x4, stride 4, no padding): exact;
- decoder input blocks ``ipt_blk1..5.conv1`` (3x3, zero padding): exact except the outermost
  1-pixel ring of each feature map.

Measured 2026-11-28 on the keyed benchmarks (M1 Pro, MPS, `--gpu-only`): folded weights match
NOVA's ONNX runtime within ~2% edge MAE at the same resolution; unfolded weights lose 8-13%.

Sources (no torch needed; reads in numpy):
- a PyTorch checkpoint from the BiRefNet GitHub release, e.g. ``BiRefNet-matting-epoch_100.pth``
  (Swin-L, trained at 1024) or ``BiRefNet_HR-matting-epoch_135.pth`` (trained at 2048);
- or NOVA's ONNX export (``~/.nova_layer/models/matting/birefnet_hr2k_matting_1280.onnx``),
  whose initializers keep the parameter names (exported without constant folding).

    python tools/convert_birefnet_for_comfyui.py SRC.pth|SRC.onnx \\
        <ComfyUI>/models/background_removal/birefnet_hr2k_matting_normfold.safetensors

Keep "matting", "hr" and "normfold" in the name: NOVA's ComfyUI runtime prefers such files.
Requires: numpy, safetensors (and onnx for ONNX sources). The checkpoint reader only rebuilds
tensors and refuses any other pickled object.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import io
import pickle
import sys
import zipfile
from pathlib import Path

import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float64)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float64)
SWIN_L_DEPTHS = (2, 2, 18, 2)
_STORAGE_DTYPES = {
    "FloatStorage": np.float32, "HalfStorage": np.float16, "DoubleStorage": np.float64,
    "LongStorage": np.int64, "IntStorage": np.int32, "BoolStorage": np.bool_,
    "ByteStorage": np.uint8,
}


def read_torch_state_dict(path: Path) -> dict[str, np.ndarray]:
    """Read a zip-format PyTorch state dict into numpy with a restricted unpickler."""
    archive = zipfile.ZipFile(path)
    root = archive.namelist()[0].split("/")[0]

    def read(name: str) -> bytes:
        with archive.open(name) as stream:
            stream._expected_crc = None  # type: ignore[attr-defined]  # torch may leave CRCs unset
            return stream.read()

    storages: dict[str, np.ndarray] = {}

    def storage(key: str, dtype: type) -> np.ndarray:
        if key not in storages:
            storages[key] = np.frombuffer(read(f"{root}/data/{key}"), dtype=dtype)
        return storages[key]

    def rebuild(stor: tuple[str, type], offset: int, size: tuple[int, ...],
                stride: tuple[int, ...], *_rest: object) -> np.ndarray:
        flat = storage(*stor)
        if not size:
            return flat[offset:offset + 1].reshape(()).copy()
        return np.lib.stride_tricks.as_strided(
            flat[offset:], shape=tuple(size), strides=tuple(s * flat.itemsize for s in stride)
        ).copy()

    class Restricted(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> object:
            if module == "torch._utils" and name == "_rebuild_tensor_v2":
                return rebuild
            if module == "torch" and name in _STORAGE_DTYPES:
                return _STORAGE_DTYPES[name]
            if module == "collections" and name == "OrderedDict":
                return collections.OrderedDict
            raise pickle.UnpicklingError(f"refusing to load {module}.{name}")

        def persistent_load(self, pid: tuple) -> tuple[str, type]:  # type: ignore[override]
            _kind, dtype, key, _location, _numel = pid
            return key, dtype

    state = Restricted(io.BytesIO(read(f"{root}/data.pkl"))).load()
    return {str(k): np.asarray(v) for k, v in state.items()}


def read_onnx_state_dict(path: Path) -> dict[str, np.ndarray]:
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(path))
    state: dict[str, np.ndarray] = {}
    for init in model.graph.initializer:
        if not init.name.startswith("network."):
            raise SystemExit(f"unnamed initializer {init.name!r}: re-export without folding")
        state[init.name[len("network."):]] = numpy_helper.to_array(init).copy()
    # ONNX stores identical constants once: restore Swin's shared relative_position_index.
    index = state["bb.layers.0.blocks.0.attn.relative_position_index"]
    for layer, depth in enumerate(SWIN_L_DEPTHS):
        for block in range(depth):
            state.setdefault(f"bb.layers.{layer}.blocks.{block}.attn.relative_position_index",
                             index.copy())
    return state


def fold_normalisation(state: dict[str, np.ndarray]) -> None:
    def fold(prefix: str, channel_of_input: np.ndarray) -> None:
        weight = state[f"{prefix}.weight"].astype(np.float64)
        bias = state.get(f"{prefix}.bias")
        bias64 = np.zeros(weight.shape[0]) if bias is None else bias.astype(np.float64)
        std = IMAGENET_STD[channel_of_input][None, :, None, None]
        mean = IMAGENET_MEAN[channel_of_input][None, :, None, None]
        state[f"{prefix}.bias"] = (bias64 - (weight * mean / std).sum(axis=(1, 2, 3))).astype(
            np.float32)
        state[f"{prefix}.weight"] = (weight / std).astype(np.float32)

    fold("bb.patch_embed.proj", np.arange(3))
    for block in range(1, 6):
        conv = f"decoder.ipt_blk{block}.conv1"
        channels = state[f"{conv}.weight"].shape[1]
        fold(conv, np.arange(channels) % 3)  # patches are concatenated RGB triplets


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--no-fold", action="store_true", help="keep ImageNet-normalised weights")
    parser.add_argument("--sha256", help="expected SHA-256 of the source file")
    args = parser.parse_args()
    if args.sha256:
        digest = hashlib.sha256(args.source.read_bytes()).hexdigest()
        if digest != args.sha256.lower():
            print(f"SHA-256 mismatch: {digest}", file=sys.stderr)
            return 1
    if args.source.suffix == ".onnx":
        state = read_onnx_state_dict(args.source)
    else:
        state = read_torch_state_dict(args.source)
    if "bb.layers.1.blocks.0.attn.relative_position_index" not in state:
        print("not a Swin-L BiRefNet state dict (ComfyUI would reject it)", file=sys.stderr)
        return 1
    if not args.no_fold:
        fold_normalisation(state)
    from safetensors.numpy import save_file

    args.destination.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        {k: np.ascontiguousarray(v) for k, v in state.items()},
        str(args.destination),
        metadata={"source": args.source.name, "normalisation_folded": str(not args.no_fold)},
    )
    print(f"{len(state)} tensors -> {args.destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
