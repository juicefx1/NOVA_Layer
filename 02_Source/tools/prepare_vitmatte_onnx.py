"""Download a pinned public safetensors model and export NOVA's RGB01+trimap contract.

Run explicitly during model provisioning, never from application startup.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

REPO = "hustvl/vitmatte-small-composition-1k"
REVISION = "6a58ad7646403c1df626fbd746900aec7361ea1d"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--size", type=int, default=512)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Output already exists; choose a new output path.")
    if args.size < 32 or args.size % 32:
        raise SystemExit("Size must be a positive multiple of 32, at least 32.")
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    api = f"https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true"
    with urllib.request.urlopen(api, timeout=60) as response:
        info = json.load(response)
    expected = next(
        x["lfs"]["sha256"] for x in info["siblings"]
        if x["rfilename"] == "model.safetensors"
    )
    for filename in ("config.json", "preprocessor_config.json", "model.safetensors", "README.md"):
        path = args.cache_dir / filename
        if not path.exists():
            url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{filename}"
            print(f"Downloading {filename}", flush=True)
            with urllib.request.urlopen(url, timeout=120) as response, path.open("xb") as stream:
                while chunk := response.read(1024 * 1024):
                    stream.write(chunk)
        if filename == "model.safetensors" and sha256(path) != expected:
            raise SystemExit("Safetensors SHA-256 does not match pinned upstream LFS identity.")
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    import transformers
    from transformers import VitMatteForImageMatting, VitMatteImageProcessor

    torch.set_num_threads(4)
    model = VitMatteForImageMatting.from_pretrained(
        args.cache_dir, local_files_only=True, use_safetensors=True,
    ).eval()
    processor = VitMatteImageProcessor.from_pretrained(args.cache_dir, local_files_only=True)

    class NovaVitMatte(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model
            self.register_buffer("mean", torch.tensor(processor.image_mean).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(processor.image_std).view(1, 3, 1, 1))

        def forward(self, rgb_trimap):
            rgb = (rgb_trimap[:, :3] - self.mean) / self.std
            pixels = torch.cat((rgb, rgb_trimap[:, 3:4]), dim=1)
            return self.model(pixel_values=pixels).alphas

    wrapper = NovaVitMatte().eval()
    torch.manual_seed(17)
    sample = torch.rand(1, 4, args.size, args.size)
    sample[:, 3] = 0.5
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".building.onnx")
    print("Exporting fixed-size ViTMatte ONNX", flush=True)
    with torch.inference_mode():
        reference = wrapper(sample).numpy()
        torch.onnx.export(
            wrapper, sample, temporary, input_names=["rgb_trimap"], output_names=["alpha"],
            opset_version=17, dynamo=False,
        )
    graph = onnx.load(temporary)
    onnx.helper.set_model_props(graph, {
        "nova.input_contract": "rgb01_trimap01_nchw",
        "nova.model_source": REPO,
        "nova.model_revision": REVISION,
        "nova.weights_sha256": expected,
        "nova.resize_policy": "letterbox",
    })
    onnx.checker.check_model(graph)
    onnx.save(graph, temporary)
    session = ort.InferenceSession(str(temporary), providers=["CPUExecutionProvider"])
    actual = session.run(None, {"rgb_trimap": sample.numpy()})[0]
    difference = np.abs(actual - reference)
    if not np.isfinite(actual).all() or float(difference.max()) > 0.001:
        raise SystemExit(f"ONNX parity failed: maximum difference {difference.max()}")
    temporary.replace(args.output)
    report = {
        "source": REPO, "revision": REVISION, "source_weights_sha256": expected,
        "model_card_license": info.get("cardData", {}).get("license"),
        "onnx_sha256": sha256(args.output), "size": args.size,
        "max_parity_error": float(difference.max()), "mean_parity_error": float(difference.mean()),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "onnxruntime": ort.__version__, "status": "passed",
    }
    args.output.with_suffix(".provenance.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
