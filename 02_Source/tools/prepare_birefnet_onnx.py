"""Export BiRefNet matting weights to NOVA's fixed-size RGB→alpha ONNX contract.

Run explicitly during model provisioning, never from application startup.

Inputs: a local checkout of https://github.com/ZhengPeng7/BiRefNet (MIT) and a
BiRefNet ``.pth`` checkpoint (for example ``BiRefNet_lite-matting-epoch_110.pth``).
The checkout is copied to a temporary directory; it is not modified.

BiRefNet's ASPP decoder uses ``torchvision.ops.deform_conv2d``, which the ONNX
exporter does not support. For export only, that layer is evaluated with an
equivalent ``grid_sample`` formulation (standard ONNX ops). The exported model is
checked against the original PyTorch model, which still uses torchvision's
operator, on a fixed random input.

Memory: each stage (reference forward, export, verification) runs in its own process,
so the peak is the largest stage rather than their sum. That lets Swin-L
(``BiRefNet_HR-matting``) export at ``--size 1280`` in about 6 GB.

Output contract: input ``image`` float32 [1,3,S,S], RGB in 0..1 normalised with
ImageNet mean/std; output ``alpha`` float32 [1,1,S,S] in 0..1 (sigmoid applied).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

BACKBONES = ("swin_v1_t", "swin_v1_s", "swin_v1_b", "swin_v1_l")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def deform_conv2d_grid_sample(x, offset, weight, bias, mask, stride, padding):
    """Modulated deformable conv with torchvision semantics (dilation 1, one group)."""
    import torch
    import torch.nn.functional as F

    # Python ints keep shapes static in the traced graph (the export input size is fixed).
    b, c, h, w = (int(value) for value in x.shape)
    o, _, kh, kw = (int(value) for value in weight.shape)
    sh, sw = (int(value) for value in stride)
    ph, pw = (padding, padding) if isinstance(padding, int) else padding
    ph, pw = int(ph), int(pw)
    ho, wo = (int(value) for value in offset.shape[-2:])
    k = kh * kw
    ys = (torch.arange(ho, dtype=x.dtype, device=x.device) * sh - ph).view(1, 1, ho, 1)
    xs = (torch.arange(wo, dtype=x.dtype, device=x.device) * sw - pw).view(1, 1, 1, wo)
    ki = torch.arange(kh, dtype=x.dtype, device=x.device).repeat_interleave(kw).view(1, k, 1, 1)
    kj = torch.arange(kw, dtype=x.dtype, device=x.device).repeat(kh).view(1, k, 1, 1)
    pairs = offset.view(b, k, 2, ho, wo)
    gy = 2.0 * (ys + ki + pairs[:, :, 0]) / max(h - 1, 1) - 1.0
    gx = 2.0 * (xs + kj + pairs[:, :, 1]) / max(w - 1, 1) - 1.0
    grid = torch.stack((gx, gy), dim=-1).view(b, k * ho, wo, 2)
    sampled = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    sampled = sampled.view(b, c, k, ho, wo) * mask.view(b, 1, k, ho, wo)
    return F.conv2d(sampled.view(b, c * k, ho, wo), weight.reshape(o, c * k, 1, 1), bias)


def _grid_sample_forward(self, x):
    import torch

    offset = self.offset_conv(x)
    modulator = 2.0 * torch.sigmoid(self.modulator_conv(x))
    return deform_conv2d_grid_sample(
        x, offset, self.regular_conv.weight, self.regular_conv.bias, modulator,
        self.stride, self.padding,
    )


def _select_backbone(config_text: str, backbone: str) -> str:
    match = re.search(r"self\.bb = \[(.*?)\]\[(\d+)\]", config_text, re.DOTALL)
    if match is None:
        raise SystemExit("Could not find the backbone list in BiRefNet config.py.")
    names = re.findall(r"'([a-z0-9_+]+)'", match.group(1))
    if backbone not in names:
        raise SystemExit(f"Backbone {backbone!r} is not offered by this BiRefNet checkout.")
    start, end = match.span(2)
    return config_text[:start] + str(names.index(backbone)) + config_text[end:]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--birefnet-repo", type=Path, required=True)
    parser.add_argument("--source-revision", required=True,
                        help="Git commit of the BiRefNet checkout, recorded in the model")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backbone", choices=BACKBONES, default="swin_v1_t")
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument(
        "--stage", choices=("all", "reference", "export", "verify", "finalize"), default="all",
        help="All steps, each in a fresh process (default), or one step",
    )
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Output already exists; choose a new output path.")
    if "--stage=" in " ".join(sys.argv):
        raise SystemExit("Pass --stage as two arguments, e.g. --stage export.")
    if args.size < 256 or args.size % 32:
        raise SystemExit("Size must be a multiple of 32, at least 256.")

    building = args.output.with_suffix(".building.onnx")
    reference_path = args.output.with_suffix(".reference.npz")
    if args.stage == "all":
        import subprocess

        base = [arg for arg in sys.argv[1:] if not arg.startswith("--stage")]
        for stage in ("reference", "export", "verify", "finalize"):
            command = [sys.executable, str(Path(__file__).resolve()), *base, "--stage", stage]
            if subprocess.run(command).returncode != 0:
                raise SystemExit(f"{stage} stage failed")
        return
    if args.stage == "reference":
        _export(args, building, reference_path, reference_only=True)
    elif args.stage == "export":
        _export(args, building, reference_path, reference_only=False)
    elif args.stage == "verify":
        _verify(args, building, reference_path)
    else:
        _finalize(args, building)


def _export(
    args: argparse.Namespace, building: Path, reference_path: Path, *, reference_only: bool,
) -> None:
    import numpy as np
    import torch

    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

    with tempfile.TemporaryDirectory(prefix="nova_birefnet_") as temporary:
        repo = Path(temporary) / "BiRefNet"
        shutil.copytree(args.birefnet_repo, repo, ignore=shutil.ignore_patterns(".git"))
        config_path = repo / "config.py"
        config_path.write_text(_select_backbone(config_path.read_text(), args.backbone))
        sys.path.insert(0, str(repo))
        birefnet_module = importlib.import_module("models.birefnet")
        deform_module = importlib.import_module("models.modules.deform_conv")
        check_state_dict = importlib.import_module("utils").check_state_dict

        network = birefnet_module.BiRefNet(bb_pretrained=False)
        state = torch.load(args.weights, map_location="cpu", weights_only=True)
        network.load_state_dict(check_state_dict(state))
        network.eval()

        class AlphaOutput(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.network = network

            def forward(self, image):
                return self.network(image)[-1].sigmoid()

        wrapper = AlphaOutput().eval()
        generator = torch.Generator().manual_seed(17)
        sample = torch.rand(1, 3, args.size, args.size, generator=generator)
        sample = (sample - torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)) / torch.tensor(
            [0.229, 0.224, 0.225]
        ).view(1, 3, 1, 1)
        if reference_only:
            with torch.inference_mode():
                reference = wrapper(sample).numpy()  # original torchvision deform_conv2d
            np.savez_compressed(reference_path, sample=sample.numpy(), alpha=reference)
            return
        if not reference_path.is_file():
            raise SystemExit("Run the reference stage first.")
        deform_module.DeformableConv2d.forward = _grid_sample_forward
        args.output.parent.mkdir(parents=True, exist_ok=True)
        print("Exporting fixed-size BiRefNet ONNX", flush=True)
        with torch.inference_mode():
            torch.onnx.export(
                wrapper, sample, building, input_names=["image"], output_names=["alpha"],
                # No constant folding: it duplicates weights in memory during export;
                # ONNX Runtime folds constants when the model is loaded.
                opset_version=17, dynamo=False, do_constant_folding=False,
            )


def _verify(args: argparse.Namespace, building: Path, reference_path: Path) -> None:
    import numpy as np
    import onnxruntime as ort

    # No torch here: importing it costs memory the parity session needs.
    if not building.is_file() or not reference_path.is_file():
        raise SystemExit("Run the export stage first.")
    saved = np.load(reference_path)
    sample, reference = saved["sample"], saved["alpha"]
    # Parity first, in a lean session: loading the ONNX graph into Python as well would
    # exceed 7 GB for large backbones (Swin-L at 1024).
    options = ort.SessionOptions()
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    # Parity is numerical; graph optimisation would only add memory (Swin-L at 1280).
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(
        str(building), sess_options=options, providers=["CPUExecutionProvider"]
    )
    actual = session.run(None, {"image": sample})[0]
    del session
    difference = np.abs(actual - reference)
    if not np.isfinite(actual).all() or float(difference.max()) > 0.01:
        raise SystemExit(f"ONNX parity failed: maximum difference {difference.max()}")
    print(f"ONNX parity ok: maximum difference {float(difference.max()):.2e}", flush=True)
    building.with_suffix(".parity_ok").write_text(json.dumps({
        "max": float(difference.max()), "mean": float(difference.mean()),
        "onnxruntime": ort.__version__,
    }))


def _finalize(args: argparse.Namespace, building: Path) -> None:
    """Record provenance in the model and publish it (own process: the graph is large)."""
    import onnx

    reference_path = building.with_name(
        building.name.replace(".building.onnx", ".reference.npz"))
    marker = building.with_suffix(".parity_ok")
    if not building.is_file() or not marker.is_file():
        raise SystemExit("Run the verify stage first.")
    parity = json.loads(marker.read_text())
    graph = onnx.load(building)
    onnx.helper.set_model_props(graph, {
        "nova.input_contract": "rgb01_imagenet_normalized_nchw",
        "nova.output_contract": "alpha01_nchw",
        "nova.model_source": "https://github.com/ZhengPeng7/BiRefNet",
        "nova.model_revision": args.source_revision,
        "nova.weights_sha256": sha256(args.weights),
        "nova.backbone": args.backbone,
        "nova.deform_conv_export": "grid_sample_equivalent_v1",
        "nova.resize_policy": "crop_then_square_resize",
    })
    onnx.checker.check_model(graph)
    onnx.save(graph, building)
    del graph
    building.replace(args.output)
    marker.unlink()
    reference_path.unlink()
    report = {
        "source": "https://github.com/ZhengPeng7/BiRefNet", "revision": args.source_revision,
        "license": "MIT", "weights": args.weights.name, "weights_sha256": sha256(args.weights),
        "backbone": args.backbone, "size": args.size, "onnx_sha256": sha256(args.output),
        "max_parity_error": parity["max"],
        "mean_parity_error": parity["mean"],
        "torch": importlib.metadata.version("torch"), "onnxruntime": parity["onnxruntime"],
        "status": "passed",
    }
    report_path = args.output.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
