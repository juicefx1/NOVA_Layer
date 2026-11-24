# BiRefNet Matting — Model and License Record

Date: 2026-11-24
Status: Optional local backend (`birefnet_onnx`); weights are not bundled.

| Item | Value |
|---|---|
| Source code | https://github.com/ZhengPeng7/BiRefNet |
| Code license | MIT (Copyright (c) 2024 ZhengPeng) |
| Checkout used for export | `f7079632d681ecf12161fcea8905682934e59e51` |
| Weights | `BiRefNet_lite-matting-epoch_110.pth` (swin_v1_t backbone) |
| Weights SHA-256 | `30d504b91664e42387f8980e5efc6927c26e67733c0e7278d03e91c5c65182c3` |
| Exported ONNX | `birefnet_lite_matting_1024.onnx`, 1024×1024, opset 17 |
| ONNX SHA-256 | `1627445fabf95f2e4d4f1593879f1287f6dab7eaa38f03fd30faa2609bc89db7` |
| Parity vs PyTorch | max 1.8e-5, mean 9.5e-7 (fixed random input) |
| Export tool | `02_Source/tools/prepare_birefnet_onnx.py` |

HR model (added 2026-11-25), same source, license and export tool:

| Item | Value |
|---|---|
| Weights | `BiRefNet-matting-epoch_100.pth` (swin_v1_l backbone), GitHub release v1 |
| Weights SHA-256 | `a8293f6692cba80105782f2f8ccbc8ea746ce8533c3897173869c073eb85ef6c` |
| Exported ONNX | `birefnet_hr_matting_1024.onnx`, 1024×1024, opset 17, 930 MB |
| ONNX SHA-256 | `c6cb041a8d9add4b472cdf05e5b382930bfc088e580ee3b600d7d1ab1dc77ebf` |
| Parity vs PyTorch | max 8.3e-5, mean 1.9e-6 (fixed random input) |
| Export environment | torch 2.15.0, onnxruntime 1.29.0 (cloud workspace, 7 GB RAM) |

No BiRefNet source is copied into NOVA Layer. The export tool imports a local checkout
at export time. Its only substitution is evaluating BiRefNet's deformable convolution
with an equivalent `grid_sample` formulation, written for NOVA, so the graph uses
standard ONNX operators. It was checked against `torchvision.ops.deform_conv2d`
(max difference < 2e-5 on random inputs with large offsets).

Before redistributing weights with a commercial release, re-check the current upstream
model card for the specific checkpoint and keep the MIT notice with any copy.
This is an engineering record, not legal advice.
