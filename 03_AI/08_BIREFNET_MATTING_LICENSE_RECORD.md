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

HR-2K model (added 2026-11-26), same source, license and export tool; preferred when
installed (`birefnet_hr2k_matting_1280.onnx` > `birefnet_hr_matting_1024.onnx` > lite):

| Item | Value |
|---|---|
| Weights | `BiRefNet_HR-matting-epoch_135.pth` (swin_v1_l, trained at 2048), GitHub release |
| Weights SHA-256 | `93842d02b902ac384676df408e9ae237cae35d8950bd4c9ca8131f3c3367238e` |
| Exported ONNX | `birefnet_hr2k_matting_1280.onnx`, 1280×1280, opset 17, 886 MB, no constant folding |
| ONNX SHA-256 | `7ed39016420c8c8746ff97ddffd2b4dd628edee97dd3b11d415d4c2bc5513806` |
| Parity vs PyTorch | max 1.5e-6 (fixed random input; ORT graph optimisation disabled) |
| NOVA end-to-end vs PyTorch session | max 1/255 on a 1080p hair frame |
| Export environment | torch 2.15.0, onnxruntime 1.29.0 (cloud workspace, 7 GB RAM; stages run in separate processes) |

Why 1280: at 2048 (native) it does not fit 7 GB on CPU; export 2048 on a 24 GB GPU
machine. At 1024 the 2K weights were worse than the HR 1024 model on short hair.

No BiRefNet source is copied into NOVA Layer. The export tool imports a local checkout
at export time. Its only substitution is evaluating BiRefNet's deformable convolution
with an equivalent `grid_sample` formulation, written for NOVA, so the graph uses
standard ONNX operators. It was checked against `torchvision.ops.deform_conv2d`
(max difference < 2e-5 on random inputs with large offsets).

Before redistributing weights with a commercial release, re-check the current upstream
model card for the specific checkpoint and keep the MIT notice with any copy.
This is an engineering record, not legal advice.
