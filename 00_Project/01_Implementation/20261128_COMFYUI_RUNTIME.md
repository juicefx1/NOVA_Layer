# 2026-11-28 — ComfyUI as an inference runtime (BiRefNet), step 1

## Why

The owner wants to develop object separation on the Mac together with ComfyUI. The Mac has
ComfyUI Desktop v0.34.0 (MPS, `127.0.0.1:8188`, no custom nodes). Its **core** nodes already
cover what NOVA needs: BiRefNet background removal (`LoadBackgroundRemovalModel`,
`RemoveBackground`; Swin-L, fixed 1024 input) and SAM 3 / 3.1 (`SAM3_Detect`,
`SAM3_VideoTrack`, `SAM3_TrackToMask`), plus RAFT flow, video deflicker, Depth Anything 3.

## Decision

- ComfyUI stays a separate process reached only over its HTTP API
  (`nova_layer/adapters/comfyui/`, stdlib only). No ComfyUI code or nodes are imported or
  vendored (GPL-3.0; same rule as `20261010_ROTO_UPSTREAM_INTEGRATION.md`). Core nodes only,
  so a stock ComfyUI on the Mac (MPS) and on the PC (CUDA) runs the same graph.
- Step 1 moves only BiRefNet **inference** into ComfyUI. Crop, trimap, inner/outer falloff,
  edge colour and temporal smoothing are unchanged: `ComfyUIBiRefNetMattingBackend`
  subclasses `BiRefNetMattingBackend` and overrides the new `_infer_crop` seam.
- Selected with `NOVA_BIREFNET_RUNTIME=comfyui` (default `onnx`; any other value is an
  error). No schema change: like `NOVA_BIREFNET_ONNX_MODEL`, the runtime is resolved outside
  the recipe and recorded in diagnostics (`backend_id: birefnet_comfyui`, `runtime: comfyui`,
  device, `model_fingerprint: comfyui:<file>`, ComfyUI version, `alpha_bit_depth: 8`). An
  unreachable server fails with `BACKEND_UNAVAILABLE`; it never falls back to ONNX.
- The ONNX path is byte-for-byte unchanged (refactor only; existing BiRefNet tests pass),
  so `PROVIDER_VERSION` and `ALGORITHM_NAME` stay.

## Known differences to measure (not yet measured)

1. ComfyUI's BiRefNet runs at 1024; the current default HR-2K runs at 1280.
2. ComfyUI feeds BiRefNet raw 0..1 RGB (`birefnet.json`: mean 0, std 1; verified in
   `comfy/clip_model.py:clip_preprocess`), while the original BiRefNet uses ImageNet
   normalisation. Comfy-Org's `birefnet.safetensors` may be adapted to that; original
   HR-matting weights loaded into ComfyUI may lose quality. Benchmark before concluding.
3. Comfy-Org's weights look like general DIS segmentation, not the matting fine-tune.
4. 8-bit mask transfer (step 1/255).

## Verification so far

- 14 new tests (`tests/test_comfyui_birefnet.py`, fake server): graph contents, crop upload
  equals the source crop, alpha placement, model choice, error codes, cancel → `/interrupt`,
  timeout, unreachable server, engine selection, no silent fallback.
- End-to-end over real HTTP against a local fake ComfyUI (probe → render 3 frames → score).
- Not yet run against the real ComfyUI on the Mac (the cloud/VM workspace cannot reach the
  Mac's localhost). Next: `tools/comfyui_matting_benchmark.py probe`, then render and score
  `short_hair` and `long_hair` against `hr2k`; record s/frame on MPS.

## Step 2 — SAM 3.1 tracking via ComfyUI (same day)

- `adapters/capabilities/comfyui_sam3_video.py`: `ComfyUISam3PropagationCapability`, same
  contract as `Sam2VideoPropagationCapability` (bidirectional, correction keyframes,
  same validation, same temporal confidence score). Opt-in `NOVA_TRACKER=comfyui_sam3`;
  `select_temporal_propagation` raises instead of falling back when ComfyUI is not ready.
- Graph (`sam3_track_graph`, core nodes only): LoadImage per frame → nested
  `BatchImagesNode` (≤ 50 inputs each, API names `images.imageN`) → `SAM3_VideoTrack`
  (initial mask from `LoadImageMask`, max_objects 1) → `SAM3_TrackToMask` → PNG per frame.
  `LoadImageDataSetFromFolder` was not used: it lists files with unsorted `os.listdir`.
- ComfyUI's tracker runs forward from a mask on its first frame only, so each frame goes
  to its nearest keyframe and gets a forward or a reversed pass; passes longer than
  `NOVA_COMFYUI_SAM3_CHUNK` (48) restart from the previous chunk's last mask (memory
  restarts; flagged `chunk_restart` in provenance). Confidence uses pseudo-logits from the
  8-bit soft mask (`confidence_source: soft_mask`), not SAM logits.
- 8 tests (`tests/test_comfyui_sam3_video.py`) + an HTTP end-to-end run of
  `tools/comfyui_matting_benchmark.py track` against a fake server. Not run on real SAM 3.

## Step 3 — measured on the real Mac (2026-11-28, M1 Pro 16 GB, Comfy Desktop, ComfyUI 0.46.2, MPS)

How it was run: the cloud/VM workspace cannot reach the Mac's `127.0.0.1:8188`, so NOVA's
own pipeline (hair preset → recipe_options → engine, BiRefNet backend subclass) wrote the
exact crops it would upload into `ComfyUI/temp/nova_bench/`, the built-in browser on the Mac
sent the same core-node graphs to ComfyUI (`/upload/image`, `/prompt`, `/history`), and the
engine was replayed with ComfyUI's masks. Same graphs and nodes as the HTTP client; only the
transport differed. Weights via Comfy Desktop's model download: Comfy-Org
`birefnet.safetensors` (423.9 MB), `sam3.1_multiplex_fp16.safetensors` (1.63 GB).

### BiRefNet in ComfyUI (Comfy-Org general weights, 1024) — **not adopted for hair**

Edge band ±24 px, rows 45:1030; MAE / gross > 0.3 / dtSSD:

| Source | short_hair (22 f) | long_hair (24 f) |
|---|---|---|
| HR-2K 1280 ONNX (default) | 0.0406 / 3.38% / 0.070 | **0.0953 / 4.96% / 0.168** |
| ComfyUI BiRefNet (general) | **0.0343 / 2.33%** / 0.073 | 0.1620 / 20.34% / 0.330 |

Looking at frames: on long flying hair ComfyUI's weights give a solid blob with no strands
(DIS segmentation, not matting); on the short-hair presenter its hard clean silhouette scores
better. Speed **13.8 s/frame** (12.9–16.8): ComfyUI's core node runs BiRefNet on the
"text encoder device", which is the **CPU in fp16** on Apple Silicon (VRAM state SHARED,
`model_management.text_encoder_device`), so there is no MPS speed-up either. Keep ONNX HR-2K as
default; the ComfyUI runtime stays opt-in (useful later on the PC/CUDA, or with matting
weights — not tried).

### SAM 3.1 tracking in ComfyUI — works with 7-frame chunks

- One pass over 22/24 frames from a first-frame mask: IoU vs keyed truth (>0.5) 0.97–0.99 for
  frames 0–6, then **empty masks from frame 7 on, on both clips** (7 = the tracker's
  `num_maskmem`). Looks like a limitation/bug of ComfyUI's port with initial-mask-only tracking.
- Chunks of 7 (seed + 6, each chunk seeded with the previous chunk's last mask) — the new
  default `NOVA_COMFYUI_SAM3_CHUNK=7`: short_hair IoU mean **0.990** (min 0.986), long_hair
  **0.950** (min 0.903 at fast flying hair; misses are thin strand tips, which matting
  handles). ≈ 4.4 s/frame on MPS including model load.
- SAM 2.1 on the same clips, same seed mask and scoring (`tools/comfyui_matting_benchmark.py
  track --tracker sam2`, Mac default checkpoint **SAM 2.1 Tiny**, MPS):

  | IoU vs keyed truth (>0.5), rows 45:1030 | short_hair (21 f) | long_hair (23 f) |
  |---|---|---|
  | SAM 2.1 Tiny (NOVA default) | 0.981 (min 0.978) | 0.947 (min 0.901) |
  | SAM 3.1 via ComfyUI, chunks of 7 | **0.990** (min 0.986) | **0.950** (min 0.903) |
  | edge-band (±24 px) disagreement | 4.7% → **2.6%** | 12.1% → **11.3%** |

  SAM 3.1 is better on 21/21 and 19/23 frames; clearly on the presenter's edges, marginally
  on flying hair. It is 3–5× slower (≈4.4 vs 0.8–1.6 s/frame). Not tested: larger SAM 2.1
  checkpoints, which may close the gap.
- Final alpha (BiRefNet HR-2K ONNX, hair preset, Mac CPU ≈19 s/frame) rendered from each
  tracker's masks (`Claude outputs/run_tracker_matting_compare.sh`); edge MAE / gross / dtSSD:

  | Masks from | short_hair (101–121) | long_hair (181–203) |
  |---|---|---|
  | benchmark stand-in masks (≈ideal) | 0.0405 / 3.35% / 0.0698 | 0.0957 / 5.01% / 0.1688 |
  | SAM 2.1 Tiny | 0.0404 / 3.32% / 0.0653 | 0.1042 / 6.88% / **0.1767** |
  | SAM 3.1 (ComfyUI, chunks of 7) | **0.0400 / 3.30% / 0.0599** | **0.1013 / 6.18%** / 0.1806 |

  SAM 3.1 helps the final matte modestly: long hair MAE −2.8% and gross errors 6.9% → 6.2%,
  short hair flicker −8%; long-hair flicker +2% (within noise). Chunk restarts show no
  flicker penalty (dtSSD at restart frames vs elsewhere: 0.047 vs 0.062 short, 0.184 vs
  0.180 long). The tracker is still the main loss on long hair (0.101 vs 0.096 with ideal
  masks). Time: SAM 3.1 adds ≈3 s/frame to ≈19 s/frame matting (+15% total).
- Recommendation (not a default change): use `NOVA_TRACKER=comfyui_sam3` for hair shots when
  ComfyUI is running (Mac MPS or the PC server); SAM 2.1 stays the dependency-free default.
  Next fairness check: SAM 2.1 Small (`03_AI/models/sam2.1_hiera_small.pt`).
- Outputs: `06_Test/benchmarks/*/sam3_chunk7_masks`, `*/comfy_birefnet` (git-ignored).

## Next steps

1. ~~Real-Mac benchmarks~~ done (above): BiRefNet-in-ComfyUI not adopted for hair; SAM 3.1
   usable with 7-frame chunks.
2. If quality is short of HR-2K: convert BiRefNet_HR-matting weights for ComfyUI and test;
   check the normalisation question with the same frames in both runtimes.
3. Real-Mac SAM 3.1 run: `track` on short_hair/long_hair (IoU vs keyer) and a GIFT/LIE shot,
   compared with SAM 2.1; measure MPS memory for 48-frame chunks at 1080p.
4. First-frame selection with `SAM3_Detect` (points/box from NOVA guidance).

## BiRefNet 매팅 가중치를 ComfyUI에서 (MPS, `--gpu-only`)
ComfyUI는 입력을 ImageNet 정규화하지 않음 → `tools/convert_birefnet_for_comfyui.py`가 정규화를 가중치에 접어 넣음.
| | short MAE / gross | long MAE / gross | s/frame |
|---|---|---|---|
| ONNX HR-2K@1280 (기본) | 0.0406 / 3.38% | 0.0953 / 4.96% | 18–19 |
| ComfyUI HR-2K normfold @1024 | 0.0489 / 3.89% | 0.0964 / 4.72% | 2.7 |
| ComfyUI HR-2K raw @1024 | 0.0553 / 4.73% | 0.1041 / 5.78% | 2.7 |
| ComfyUI HR 1024 normfold | 0.0410 / 3.09% | 0.1044 / 7.22% | 2.7 |
결론: 같은 해상도에서 ONNX와 ≤2% 동등. 짧은 머리 격차는 1024 고정 해상도 때문. 기본값 유지, ComfyUI는 빠른 작업용.
아카이브: `00_Project/09_Research_Archive/2026-11-28_birefnet_matting_in_comfyui/`.

### 1280 + 8-bit 디코드 보정 (같은 날)
- 보조 노드 `NovaBiRefNetResolution`(ComfyUI import 없음)으로 1280 실행, `NOVA_COMFYUI_BIREFNET_SIZE=1280`.
- ComfyUI `PreviewImage`는 마스크를 버림 저장 → 내부가 254(0.996). 중간값 디코드 + 254/255→1 보정.
- HR-2K normfold @1280 + 보정: short 0.0379 / 3.12%, long 0.0950 / 5.08% (기본 0.0406 / 3.38%, 0.0953 / 4.96%), ~4 s/frame.

### 그린스크린 클립 (screen 프리셋, NOVA→ComfyUI 직접 연결)
- fighter 90–119 / presenter 100–129: ONNX와 경계 대역 차이 0.0025 / 0.0015, 육안 구별 불가.
- 깜빡임(Farneback) 0.0166→0.0175, 0.0133→0.0144 (+5–8%). 속도 19.4→4.2, 19.8→5.1 s/frame.
- 결론: 빠른 경로 권장 유지, 기본값 교체는 16-bit 마스크 전송 실험 후. 아카이브 `2026-11-28_greenscreen_comfyui/`.

### 깜빡임 원인과 parity 프로필
- 16-bit 전송(`NovaMaskPNG16`)으로는 변화 없음(0.0175→0.0176, 0.0144→0.0144) → 8-bit 가설 기각.
- 원인은 ComfyUI 리샘플링(bicubic 축소, logit bicubic 확대). NOVA가 1280으로 미리 줄여 보내고 ONNX와 같은
  bilinear로 되돌리면: 깜빡임 0.0167/0.0134(ONNX 0.0166/0.0133), 머리카락 0.0407/0.0957(0.0406/0.0953).
- 옵션 `NOVA_COMFYUI_MASK_BITS=16`, `NOVA_COMFYUI_BIREFNET_RESAMPLE=nova`. 메타데이터 `resample`, `alpha_bit_depth`.
- 종단 확인(실제 NOVA 백엔드): 중계와 픽셀 차이 ≤1 코드값, 깜빡임 0.0167/0.0134, 4.8/5.5 s/frame (ONNX 19.4/19.8).

### 앱 스위치 (2026-11-29)
- Matte Edge Settings에 "Inference (this computer)": This computer (ONNX) / ComfyUI fast(parity 프로필) + Check(서버·노드·모델 확인).
- 컴퓨터별 설정(`~/.nova_layer/settings.json`, `app/inference_runtime.py`), 시작 시 적용; 환경변수가 이미 있으면 우선하고 UI는 잠김.
- 프로젝트 스키마 변경 없음(결과가 같으므로 레시피가 아님). 렌더 진단에 실제 런타임 기록.
- 테스트: `tests/test_inference_runtime.py`(4), 대화상자·컨트롤러 3개.
