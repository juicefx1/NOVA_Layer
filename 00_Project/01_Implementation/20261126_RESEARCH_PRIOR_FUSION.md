# Research prior fusion: MatAnyone 2 / VideoMaMa / GVM / ZIM + BiRefNet HR (2026-11-26)

**Status: personal research only.** All four models forbid commercial use (S-Lab 1.0,
CC BY-NC 4.0 + Stability community, BSD-2 academic, CC BY-NC 4.0). They are in
`nova_layer/research/`, off unless `NOVA_ENABLE_RESEARCH_MODELS=1`, and every render
that uses one records the licence (`diagnostics.research_prior`, `commercial_use: false`).

## Idea

BiRefNet HR (NOVA's edge model) has no object memory: it resolves fine edges but bleeds
into lookalike background (another person's hair of the same colour). Video matting
models with object memory (MatAnyone 2) or generative priors (VideoMaMa, GVM) know which
object a pixel belongs to but soften or cut fine fringe. Fusion: the prior decides
*where*, BiRefNet decides *how the edge looks*.

## Benchmark with ground truth

The green-screen presenter (`04_Assets`, frames 100–121) was keyed (IBK-style colour
difference), despilled and composited over the LIE_103 crowd plate (letterbox cropped
off). The key alpha is then exact ground truth for a natural-background shot. NOVA
rendered the composite with the hair preset + BiRefNet HR (app render path); MatAnyone 2
ran from the first-frame SAM mask. Score inside a ±24 px band around the mask edge
(`tools/research_fusion_benchmark.py`):

| Source | Edge MAE | Gross errors (>0.3) | Temporal dtSSD |
|---|---|---|---|
| BiRefNet HR (current) | 0.0452 | 3.79% | 0.0830 |
| MatAnyone 2 | 0.0386 | 3.60% | 0.0689 |
| gate (r=3) | 0.0313 | 2.19% | 0.0668 |
| gate_fill | 0.0312 | 2.24% | 0.0696 |
| **fringe_gate (default)** | 0.0319 | 2.35% | 0.0715 |
| lowhigh | 0.0356 | 2.20% | **0.0506** |

Why HR loses: it extends the presenter's head into the dark hair of a woman behind him
(MatAnyone 2 excludes it). Why MatAnyone 2 loses: it drops thin detail (glasses arm) and
cuts long-hair fringe ~20–30 px inside BiRefNet's edge on the hair plate.

Why `fringe_gate` is the default although `gate`/`gate_fill` score slightly better here:
the presenter has short grey hair. On the long-hair plate (frames 192/194, no ground
truth) `gate` and `gate_fill` cut the wisps; `fringe_gate` keeps them (sparse fringe may
reach 24 px past the prior; opaque blobs may not) and still removes the crowd-hair leak
apart from a thin sliver. `lowhigh` has much better temporal stability but more edge
error: candidate for a "motion" variant. Images: `06_Test/reports/research_prior/`.

On the low-resolution fighter clip (590p) MatAnyone 2 and HR were equal (key MAE 0.051).

## Integration

- Recipe `research_prior: off | matanyone2 | videomama | gvm | zim` (Schema 1.7,
  migration 1.6→1.7, fingerprint omits "off"). Matte Edge Settings shows it only when
  research is enabled (or already set).
- `alpha_clip_service`: the prior is fed frames in order; its alpha is fused with the
  finished frame alpha before temporal smoothing; letterbox bars stay background.
  Errors: `RESEARCH_MODEL_DISABLED`, `RESEARCH_MODEL_UNAVAILABLE`.
- **MatAnyone 2** (`video_prior.py`): in-process, streaming one frame at a time (the
  upstream CLI loads the whole clip and was OOM-killed at 22 frames of 1080p in 7 GB;
  streaming stays flat). Matches the CLI (mean |Δ| 0.0003). Optional re-anchor on the
  SAM mask every N frames; a frame gap restarts propagation. Weights
  `~/.nova_layer/models/research/matanyone2.pth` (GitHub release). CPU ≈ 8 s/frame at
  1080p. Needs `pip install git+https://github.com/pq-yang/MatAnyone2` (the first run
  downloads ImageNet ResNet weights from download.pytorch.org).
  End-to-end run through the real clip service verified (4 frames, licence recorded).
- **ZIM** (`zim_prior.py`): ONNX encoder/decoder, prompted with the SAM mask's box,
  per frame (no temporal memory). Weights: HF `naver-iv/zim-anything-vitl` →
  `~/.nova_layer/models/research/zim_vit_l/{encoder,decoder}.onnx`. Not run yet.
- **VideoMaMa / GVM** (`external_runner.py`): own Python env + CUDA (RTX 3090 Ti);
  NOVA writes frames/masks, calls the upstream script, reads alphas. VideoMaMa runs in
  16-frame windows with 4-frame cross-faded overlap; GVM mattes all people, so its
  alpha is restricted to 24 px around the selection. Configure `NOVA_VIDEOMAMA_REPO`,
  `NOVA_VIDEOMAMA_PYTHON`, `NOVA_VIDEOMAMA_BASE_MODEL`, `NOVA_VIDEOMAMA_UNET`,
  `NOVA_GVM_REPO`, `NOVA_GVM_PYTHON`, `NOVA_GVM_WEIGHTS`. Not run yet.

## Not done / next

- Weights for ZIM, VideoMaMa, GVM are on Hugging Face (blocked in this sandbox): run on
  the Mac/PC, then score with the benchmark tool.
- Ground truth with long hair (green-screen long-hair plate) to tune `fringe_gate`.
- MatAnyone 2 on CUDA/MPS timing; 3090 run of VideoMaMa/GVM.

## Update: long-hair ground truth changes the default to `veto`

A second benchmark with long flying hair: the LIE_101 plate (f180–203) has a flat teal
background, so it was keyed (blue-minus-red difference with a two-pass local clean
plate) and composited as `comp = I + (1 - a)(crowd - clean_plate)`; the key alpha is the
reference (grainy, but self-consistent with the composite). Results (f180–195):

| Source | Long hair MAE | gross | Short hair + leak MAE | gross |
|---|---|---|---|---|
| BiRefNet HR | 0.094 | 5.6% | 0.045 | 3.8% |
| MatAnyone 2 | 0.194 | 26.0% | 0.039 | 3.6% |
| fringe_gate (previous default) | 0.146 | 14.7% | 0.032 | 2.4% |
| **veto (new default)** | 0.094 | 5.6% | 0.033 | 2.6% |

MatAnyone 2 fills the background between flying strands and around the whip (73% of
`fringe_gate`'s extra errors came from its fill, the rest from cutting HR strands). The
earlier conclusion from short hair alone was wrong for long hair. `veto` only removes
opaque blobs away from the prior's object (their rims grown by 8 px), so it matches HR on
long hair and keeps most of the leak removal. Image: `06_Test/reports/research_prior/research_prior_veto.jpg`.

Temporal: a low-frequency-from-prior variant cut dtSSD (0.072 → 0.062) but drew a dark
seam at the prior's edge inside hair fringe: rejected. NOVA's temporal smoothing "strong"
on the fused matte: MAE 0.0319 → 0.0314, dtSSD 0.0715 → 0.0679, no visible artefacts.

MatAnyone 2 memory: the streaming prior is bounded but needs ~6 GB at 1080p on CPU (it
was OOM-killed at frame 16 in 7 GB). New `max_internal_size` (default 720, env
`NOVA_MATANYONE2_MAX_SIZE`; resizing done in NOVA because upstream's resize breaks with a
2-D mask): 1.7 GB, 3.6 s/frame, and better on the short-hair benchmark (prior MAE 0.039 →
0.033, dtSSD 0.069 → 0.058); long hair unchanged in kind (0.18).
