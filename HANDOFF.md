# HANDOFF.md — NOVA Layer development history and state (as of 2026-12-04)

> **한국어 안내 (소유자용):** 이 파일은 새 Claude가 지금까지의 개발 과정을 전부 이해하도록
> 정리한 인계 문서입니다. 새 Claude에게 **"CLAUDE.md와 HANDOFF.md를 읽고 §9의 첫 작업부터
> 진행해줘"**라고 말하면 됩니다.

This file is for the next Claude (new account, Windows PC). Conversation history does not
transfer; **the repository is the memory**. Read in this order:

1. `CLAUDE.md` — rules, conventions, current pipeline (§6), git workflow, PC handoff list (§7b).
2. This file — what was done, why, measured results, what failed, what is left.
3. **§11 of this file** for the second phase (2026-11-28 → 12-04): ComfyUI runtime, SAM 3.1
   person snap / per-person / identity re-check, shot DB, Nuke roto export, company-server truths.
4. Trial records in `00_Project/01_Implementation/` (phase 1) and the **research archive**
   `00_Project/09_Research_Archive/` (phase 2, one `ENTRY.md` per experiment, index in its
   `README.md`) when you need the detail behind a number.

---

## 1. Project in one paragraph

NOVA Layer (Python 3.12, PySide6) separates objects from VFX plates for compositing in
Nuke: SAM 2 selection and tracking → trimap → matting (BiRefNet ONNX by default) →
straight-alpha RGBA renders and exports (PNG/EXR/True Scene EXR/QuickTime) with a Nuke
plug-in. **Top priority: separation quality, including individual hair strands, stable over
time.** Owner: Juwon Lee (Dexter VFX). Always reply in Korean. One codebase for Mac
(Apple Silicon) and Windows (RTX 3090 Ti 24 GB, 64 GB RAM); never fork per machine.

## 2. How the owner works (keep doing this)

- "계속하자 / 진행해줘 / 추천해준대로 계속하자" = continue with your own recommended next
  step. Do not stop to ask when a sensible default exists; when a real choice is needed,
  ask one short question with options.
- Send short Korean progress messages during long jobs (what step, what was measured).
- "네가 테스트해줘": test it yourself on real clips and the ground-truth benchmarks, look
  at the frames, and report negative results and corrections plainly. Several times in
  this history a small-sample result was later corrected on the full clip — always say so.
- Allowed without asking: installing tools/models from GitHub for testing; deleting
  regenerable no-effect files (caches, git temp/lock files, transfer chunks, duplicate
  model copies). Ask before deleting anything else.
- Non-commercial research models are allowed **only** as opt-in research (§6.4).
- Commit as `Juwon Lee <juicefx1@gmail.com>`; push only when asked. Never commit files
  you did not change (Cursor/Codex also edit this repo, see §10).
- The owner prefers simple step-by-step instructions (he found git clone/branch steps
  "too complex"; copying via SSD and letting Claude set things up worked better).

## 3. State at handoff

- Branch `sync/2026-11-worktree-history` (do not commit to `main`). Latest commit at
  writing: see `git log -1`; the last eight commits (frame numbers, export numbering,
  matte views, viewer zoom, this file) were made after the last push (`6aa4a00`), so
  **push from the Mac before cloning on the PC**, or copy the folder again.
- An SSD copy (`Extreme SSD/NOVA_for_PC/`, commit `0a241ff`) exists with the project
  (no `.venv`), `nova_layer_models/matting/` (model files) and `PC에서_시작하기.txt`.
  It is older than the branch tip; refresh it or `git pull` after copying.
- Uncommitted, not ours: `02_Source/tests/test_statistical_edge.py` (Cursor); ask before
  committing it.
- Another session committed `CLAUDE.md` §9 "Sibling project: NOVA Comp" (`1d7a5f0`):
  NOVA Comp lives in `../nova-comp`, reads Layer snapshots and model files, and must be
  kept side by side with `NOVA_Layer` on the PC. Read its `CLAUDE.md` when a task
  touches both; keep the snapshot format backward compatible.
- Project schema **1.7**; matting provider `1.6.0`; algorithm `birefnet_crop_matting_v3`;
  trimap `round_band_v3`. *(2026-12-04: schema is now **1.9** — see §11; provider/algorithm ids
  unchanged.)*

## 4. Timeline of this phase (2026-11-23 → 11-27) and why

Older history (persistence, render transactions, Nuke plug-in, SAM 2 motion-aware
selection, BiRefNet backend, edge colour estimation…) is in `git log` and the trial
records. This phase:

| Commits | What | Why / result |
|---|---|---|
| `694ca75`, `3693c1c`, `e1ba10f` | Motion-compensated temporal alpha smoothing (`nova-temporal-smooth`, recipe `temporal_smoothing` off/standard/strong, Schema 1.6) | Reduce matte flicker. First version moved hard edges; fixed by soft gates and blurring only the reliability term |
| `2324fe5` | SAM 2 on CUDA (`torch_device.py`, bf16+TF32, largest SAM 2.1 on CUDA) | Same code, platform profile for the 3090 |
| `321a5ef`, `93c1f44` | Inner and outer falloff instead of hard clamps at the trimap band | Removed the arc/step at the definite-foreground edge and white shards in hair |
| `7dbb0b6`, `566742f` | Round, then exact Euclidean trimap distance | Removed staircase steps on the head ("계단현상") |
| `990843b` | Prefer BiRefNet HR (Swin-L, 1024) over lite | Much better hair gaps and motion-blur alpha; ~5x slower |
| `978ee23` | Letterbox/slate bars forced to background | Alpha leaked into black bars on review comps |
| `08086f4` | `nova-render-parity` (Mac vs PC render comparison) | Thresholds strict, not yet calibrated on a real pair |
| `3c0f78c` | Matte Edge Settings presets (hair/screen/motion/default) | Encodes measured recommendations |
| `9d3d343` | Green-screen test + hair-matting licence research | HR beats a chroma key on flicker/edges; screen pockets inside the subject stay green (open) |
| `4cfd43e`, `a0ccf54` | Research priors (MatAnyone 2, VideoMaMa, GVM, ZIM) fused with BiRefNet, opt-in, Schema 1.7 | See §6.4; default fusion became `veto` after the long-hair benchmark reversed the short-hair conclusion |
| `648fd52`, `b669448` | BiRefNet_HR-matting **2K weights at 1280** preferred | Long hair edge MAE 0.104 → 0.095, gross errors 7.0% → 5.0%; short hair equal; less flicker |
| `95f438a`, `e2dcab4` | Runbook for VideoMaMa/GVM + Mac timing; provider benchmark recommends only when faster | M1 Pro: CoreML is 2.9x slower for HR-2K → Mac stays on CPU |
| `0a241ff` | Owner working notes, PC handoff list, benchmark build scripts | Continuity across machines |
| `9f1499c` | Workspace shows/accepts source frame numbers (frame_0180 → 180) | Artists/Nuke think in file numbers; stored values stay 0-based |
| `ea1f0ad` | Exports named and ranged by source frame numbers | Nuke lines the layer up with the plate without an offset |
| `5ac0229` | Matte review views (checker/alpha/red overlay on plate/over black/source; Alt+1..5, M) | Judge hair edges inside the app |
| `8504e3e` | Viewer zoom/pan (wheel/pinch, trackpad scroll, middle/Alt drag, F fit, 1 = 100%) | Inspect single strands; guidance clicks stay correct |

## 5. Current matting pipeline and defaults

- SAM 2.1 mask → trimap `round_band_v3` (exact Euclidean) → BiRefNet crop matting with
  outer falloff (band width) and inner falloff (band/4) → letterbox bars → optional edge
  colour estimation (`foreground_color="estimated"`) → optional research prior fusion →
  optional temporal smoothing.
- Model search order under `~/.nova_layer/models/matting/` (Windows
  `%USERPROFILE%\.nova_layer\models\matting\`): `birefnet_hr2k_matting_1280.onnx` >
  `birefnet_hr_matting_1024.onnx` > `birefnet_lite_matting_1024.onnx`;
  `NOVA_BIREFNET_ONNX_MODEL` overrides. Licence records:
  `03_AI/08_BIREFNET_MATTING_LICENSE_RECORD.md` (all MIT; SHA-256 values there).
- Hair preset: edge region 48 px, edge colour on with an HR model, smoothing off (strong
  smoothing helps < 1% MAE; left off on purpose). Motion preset: smoothing standard.
- Execution provider: `NOVA_ONNX_PROVIDER` auto (CUDA when present). Mac: CPU.

## 6. Measurements you can rely on

### 6.1 Ground-truth benchmarks (`06_Test/benchmarks/`, git-ignored, internal plates)

| Name | Built from | Frames |
|---|---|---|
| `short_hair` | Green-screen presenter keyed (IBK-style) and composited over the LIE_103 crowd (letterbox cropped); a dark-haired woman behind him is a lookalike-leak trap | 100–121 |
| `long_hair` | LIE_101 flying long hair on a flat teal background, keyed (blue − red, two-pass local clean plate), composited as `I + (1−a)(crowd − clean_plate)` | 180–203 |

Each folder has `frames`, `masks` (selection stand-in), `keyer` (ground truth), `hr2k`,
`ma2_720`. Score: `02_Source/tools/research_fusion_benchmark.py ... --rows 45:1030`
(rows outside 45:1030 hold a burned-in slate strip; an earlier analysis that blamed the
definite foreground was an artefact of that strip). Build scripts:
`00_Project/01_Implementation/benchmark_scripts/`.

### 6.2 Results (edge band ±24 px; MAE / share of errors > 0.3 / temporal dtSSD)

| Source | Long hair (24 f) | Short hair (22 f) |
|---|---|---|
| BiRefNet HR 1024 | 0.1036 / 7.03% / 0.178 | 0.0401 / 3.15% / 0.077 |
| **BiRefNet HR-2K 1280 (default)** | **0.0953 / 4.96% / 0.168** | 0.0406 / 3.38% / 0.070 |
| HR-2K + smoothing strong | 0.0950 / 4.87% / 0.167 | 0.0404 / 3.32% / 0.066 |
| HR-2K + MatAnyone 2 veto (research) | 0.0954 / 5.14% / 0.170 | **0.0338 / 2.68% / 0.062** |
| MatAnyone 2 alone (720) | 0.18 / ~23% | 0.033 / 2.4% |

HR-2K at 1024 was worse than HR 1024 on short hair; at native 2048 it does not fit 7 GB
CPU RAM (export it on the 3090: `prepare_birefnet_onnx.py --size 2048`).

### 6.3 Speed

- CPU, 2 cores (cloud): HR 1024 and HR-2K 1280 ≈ 31 s/frame (1080p).
- MacBook Pro 14 M1 Pro 16 GB (onnxruntime 1.28): HR-2K 1280 CPU **18.3 s**, CoreML 52.6 s
  (54 partitions); HR 1024 CPU 14.3 s, CoreML 11.7 s. CoreML first compile ≈ 10 min and
  needs several GB of free disk. Keep CPU on Mac.
- MatAnyone 2 (CPU): 8 s/frame at full 1080p (~6 GB RAM), 3.6 s at 720 (1.7 GB).
- RTX 3090: not measured yet (PC task 2).

### 6.4 Research models (non-commercial; `nova_layer/research/`)

- Off unless `NOVA_ENABLE_RESEARCH_MODELS=1`; recipe `research_prior` (off, matanyone2,
  videomama, gvm, zim); licence written into render diagnostics (`commercial_use: false`).
- MatAnyone 2: in-process streaming prior, verified end to end; 720 internal size default
  (better than full res on the benchmark). Weights: GitHub release `matanyone2.pth` →
  `~/.nova_layer/models/research/` (the first run downloads ImageNet ResNet weights).
- Fusion default `veto`: keep BiRefNet everywhere except opaque blobs away from the
  prior's object. It is the only mode never worse than BiRefNet on long hair. MatAnyone 2
  fills the background between flying strands, so `gate`, `gate_fill`, `fringe_gate`,
  `lowhigh` lose badly there.
- ZIM (ONNX), VideoMaMa and GVM (external CUDA runners): **code written, never run** —
  weights are on Hugging Face, unreachable from the old environment. PC task 5:
  `05_Documents/User/RESEARCH_MODELS_RUNBOOK.md`, `tools/research_external_benchmark.py`.

### 6.5 Earlier real-clip results

- Hair plate flicker (Farneback, reference-free): lite 0.140 → HR 0.101. The metric
  penalises sharpness when flow fails (fast whips, LIE_103 tilt) — never use it alone.
- Green screen: NOVA HR + screen preset beat a chroma key (presenter 0.0132 vs 0.0169,
  fighter 0.0188 vs 0.025) and has no green fringe.

## 7. Tried and rejected (do not repeat without new evidence)

- Opening interior "pockets" where raw BiRefNet alpha < 0.35 inside the definite
  foreground: no false pockets on two clips but only 0.0232 → 0.0227 on hair.
- Re-solving alpha by projecting onto estimated F/B colours: ~1% gain.
- Low-frequency-from-prior fusion: lower flicker but a dark seam inside hair fringe.
- Chroma pocket prototype for green screen (key alpha < 0.2): notched the shield rim on
  the compressed mp4. Follow-up idea: interior-only soft key with minimum area.
- `fringe_gate` as default: chosen from short hair, reversed by the long-hair benchmark.

## 8. Tools and commands added in this phase

`nova-temporal-smooth`, `nova-temporal-stability` (`--flow farneback`),
`nova-render-parity`, `nova-sequence-quality`; `tools/prepare_birefnet_onnx.py`
(stages reference/export/verify/finalize in separate processes, no constant folding),
`tools/benchmark_onnx_providers.py` (speed vs CPU), `tools/research_fusion_benchmark.py`,
`tools/research_external_benchmark.py`.

## 9. Next steps on the Windows PC (in order)

> **2026-11-28 change:** NOVA runs on the Mac; the PC is a ComfyUI inference server
> (`05_Documents/User/PC_COMFYUI_SERVER.md`, CLAUDE.md §2). Steps 1–3 below are on hold.

1. Copy/clone (see `PC에서_시작하기.txt` on the SSD), install per
   `05_Documents/User/WINDOWS_NVIDIA_SETUP.md`, copy models to
   `%USERPROFILE%\.nova_layer\models\matting\`, then run
   `python -m ruff check src tests`, `python -m mypy`,
   `pytest -m "not real_model and not real_host"`. The full Qt suite has **never been run
   on the Mac** in this phase (only in a headless Linux workspace), and
   `test_atomic_png_stores` (2 tests from `6a8a7d0`) failed there — check it first.
2. Measure CUDA: `nova-video-benchmark`; `tools/benchmark_onnx_providers.py` on the HR-2K
   model; record s/frame in the runbook.
3. Render a reference shot on PC and Mac; calibrate `nova-render-parity` thresholds.
4. Export HR-2K at 2048 and score it on both benchmarks against 1280; promote only if
   better (add it to the model search order in `birefnet_matting.py`).
5. VideoMaMa / GVM / ZIM on the benchmarks (research only).
6. Later: SAM 3.1 as an optional Windows tracker; green-screen interior pockets;
   first-screen/toolbar cleanup (developer wording "Phase 1/schema 2.0/Prototype mode",
   white recent-projects list on the dark theme, 3-row toolbar); a third benchmark from the
   fighter green-screen clip (fast motion, dark costume, shield).

## 10. Pitfalls learned

- Measure on full clips; small samples flipped two conclusions here.
- Exclude burned-in slates and letterbox bars from scoring.
- ONNX Runtime on Swin-L at 1280 needs ~5.6 GB with graph optimisation disabled; the
  CoreML provider splits it into 54 partitions and is slower.
- MatAnyone 2's own CLI loads the whole clip into RAM; use the streaming prior.
- Copying the repo to exFAT (SSD) flips file modes: set `core.fileMode false`.
- Headless Qt test runs may segfault at interpreter exit after all tests passed; check
  the dots, not the summary line.
- `src/nova_layer/object_workflow/adapters/statistical_edge.py` and its test come from
  Cursor and have mypy errors; not ours.


---

## 11. Phase 2 (2026-11-28 → 2026-12-04): what changed after §3 (as of commit `0383808`)

Everything below is measured and recorded in `00_Project/09_Research_Archive/` (index:
`README.md` there, 24 entries). CLAUDE.md §6 carries the current one-line state of each item.
About 100 commits on `sync/2026-11-worktree-history`; **9 are not pushed** at writing
(`git log origin/sync/2026-11-worktree-history..HEAD`) — push from the Mac before cloning.

### 11.1 Inference now runs through ComfyUI (optional, both machines)
- `NOVA_BIREFNET_RUNTIME=comfyui` runs BiRefNet inside a running ComfyUI over HTTP
  (`adapters/comfyui/`, stdlib only; no fallback to ONNX if the server is down). The app's
  "Inference (this computer)" setting (`app/inference_runtime.py`, `~/.nova_layer/settings.json`)
  selects onnx | comfyui_fast per computer. Parity profile reproduces ONNX (hair 0.0407/0.0957).
  Mac: 4.8–5.5 s/frame vs ONNX 19 s. **On the PC this is the natural path: ComfyUI on CUDA.**
- SAM 3.1 lives only in ComfyUI (`SAM3_Detect`, `SAM3_VideoTrack`): person detection for person
  snap, per-person matting, identity re-check. SAM 2.1 Small stays the default tracker.
- `adapters/comfyui/client.py` keeps polling a queued prompt through UNREACHABLE until the
  deadline (the server blocks while another job runs).

### 11.2 Selection quality: the first mask decides most of the result
- **Person snap** (`NOVA_PERSON_SELECT` auto|on|off): a click on a detected person selects the
  whole person. Click-only selection failed on every hard real shot (jacket only, face markers
  only, a wall): GIFT 0211 edge 0.186 → 0.042, BIB screens 0.22/0.38 → 0.073/0.047, TAM close-up
  0.49 → 0.0335 (= the truth-mask ceiling).
- **Per-person matting** (recipe `matting_subjects` together | per_person, schema 1.9;
  `per_person_v2` merges with the group matte): crowd edge −32 %, 12× slower; owner judged
  crowd splitting itself low value.
- **Identity re-check v2** (`NOVA_IDENTITY_RECHECK=on`, every 24 frames, cap 2 corrections):
  neighbour leaks 858 → 6 px/frame on GIFT 0140 at 1.4× cost. Opt-in until a held-out shot
  confirms the thresholds (none exists yet).

### 11.3 Truth data and the shot DB (`2026-12-01_shot_db`, `2026-12-02_tam_artist_mask_truth`)
- `06_Test/benchmarks/` now has **34 windows / 17 shots** (git-ignored; copies on the SSD
  `Matte_data/`): keyed movie plates (kb_), BIB camera-original linear keys (kbb_), vendor /
  artist roto on real plates (kr_, incl. TAM_102_231_1900 close-up and 2100 defocused head),
  artist comp mattes (kp_), cutouts (kg_), AI green-screen keys (ka_). Truth types must not be
  mixed when learning. `tools/harvest_truth.py` builds windows from past jobs.
- Company server (`/opt/mach/tam`, NFS): scan names only, never view or copy images to the
  cloud. `comp/comp/mask/<character>` = CG element mattes (not actors);
  `comp/roto/images/png/<actor part>` = DEX roto, mixed with FX holdouts — filter by name,
  coverage and the plate the roto `.nk` reads (`works/CMP/<seq>/<shot>/roto/*.nk`; UHD rotos
  map to the plate through its Reformat/Transform, `roto_map_check.py`). Builders:
  `build_tam_benchmark.py`, `build_tam_roto_benchmark.py` (ACES AP0 EXR → 1080 LogC3 look).
- Shot DB v0 (`build_shot_db.py`, `evaluate_shot_db.py`, LOSO): no truth-free recommendation
  beats **always 8 px** (0.0807 vs oracle 0.0789); 48 px wins only on wide blur / flying hair and
  collapses on a defocused dark head (0.43). Error-rank prediction ridge ρ 0.736 with the new
  fingerprint `blur_soft` (plate edge blur width / matte soft width): > 5 flags "the matte came
  out hard on a blurred edge" (2 of 34 windows); an alpha-side soft extension
  a' = max(a, clip(2·blur(a,10))) recovers 27–45 % there and hurts everywhere else → candidate
  option, not shipped.
- `nova-shot-learn` (extra `[learn]`): one corrected frame per shot, edge MAE −16 % over 23
  windows. Cross-shot pixel learning only works within one truth type.

### 11.4 Nuke and workflow
- `nova-roto-shapes` + `host/nuke_plugin/nova_roto.py`: mask sequence → one animated Bezier with
  few points (corners + misses > 3 px). IoU 0.971 vs artist cutout. **Never run in a real Nuke:
  first thing to test on the PC** (the Mac has no Nuke).
- Burned-in shot info is ignored automatically (`burnin.py`); matte views, viewer zoom, frame
  numbers from the media, bicubic input resample (schema 1.8), shot analysis "Analyze shot".

### 11.5 Rejected in this phase (do not repeat without new evidence)
Re-detect-and-restart every 24 frames; dilating the track before matting; 48 px as a default;
alpha extension as a fixed setting; ComfyUI's general BiRefNet weights for hair; uniform feather
correction; cross-truth-type pixel learning; kh_ held-out windows from `people/` crops;
TAM `comp/comp/mask` and the UHD rotos of 108_2600 / 212A_0300 as truth.

### 11.6 Next steps on the PC (replaces §9 items 5–6; items 1–4 of §9 still apply)
1. Install ComfyUI with the SAM 3.1 and BiRefNet nodes on CUDA (`05_Documents/User/
   COMFYUI_INTEGRATION.md`); set "Inference (this computer)" to comfyui_fast; verify parity with
   the Mac on one window (`score_alpha_dir.py` in the TAM entry scripts).
2. Real-Nuke test of `Import NOVA Roto Shapes...` with `GIFT_101_045_0211_nova_roto.json`
   (`Claude outputs/`).
3. Re-run `run_tam_231.command` / `run_ka_ai_test.command` on CUDA and compare with the Mac
   numbers in the entries (MPS non-determinism was 20–36 % on leak px; edge MAE should match
   within a few %).
4. Identity re-check on a held-out crowd shot once one with truth exists; `blur_soft` option
   once ~5 cases exist.
5. HR-2K at native 2048 (§9 item 4) and SAM 3.1 as a tracker (§9 item 6) remain.
