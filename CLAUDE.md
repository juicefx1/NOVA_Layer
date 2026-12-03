# CLAUDE.md — NOVA Layer

Read this first in every session, on every machine. Claude conversation history is
stored per device; **this repository is the shared memory**. Keep this file current
(see "Updating this file").

**Moving to a new machine or Claude account?** Read `HANDOFF.md` next: the full history,
measured results, rejected approaches and the ordered next steps.

## 1. Project and priority

NOVA Layer is a VFX tool (Python 3.12, PySide6 desktop) that separates objects from
plates: SAM 2 selection/tracking → trimap → matting (BiRefNet / ViTMatte / colour
matting) → straight-alpha RGBA renders for Nuke.

**Top priority: plate separation quality** — clean, stable, temporally steady mattes,
including hair. Judge changes by measured quality and by looking at the frames.

Owner: Juwon Lee (Dexter VFX). **Reply to the user in Korean.**

### Working with the owner

- "계속하자" / "진행해줘" = continue with your own recommended next step; do not stop to
  ask when a reasonable default exists. Report progress in short Korean text messages
  while long jobs run (what step, what was measured).
- Test it yourself ("네가 테스트해줘"): run the pipeline on real clips, look at frames,
  and use the ground-truth benchmarks (§6) before claiming a quality change. Report
  negative results and corrections plainly.
- Installing tools/models from GitHub for testing is allowed. Deleting regenerable,
  no-effect files (caches, git temp files, transfer chunks, duplicate model copies) is
  allowed; ask before deleting anything else.
- Non-commercial research models are allowed only as opt-in research (§6).
- Commit as `Juwon Lee <juicefx1@gmail.com>`; push only when asked.
- **Back up before any restart** (owner's rule, 2026-11-29): before restarting ComfyUI or rebooting the
  Mac, copy valuable intermediate data out of places that a restart clears. ComfyUI empties its
  `temp/` folder on start (crops, masks, renders kept there by benchmark runs). Copy what is still
  needed to `06_Test/comfy_temp_backup/<YYYYMMDD_HHMM>/` (git-ignored, like all of `06_Test`), say
  what was copied, then restart. Results already replayed into `06_Test/benchmarks` need no copy.

## 2. One codebase, platform profiles

**Decision 2026-11-28:** the NOVA Layer desktop app runs on the **Mac**. The Windows PC
(RTX 3090 Ti) is a **ComfyUI inference server** reached over the LAN
(`NOVA_COMFYUI_URL=http://<PC>:8188`, `05_Documents/User/PC_COMFYUI_SERVER.md`). Reason: the
persistence layer (`adapters/persistence/`, ~5k lines) needs POSIX `fcntl` locks, dir-fd removal,
unlink-while-open and directory fsync and fails closed without them; on Linux, disabling just
`fcntl` and dir-fd removal turns 14 offline-test failures into 687. Windows NOVA app is on
hold (simplest future route: WSL2, no code change). The rules below still apply to code that
must run on both (e.g. ComfyUI graphs, CUDA/MPS profiles).


Mac (Apple Silicon, MPS/CoreML) and Windows (NVIDIA RTX 3090 Ti 24 GB, CUDA) are the
same product. Do **not** fork the code per machine.

- Core logic (domain, recipes, trimap, matting pipeline, project schema) is shared and
  platform-free.
- Platform differences live only in device/provider selection and defaults:
  `adapters/capabilities/torch_device.py` (`NOVA_TORCH_DEVICE`, CUDA bf16, offload),
  `object_workflow/adapters/neural_matting.py` (`NOVA_ONNX_PROVIDER`), model lookup in
  `birefnet_matting.py`, SAM checkpoint choice in `app/capability_selection.py`.
- A tuning for one machine (e.g. BiRefNet 2K model at 2048 on the 3090) is added as an
  option/profile that works on both machines, never as a separate code path that
  changes results silently. Renders record device, model fingerprint and algorithm
  versions so outputs stay comparable.
- Projects must open on both machines. Never change the project schema on one branch
  only.
- Check parity with `nova-render-parity` on a reference shot after platform-specific
  changes. (No separate PC work existed before 2026-11-25; the PC starts from this repo.)

## 3. Repository map

| Path | Content |
|---|---|
| `02_Source/` | Python package `nova_layer` (`src/`), tests, tools, `pyproject.toml` |
| `02_Source/src/nova_layer/object_workflow/adapters/` | Matting: `local_matting_extraction.py` (engine), `birefnet_matting.py`, `neural_matting.py`, `trimap.py`, `foreground_estimation.py` |
| `02_Source/src/nova_layer/app/` | Render/alpha services: `alpha_clip_service.py`, `alpha_extraction.py`, `capability_selection.py` |
| `02_Source/src/nova_layer/adapters/capabilities/` | SAM 2 image/video adapters, motion-aware selection, torch device |
| `02_Source/src/nova_layer/domain/models.py` | Smart Layer project schema (currently **1.8**), `AlphaExtractionRecipe` |
| `02_Source/src/nova_layer/research/` | **Non-commercial research models** (MatAnyone 2, VideoMaMa, GVM, ZIM): licence gate, priors, fusion |
| `02_Source/tools/` | `prepare_birefnet_onnx.py`, `benchmark_onnx_providers.py`, … |
| `00_Project/01_Implementation/` | Architecture (`ARCHITECTURE.md`) and **trial records** (e.g. `20261124_BIREFNET_EDGE_TRIAL.md`) |
| `03_AI/` | Model notes and license records; weights in `03_AI/models/` (git-ignored) |
| `05_Documents/User/` | User guides (`SMART_LAYER_ALPHA_WORKFLOW.md` in Korean, `SEQUENCE_QUALITY_GUIDE.md`, `WINDOWS_NVIDIA_SETUP.md`, `NUKE_INTEGRATION.md`) |
| `04_Assets/` | Test plates/clips (git-ignored) |
| `06_Test/reports/` | Generated reports and trial images (git-ignored) |

Architecture rules are in `00_Project/01_Implementation/ARCHITECTURE.md` and
`05_Documents/Developer/00_DEVELOPER_GUIDE.md` (dependency direction, no Qt/AI in
domain, Object Workflow schema 2.0 kept separate from the Smart Layer schema).

## 4. Setup and checks

```bash
cd 02_Source
python3.12 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
python -m pip install -e ".[desktop,dev,ai,depth,matting]"   # NVIDIA: matting-cuda instead of matting
# Windows CUDA torch first: see 05_Documents/User/WINDOWS_NVIDIA_SETUP.md
```

Required gate before committing (mirrors `.github/workflows/ci.yml`):

```bash
python -m ruff check src tests
python -m mypy                      # strict, src/nova_layer
QT_QPA_PLATFORM=offscreen python -m pytest -m "not real_model and not real_host"
```

- Ruff: py312, line length 100, rules E/F/I/UP/B. The Nuke plug-in
  (`host/nuke_plugin/`) must stay Python 3.7 compatible and stdlib-only.
- mypy strict on `src/nova_layer`; vendored code under `_vendor/` is excluded.
- Headless environments without Qt (e.g. a Linux VM without libEGL) cannot collect
  Qt-dependent tests; run Qt-free tests with `--noconftest` there and say clearly that
  the full suite must be run on the Mac/PC.

## 5. Change conventions

- Every behaviour change gets tests (Qt-free where possible) and a short entry in the
  relevant trial record or user doc.
- **Versioning provenance:** when matting output changes, bump
  `PROVIDER_VERSION` in `local_matting_extraction.py` and/or the algorithm id
  (`ALGORITHM_NAME` in `birefnet_matting.py`, `TRIMAP_ALGORITHM` in `trimap.py`) and
  note why in the comment.
- **Schema changes:** add a field with a default, bump `schema_version` in
  `domain/models.py`, add `migrate_X_to_Y` in `adapters/persistence/migrations.py`,
  update `host/snapshot_export.py` accepted versions, and omit the default value in
  `HeadlessHostSession._render_input_fingerprint` so existing operation IDs stay valid.
  Update tests that assert the schema version.
- **New CLI command:** add to `[project.scripts]` in `pyproject.toml`, to
  `EXPECTED_COMMANDS` (`release_artifact.py`) and `SMOKE_MODULES`
  (`release_install_smoke.py`), and to the command list in `02_Source/README.md`.
- Optional heavy dependencies (torch, onnxruntime, OpenCV) are imported lazily and fail
  with a clear error; never silently fall back to a different engine or device.
- Never claim a quality improvement from a metric alone. Use an independent measure
  (e.g. `--flow farneback` when the processing used DIS flow), check frames visually,
  and report negative or inconclusive results honestly.

## 6. Matting pipeline: current state (keep updated)

- Default quality path: SAM 2.1 mask → round trimap (`round_band_v3`, exact Euclidean
  distance) → **BiRefNet** crop matting (`birefnet_crop_matting_v3`, provider 1.6.0)
  with outer falloff (band width) and inner falloff (¼ band) instead of hard clamps →
  optional edge foreground colour estimation → optional temporal smoothing.
- Letterbox/slate bars at frame edges are detected and forced to background.
- Models, in preference order under `~/.nova_layer/models/matting/`:
  `birefnet_hr2k_matting_1280.onnx` (Swin-L "BiRefNet_HR-matting", trained at 2048, run
  at 1280; on keyed ground truth over full clips: long flying hair edge MAE 0.095 vs
  0.104 and gross errors 5.0% vs 7.0%; short hair equal (0.041 vs 0.040); less flicker
  on both; same CPU time), `birefnet_hr_matting_1024.onnx`,
  `birefnet_lite_matting_1024.onnx`;
  `NOVA_BIREFNET_ONNX_MODEL` overrides. Create with `tools/prepare_birefnet_onnx.py`.
  License records: `03_AI/08_BIREFNET_MATTING_LICENSE_RECORD.md`.
- HR vs lite: HR fixes alpha under-estimation in motion blur and separates hair
  strands/gaps far better; ~5× slower (≈30 s/frame on 2 CPU cores, ~6 GB RAM).
- Recommended settings (revised 2026-11-29, keyed ground truth): 48 px edge region only for fast,
  flying hair (new Flying hair preset); 8 px is more accurate on every other clip tested, incl. fast
  rigid motion blur, so Hair and Motion presets are now 8 px (Screen stays 48 px). With HR, Edge colour **on** (also
  for blue/green screen); with lite on screens or heavy motion blur, Edge colour off.
  These are the Matte Edge Settings presets in `app/alpha_presets.py` (keep the two in
  sync when the evidence changes).
- Recipe field `temporal_smoothing` (off/standard/strong, Schema 1.6) runs
  motion-compensated smoothing in `alpha_clip_service.py` with a one-frame delay.
- Evaluation tools: `nova-sequence-quality` (vs reference), `nova-temporal-stability`
  (reference-free flicker; unreliable during fast camera moves), `nova-temporal-smooth`,
  `nova-render-parity` (Mac vs PC render of the same recipe; strict defaults, not yet
  calibrated on a real Mac/PC pair).
- Green-screen clips (2026-11-26, `20261126_GREENSCREEN_TEST_AND_HAIR_RESEARCH.md`): HR +
  screen preset beats a chroma key on flicker and edges; screen pockets *inside* the
  subject stay green (follow-up: interior screen-pocket opening with a soft key).
- Licences: the strongest video matting models (MatAnyone 1/2, VideoMaMa, GVM, ZIM) are
  non-commercial. They live only in `nova_layer/research/` for personal research
  (owner's decision, 2026-11-26): off unless `NOVA_ENABLE_RESEARCH_MODELS=1`, recipe
  field `research_prior` (Schema 1.7, default "off"), licence written into every render's
  diagnostics (`research_prior.commercial_use: false`). Never make one a default, never
  import model code outside `research/` (the UI imports only `research.licensing`),
  never ship their weights.
- Research prior fusion (`research/fusion.py`, default `veto`): BiRefNet's matte is
  kept everywhere except opaque blobs lying away from the prior's object (a lookalike
  neighbour's hair); the prior never adds or cuts strands. Two ground-truth benchmarks
  (keyed subject over the LIE_103 crowd plate, edge MAE): short hair + leak HR 0.045 →
  veto 0.033; long flying hair HR 0.094 → veto 0.094 (MatAnyone 2 alone 0.19: it fills
  the background between strands, so modes that let the prior add/cut matte, e.g.
  `fringe_gate`, lose badly there). Tool: `tools/research_fusion_benchmark.py`.
  MatAnyone 2 runs in-process (`video_prior.py`, streaming, works at 720 short side by
  default: better than full 1080p on the benchmark, 1.7 GB RAM, 3.6 s/frame CPU); ZIM
  via ONNX (`zim_prior.py`); VideoMaMa and GVM as external CUDA processes
  (`external_runner.py`, untested: weights are on Hugging Face, unreachable here).
  Veto radii are in pixels, tuned at 1080p.
- Ground-truth benchmarks (keyed plates composited over the LIE_103 crowd plate) live in
  the cloud workspace; method in `20261126_RESEARCH_PRIOR_FUSION.md`. Exclude burned-in
  slate rows (`--rows 45:1030`). Interior "pocket" opening and colour-projection haze
  removal were measured and rejected (≤ 2% gain).
- UI frame numbers: the workspace shows and accepts the media's own frame numbers
  (`frame_0180.png` → 180; `ui/frame_numbers.FrameSpinBox`, offset from
  `sequence_first_frame_number`). Exports (PNG/EXR/True Scene EXR) are named and ranged by
  the same source numbers (`source_frame_offset` in `export_smart_layer_assets`), so Nuke
  needs no offset. Stored values, signals and internal render files stay 0-based indices.
- Matte review: View → Matte View (Alt+1…5, M cycles) redraws the alpha preview as
  checkerboard, alpha, red overlay on the plate, over black, or source
  (`app/alpha_extraction.render_matte_view`). Viewer zoom/pan (`ui/guidance_viewer.py`):
  wheel or pinch zooms at the cursor, trackpad scroll / middle-drag / Alt+drag pans, F fits,
  1 = 100%; above 2x pixels draw sharp. All widget↔image mapping goes through
  `_display_rect`, so guidance clicks stay correct when zoomed.
- Mac speed (M1 Pro 16 GB, CPU): HR-2K 1280 18.3 s/inference, HR 1024 14.3 s. CoreML is
  slower for HR-2K (52.6 s, 54 partitions) and only 1.2x faster for HR 1024: keep CPU on
  Mac. Details: `05_Documents/User/RESEARCH_MODELS_RUNBOOK.md`.
- ComfyUI runtime (2026-11-28, `20261128_COMFYUI_RUNTIME.md`, user doc
  `05_Documents/User/COMFYUI_INTEGRATION.md`): `NOVA_BIREFNET_RUNTIME=comfyui` runs the
  BiRefNet inference step in a running ComfyUI (core `RemoveBackground` node, 1024, MPS/CUDA)
  over HTTP (`adapters/comfyui/`, stdlib, no ComfyUI code imported); crop/trimap/falloff
  unchanged; diagnostics record `runtime: comfyui`; unreachable server = error, never an ONNX
  fallback. Default stays ONNX. Optional tracker `NOVA_TRACKER=comfyui_sam3`
  (`adapters/capabilities/comfyui_sam3_video.py`, core `SAM3_VideoTrack`, bidirectional per
  keyframe, chunks of `NOVA_COMFYUI_SAM3_CHUNK`=7; SAM 2.1 stays default). Measured on the Mac
  (2026-11-28): ComfyUI BiRefNet (Comfy-Org general weights) is NOT for hair (long hair MAE
  0.162 vs 0.095, strands lost) and runs on CPU fp16 (13.8 s/frame); SAM 3.1 loses the object
  after 7 frames in one pass, so chunks of 7 → IoU 0.990 / 0.950 (short / long hair), 4.4 s/frame.
  vs SAM 2.1 Tiny: masks IoU 0.981 / 0.947; final HR-2K alpha long hair MAE 0.104 → 0.101,
  gross 6.9% → 6.2% (recommended for hair shots when ComfyUI runs; SAM 2.1 stays default).
  Mac Comfy Desktop needs startup arg `--gpu-only` (else CPU fp16): ComfyUI BiRefNet then ~2 s/frame
  on MPS (vs ONNX HR-2K 18 s CPU). Matting weights in ComfyUI need ImageNet normalisation folded
  in (`tools/convert_birefnet_for_comfyui.py`, "normfold"): parity with ONNX ≤2% at equal size;
  HR-2K normfold @1024 = long hair 0.0964 (default 0.0953) but short hair 0.0489 (0.0406), 2.7 s/f.
  Default unchanged; ComfyUI runtime prefers matting+hr+normfold files.
  1280 in ComfyUI: NOVA helper node `02_Source/comfyui_nodes/nova_birefnet_resolution` (no ComfyUI
  imports) + `NOVA_COMFYUI_BIREFNET_SIZE=1280`. ComfyUI's 8-bit mask transfer truncates; NOVA decodes
  mid-bin with 254/255→1 (`decode_comfyui_mask_8bit`). Result: short 0.0379 / long 0.0950 vs default
  0.0406 / 0.0953 at ~4 s/frame (MPS) — recommended fast path on Mac. Green-screen clips (screen preset):
  same matte as ONNX (edge-band diff 0.002), 4–5x faster, but flicker +5–8% (Farneback). Cause:
  ComfyUI's resampling (bicubic in, bicubic on logits out), not 8-bit transfer. "Parity" profile
  `NOVA_COMFYUI_BIREFNET_SIZE=1280 NOVA_COMFYUI_MASK_BITS=16 NOVA_COMFYUI_BIREFNET_RESAMPLE=nova`
  (node `NovaMaskPNG16`) reproduces ONNX: hair 0.0407/0.0957, flicker 0.0167/0.0134; end-to-end
  on the Mac 4.8–5.5 s/f vs ONNX 19.4–19.8 (same output as the relay measurement).
  Side finding: bicubic/logit upsampling lowers short-hair MAE 7% but raises flicker — test as an
  ONNX-path option later.
  UI: Matte Edge Settings → "Inference (this computer)" (onnx | comfyui_fast) sets the parity env in
  the app; per-computer, saved in `~/.nova_layer/settings.json` (`app/inference_runtime.py`), applied
  at startup unless NOVA_BIREFNET_RUNTIME is already set. Not in the project schema.
- Recipe field `matting_input_resample` (bilinear default | bicubic, Schema 1.8): crop → model resize
  for BiRefNet (ONNX and ComfyUI parity). Bicubic: lower edge MAE on 6/7 keyed clips, +2–5% flicker
  on screens. `app/shot_analysis.py` (rules `shot_rules_v1`) measures screen/edge detail/motion and
  recommends edge region / smoothing / edge colour / input resize per setting (`shot_rules_v6`:
  8 px on every shot; shape change >= 0.035 only adds smoothing and a note offering Flying hair 48 px
  for steadiness. Evidence: 23 runs with real SAM 2.1 masks on keyed, camera-original linear and
  production-matte truths — always 8 px 0.0764 vs v5 rule 0.0809 vs best per run 0.0748; 48 px won 3
  times and no measured signal picked them; research archive 2026-11-30_exr_linear_truth. v5 had
  48 px above the threshold from tracker-like proxy masks)
  with evidence; UI "Analyze shot" in Matte Edge Settings, artist applies. Thresholds set in-sample on 9 clips; keyed benchmarks: `tools/build_keyed_benchmark.py`.
  Relighting passes: MoGe-3 normals good on upper-body shots, fail on the close-up composite
  (research archive 2026-11-28_relighting_survey).
  Next: SAM 3.1 vs SAM 2.1 on the same clips; `SAM3_Detect` first-frame selection.
- Per-person matting (recipe `matting_subjects`: together | per_person, Schema 1.9): a selection of
  several people is split on its largest frame with SAM 3.1 person detection in ComfyUI
  (`SAM3_Detect`, prompt `person:40`; `adapters/capabilities/comfyui_sam3_detect.py`), each part is
  tracked by the app's video tracker, clipped to the confirmed selection (+8 px), matted alone and
  merged by max alpha (`app/per_person_matting.py`, renders only; previews matte together). No
  fallback: without ComfyUI/SAM 3 or a real tracker the render stops (PER_PERSON_UNAVAILABLE).
  `per_person_v2` also mattes the selection itself and merges it in (max): parts alone left holes
  where a track was lost (full-frame +25 %). Crowd plate vs vendor roto, two windows, against
  together: edge -32 % / -31 %, full-frame -32 % / -29 %, missed subject px -67 % / -46 %, extra px
  +23 % / +46 %; ~12x slower with 9 people (archive 2026-11-30_exr_linear_truth §15–17). Score
  full-frame MAE and missed subject pixels too, not only the edge band.
- Person snap (`adapters/capabilities/person_snap_segmentation.py`, `NOVA_PERSON_SELECT` auto|on|off,
  auto = on when SAM 3.1 detection in ComfyUI is ready at start-up): an all-positive click on a
  detected person, with SAM 2's own mask >= 80 % inside that person, selects the whole person.
  Hard GIFT shots (archive 2026-12-01_single_person_extraction): mask IoU 0.82 -> 0.97, 8 px edge
  MAE 0.186 -> 0.042 (truth-mask ceiling 0.040). Re-detecting every 24 frames with tracker restarts
  was not better (memory loss, 6.5x slower). Tests run with NOVA_PERSON_SELECT=off (tests/conftest.py).
  New BIB screen truths (kbb_107_030 / kbb_108_025): click 0.223 / 0.375 vs detection 0.073 / 0.047.
- Identity re-check (`adapters/capabilities/identity_recheck_propagation.py`, `NOVA_IDENTITY_RECHECK`
  off (default) | on, `NOVA_IDENTITY_RECHECK_EVERY` 24): every N frames from the master, SAM 3.1
  detection; the detection overlapping the track most (IoU >= 0.5) becomes a SAM 2 correction
  keyframe when the track/detection IoU < 0.85, then one more tracking pass (artist corrections win).
  v2 also corrects when the largest piece of the track outside the detection (5 px tolerance) is
  >= 1.2 % of the track (a neighbour leak barely moves IoU); detection without per-instance refinement
  (refine_iterations 0: ~10 s instead of 80–126 s per crowd frame, same person IoU 0.99). Product v2 on
  GIFT 0140: leak px 351/1127/858 (det) -> 23/0/6; 0211 mask IoU vs cutout 0.954 -> 0.983. Cost: tracking
  2.1–2.6x det with all corrections; `NOVA_IDENTITY_RECHECK_MAX` (default 2) keeps the 2 most severe
  corrections: 0140 leak 24/2/27 px in 589 s (1.4x det). Thresholds fitted on these two shots → still
  opt-in until a held-out shot confirms them.
- Roto export (`roto_shapes.py`, `nova-roto-shapes`; Nuke `host/nuke_plugin/nova_roto.py`, menu
  Import NOVA Roto Shapes...): mask sequence -> one animated Bezier shape with few points (corners >
  40 deg + where a segment misses by > 3 px, fitted handles, points slide along the outline per
  frame with a stay-put cost). 0211: 26 points, IoU vs artist cutout 0.971 (mask 0.967). Owner wants
  minimal, controllable points. Not yet tried in real Nuke.
- Burned-in shot info (`burnin.py`, numpy only): dark text boxes at the top/bottom edge found on
  >= 2 of 24 frames are not the subject; on frames that show them the render cleans the mask before
  matting and the matte after (subject continued through the box; diagnostics `burnin`), and
  `nova-roto-shapes --frames` does the same. Owner's rule: ignore burn-ins, mask only the object.
- Learning (archive 2026-12-01_shot_db): shot DB v0 (fingerprints + outcomes, truth type per
  window; recommendation does not beat always-8 px yet; soft-edge width ranks difficulty 0.77);
  learning across shots only works within one truth type; `nova-shot-learn` (extra [learn],
  scikit-learn) learns one shot's edge from one corrected frame: 23 windows edge MAE -16 %
  (18 better / 5 worse). `tools/harvest_truth.py` turns past jobs' mattes into benchmark windows.
- Measured and rejected (2026-12-03): dilating the tracked mask outward before the 8 px matte on
  defocused / motion-blurred edges (`2026-12-02_tam_artist_mask_truth` §5): missed px → 0 but extra
  px 2.5–5×, edge MAE worse on 3 of 4 windows and 2.3× worse on a sharp control. BiRefNet trusts the
  mask interior, so never shift the track; a wider band (48 px) also collapses on a heavily
  defocused dark head (0.43 vs 0.077). Soft halos need better alpha estimation, not mask/band tricks.
  What does work (2 of 34 windows, cross-validated): when the truth-free fingerprint `blur_soft`
  (plate edge blur width / matte soft width, in the shot DB) is > 5, the matte came out hard on a
  blurred edge and an alpha-side soft extension a' = max(a, clip(2·blur(a, 10))) recovers 27–45 %.
  Candidate option, not shipped (wait for ~5 cases).
- Open items: HR-2K at native 2048 on the 3090 (export there:
  `prepare_birefnet_onnx.py --size 2048`); Mac CoreML timing for HR; SAM 3.1 as an optional Windows tracker.

Details and measurements: `00_Project/01_Implementation/20261124_BIREFNET_EDGE_TRIAL.md`.

## 7. Git workflow and cross-device continuity

- GitHub (`juicefx1/NOVA_Layer`) is the source of truth between Mac and PC. Pull before
  starting; push finished work so the other machine (and its Claude) sees it.
- Work on a branch (currently `sync/2026-11-worktree-history`); do not commit directly
  to `main`. Push or open PRs only when the user asks.
- Other tools (Cursor, Codex, ChatGPT) also edit this repo. Check `git status` first and
  never commit or revert files you did not change (e.g. untracked `tools/*.py` trials,
  `05_Documents/Development/`, `genjutsu_work/`, `Claude outputs/`).
- Commit messages: imperative subject, a body that says what changed and the measured
  result.
- Do not commit model weights, plates, or generated reports (all git-ignored).

## 7b. Handoff: where the work stands (2026-11-26, Mac → PC)

> Superseded on 2026-11-28 (see §2): the PC now runs ComfyUI as a server; NOVA stays on the
> Mac. PC tasks: set up ComfyUI per `PC_COMFYUI_SERVER.md`, probe from the Mac, test whether
> SAM 3.1 still stops after 7 frames on CUDA. Items 1–3 below (Windows NOVA install, render
> parity) are on hold; items 4–5 (HR-2K 2048 export, VideoMaMa/GVM) still need a CUDA Python.

Last Mac commit before the PC move: see `git log`; the PC copy came on an SSD
(`NOVA_for_PC`, with models in `nova_layer_models/matting`). Next steps on the PC
(RTX 3090 Ti 24 GB), in order:

1. Install per `05_Documents/User/WINDOWS_NVIDIA_SETUP.md`; copy the matting models to
   `%USERPROFILE%\.nova_layer\models\matting`; run the Qt-free and full test suites.
2. Check CUDA SAM 2 (`nova-video-benchmark`) and BiRefNet on CUDA
   (`tools/benchmark_onnx_providers.py` on the HR-2K model); record s/frame.
3. Render a reference shot on PC and compare with the Mac render (`nova-render-parity`)
   to calibrate parity thresholds.
4. Export HR-2K at native 2048 (`prepare_birefnet_onnx.py --size 2048`) and score it on
   `06_Test/benchmarks` against the 1280 model; promote only if better.
5. If Hugging Face is reachable: VideoMaMa and GVM via
   `tools/research_external_benchmark.py` (`05_Documents/User/RESEARCH_MODELS_RUNBOOK.md`).
6. Later: SAM 3.1 as an optional Windows tracker.
7. Company shot server (TAM, `/Volumes/shot`, names-only scan, 2026-12-02): the
   `comp/comp/mask/<character>` elements are **CG/FX element mattes, not actor roto**
   (TAM_102_231_2100 tested and rejected). Actor roto lives in `comp/roto/images/png/<actor part>`
   (DEX roto PNGs); plates are ARRI ALEXA 35 ACES AP0 EXR — builder
   `2026-12-02_tam_artist_mask_truth/scripts/build_tam_benchmark.py` converts them to the 1080 LogC3 look.
   Done so far: `kr_tam_231_1900_a/b` (actress close-up, hard roto) and `kr_tam_231_2100_hair_a/b`
   (defocused head) and `kr_tam_224_0900` (motion-blur torso) in the shot DB (34 windows / 17 shots with
   the ka_ AI-key windows; `build_tam_roto_benchmark.py`). 108_2600 and 212A_0300 rotos are UHD reformats:
   placement on the plate unknown until the comp Nuke script (`_2d/works/`) is read.

History of decisions and measurements: `00_Project/01_Implementation/` (newest:
`20261126_RESEARCH_PRIOR_FUSION.md`, `20261126_GREENSCREEN_TEST_AND_HAIR_RESEARCH.md`,
`20261124_BIREFNET_EDGE_TRIAL.md`); benchmark build scripts in
`00_Project/01_Implementation/benchmark_scripts/`.

## 8. Updating this file

At the end of a work session that changes behaviour, defaults, versions or open items,
update §6 (and §2/§5 if conventions change) in the same commit as the work. Keep it
short; put measurements in the trial records, not here.

## 9. Sibling project: NOVA Comp (`../nova-comp`)

NOVA Comp is the compositing platform of the NOVA series (node-graph engine, radial wheel UI, parts such as the
muzzle flash, render queue, Nuke export/plug-in). NOVA Layer is one "slice" in it (prep / separation).
Read `../nova-comp/CLAUDE.md` for the platform context when a task touches both.

- Comp reads Layer **snapshots** (accepted per-frame masks, RGBA extractions) and Layer's **model files**; it never
  imports Layer code. Keep the snapshot format backward compatible or tell the Comp side
  (`host/snapshot_export.py` accepted versions).
- Comp uses `03_AI/models/face/face_detection_yunet_2023mar.onnx` (YuNet, MIT; SHA256 pinned in
  `nova-comp/nova_graph/face.py`) and, through env vars, the SAM 2 / depth / BiRefNet weights
  (`NOVA_COMP_SAM_PYTHON`, `NOVA_COMP_SAM_CHECKPOINT`, `NOVA_COMP_DEPTH_MODEL`, `NOVA_COMP_MATTING_WEIGHTS`,
  `NOVA_FACE_MODEL`). These weights are not in git: copy them with the models when moving to the PC.
- On the PC keep `NOVA_Layer` and `nova-comp` side by side under one folder (Comp's default face-model path assumes it);
  Comp's Windows setup is `../nova-comp/WINDOWS_SETUP.md`.

## 10. Research archive (owner's KAIST PhD thesis) — always keep it current

All research is backed up for the owner's PhD thesis in `00_Project/09_Research_Archive/`
(index and rules in its `README.md`, template `_TEMPLATE.md`). After every experiment,
measurement, rejected approach or design decision, add a dated `YYYY-MM-DD_<topic>/ENTRY.md`
(question, setup with versions/commit/models/licences, method, metric definitions, results
tables, interpretation and limits, decision, reproduction commands) and copy the raw logs,
small JSON reports and comparison figures next to it; update the README index. Record
negative results too. Never put model weights, API keys or raw internal plates there. Keep
the claude.ai project doc `claude/research_log.md` in sync (short summary per entry).

