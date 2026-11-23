# NOVA Layer — 2026-09-14 implementation handoff

This is a development verification snapshot of the existing 1.0.0rc1 working tree, not a GA approval or a newly published release. Existing D3.12/D3.13 edits were retained. No commit, push, deployment, model replacement, or modification of the artist's `111.nova` package was performed.

## Recovered product context

The main ChatGPT conversation, **NOVA Layer v1.0.0rc1 Release Preparation** (`6a1673db-bea0-83a2-b296-9799556a20be`), was paginated to its beginning: 874 returned turns across the initial page and 87 older pages. Individual tool responses can truncate long messages; this does not represent a complete attachment archive or unrestricted access to every ChatGPT conversation. Related accessible discussions **AI VFX 오케스트레이션**, **그래픽 소프트웨어 전문 엔지니어**, **VFX 솔루션 조언**, and the existing Codex task **Continue Cursor VFX tool work** were also inspected. Private transcript content is not copied into source control.

The implementation follows these recovered requirements:

- NOVA Layer is the foreground/alpha extraction component. Keep the current application; do not replace it with the broader future NOVA Studio concept.
- Artist guidance combines RGB shape, coarse depth priors, Include/Exclude points, and optional virtual bones. Depth must not become a hard object identity boundary.
- Generate a reviewable hypothesis. Accept/Reject/Refine remains the artist's decision before identity propagation.
- Keep Open/Import visible and the workflow compact on 1280×800 and 1440×900 screens: Select → Refine → Generate → Review → Propagate → Render/Export.
- Shift extends the current object instead of starting over. Keep existing positive and manual negative guidance.
- Automated pipeline success does not substitute for a human quality study or product signoff. Earlier D3.9H human-evidence HOLD is not resolved by these tests.

The project specification's GA approval process is documented in `00_Project/00_Philosophy/27_V1_GA_APPROVAL.md`; its status describes the process document, not approval of this new working tree.

## Implemented changes

### Selection and visible feedback

An explicit Include outside an automatically generated depth box expands only the crossed sides with the existing 2% padding. Obsolete automatic negative points at those edges are removed; artist negatives and all earlier positives remain. A manual box edit relinquishes automatic box ownership. Shift on a different frame is rejected with a Master Frame instruction, preventing coordinates from another frame from modifying master guidance.

Cursor was directly instructed through its local app to repair the dark-theme label/toolbutton contrast, retain the compact workflow, and synchronize controller guidance changes back to the viewer and inspector without recursively saving them. Fusion styling makes the palette predictable across host themes.

### Persistence and asynchronous processing

A missing canonical package is restored from a valid last-committed `.backup` if the process died between directory renames. Existing canonical packages take precedence. Invalid backups remain untouched; temporary/uncommitted packages are not silently selected. The normal journal recovery remains explicit. Tests kill a child process at the actual rename boundary. This does not claim filesystem power-loss durability or a complete transactional redesign.

Async completion now verifies project instance, package path, and serialized authoritative state before committing. Reopening a package or editing guidance invalidates an older result; ordinary frame scrubbing does not. Both worker-side and queued-delivery cancellation discard results and clean render staging. Export jobs capture the original project/shot/package and source/color dependencies before starting, preventing another project's metadata from entering the export after a project switch. A valid propagation no longer emits the erroneous missing-master-mask message.

### Tooling

Cursor repaired first-party Ruff findings, including the missing `ColorPipelineDiagnostics` type import and the explicit `ImageSequenceReader` public export. Vendored upstream depth code is excluded from first-party style checks. CI includes the Qt UI tests with the offscreen platform and Linux runtime libraries. GitHub Actions itself has not been run from this session.

## Verification evidence

Generated evidence is under `07_Build/verification_20260913/` (the directory name reflects when this session started):

- `pytest.log`, `pytest.xml`: final default suite, including UI tests; see final counts below.
- `acceptance/phase1_acceptance_latest.json`: Phase 1 acceptance, 9/9 passed.
- `native_workflow_report.json`: actual SAM2 MPS / SAM2 Video MPS plus Depth Anything workflow on five 640×360 frames sampled from the artist-linked footage. No mock model. Torso click → head Shift Include → explicit test API Accept → bidirectional propagation → render → checksum verification → PNG sequence export.
- `workspace_proposal.png`, `proposal_before_extend.png`, `proposal_after_extend.png`: actual populated UI and masks.
- `wheels/` and `wheel_install_smoke.json`: verification wheel and installation/startup checks.

The API Accept and frame acceptance in the smoke harness exercise the pipeline only. `human_quality_approval` is deliberately false. The output is an engineering sample, not an artist-approved deliverable. The real-model object-workflow SAM2 and matting smoke tests also passed (2 tests).

## Remaining product acceptance

This pass establishes an executable, regression-tested implementation of the current workflow. It does not prove production alpha quality for fine hair, motion blur, transparency, long occlusions, every source resolution, or every Host integration. The five-frame smoke sample is insufficient for those claims. Precision matting in the separate Object Workflow is not evidence that every Smart Layer render path produces a production-quality matte. Human study/closed beta evidence and release identity sealing must use the final reviewed build before GA. Existing limitations remain in `05_Documents/Release/v1.0/02_KNOWN_LIMITATIONS.md`.

## Re-run

From `02_Source`:

```sh
.venv/bin/python -m ruff check src tests
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest
.venv/bin/python -m nova_layer.acceptance --output ../07_Build/verification_20260913/acceptance
.venv/bin/python -m pip wheel . --no-deps --no-build-isolation --wheel-dir ../07_Build/verification_20260913/wheels
QT_QPA_PLATFORM=offscreen .venv/bin/python -m nova_layer.release_install_smoke ../07_Build/verification_20260913/wheels/nova_layer-1.0.0rc1-py3-none-any.whl --report ../07_Build/verification_20260913/wheel_install_smoke.json
```

The wheel requires the existing desktop dependencies and separately installed model weights. It is a local verification artifact, not a standalone signed macOS installer.

## Final verified snapshot

- Default suite: **1133 passed, 27 skipped, 3 deselected**, 25.60 s. The 11 warnings are Qt test-event API deprecations. Optional environment/Host cases are not counted as passes.
- Ruff: all first-party `src tests` checks passed. `git diff --check`: passed after removing a trailing blank line in a UI test.
- Phase 1 acceptance: **9/9 passed**.
- Installed wheel: **PASS**, 22 command modules and GUI startup; SHA-256 `ab64d0b6b270a0aef5b5115b90c6dc63bdb0e540535963aa952581f5cc0679f8`.
- Final native sample: **PASS**, no controller errors, five render checksums valid, head Include recovered. Timings on this host/sample: initial depth + hypothesis 5.611 s; Shift extension 0.075 s; propagation 4.248 s; render 0.258 s. These are smoke timings, not benchmark claims.
- The existing desktop `NOVA Layer.app` launcher points at this checkout's `02_Source/.venv/bin/nova-layer`; restarting it loads these source changes. Existing projects and weights are retained.
- The actual desktop launcher was opened after verification. Startup Diagnostics confirms SAM 2.1 Tiny interactive segmentation and bidirectional propagation on Apple MPS. One warning remains: automatic Skeleton Detection uses mock 1.0 because no external pose detector is configured. Manual Bone guidance is available; automatic pose detection is not claimed as complete. The app is left on its welcome screen.

## Follow-up: Smart Layer alpha extraction

Added an explicit session-scoped alpha mode in the Advanced controls: existing mask refinement, CPU RGB color-affinity matting, and optional neural ONNX matting. The latter reports unavailable when its dependency/model is missing; no silent fallback. The normal Render action routes through clip extraction when a matting mode is selected. The baseline mask render remains compatible.

The existing `LocalMattingExtractionEngine` is reused through the application-owned `VideoExtractionService`, keeping Smart Layer and Object Workflow project schemas separate. Confirmed masks remain unchanged; the RGBA output carries the refined alpha. Render color metadata includes actual extraction diagnostics and selected mode. Cached engine sessions are released on mode changes and completed shutdown; mode changes are blocked during processing.

Preview now composites straight RGBA over a checkerboard, without baking that background into exported pixels. A preview for an older timeline frame cannot overwrite the currently displayed frame.

New tests cover fractional alpha, preservation of RGB/known foreground/background, missing neural dependency/model without fallback, session cleanup, busy-mode locking, Render routing, preview compositing, and stale preview frames. A synthetic known soft-edge fixture requires color-matting mean absolute error to be less than one quarter of binary-mask error; this is an algorithm regression test, not a footage-quality benchmark.

Actual MPS segmentation/propagation followed by CPU color matting passed on the five-frame sample (`07_Build/alpha_verification_20260914/`): 15,349 fractional-alpha pixels in the master preview, all five rendered frames passed integrity checks, PNG export completed, no controller errors. Human quality approval remains false. See `05_Documents/User/SMART_LAYER_ALPHA_WORKFLOW.md` for the workflow.

### Follow-up verification completed

- Final default suite: **1150 passed, 27 skipped, 3 deselected**, 26.61 s. Ruff (`src tests hatch_build.py`) and `git diff --check` pass.
- Cursor fixed the missing plugin in both wheel and sdist using `hatch_build.py`. Four packaging regressions verify checkout lookup, bundled installed lookup/extraction outside the repository, sdist-to-wheel rebuild, and absence of Python bytecode in archives. Installation tests run offline with `--no-deps --no-index --target`; hatchling is now a dev dependency.
- Final follow-up wheel: `07_Build/alpha_verification_20260914/wheels/nova_layer-1.0.0rc1-py3-none-any.whl`, SHA-256 `b161ff48affd976803d3389c8627de7858adbd60021285f1f33ba022a2d4cb97`. Installed smoke: PASS, 22 modules and GUI startup. Matching sdist is in the same directory. This supersedes the earlier stabilization wheel for these additional changes.
- Actual **48 consecutive frames at 640×360**: SAM2 MPS propagation → CPU color matting → render → PNG export completed with no controller errors and **48/48** render integrity checks. Propagation took 43.961 s and alpha render 6.105 s on this sample/host. Evidence: `07_Build/alpha_48frame_verification_20260914/native_workflow_report.json`.
- Exported alpha pixel inspection confirms all 48 frames contain fractional alpha (10,199–15,349 pixels/frame) and nonempty foreground (20,942–22,864 pixels above alpha 127). These are coverage sanity checks, not quality scores. `alpha_pixel_coverage.json` records each frame. Human quality approval remains false.
- The first longer-sample harness attempt used frame 2 while import automatically selected a later Master Frame; the application correctly rejected it. The successful run explicitly sets Master Frame 2. This failed harness attempt also exposed a decoder teardown race, which was repaired: decoder workers have an owned pool, shutdown invalidates queued deliveries and waits before releasing resources, and media switches disconnect retired decoder signals. Timeout/queued-delivery tests cover this lifecycle. Existing cache tests now drain the actual decoder pool instead of the unrelated global pool.
- Advanced → Alpha now has a persistent submenu with mutually reflected selection state, including a regression test that triggers the visible menu action. Current-session mode changes route normal Render to the matching extraction path.

Automatic external pose detection and an actual neural ONNX matting model are still not configured on this host. This follow-up does not claim otherwise and does not change the GA/human-acceptance status.

## 2026-09-14 실제 Neural Matting / MediaPipe Pose 연결

- Cursor에 `CURSOR_POSE_TASK.md`를 직접 전달해 MediaPipe Tasks 어댑터,
  선택 로직, 테스트, 문서를 구현하도록 지시했다. 통합 과정에서 유효하지 않은
  confidence를 생략하고 작업 종료 후 pose session을 닫도록 보완했다.
- 공식 MediaPipe Pose Lite float16 v1 SHA256:
  `59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a`.
  사용자 영상 프레임 2에서 14개 관절을 실제 추론했다. 관절 깊이는 생성하지 않는다.
- ViTMatte Small Composition-1k revision
  `6a58ad7646403c1df626fbd746900aec7361ea1d`를 RGB+trimap ONNX로 변환했다.
  원본 weights SHA256 `bda9289db1bb6762d978b42d1c62ae3f34daf7497171a347a1d09657efd788cb`.
  ONNX SHA256 `0fb275ae34afebe87ab9a5d0bbfaa50780b02fb9f7734de7f824c43926a80f7d`.
  512×512 고정 입력, RGB 평균/표준편차 정규화를 모델 안에 포함.
  PyTorch/ORT 최대 절대 오차 0.000005722, ONNX checker 통과.
- 실제 640×360 5프레임: SAM2 MPS + Depth Anything V2 → 선택 확장 →
  검토 API → SAM2 Video MPS → Neural 알파 → PNG sequence 검증 통과.
  연속 알파 6,045픽셀(미리보기), 렌더 2.687초, 5파일 무결성 검증.
  자동 검증의 Accept는 사람 품질 승인으로 간주하지 않는다.
- 검증 근거: `07_Build/neural_verification_20260914/` 및
  `07_Build/neural_workflow_verification_20260914/native_workflow_report.json`.
- 모델은 `~/.nova_layer/models/{pose,matting}`에 해시 확인 후 설치.
  출처와 변환 설정은 각 모델 옆 provenance JSON에 기록.
- MediaPipe 0.10.35가 opencv-contrib-python을 요구하므로 depth/pose extras를
  동일한 contrib 4.x로 통일했다. 기존 headless 휠 제거 후 설치; pip check 통과.
  실제 추론은 로컬, 앱 자동 다운로드 없음. wheel에는 모델을 넣지 않는다.
- 원본 111.nova 및 링크된 영상은 수정하지 않았다. D3.9H human study HOLD 유지.

최종 검증: 1178 passed, 27 skipped, 4 deselected. 실제 Pose 빈 영상 테스트 별도 통과. Ruff/diff check/pip check 통과. wheel/sdist 재빌드 및 checkout 밖 wheel 설치 후 실제 Pose/Neural 모델 검색 통과. 전체 테스트의 Qt 충돌은 테스트 컨트롤러 종료 누락으로 재현되어 tests/conftest.py에서 앱과 같은 shutdown 수명 관리를 적용한 후 해소했다.

## Follow-up: whole-clip alpha validation exposed a camera-cut identity failure

The linked source contains 221 frames (24000/1001 fps, 1920×1080) with a hard
camera cut at frame 121. The first 48 frames passed actual SAM2 MPS propagation,
Neural ONNX rendering and 48 PNG integrity checks. Full 221-frame processing
also passed all file-integrity checks, but visual inspection exposed incorrect
foreground after the cut: background and another person entered the matte.
The full-clip artifact is **a diagnostic failure example**, not approved output.
See `07_Build/neural_fullclip_verification_20260914/alpha_contact_sheet.png`.

Added a conservative persistent hard-cut guard before both synchronous and
asynchronous identity propagation. It reports the transition frame and asks for
a single-shot range rather than carrying an identity through a camera cut.
Brightness centering suppresses exposure-only changes; spatial correlation and
adjacent-frame persistence reduce isolated-frame false positives. This heuristic
is intentionally not a complete scene detector; dissolves and similar-layout
cuts can be missed, and very fast camera changes can need manual range selection.
Tests verify the provider is never invoked for a detected cut and that the
confirmed layer remains unchanged. The actual source reports exactly `[121]`.

A separate model-selection bug was fixed: an invalid NOVA_MATTING_ONNX_MODEL
path now reports missing rather than silently selecting unrelated installed
weights. New regression coverage tests an existing alternative model.

Native 1920×1080 RGB frames 2/24/47 also passed ONNX alpha inference, finite values,
output shape and exact known-foreground/background preservation. These runs used
nearest-upscaled 640×360 masks, not native-resolution segmentation; ONNX input
remains 512×512. Evidence: `07_Build/neural_1080p_verification_20260914/report.json`.

Initial post-guard suite: 1185 passed, 27 skipped, 4 deselected; Ruff and diff checks
pass. The original source and 111.nova remain untouched. Independent first-shot
and second-shot native verification is recorded separately below when complete.

### Completed shot-aware verification and Cursor review

- Cursor performed a read-only review and identified stale propagation diagnostics,
  cancellation gaps, and reuse of a confirmed mask after changing Master Frame.
  Diagnostics now reset at each new propagation attempt; cut scanning cooperates
  with cancellation and checks again before entering the provider.
- Master Frame changes now deep-copy and invalidate the active confirmation,
  propagated observations, corrections and preview entries. A new generated master
  hypothesis must be accepted. Evidence and versioned render history remain intact.
  Merely shortening the range with the same master retains that confirmed identity.
- First shot 0–120: 121/121 PNGs and integrity checks passed. Second shot 121–220:
  initial depth proposal included the ground and another person, so that automated
  acceptance run was rejected visually. Region + Include/Exclude refinement then
  passed 100/100 PNGs; the other-person ROI [420,115,510,290] has alpha zero in all
  100 frames, with nonempty target foreground throughout. This ROI check is specific
  to this source, not a general identity or quality score.
- Good verification outputs: `07_Build/neural_firstshot_verification_20260914/`
  and `07_Build/neural_secondshot_refined_verification_20260914/`. Their contact
  sheets compare source, black/white composites and alpha. Reproducible harnesses
  and per-frame optical-flow residual diagnostics are retained alongside results.
- Final suite: **1189 passed, 27 skipped, 4 deselected**, 29.86 s. Ruff and diff check
  pass. Updated wheel/sdist under `neural_verification_20260914/shot_guard_dist/`.
- Human production approval remains false. Native matting detail remains limited
  by 512 model input, and this quiet footage does not establish severe motion-blur
  quality. Initial depth proposals still require review and manual refinement.

Cursor's final read-only re-review confirmed the cross-shot confirmed-identity
reuse path is closed and found no additional critical omission in these changes.
Retained historical renders and out-of-range observations can still be viewed
when only an endpoint changes; they are historical artifacts, not newly generated
output for the shortened range. Final installed-wheel smoke passed 22 modules
and GUI startup; wheel SHA256
`ffa71d1b74b304dd6fdbea79ea1b9fe20482f2c2b2aef005f4a584b07193f982`.

## Range-change stabilization and recovered RC1 build

Cursor implemented range-only invalidation: retain the accepted master and historical
evidence/renders, clear active propagation, temporal pose corrections and previews,
and return the confirmed identity to CONFIRMED. New-range rendering requires renewed
propagation and review. Render labels show stored frame ranges and Historical for
range mismatches; historical verification/export remains available.

The model preflight now reports the detected SAM 2.1 Hiera Tiny checkpoint separately
from the Small benchmark recommendation. Actual MPS runtime and weights gates are
ready; quality remains pending.

- Full suite before packaging: **1196 passed, 27 skipped, 4 deselected**, 11 Qt
  deprecation warnings. Evidence: `07_Build/live_tree_rc1_20260914_full_suite.xml`.
- Ruff and `git diff --check`: passed. Phase 1 acceptance: **9/9 passed**.
- Isolated build initially failed downloading hatchling because DNS was unavailable.
  Resumed with installed build dependencies using `python -m build --no-isolation`;
  wheel and sdist both built successfully.
- Wheel verification and temporary installed-wheel smoke: PASS, 22 modules and GUI
  startup. Final wheel SHA256:
  `2fec522f187e51f8ed4f95e3d2d0654d62906105433b812a1f41ff15e28fbcf6`.
- Current artifacts/reports: `07_Build/live_tree_rc1_20260914/`.
  This is an unsealed local engineering snapshot; human quality approval and GA
  release sign-off remain pending. See the live-tree RC1 status document.

## Persistence and worker-lifecycle hardening

- Project-save and render-staging directories now carry advisory-lock leases.
  Cleanup accepts only exact NOVA temporary names, waits for the default 24-hour
  grace period, rejects active/malformed/symlinked trees, and removes contents
  through verified directory file descriptors. A root-path replacement at the
  final removal boundary cannot recursively delete the replacement.
- Recovery journals use per-save UUID temporary files created with exclusive,
  no-follow semantics and an fsynced descriptor before atomic replacement. Old
  exact regular recovery temporaries are cleaned conservatively; the former fixed
  `.recovery.json.tmp` symlink overwrite path is closed.
- Render commits require a live staging lease. The lease remains authoritative
  through finalization, its marker is detached before package serialization, and
  a pre-commit failure removes only the owned directory. Lease-free output is
  preserved and rejected instead of entering a raw recursive-delete fallback.
- Public project mutators reject entry while a processing job is active;
  `_save_current()` retains a second guard. This prevents package directory swaps
  while workers write staging data and preserves the live Project identity and the
  worker stale-result snapshot. Matching UI editing controls are disabled.
- Retired frame decoders are polled by a short Qt timer and released individually
  after their workers drain. A shutdown timeout leaves the window open but locks
  its UI because decoder/job shutdown is irreversible in this version.
- Cross-process lease, last-moment root replacement, partial-cleanup retry, render
  rollback and multi-decoder drain tests cover these paths. Final default suite:
  **1304 passed, 27 skipped, 4 deselected**, 33.22 s. Ruff
  (`src tests hatch_build.py`), Mypy (208 source files), and `git diff --check` pass.

The package-lifetime lock and power-loss durability items in the preceding snapshot
were completed in the continuation below.

## Package ownership and power-loss durability continuation

- Desktop and headless editing sessions now hold one exclusive sibling
  `.<package>.write.lock` lease for the full open-project lifetime. The persistent
  lock inode survives atomic package-directory replacement. Acquisition validates
  the parent and lock inode without following the final symlink, rejects unsafe
  ownership/hard links, writes schema-versioned diagnostic metadata, and fails
  immediately when another process or session owns the package.
- Borrowed operation references keep the lease pinned across save/load/export.
  Same-process ownership, fork inheritance, release failures, shutdown retry, and
  Headless save/close serialization are covered. Controller shutdown retains a
  lease whose unlock and close outcome is unknown instead of reporting a false
  release.
- Render, benchmark, and Depth/Pose dataset exports keep package ownership for the
  complete source-read/checksum/copy operation. A lock for two different packages
  concurrently writing the same external output manifest remains a separate P2.
- Changing the Master Frame after a successful project mutation clears prior-frame
  Depth cache/region/proposal/owned guidance. A range-only edit with the same master
  retains that ephemeral guidance. Failed persistence does not clear it.
- A save serializes the mutable Project exactly once and uses that byte-identical
  snapshot for recovery and the final manifest. Before publishing recovery, known
  controller-owned mask/preview/render assets are synchronized from explicit
  package-relative receipts. Metadata-only controller mutations explicitly pass an
  empty receipt set. Public, headless, standalone-store, and unclassified internal
  saves retain the conservative full current-package synchronization fallback.
- Recovery is written and fsynced through a unique exclusive temporary, atomically
  renamed, then ordered by a parent-directory durability barrier. The replacement
  package is synchronized file-by-file and directory-by-directory (bottom-up), then
  each package-to-backup and temporary-to-package rename is followed by another
  strict parent barrier. On macOS the milestone barrier includes `F_FULLFSYNC`.
- Failures before the final commit preserve the old package; a failed final rename
  restores and barriers the backup. If the final rename is visible but its barrier
  fails, the new package, old backup, and recovery snapshot are all retained for a
  conservative next launch. Cleanup failures after a confirmed commit are logged
  and cannot make callers roll back already-authoritative data.
- Interrupted-backup restoration now pins the parent and backup with file
  descriptors, requires a real directory and regular no-follow manifest, verifies
  inode identity before rename, and rejects backup symlinks instead of turning one
  into the canonical project path.

Continuation verification: **1346 passed, 27 skipped, 4 deselected**. Ruff
(`src tests hatch_build.py`), Mypy strict (**210 source files**), and
`git diff --check` pass. Focused durability tests cover ordering, tree-sync failure,
recovery-barrier failure, final-rename rollback, uncertain final barriers,
post-commit cleanup failure, single-snapshot serialization, and backup symlink
rejection. Lock tests cover cross-process/session exclusion, BaseException cleanup,
fork handling, deferred release, and low-level release failure.

### Incremental pre-recovery source durability

- Controller-owned hypothesis, propagation, validation-preview, correction, and
  render commits now pass only the assets created by that transaction. A render
  passes its complete immutable `renders/vNNNN` subtree so frames and sidecar
  metadata share one durability boundary.
- Selected files/subtrees are synchronized together with their namespace ancestry.
  Traversal rejects absolute/traversal paths, missing entries, symlinks, and special
  files. Ancestors receive ordinary directory `fsync`; the package parent retains
  one strict macOS `F_FULLFSYNC` milestone before the recovery journal is published.
- `_save_current()` defaults to the full fallback, so a future caller that forgets
  to classify its write is slow rather than unsafe. Every currently known
  metadata-only transition opts into `()` explicitly. Regression tests record the
  actual controller-to-store arguments for masks, previews, render subtrees,
  metadata-only edits, and the public fallback.
- A package opened from disk is not immediately trusted as a synchronized source
  baseline. Its first internal save is promoted to the full fallback; only a
  successful save enables later metadata-only/incremental transactions. Newly
  created and recovery-restored packages already crossed that full boundary.
- Smart Layer, Benchmark, Depth/Pose, and Artist Study exports reject the active
  package itself and every lexical or symlink-resolved descendant before writing.
  The separate Object Workflow tracks its saved/loaded package too. Batch jobs
  persist a protected-package receipt and recheck both that receipt and the package
  active at run time before creating an export directory and again before delivery.
- Successful final-render and orphan-staging removals now synchronize the immediate
  `renders/` namespace. A post-commit removal/barrier failure is logged without
  pretending the already-authoritative manifest can be rolled back.
- This is deliberately a phase-one optimization. It removes the full current-source
  tree synchronization before recovery for classified controller transactions, but
  the final temporary package is still reconstructed and synchronized as a complete
  tree. Total save cost can therefore still scale with package size.

Latest verification: **1384 passed, 27 skipped, 4 deselected**, 57.09 s. Ruff
(`src tests hatch_build.py`), Mypy strict (**210 source files**), and
`git diff --check` pass.

Remaining P2 items are bounded: replace the final full temporary-package copy/sync
with a proven copy-on-write or manifest-level transaction; capture publish-time
inode identity receipts and move traversal fully to pinned `dirfd` ancestry for
protection against a malicious same-user replacement race; define policy for
filesystems that reject strict `F_FULLFSYNC` (for example some network/external
volumes); bring the separate Object Workflow JSON store onto the same durability
stack (completed in the continuation below); make final-render removal part of the package
transaction (or add a durable
tombstone/unreferenced-render collector) to close the save-to-delete crash window;
and split the current `recovery_committed` concept into explicit
namespace-published versus durability-confirmed states when the save outcome API is
next revised. These do not invalidate the tested local APFS transaction path.

## Object Workflow durable package continuation

- The independent Schema 2.0 Object Workflow store now rejects non-NOVA
  destinations, real-file or symlink package roots, ordinary directories, and
  main Schema 1.x packages without replacing them. The final package leaf is
  never resolved through a symlink.
- Project and asset inputs are frozen before transaction files are created. The
  Project is serialized exactly once, normalized asset aliases are rejected, and
  every model-referenced asset must exist in that same byte snapshot.
- Save and load operations use the shared package lease. Temporary packages use
  an active-directory lease, exclusive no-follow writes, full tree
  synchronization, and strict parent barriers before and after both namespace
  swaps.
- A missing canonical package is restored only from a valid, plain Schema 2.0
  backup. Package, manifest, directory ancestry, and referenced assets are opened
  without following symlinks and checked for inode replacement while read.
- A pre-commit failure restores and barriers the prior package. A visible final
  rename whose barrier fails returns SAVE_COMMIT_UNKNOWN and preserves both the
  new package and old backup. Before a later save clears that backup, it first
  promotes the canonical tree to a confirmed durable baseline.
- Backup cleanup and cleanup-barrier failures after a confirmed commit are logged
  rather than misreported as save failure.
- ObjectWorkflowService now serializes save and load through its state lock,
  rejects either operation while generation or extraction is running, and passes
  a deep Project copy plus an asset snapshot to the store. This prevents a
  terminal async callback from producing a manifest/assets generation mismatch.

Latest verification: **1413 passed, 27 skipped, 4 deselected**. Ruff
(src, tests, and hatch_build.py), Mypy strict (**210 source files**), and the diff
whitespace check pass. Focused tests cover path/schema preservation, snapshot
consistency, missing assets, alias collisions, no-follow package content, package
lease exclusion/release, rename/barrier ordering, interrupted restore,
commit-unknown preservation, safe retry, post-commit cleanup, and
running-operation save/load rejection.

### Object Workflow session ownership continuation

- A saved or loaded Object Workflow project now retains an opaque store session
  for its complete in-memory lifetime. A second service or NOVA window receives
  `PACKAGE_BUSY` instead of loading the same package and later overwriting a newer
  revision with stale state.
- Saving to the current package reuses its session. Save As acquires and holds the
  destination while retaining the source until the write returns; a failed Save As
  releases only the destination and preserves the source binding. A successful
  load or Save As publishes the new binding before retiring the old session.
- A candidate load session is released if decoding, migration, or derived-state
  reconstruction fails. An unconfirmed old-session close is retained for retry
  without rolling back a successfully prepared replacement project.
- Before a load is published, the active source is fully decoded and checked
  against its dimensions, byte size, and SHA-256 metadata; active mask and
  extraction outputs are decoded and dimension-checked as well. A malformed
  active visualization therefore preserves the prior project, workspace path,
  and lease instead of failing only after the service has switched projects.
- `SAVE_COMMIT_UNKNOWN` now keeps the already-visible destination exclusively
  owned and makes it the active retry target. This prevents another writer from
  entering the durability-uncertain package slot. The workspace follows that
  conservative destination binding while still reporting the error.
- Creating a new unsaved project clears the workspace active-project reference and
  retires the previous package session. Repeated service and controller shutdowns
  retry any release whose outcome could not be confirmed.
- Shutdown is a terminal lifecycle transition: later create/load/save and async
  generation entrypoints return `SERVICE_SHUT_DOWN` without acquiring another
  lease. A load that linearizes before concurrent shutdown completes normally,
  after which shutdown releases its newly active session.
- Controller load now returns an explicit success result, so startup restore and
  Reopen Last do not report success after `PACKAGE_BUSY` or another load failure.
  Existing round-trip tests explicitly close the producing session before opening
  a consumer, matching the product's single-writer policy.
- UI and automation workspaces record the store's canonical active path rather
  than a caller-supplied symlink-parent alias. Foreign-store, wrong-package, and
  closed sessions are rejected as `PACKAGE_SESSION_INVALID`. The internal
  `ProjectStore` port now requires this session API; direct adapter save/load calls
  retain one-shot locking, while editing lifetime protection is provided by the
  service.

Latest verification: **1443 passed, 27 skipped, 4 deselected**, 59.28 s. Ruff
(`src tests hatch_build.py`), Mypy strict (**210 source files**), and
`git diff --check` pass. Focused session tests cover cross-service exclusion,
same-target reuse, load and Save As transfer, failure rollback, migration-failure
cleanup, uncertain release retry, commit-unknown destination protection,
post-shutdown rejection, malformed active assets, controller restore,
canonical-path recording, recent-project handling, and unsaved-project workspace
state.

### Object Workflow backup tombstone continuation

- A valid stale or post-commit `.backup` is no longer recursively deleted from the
  reserved recovery slot. The canonical tree is first fully synchronized and its
  inode is rechecked after the strict parent barrier. The backup is then given an
  exclusive active-directory marker, rechecked, and atomically renamed to an exact
  `<package>.backup.<32-lowercase-hex>.tombstone` name.
- The marker directory is synchronized before the rename and the package parent is
  strictly barriered after it. Handle-relative recursive cleanup starts only after
  that milestone. A false, partial, or unexpected cleanup failure leaves the marker
  last, logs the pending tombstone, and does not occupy `.backup` or block the
  current/next save.
- Existing inactive markers from a crash before rename are reclaimed rather than
  overwritten. Active, symlinked, special, raced, and unmarked candidates fail
  closed. Marker attachment uses exclusive no-follow creation and a non-blocking
  advisory lock, preserves the supplied directory on failure, and cleans up its own
  marker and descriptor across ordinary errors and user cancellation.
- Load/save collectors consider only the exact tombstone grammar after a canonical
  Schema 2.0 package has been successfully decoded. They require an old, plain tree
  and a claimable inactive marker, isolate failures per candidate, and preserve
  near-matches, files, links, active markers, and unmarked directories. When the
  canonical package is missing, valid `.backup` restoration still runs first.
- A barrier failure after backup-to-tombstone rename preserves the marker-backed
  tombstone without starting deletion; the next save can claim and recover it. A
  final-package `SAVE_COMMIT_UNKNOWN` still keeps the old commit in exact `.backup`.
  A legacy already-invalid exact `.backup` remains preserved and rejected pending a
  separate explicit migration policy.

Latest verification: **1464 passed, 27 skipped, 4 deselected**, 63.17 s. Ruff
(`src tests hatch_build.py`), Mypy strict (**210 source files**), and
`git diff --check` pass. Focused tests cover ordering, unique names, active and
inactive markers, attach failures, cancellation cleanup, canonical replacement,
post-rename barrier uncertainty, partial and raised deletion failures, collector
isolation, safe next-save retry, exact-name filtering, and restore-first behavior.

The recovery-publish uncertainty item is completed in the continuation below.
Remaining Object Workflow work is bounded: add a formal Schema 2.0 migration
registry; and verify sizes and fingerprints for every historical persisted asset
rather than only the active source.

### Object Workflow recovery publication continuation

- Interrupted-save restoration now publishes a validated `.backup` with a durable
  active-directory marker. A parent-barrier failure while the expected backup inode
  is visible at the canonical name returns `RECOVERY_PUBLISH_UNKNOWN`; failures
  before visibility, marker failures, and canonical inode replacement return
  `RECOVERY_FAILED`.
- A later store instance claims that exact marker, rechecks the directory identity,
  repeats the parent barrier, and only then detaches and synchronizes marker cleanup.
  Every claim is released through a `BaseException`-safe `finally` boundary, so
  cancellation cannot leave an in-process advisory lock behind.
- Backup-to-canonical restoration uses an atomic no-replace rename (`renameatx_np`
  with `RENAME_EXCL` on macOS, `renameat2` with `RENAME_NOREPLACE` on Linux, and
  fail-closed handling elsewhere). An empty directory that appears after the
  existence check is preserved rather than silently replaced. Save-failure rollback
  uses the same primitive.
- The service treats recovery publication uncertainty as a failed candidate, not as
  a newly committed user snapshot. Load and Save As therefore preserve the prior
  Project, package session, and workspace binding while releasing the candidate.
  `SAVE_COMMIT_UNKNOWN` retains its distinct destination-binding behavior.
- Startup restore and Reopen Last recognize the exact `.backup` recovery slot when
  the canonical package is missing. An uncertain first attempt retains the workspace
  reference, and a later attempt can confirm the marker and finish recovery. The UI
  formatter supplies an explicit open/save retry instruction.
- Backup retirement and the shared active-directory lease now also close descriptors
  when ownership probing or marker detachment is interrupted. Recovery, retry,
  external-inode substitution, empty-destination races, and controller workspace
  behavior are covered by focused fault-injection tests.

Latest verification: **1488 passed, 27 skipped, 4 deselected**, 64.52 s. Ruff
(`src tests hatch_build.py`), Mypy strict (**210 source files**), and
`git diff --check` pass.

Remaining bounded follow-ups are a future schema-versioned integrity ledger for
non-source assets and giving save-failure rollback its own marker-backed retry
state if the backup-to-canonical rename succeeds but its parent barrier cannot be
confirmed. The marker remains a cooperative single-writer contract;
fully pinned `dirfd` ancestry and non-cooperating older writers remain a separate
hardening boundary.

For the main store, the next measured optimization is APFS copy-on-write cloning
with byte-copy fallback while retaining the complete temporary-tree sync and all
rename barriers. Hard links are excluded because the active package and retained
backup must never share mutable inodes.

### Object Workflow Schema 2.0 migration registry continuation

- Object Workflow load policy now has a dedicated, fail-closed migration registry.
  The production current, supported, and writer versions are all exactly `"2.0"`,
  and production registers no transitions. Schema `0.x`/`1.x` remains owned by the
  separate legacy main-project bounded context and is rejected at every registry
  source/edge; it cannot be admitted through dependency injection.
- Future Object Workflow transitions must explicitly declare every supported
  version and forward edge. Each step receives a deep copy, must return an object
  with the declared version, and cannot jump beyond the selected current version.
  Malformed, missing, oversized, unsupported, and future manifest versions fail as
  `UNSUPPORTED_SCHEMA`; broken registered migrations and invalid documents fail as
  `LOAD_FAILED`.
- The store applies the registry before model validation and revalidates after the
  same-Schema-2.0 generation-history reconstruction. Failed canonical or backup
  migrations leave the manifest and assets byte-for-byte untouched. Save also
  checks the serialized Project version against the writer-version constant, so a
  future Literal/registry drift fails closed.
- Pre-generation Schema 2.0 documents receive deterministic UUID5 generation and
  generation-record identities derived from their persisted operation identity.
  Their reconstructed record timestamp uses the candidate-set timestamp; when the
  documented optional candidate-set ID/time fields are absent, only those inputs
  are stabilized in memory with an order-qualified UUID5 and the persisted project
  time (or the Unix epoch). Other documented optional defaults remain accepted, so
  the migration does not silently narrow the public Schema 2.0 contract.
- Focused coverage includes exact/default policy, deep-copy step isolation, future
  chains, legacy-family boundary rejection, malformed/oversized versions, migration
  failures during canonical and backup reads, optional-default compatibility,
  duplicate generation ownership, deterministic backup recovery/reload, and writer
  version alignment.

Latest verification: **1531 passed, 27 skipped, 4 deselected**, 59.92 s. Ruff
(`src tests hatch_build.py`), Mypy strict (**211 source files**), and
`git diff --check` pass. An independent final read-only audit found no remaining
P0/P1 issue in the registry, store integration, or deterministic reconstruction.

### Object Workflow historical SourceImage integrity continuation

- Save and load now validate every persisted `SourceImage`, including inactive
  historical revisions, against the authoritative raw-byte length and lowercase
  SHA-256 recorded in Schema 2.0. Duplicate normalized paths share one measurement,
  but every referencing SourceImage must agree with it.
- Snapshot validation runs before the package lease, temporary tree, backup, or
  namespace swap is created. Caller snapshots with mismatched metadata fail as
  `SAVE_FAILED`, while the existing missing-reference priority remains
  `MISSING_ASSET`.
- Package validation reads every referenced regular file through the existing
  no-follow descriptor path and checks source integrity before returning or
  publishing state. Validation-only reads may omit returned bytes but no longer
  skip the underlying reads. A damaged exact `.backup` is therefore not renamed to
  canonical, and a damaged stale backup cannot be retired to admit a new save.
- Canonical precedence is unchanged: a damaged canonical package is reported as
  `LOAD_FAILED` even when a separate valid backup exists; neither tree is mutated.
  Application validation repeats historical source checks for alternate
  `ProjectStore` adapters and retains the previous Project/session when a candidate
  load fails.
- Existing active-source decoding and dimensions retain their earlier error
  precedence. The malformed-source and symlink fixtures now carry contract-valid
  SHA-256 metadata so they continue to exercise decode and no-follow failures,
  respectively.
- Schema 2.0 mask, preview, and extraction models persist paths but no authoritative
  byte size or digest. Full non-source tamper detection is deliberately left as a
  future Schema 2.1-style, normalized-path integrity ledger with an explicit
  migration; adding optional or required digest fields silently to 2.0 would create
  downgrade or compatibility failures.

Latest verification: **1550 passed, 27 skipped, 4 deselected**, 60.47 s. Ruff
(`src tests hatch_build.py`), Mypy strict (**211 source files**), and
`git diff --check` pass. An independent final read-only audit found no remaining
P0/P1 issue across save, load, recovery, normalized aliases, or alternate-store
session preservation.

### Shared atomic no-replace rename continuation

- Directory publication is now backed by one shared `rename_no_replace` primitive.
  It uses `renameatx_np` plus `RENAME_EXCL` on macOS, `renameat2` plus
  `RENAME_NOREPLACE` on Linux, and the native non-replacing rename contract on
  Windows. Platforms or directory-relative combinations without a true atomic
  contract fail closed rather than falling back to check-then-replace behavior.
- Optional source and destination directory descriptors preserve the legacy main
  store's already-validated parent-directory anchor during interrupted-save
  recovery. Its post-rename durability barrier now synchronizes that exact open
  parent descriptor instead of reopening the path, then rejects a parent-path inode
  replacement before reporting recovery success. Embedded NUL paths are rejected
  before entering `ctypes`; native errno and destination details are retained, with
  `EIO` as the zero-errno failure fallback.
- Both main and Object Workflow stores use the primitive for the expected-absent
  `package -> backup` and `temporary -> package` commit moves as well as
  backup-to-canonical rollback/recovery. Object Workflow backup retirement also
  publishes its UUID tombstone without replacing a raced entry. Every successful
  namespace move retains its existing parent durability barrier.
- Both save implementations recheck the temporary lease in the exception path. If
  a wrapper, filesystem boundary, or injected fault reports an error after the
  final temporary-to-canonical move is already visible, the stores preserve the
  new package and old backup and report commit-unknown instead of a normal failed
  save.
- Fault-injection coverage creates empty destinations at each forward, rollback,
  and startup-recovery boundary and verifies that the new inode is preserved along
  with the committed backup/source. File, directory, dangling symlink, FIFO,
  descriptor-relative, missing-symbol, native-errno, zero-errno, unsupported
  platform, and embedded-NUL contracts are covered independently. Existing
  process-exit and controller recovery tests now interrupt the shared rename seam
  instead of the obsolete `os.replace` implementation detail.

Latest verification: **1576 passed, 27 skipped, 4 deselected**, 85.89 s. Ruff
(`src tests hatch_build.py`), Mypy strict (**212 source files**), and
`git diff --check` pass.

### BaseException-safe save cancellation continuation

- The legacy and Object Workflow save transaction handlers now settle their
  temporary-directory lease for every `BaseException`, not only ordinary
  `Exception` failures. `KeyboardInterrupt`, `SystemExit`, and equivalent
  cancellation therefore remove an owned temporary tree or detach the marker from
  an already-published canonical inode before propagating the original cancellation
  unchanged. Ordinary failures retain their existing store-specific error mapping.
- One shared settlement helper makes the publish-state decision from the leased
  directory inode rather than a path-existence guess. Its outer `finally` always
  releases the lease without unlinking an unverified marker, including cancellation
  during either ownership probe or marker cleanup.
- Object Workflow now arms the committed backup identity before the
  canonical-to-backup rename. If cancellation arrives after the namespace move but
  before the rename call returns, the exception path can still authenticate and
  restore that exact backup instead of leaving the canonical slot empty.
- Advisory unlock and descriptor close are nested so cancellation from
  `flock(LOCK_UN)` cannot skip `close()` while making the lease appear inactive.
  The same primitive covers normal release, attach-failure cleanup, and the
  claim-time directory-identity race path.
- Fault-injection tests cover cancellation during temporary-tree sync, cancellation
  after a real final rename becomes visible, ownership-probe interruption during
  settlement, and unlock interruption. They verify exact exception identity,
  old/new canonical and backup preservation, recovery-journal retention, absence of
  abandoned UUID temporary trees, inactive captured leases, a closed descriptor,
  marker reclaimability, and immediate package-lock reacquisition.

Latest verification: **1582 passed, 27 skipped, 4 deselected**, 62.03 s. Ruff
(`src tests hatch_build.py`), Mypy strict (**212 source files**), and
`git diff --check` pass. A separate read-only review found no cancellation,
exception-mapping, namespace, or identity regression in this increment.

### Marker-backed recovery publication continuation

- Legacy interrupted-save recovery now attaches or reclaims an
  `.nova-active.lock` marker on the validated backup inode and synchronizes that
  exact open backup directory before publishing it. The backup-to-canonical rename
  and strict parent barrier both use the already-pinned parent descriptor, with
  parent and package inode identity checks before and after the barrier.
- A marker is detached only after canonical publication is confirmed. If the rename
  becomes visible but reports an error, or the parent barrier fails, the lock is
  released while the marker link remains. The next load or save claims the marker,
  repeats the pinned parent barrier, revalidates both identities, and then detaches
  it. Repeated failures remain `RECOVERY_PUBLISH_UNKNOWN` and stay retryable.
- Legacy load preserves the `RECOVERY_PUBLISH_UNKNOWN:` prefix instead of hiding it
  inside a generic load error, allowing the existing UI formatter to present the
  recovery-specific retry guidance. Backup manifest validation no longer replaces
  the caller's migration-step report as a side effect.
- Both legacy and Object Workflow save rollback paths now reuse their
  marker-backed interrupted-save publisher. A rollback that is visible but not yet
  durability-confirmed therefore preserves the old canonical commit, the marker,
  and (for the legacy store) the newer recovery journal. Object Workflow retains
  its existing `SAVE_FAILED` surface for the original failed save while a fresh
  load performs the marker confirmation.
- Successful save lease release now remains inside the same guarded transaction as
  the final parent barrier. A line-level cancellation immediately after commit is
  therefore routed through inode-aware settlement instead of leaving an active
  descriptor, flock, and canonical marker in the process. Release completes before
  the local lease reference is cleared.
- Fault-injection coverage verifies marker-before-rename ordering, descriptor-pinned
  parent confirmation, error-after-visible-rename classification, repeated retry
  failure, fresh-store recovery before marker detach, active-marker fail-closed
  behavior, recovery-journal retention, both stores' rollback paths, and
  cancellation immediately before committed-directory lease release.

Latest verification: **1592 passed, 27 skipped, 4 deselected**, 62.32 s. Ruff
(`src tests hatch_build.py`), Mypy strict (**212 source files**), and
`git diff --check` pass. Independent re-audit found no remaining P0/P1 issue in
this increment.

The future non-source asset integrity ledger still requires a schema-versioned
migration rather than a silent Schema 2.0 change.

### Object Workflow lease-pinned recovery ancestry continuation

- `ProjectPackageLease` now lends a duplicate of the parent descriptor pinned at
  lock acquisition, only inside an active borrowed operation. Object Workflow
  save and load carry that descriptor into startup recovery and failed-save
  rollback instead of reopening the package parent by pathname.
- Recovery inspects backup and canonical slots relative to that descriptor, opens
  and verifies the exact directory inode, persists the recovery marker through the
  opened backup descriptor, and performs backup-to-canonical no-replace rename plus
  the strict parent barrier through the same parent descriptor. Parent path and
  directory identities are rechecked before and after publication confirmation.
- A failed rename or barrier is classified as `RECOVERY_PUBLISH_UNKNOWN` only when
  the leased backup inode is still canonical beneath the same pinned parent.
  Parent ABA replacement, canonical inode replacement, or ownership mismatch is
  `RECOVERY_FAILED`, and the marker is not detached. Cancellation continues to
  propagate unchanged while recovery-owned descriptors and marker locks close in
  nested `finally` blocks.
- The parent-descriptor duplicate closes on normal exit and cancellation during
  setup. Package-lease release now also closes and reconciles both owned
  descriptors if unlock is interrupted, then re-raises the original cancellation;
  the package can be acquired again immediately.
- Fault-injection coverage moves the original parent aside during both initial
  recovery publication and marked-publication retry, creates a replacement parent,
  and reinserts the same marked package inode. Both cases fail closed without
  detaching the marker, while proving rename and barrier used the original parent
  descriptor. Additional tests cover duplicate descriptor identity/lifetime,
  parent-path replacement, setup cancellation, and unlock cancellation.

Latest verification: **1598 passed, 27 skipped, 4 deselected**. Ruff
(`src tests hatch_build.py`), Mypy strict (**212 source files**), and
`git diff --check` pass. A separate read-only audit confirmed descriptor cleanup
and recovery result classification for this increment.

The pathname-based marker-lifecycle item below is now resolved for parent ABA.

### Handle-relative recovery marker lifecycle continuation

- `ActiveDirectoryLease` now exposes recovery-specific handle-relative attach,
  claim, exact-link proof, and detach operations. The caller retains its already
  opened directory descriptor; the lease owns only the locked marker descriptor.
  Every operation verifies the directory inode and marker inode without reopening
  the recovery tree by pathname.
- Marker attachment creates, locks, writes, and synchronizes the marker relative to
  the supplied directory descriptor. Failure or cancellation removes only the
  marker inode created by that attempt, releases its flock and descriptor, and
  leaves the caller's directory descriptor open. Claim failures never unlink an
  existing marker and release any acquired lock before returning or propagating
  cancellation.
- Object Workflow recovery uses the opened backup descriptor for marker attach,
  proof, and detach even after backup-to-canonical rename. Marked-publication retry
  uses its opened package descriptor. `RECOVERY_PUBLISH_UNKNOWN` now additionally
  requires proof that the exact locked marker inode is still linked in the exact
  directory inode; marker replacement or disappearance fails as `RECOVERY_FAILED`.
- Marker unlink cleanup is synchronized through the same open directory descriptor.
  No successful recovery marker operation consults a replacement parent tree.
  Fault injection during attach and detach confirms that a foreign replacement
  backup/package and its marker remain untouched, while the original displaced
  marker remains claimable whenever publication was not confirmed.
- Focused unit coverage verifies wrong-identity claim rejection, caller descriptor
  ownership, exact marker-link proof, detach isolation after path replacement, and
  cancellation cleanup followed by immediate retry. Existing rollback, repeated
  retry, service binding, and durability-order tests now inject through the new
  handle-relative seams.

Latest verification: **1605 passed, 27 skipped, 4 deselected**, 67.13 s. Ruff
(`src tests hatch_build.py`), Mypy strict (**212 source files**), and
`git diff --check` pass. Independent read-only audit found no P0/P1 issue in marker
descriptor ownership, cleanup, recovery classification, or cancellation behavior.

The direct marker-name ABA item below now resolves this remaining handle-relative
recovery boundary.

### ABA-safe recovery marker detachment continuation

- Recovery marker detachment no longer performs a check followed by `unlinkat` on
  the shared canonical name. It atomically moves that name, without replacement,
  to a same-directory UUID `detach-tombstone` through the already-open exact
  directory descriptor, then classifies the moved inode against the still-locked
  marker descriptor.
- A raced replacement marker is never deleted or overwritten. If the atomic move
  captured a foreign inode, recovery attempts a no-replace restoration only while
  the canonical slot is empty; otherwise the entry remains preserved under one of
  the two names and detachment fails closed. Regular files, symlinks, other
  non-regular entries, and a raced canonical newcomer all follow that rule.
- Rename errors and cancellation after a visible namespace change are settled from
  inode identity rather than syscall return. The lease records specifically whether
  its exact inode remains at the canonical marker name, propagates the original
  `BaseException`, retains the flock until release, and never closes the
  caller-owned directory descriptor.
- POSIX and macOS do not provide a portable conditional unlink-by-open-inode. The
  exact detached marker therefore remains as an inert regular tombstone instead of
  introducing the same ABA race under a new name. Object Workflow reads only the
  manifest and referenced assets, accepts the tombstone as a plain regular entry,
  and naturally drops it when the next successful save builds a fresh package.
- Deterministic coverage now exercises direct marker-name replacement between proof
  and rename, replacement restoration, an error after a visible rename, cancellation
  after forward rename and after visible restoration, non-regular canonical
  replacement, bounded UUID collision retry, exact lock retention/reclaim, and
  caller descriptor lifetime. Recovery, durability, migration, backup-tombstone,
  and historical-asset integration suites remain green.

Latest verification: **1611 passed, 27 skipped, 4 deselected**, about 60.2 s. Ruff
(`src tests hatch_build.py`), Mypy strict (**212 source files**), focused Ruff format,
and `git diff --check` pass. An independent read-only review found no P0/P1 issue in
the quarantine, restoration, cancellation, or link-state protocol.

The generic marker-cleanup item below now resolves this remaining pathname and
attachment-failure boundary.

### Generic lease cleanup and descriptor ownership continuation

- Generic `detach_marker()` now opens and verifies the lease's exact directory
  inode, delegates marker removal to the same descriptor-relative no-replace
  tombstone protocol, and rechecks the caller-visible directory path before
  reporting success. A marker-name or root-path replacement is preserved and the
  operation fails closed instead of deleting through the replacement namespace.
- `attach_existing()` and `attach_existing_at()` create a provisional lease as
  soon as the new marker inode is known. Any post-lock write, sync, identity, or
  cancellation failure settles that marker through `detach_marker_at()` and then
  releases only the owned marker fd. Cleanup errors never replace the authoritative
  attach exception; the caller-owned `_at` directory fd is never closed. A failure
  before flock authority is acquired leaves a closed, inactive canonical marker
  that can be reclaimed rather than conditionally deleting an unowned name.
- Cached detach results now distinguish a confirmed exact detach from a foreign
  marker race and still require the same live directory fd and expected inode on
  retry. A failed race therefore cannot turn into a successful second call merely
  because the lease's own marker was already quarantined.
- Cancellation while closing the internally owned directory fd after a nominally
  successful attach releases the otherwise-unreturned marker lease before
  propagating the same cancellation. Pre-lock raw-fd ownership is explicitly
  cleared from the provisional object, preventing a later cleanup path from
  closing a newly reused foreign descriptor number.
- `release()` now serializes descriptor ownership per lease. Concurrent UI/worker
  or shutdown releases cannot both detach, unlock, and close the same raw fd, so a
  descriptor number reused after the first close is not closed by a second caller.
- Deterministic coverage injects pathname and marker-name ABA, foreign regular
  markers, original plus secondary cleanup errors, forward and cleanup
  cancellation, pre-lock failure, post-success directory-close cancellation,
  forced fd-number reuse, exact-handle cached retries, and concurrent release.
  It verifies replacement payload/inode preservation, original exception identity,
  flock reclaimability, caller fd lifetime, and single descriptor close ownership.

Latest verification: **1622 passed, 27 skipped, 4 deselected**, about 53.5 s. Ruff
(`src tests hatch_build.py`), Mypy strict (**212 source files**), focused Ruff format,
and `git diff --check` pass. Independent read-only audits found no remaining P0/P1
issue in the generic detach, failed-attach settlement, cancellation, or concurrent
descriptor-ownership paths.

Remaining P2 items are operational rather than current data-loss failures. Exact
detach tombstones are intentionally retained because portable POSIX has no
conditional unlink-by-open-inode; repeated leases on a long-lived directory can
therefore accumulate hidden regular files, and legacy render directories carry
their tombstones through later `copytree` saves. A future collector needs an
explicit safe lifecycle rather than reintroducing name-based deletion. Separately,
the older recursive leased-directory remover still has child/root stat-to-name-op
ABA windows against a writer that ignores the held flock; hardening that remover is
the next isolated safety increment.

### Leased-directory removal quarantine and final audit fixes

- Recursive cleanup now retires the exact root to a recognizable, non-stacking
  UUID `remove-tombstone` name and completes a parent-directory durability barrier
  before deleting contents. Temporary-package, backup, and render-staging
  collectors recognize this retirement suffix. Child directories, regular files,
  and the deferred lease marker are captured with no-replace renames and checked
  against pinned inode identities before deletion. Regular-file descriptors stay
  open through deletion to prevent inode-number reuse from defeating the check.
- Detected foreign entries produce a durable `.nova-removal-conflict` marker and
  are excluded from subsequent cleanup. A visible marker alone is not persistence
  proof: even an existing marker requires a directory barrier. If recording the
  conflict fails, cleanup retires the active marker without deleting it and
  confirms that detach with a directory barrier. Cancellation after visible detach
  does not restore cleanup authority. If both persistence mechanisms fail, the
  failure is surfaced rather than reporting successful cleanup.
- Markerless empty retirements are attached through one continuously pinned
  directory descriptor. Their removal may delete only the lease marker, never
  newly arrived payloads or child directories. Recovered `remove-tombstone`
  candidates retain this empty-only policy even after a process restart. This
  deliberately preserves nonempty partial retirements for inspection rather than
  guessing ownership on a later collection pass.
- Marker deletion and final directory-removal failures can reseed an exact empty
  root for retry. A newcomer observed during reseeding instead enters conflict
  preservation. Root and child descriptor cleanup attempts every owned close and
  retains the original cancellation. The two `try_claim_existing()` early-close
  branches clear descriptor ownership before closing, preventing cancellation from
  closing a reused, unrelated descriptor a second time.
- The final read-only audit identified three P1 issues: late entries after empty
  reseeding, non-durable conflict visibility, and double-close on cancellation.
  All three now have fixes and deterministic regression coverage. The lease test
  module passes **65 tests**, including file/directory newcomers, restart/repeated
  collection, failed conflict creation/sync, cancellation after visible detach,
  simulated loss of a non-durable conflict link, and forced descriptor reuse.
- Developer instructions now use `python -m pytest`, matching CI. The bare
  `pytest` entry point failed collection of two existing test-helper imports in
  this environment; module invocation includes the project directory correctly.

Latest verification: **1646 passed, 27 skipped, 4 deselected**, 64.80 s, using
`.venv/bin/python -m pytest -ra`. Ruff lint across `src tests hatch_build.py`,
Mypy strict (**212 source files**), focused Ruff format, and `git diff --check`
pass. Skips cover unavailable optional color/image dependencies and the sandbox's
loopback restriction; real-model and real-host tests remain deselected.

At this snapshot, the remaining P2 follow-ups were to define an explicit
inspection/recovery lifecycle for
preserved conflict and nonempty retirement directories, and for accumulated
detached lease markers. Final physical deletion under a private UUID name still
assumes cooperating local writers; portable POSIX offers no conditional
unlink/rmdir-by-open-inode operation against a same-user writer that continues
replacing private quarantine names. Whole-tree formatting also reports existing
style differences in 132 files; this increment formats only its two edited Python
files and does not perform an unrelated bulk rewrite.

### Preserved-retirement inspection lifecycle

- Storage maintenance now exposes typed `DirectoryRetirementState`,
  `DirectoryRetirementAction`, and `DirectoryRetirementInspection` models. A
  read-only, no-follow inspection distinguishes automatic retry, empty reseeding,
  durable conflict preservation, markerless nonempty preservation, retired cleanup
  authority, and unsafe paths. The report includes payload and retired-marker
  counts plus an operator-facing explanation.
- `inspect_directory_retirements()` scans only recognizable UUID removal
  retirements in one parent and returns stable name ordering. Ordinary directories
  are ignored. Direct inspection also recognizes a durable conflict marker after a
  retirement was safely restored to its original non-tombstone name.
- Main project saves, Object Workflow temporary/backup collection, and render
  staging collection now log typed state and recommended action when a recognized
  directory is preserved. Retryable and merely young/active candidates do not
  produce a false recovery warning.
- The user recovery guide documents each lifecycle state and requires copying and
  reviewing the complete preserved tree before manual removal. NOVA Layer does not
  automatically merge conflicting save trees because the authoritative artistic
  result cannot be inferred safely.
- Deterministic inspection coverage verifies all lifecycle states, counts, action
  policy, no-follow symlink handling, stable scans, ordinary-directory filtering,
  and restored non-tombstone conflict discovery.

Latest verification: **1654 passed, 27 skipped, 4 deselected**, 63.00 s. Ruff
lint across `src tests hatch_build.py`, Mypy strict (**212 source files**), focused
format verification, and `git diff --check` pass. The eight added tests cover the
new inspection lifecycle; the existing optional dependency and sandbox skips are
unchanged.

The remaining storage P2 at this snapshot was narrower: detached markers inside
otherwise live legacy directories could accumulate until a successful package
rebuild replaced the tree. The continuation below implements their reviewed
lifecycle.

### Validated detached-marker collection

- Completed render directories now collect immediate-child detached lease markers
  after the normal orphan-staging sweep. Collection is limited to render versions
  recorded by the authoritative project manifest and resolved as exact direct
  children of `renders/`; it never recurses or touches render payloads.
- A candidate must have the exact lowercase UUID marker name, be an old regular
  file with one link, contain the schema-1 lease payload (`pid`, creation time, and
  token), and permit a nonblocking exclusive advisory lock. Young, active,
  malformed, hard-linked, linked, or unreadable candidates are preserved and
  counted in a typed `DetachedMarkerCleanupReport`.
- An eligible marker is opened and held, atomically moved without replacement to a
  fresh non-stacking `detach-cleanup-tombstone`, identity-verified through the
  pinned render directory, and ordered by a directory durability barrier before
  unlink. A second barrier confirms deletion. Rename errors are settled from inode
  identity; cancellation after visible capture leaves a recognizable retryable
  name. A barrier failure also leaves that name for the next pass.
- The collector reports removed, active, young, invalid, and failed counts. Normal
  young/active retention is quiet; invalid or failed candidates are logged while
  committed render data remains available. The user recovery guide now describes
  the automatic validation rules.
- Deterministic tests cover valid removal with payload preservation, invalid
  lookalikes, grace-period retention, a still-locked detached marker, retry after
  cancellation following visible capture, retry after a durability failure, and
  ProjectController integration on an authoritative render version.

The portable POSIX boundary remains explicit: final unlink under an unpredictable
private UUID name assumes same-user writers do not discover and replace that name
after capture. The marker descriptor remains open through unlink, and every shared
name operation before that boundary is no-replace and identity checked.

Latest verification: **1659 passed, 27 skipped, 4 deselected**, 64.00 s. Ruff
lint across `src tests hatch_build.py`, Mypy strict (**212 source files**), focused
format verification, and `git diff --check` pass. The optional dependency and
sandbox skips are unchanged.

### External export destination serialization

- Smart Layer renders now hold a fail-fast external-write lease for the exact
  final export directory during staging and publication. Benchmark and Depth/Pose
  exports hold the same kind of lease for their shared manifest through the
  complete read-modify-write operation, so exports from different project
  packages cannot silently overwrite one another's manifest update.
- Benchmark review decisions use the manifest lease as well. An export and a QA
  review therefore cannot race through independent stale manifest snapshots.
- The lease uses the existing hardened persistent sibling-lock implementation:
  same-process ownership and cross-process POSIX `flock` agree on one output
  slot, acquisition never waits, unsafe lock inodes fail closed, and release
  failures remain quarantined rather than reporting false availability.
- Non-Scene render references are validated before the persistent output marker
  is created, retaining the prior contract that an invalid input path does not
  modify the selected destination. Scene OpenEXR retains its format-specific
  source/context validation order.
- Focused tests verify that a busy render destination and a busy Depth/Pose
  manifest fail immediately, leave no partial result, and export normally after
  the owner releases the lease.

Latest verification: **1661 passed, 27 skipped, 4 deselected**, 61.44 s. Ruff
lint across `src tests hatch_build.py`, Mypy strict (**213 source files**), focused
format verification, and `git diff --check` pass. The optional dependency and
sandbox skips are unchanged.

### Durable unreferenced-render retirement

- Render deletion now attaches and synchronizes a canonical
  `.nova-active.lock` before removing the render from the Project model. The
  marker is included in the pre-recovery asset receipt, so a committed manifest
  can never become durably unreferenced without leaving cleanup authority in the
  corresponding render directory.
- Because a save replaces the complete package inode, the pre-save lease is used
  only to publish the marker. After a successful save, deletion releases that old
  descriptor, claims the copied marker in the new canonical package, and removes
  the directory through the hardened leased-directory quarantine path.
- A crash or physical-cleanup failure leaves the copied canonical marker. Project
  maintenance removes an exact canonical `renders/vNNNN` directory only when no
  value in the authoritative manifest references that directory, the marker is
  inactive and claimable, and the normal age policy permits cleanup. Markerless,
  malformed, linked, noncanonical, active, or still-referenced directories remain
  untouched.
- If a failed/uncertain save leaves the render referenced, maintenance detaches
  the stale inactive marker and preserves all payload. An unresolved recovery
  journal still blocks every render deletion decision until the artist restores
  or discards it.
- Deterministic coverage verifies successful leased deletion and namespace
  barriers, cleanup failure retention, marked crash-remainder collection,
  markerless unreferenced preservation, and stale-marker cleanup on a referenced
  render.

The follow-up audit narrowed automatic authority further: directory leases now
support an optional typed `purpose`, render staging writes `render_publish`, and
explicit deletion writes `render_deletion`. Unreferenced-version collection
requires one of those exact purposes plus a valid schema, PID, creation timestamp,
and lowercase UUID token. A regular marker with a missing, malformed, or unrelated
purpose remains preserved even when its advisory lock is available. Purpose-free
callers retain their previous API and cleanup behavior.

Latest verification: **1665 passed, 27 skipped, 4 deselected**, 67.71 s. Ruff
lint across `src tests hatch_build.py`, Mypy strict (**213 source files**), focused
format verification, and `git diff --check` pass. The optional dependency and
sandbox skips are unchanged.

### Recovery publication settlement and choice retention

- Recovery journal publication now captures the exclusive temporary inode before
  `os.replace()` and settles the destination identity afterward. If a filesystem
  or wrapper reports an error after the rename became visible, the exact journal
  is classified as published; controller mutations retain the model and materialized
  assets it references instead of rolling them back underneath a visible recovery
  manifest. A different or absent destination still produces a full rollback.
- Restore now binds the loaded recovery model before attempting the fallible
  package save. If that save fails at any stage, the user's selected recovered
  state remains authoritative in memory and the journal remains available for a
  retry.
- Discard similarly binds the committed package model before unlinking the
  journal. If unlink becomes visible but the parent durability barrier fails, the
  controller cannot resurrect the recovery model on a later save.
- While a recovery journal remains present, ordinary controller saves fail closed
  with an explicit resolution instruction. Restore and Discard use their direct,
  leased store operations, so they remain able to complete the resolution.
- Fault-injection coverage verifies recovery rename visibility followed by an
  error at both store and controller levels, restore-save failure retention and
  stale-save blocking, and discard unlink visibility followed by a failed parent
  barrier. Parallel read-only audits found no other P0/P1 in ordinary mutation
  rollback or Object Workflow rollback/session binding.

Latest verification: **1669 passed, 27 skipped, 4 deselected**, 64.63 s. Ruff
lint across `src tests hatch_build.py`, Mypy strict (**213 source files**), focused
format verification, and `git diff --check` pass. The optional dependency and
sandbox skips are unchanged.

### Object Workflow typed lease authority and pinned rollback

- Object Workflow directory leases now declare one of three schema-validated
  purposes: `object_workflow_save_publish`,
  `object_workflow_recovery_publish`, or
  `object_workflow_backup_deletion`. Canonical publication confirmation accepts
  only the two publication roles; temporary collection accepts only save
  publication; and backup retirement accepts only recovery publication or backup
  deletion.
- Both path-based and descriptor-relative marker claims validate the purpose only
  after acquiring the exact marker inode's advisory lock. Missing, malformed, or
  unrelated purposes fail closed without detaching the marker or modifying its
  payload tree.
- Read-only retirement inspection accepts the same required-purpose filter. A
  recognizable Object Workflow candidate with unauthorized authority is reported
  as `preserved_authority`, rather than being mislabeled as an automatically
  retryable cleanup.
- Failed-save rollback now checks both the canonical slot and backup identity
  through the parent descriptor held by the package lease. Replacing the parent
  pathname and creating a foreign same-named package can no longer suppress the
  rollback decision; recovery detects the parent mismatch, preserves the committed
  backup, and fails closed without touching the foreign namespace.
- Fault-injection coverage includes untyped and cross-subsystem markers, valid
  save/recovery/deletion roles, purpose-aware diagnostics, and a parent-ABA during
  the post-backup durability boundary.

Latest verification: **1683 passed, 27 skipped, 4 deselected**, 66.78 s. Ruff
lint across the repository, Mypy strict (**213 source files**), focused format
verification, and `git diff --check` pass. The optional dependency and sandbox
skips are unchanged.

### Main project-store typed retirement authority

- The primary `.nova` store now gives every persistent directory marker one of
  three schema-validated purposes: `project_save_publish`,
  `project_recovery_publish`, or `project_backup_deletion`. Canonical publication
  accepts only save/recovery roles, temporary collection accepts only save, backup
  recovery accepts only recovery, and backup retirement accepts only recovery or
  deletion authority. Untyped, malformed, active, and cross-subsystem markers are
  preserved without detaching or deleting their tree.
- A reserved `.nova.backup` is no longer passed directly to path-based recursive
  removal. Its manifest and root inode are validated first, a typed marker is made
  durable, and the exact inode is moved without replacement to a UUID backup
  tombstone. Recursive cleanup begins only after the parent namespace barrier;
  failures leave the marker-backed tombstone available to the exact-role collector.
- Before retiring a stale backup, the canonical package is validated, fully
  synchronized when the caller supplied only an incremental/metadata receipt, and
  rechecked against its captured inode. The canonical-to-backup move, failed-save
  rollback, and final temporary-to-canonical publication also require their exact
  captured inode. A late or replacement package is preserved and cannot be adopted
  as this transaction's backup or reported as its successful commit.
- Post-commit backup, recovery-journal, marker, temporary, and tombstone cleanup is
  best-effort for ordinary exceptions. Once the namespace commit is authoritative,
  a maintenance failure is logged instead of returning a false save failure.
- Regression coverage includes authorized and unauthorized purpose sets, active
  foreign markers, invalid stale backups, canonical/backup/final-publication inode
  replacement, late first-save arrivals, exact rollback identity, tombstone
  collection, and post-commit cleanup failures.

Latest verification: **1701 passed, 27 skipped, 4 deselected**, 80.84 s. Ruff
lint across `src tests hatch_build.py`, Mypy strict (**213 source files**), focused
format verification, and `git diff --check` pass. The optional dependency and
sandbox skips are unchanged.

### Main project-store pinned namespace finalization

- Main-store load, save, restore, discard, and orphan collection now keep the
  project parent directory pinned for the complete operation. Candidate identities
  are enumerated through that descriptor, and recovery temporary files are opened
  and removed relative to it, so replacing the visible parent path cannot redirect
  cleanup into a foreign workspace.
- Final save publication pins the new package inode, verifies its typed marker,
  performs the namespace durability barrier, explicitly detaches that exact marker,
  releases the lease, and then verifies the parent/package slot once more. A
  canonical replacement during either marker detach or lease release therefore
  fails closed and retains the backup and recovery journal.
- Backup retirement now settles error-after-visible renames by inode. If a foreign
  backup was moved to the UUID tombstone, it is returned with a no-replace rename
  to the original `.backup` slot before the save error propagates; the authorized
  backup lease never grants deletion authority over the replacement.
- Fault-injection coverage swaps the complete parent during both directory and
  recovery-file cleanup, swaps the canonical package during final detach and
  release, and replaces the backup immediately before both successful and
  error-after-visible tombstone renames. A final read-only adversarial re-audit
  found no remaining P0/P1 on those boundaries.

Latest verification: **1707 passed, 27 skipped, 4 deselected**. Ruff lint across
the repository, Mypy strict (**213 source files**), the focused persistence suite,
and the complete test suite pass. The optional dependency and sandbox skips are
unchanged.

### Descriptor-relative publication and Object Workflow parity

- Both main-store namespace moves (`package -> backup` and
  `temporary -> package`) now use basenames relative to the parent descriptor held
  by the package lease. Replacing the visible parent during either rename can no
  longer redirect the move into a foreign workspace.
- Object Workflow now applies the same pinned-parent cleanup rule: candidates are
  enumerated through the held parent descriptor, their inode identities are passed
  into leased removal, and path-based diagnostics are skipped after a namespace
  mismatch. Its two forward publication renames are descriptor-relative as well.
- Object Workflow final publication opens the published inode through that parent,
  validates the typed marker, detaches the exact marker, releases the lease inside
  the transaction guard, and rechecks the parent/package slot before reporting
  success. A canonical replacement during detach or release is therefore reported
  as an uncertain commit rather than a successful save.
- Object Workflow backup retirement now settles both ordinary and
  error-after-visible tombstone renames by inode. If a replacement backup was
  moved instead of the authorized inode, that exact replacement is returned to the
  reserved backup name without overwriting another entry before the error is
  propagated.
- Directory-lease cancellation coverage now exercises purpose rejection and final
  identity mismatch after descriptor-number reuse. Descriptor ownership is cleared
  before close, preventing an interrupted close path from closing a later,
  unrelated descriptor. Additional tests preserve reseeded foreign entries and
  require conflict-marker namespace changes to cross their durability barrier.
- New adversarial tests cover both parent-relative forward renames, temporary and
  backup-tombstone cleanup after complete parent replacement, final detach/release
  swaps, wrong-inode retirement in normal and visible-error modes, and the lease
  cancellation/reseed boundaries above.

Latest verification: **1722 passed, 27 skipped, 4 deselected**, 82.58 s. Ruff
lint across the repository, Mypy strict (**213 source files**), focused format
verification for the changed persistence files, `git diff --check`, and the
complete test suite pass. The optional dependency and sandbox skips are unchanged.

### Stale-result isolation and recovery-journal ownership

- Segmentation adapters now receive deep snapshots of artist points, skeleton
  guidance, bounding regions, extraction settings, and source/candidate state.
  Asynchronous Object Workflow completion revalidates the bound project,
  generation, source and mask identities before publishing assets. Public
  mutations share one serialized commit boundary, preventing a state change from
  entering between stale validation and commit.
- Recovery failures expose a typed publication state (`none`, namespace
  published, or durability confirmed) rather than a single ambiguous boolean.
  Pre-existing recovery is reported separately from a journal published for the
  current mutation, so callers roll back only when no durable journal owns that
  edit.
- Ordinary controller and headless-host saves publish recovery with an atomic
  no-replace policy. A journal created after the optimistic precheck is preserved,
  the package stays unchanged, and the in-memory mutation is rolled back.
- Restore uses a distinct reuse policy: the linked no-follow recovery inode is
  parsed and compared with the selected recovered project, then that exact inode
  is reused. Changed content fails closed. Successful cleanup removes only the
  transaction-owned/reused inode. Cleanup first atomically claims the canonical
  file under a unique quarantine name; a last-moment replacement is restored, or
  both competing files are preserved when the canonical slot is occupied again.
- Focused persistence, controller, host, stale-result, and SAM coverage passes
  (**193 tests**).

### Nova Studio selection audit and SAM postprocessing

- The historical `/Users/juwon.lee/Desktop/Nova_studio` tree contains 109 design
  documents and four UI images, but no source, model/checkpoint, executable sample,
  dependency manifest, tests, or licence material. No historical code or weights
  were copied. The traceability result is recorded in
  `20260921_NOVA_STUDIO_REUSE_AUDIT.md`.
- Its reusable requirement is already the NOVA Layer contract: depth remains a
  coarse spatial cue, becomes points/bounds for SAM, and cannot become a final
  matte or auto-confirmed object by itself. Confirmed masks then proceed to
  trimap/morphology and optional neural matting.
- Image, video, and Object Workflow SAM 2 builders now enable the pinned upstream
  model's postprocessing by default, retain an explicit opt-out, and record the
  choice as `model_postprocessing` provenance. This restores SAM 2's
  stability-based dynamic multimask fallback and its video small-hole cleanup.
  Representative-footage A/B validation is still required before claiming a
  measured quality gain.
- The concurrent export/preview smoke test no longer contains a circular
  two-second gate dependency that could exhaust its suite timeout under load.

Latest verification: **1746 passed, 27 skipped, 4 deselected**, 79.48 s. Ruff
lint across the repository, Mypy strict (**213 source files**), focused format
verification, and `git diff --check` pass. The optional dependency and sandbox
skips are unchanged.

### Reproducible SAM 2 selection diagnostic

- A new opt-in runner compares model postprocessing OFF and ON on identical
  local source frames, prompts, checkpoint, and device. It writes unique run
  folders containing source/variant masks, a contact sheet, model/source hashes,
  prompt settings, confidence, agreement, area, changed-pixel and timing data.
  Failed partial runs are marked incomplete and never receive a finished report.
- Real MPS execution on the local 720p car clip at frames 0, 60, and 208 found
  identical OFF/ON masks (agreement IoU 1.0 and zero changed pixels in each
  frame). The broad historical car prompt selected 87.1%, 89.7%, and 94.1% of
  those frames. These values are diagnostic, not accuracy or a production-quality
  judgement: there is no independently human-approved ground truth in this tree.
- A sandbox-only MPS availability check returned false, but a host-level MPS
  matrix smoke and the real SAM 2 run succeeded. This does not support the claim
  that SAM is unavailable on this Mac.
- The evidence and next quality experiment are recorded in
  `20260921_NOVA_STUDIO_REUSE_AUDIT.md`. The next experiment should compare
  prompt/depth-guidance variants and candidate selection against reviewed masks,
  rather than add an unvalidated area cutoff.

Latest verification: **1755 passed, 27 skipped, 4 deselected**, 82.79 s. Ruff
lint across the repository, Mypy strict (**214 source files**), focused format
verification, and `git diff --check` pass. Optional dependency and sandbox skips
remain unchanged.

### Multi-candidate diagnostics and coherent depth exclusions

- The legacy SAM image adapter now has a typed, backward-compatible
  multi-candidate result. Runtime order, confidence, score-selected index and
  selection reason are retained; the existing single-result method still uses
  the highest model score and the same persistent mask reference.
- The local postprocessing diagnostic schema is version 2. It writes every
  candidate mask, per-candidate area/score/selection metadata, indexed OFF/ON
  agreement, and a candidate contact sheet. It remains diagnostic-only and does
  not write project state or infer accuracy without human reference data.
- A matched frame-0 MPS comparison showed that the historical positive-only
  prompt selected 87.08% frame coverage, while adding explicit background
  exclusions changed candidate generation/order and selected 66.47%. All three
  OFF/ON candidate pairs were identical. This supports improving prompt quality,
  not an automatic area rule or an accuracy claim.
- Depth-generated negative points now use the exact final padded guidance box
  as their exclusion boundary. They stay outside that box when possible and are
  omitted on impossible edge sides, eliminating a contradictory box/negative
  prompt while preserving manual guidance and coverage caps.
- Benchmark QA wording distinguishes a candidate from an approved benchmark
  reference and no longer presents review approval alone as proof of independent
  ground truth.

Latest verification: **1764 passed, 27 skipped, 4 deselected**. Ruff lint across
the repository, Mypy strict (**214 source files**), focused formatting for the
changed files, `git diff --check`, and the complete test suite pass. The
repository-wide format audit still lists pre-existing files outside this slice;
they were intentionally not rewritten.

### Qualified segmentation references and read-only SAM 2 comparison

- Segmentation reference authorship is now typed as
  `independent_human_authored`, `model_seeded_human_corrected`, or
  `model_seeded_review_only`. Only the first two qualify for official quality
  measurement; approval or visual review alone does not.
- An approved quality reference carries its mask digest, canonical reference
  contract digest, and chained review digest. The canonical contract binds the
  case/media locator and source fingerprint, frame, mask locator and digest,
  normalized points/box, minimum IoU, annotation source, and authorship. The
  permissive visual-review load path cannot be used by `run_benchmark()`.
- `python -m nova_layer.sam2_reference_comparison` is a read-only diagnostic for
  the fixed `manifest`, `positive-only`, `points-only`, and `box-only` prompt
  variants. It retains every SAM candidate and reports model-score selection
  versus a reference-best post-hoc oracle, IoU regret, and all-pairs agreement.
  The oracle is diagnostic only: there is no gate, automatic selection, or
  `.nova`/Project mutation.
- Full preflight completes before output creation, including the strict reference
  contract, source fingerprint/frame/dimensions, binary reference, prompt and
  checkpoint validation, and lexical/resolved `.nova` output exclusion. Unique
  runs snapshot source/reference artifacts and hashes, retain `INCOMPLETE.json`
  on failure, and publish the final report by atomic replacement before removing
  the marker.

No approved, quality-qualified segmentation reference currently exists in the
repository. Consequently this work establishes measurement plumbing only; it
does not produce an accuracy result or support an accuracy claim.

TODO: legacy approved segmentation histories need an explicit append-only
migration and re-approval path before reuse. No in-place upgrade or current
compatibility with the qualified-reference contract is implemented.

Latest verification: **1788 passed, 27 skipped, 4 deselected** in the complete
default suite. Ruff lint across the repository, Mypy strict (**216 source
files**), focused formatting for the eight changed source/test files, CLI help,
and `git diff --check` pass.
