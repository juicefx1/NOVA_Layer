# 2026-11-28 — ComfyUI를 추론 런타임으로: BiRefNet 매팅과 SAM 3.1 트래킹

상세 기술 기록: `00_Project/01_Implementation/20261128_COMFYUI_RUNTIME.md`
사용 안내: `05_Documents/User/COMFYUI_INTEGRATION.md`, `05_Documents/User/PC_COMFYUI_SERVER.md`

## 연구 질문
1. ComfyUI(코어 노드만, 별도 프로세스·HTTP)로 NOVA의 분리 파이프라인 일부를 옮기면 품질·속도가 어떤가?
2. SAM 3.1 비디오 트래킹이 NOVA 기본 SAM 2.1보다 선택 마스크와 **최종 알파**를 개선하는가?

## 조건
- 하드웨어: MacBook Pro 14 (M1 Pro, 16 GB 통합 메모리)
- ComfyUI Desktop, ComfyUI 0.46.2 (인스턴스 표기 v0.46.4), PyTorch 2.12.1, Python 3.13, 장치 MPS
  (VRAM 상태 SHARED)
- NOVA Layer: 브랜치 `sync/2026-11-worktree-history`, 기준 커밋 `d351404` + 미커밋 변경
  (ComfyUI 어댑터; 파일 목록은 상세 기록 참조). NOVA venv: Python 3.12, SAM 2 MPS, onnxruntime CPU.
- 모델:
  - `birefnet.safetensors` (Comfy-Org 재배포, 423.9 MB, BiRefNet Swin-L 일반 배경 제거, MIT 원본)
  - `sam3.1_multiplex_fp16.safetensors` (Comfy-Org 재배포, 1.63 GB, 원본 Meta SAM 3.1 — Meta 라이선스)
  - 기준: `birefnet_hr2k_matting_1280.onnx` (BiRefNet_HR-matting, MIT), `sam2.1_hiera_tiny.pt` (Apache-2.0)
- 데이터: 키잉 정답 벤치마크 `06_Test/benchmarks/short_hair` (100–121), `long_hair` (180–203).
  정답 = 그린스크린 키 알파를 LIE_103 군중 플레이트 위에 합성 (`20261126_RESEARCH_PRIOR_FUSION.md`).
  채점 영역: 마스크 경계 ±24 px, 행 45–1030 (번인 슬레이트 제외).

## 방법
- ComfyUI 접근: 작업 환경에서 맥 localhost에 직접 접근할 수 없어서, NOVA 파이프라인이 업로드할 크롭을
  그대로 파일로 만들고 맥의 내장 브라우저에서 동일한 코어 노드 그래프를 ComfyUI API에 보낸 뒤 결과를
  NOVA 엔진에 재주입(replay). 그래프·노드는 NOVA HTTP 클라이언트와 동일, 전송 경로만 다름.
- BiRefNet: hair 프리셋(엣지 48 px, 엣지 색 추정) 동일, 추론만 ComfyUI `RemoveBackground`(1024).
- 트래킹: 첫 프레임 마스크에서 정방향 추적. SAM 3.1은 `SAM3_VideoTrack`(initial_mask) → 7프레임 청크
  (seed+6, 이전 청크 마지막 마스크로 재시작). SAM 2.1은 NOVA `Sam2VideoPropagationCapability`.
- 최종 알파: 각 트래커 마스크 → NOVA 기본 매팅(HR-2K ONNX, hair 프리셋)으로 렌더 → 정답과 비교.

## 지표
- 매트: 경계 대역 MAE, gross(|오차|>0.3 비율), dtSSD(프레임 간 변화의 정답 대비 RMS; 깜빡임).
- 마스크: IoU(정답 알파>0.5 대비), 경계 대역 불일치율.

## 결과

### A. ComfyUI BiRefNet (일반 가중치) vs 기본 HR-2K
| | short_hair MAE / gross / dtSSD | long_hair MAE / gross / dtSSD |
|---|---|---|
| HR-2K 1280 ONNX (기본) | 0.0406 / 3.38% / 0.070 | **0.0953 / 4.96% / 0.168** |
| ComfyUI BiRefNet 1024 | **0.0343 / 2.33%** / 0.073 | 0.1620 / 20.34% / 0.330 |
- 속도 13.8 s/frame: ComfyUI가 이 노드를 "text encoder device"(맥 SHARED → **CPU fp16**)에서 실행.
- 그림: `figures/comfy_vs_hr2k_long_hair_192.jpg` (가닥 소실, 덩어리 마스크), `figures/comfy_vs_hr2k_short_hair_110.jpg`

### B. SAM 3.1 단일 패스 한계
- initial_mask만 주면 0–6프레임 IoU 0.97–0.99, **7프레임째부터 빈 마스크** (두 클립 모두; 7 = num_maskmem).
  → 기본 청크 7로 설정.

### C. 선택 마스크 (IoU vs 정답)
| | short_hair (21 f) | long_hair (23 f) |
|---|---|---|
| SAM 2.1 Tiny | 0.981 (min 0.978) | 0.947 (min 0.901) |
| SAM 3.1 청크 7 | **0.990** (min 0.986) | **0.950** (min 0.903) |
| 경계 대역 불일치 | 4.7% → 2.6% | 12.1% → 11.3% |
| s/frame (MPS) | 1.6 → 4.4 | 0.8 → 4.4 |
SAM 3.1 우세 프레임: 21/21, 19/23. 그림: `figures/sam3_chunk7_long_hair_196.jpg`

### D. 최종 알파 (HR-2K, 트래커 마스크 입력)
| 마스크 | short_hair (101–121) | long_hair (181–203) |
|---|---|---|
| 벤치마크 대체 마스크(≈이상적) | 0.0405 / 3.35% / 0.0698 | 0.0957 / 5.01% / 0.1688 |
| SAM 2.1 Tiny | 0.0404 / 3.32% / 0.0653 | 0.1042 / 6.88% / **0.1767** |
| SAM 3.1 청크 7 | **0.0400 / 3.30% / 0.0599** | **0.1013 / 6.18%** / 0.1806 |
- 청크 재시작 프레임의 dtSSD: 0.047 vs 기타 0.062 (short), 0.184 vs 0.180 (long) → 재시작 페널티 없음.
- 매팅 19 s/frame(CPU) 대비 SAM 3.1 추가 시간 ≈3 s/frame(+15%).

## 해석과 한계
- 세그멘테이션용 BiRefNet 가중치는 머리카락 매팅을 대체할 수 없음(가닥 소실). 짧은 머리에서 점수가
  좋은 것은 경계가 단단한 대상에 유리한 지표 특성 때문으로 보임 — 지표 단독으로 판단하지 않음.
- SAM 3.1의 이득은 선택 마스크에서 분명하고 최종 알파에서는 작음(긴 머리 MAE −2.8%, gross −0.7%p).
  긴 머리에서 트래커 손실(0.101 vs 이상적 0.096)이 여전히 큼 → 트래커 개선의 여지.
- 비교 대상 SAM 2.1은 Tiny. Small 비교는 진행 중(`run_sam2_small_compare.sh`).
- 2개 클립(44프레임)만 사용. 일반화에는 더 많은 정답 클립 필요.
- SAM 3.1의 7프레임 한계 원인은 ComfyUI 이식 코드로 추정, 미확인(CUDA에서 재확인 예정).

## 결정
- 매팅 기본값 유지(HR-2K ONNX). ComfyUI BiRefNet은 옵트인, 머리카락 비권장.
- `NOVA_TRACKER=comfyui_sam3`은 옵트인, 머리카락 샷 권장. SAM 2.1 기본 유지.

## 재현 명령
```bash
cd 02_Source && source .venv/bin/activate
python tools/comfyui_matting_benchmark.py probe
bash "../Claude outputs/run_sam2_compare.sh"          # SAM 2.1 트래킹 (logs/sam2_compare.log)
bash "../Claude outputs/run_tracker_matting_compare.sh" # 최종 알파 비교 (logs/tracker_matting_compare.log)
```
SAM 3.1/BiRefNet ComfyUI 실행은 `tools/comfyui_matting_benchmark.py track|render`(HTTP 직접) 또는
본 세션의 파일 중계 방식(`scripts/comfy_bridge.py`, `scripts/sam3_score.py`).

## 원자료
- `logs/`: sam2_compare.log, tracker_matting_compare.log, (예정) sam2_small_compare.log
- `figures/`: 비교 이미지 3장
- `scripts/`: comfy_bridge.py(크롭 캡처/재주입), sam3_score.py, 셸 스크립트
- 렌더 결과(git 제외): `06_Test/benchmarks/*/{comfy_birefnet,sam2_masks,sam3_chunk7_masks,hr2k_from_*}`
