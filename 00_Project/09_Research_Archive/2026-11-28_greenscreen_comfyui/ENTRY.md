# 2026-11-28 — 그린스크린 클립: ComfyUI HR-2K 1280 vs 기본 ONNX

## 질문
머리카락 벤치마크에서 기본값과 동등했던 ComfyUI 경로(HR-2K normfold, 1280, 8-bit 중간값 디코드, MPS)가
그린스크린(블루/그린스크린 프리셋, 가장자리 색 추정 켬)에서도 기본 ONNX와 같은 결과를 내는가?

## 조건
- 클립(사용자 제공, 04_Assets): fighter `usWMdG2AkDQ_ff9af0.mp4` 1280×590 빠른 동작, 90–119;
  presenter `zpyzV4xgjYY_cf1560.mp4` 1080p 회색 머리, 100–129. 마스크: 11-26 SAM 2.1 마스크(동일 입력).
- 프리셋 `screen`(HR, edge region 48 px, 가장자리 색 추정 켬), `birefnet_crop_matting_v3`.
- ComfyUI 경로는 **NOVA 런타임이 맥에서 ComfyUI HTTP API에 직접 연결**(파일 중계 아님):
  `NOVA_BIREFNET_RUNTIME=comfyui NOVA_COMFYUI_BIREFNET_SIZE=1280`, 지문 `comfyui:birefnet_hr2k_matting_normfold.safetensors@1280`, 장치 mps.
- 정답 매트 없음 → (1) 두 결과의 경계 대역(SAM 마스크 ±24 px) 차이, (2) 참조 없는 깜빡임
  (`nova_layer.temporal_stability --flow farneback`, 처리와 독립된 광류), (3) 회색 배경 합성 육안 비교.

## 결과
| 클립 | 경계 대역 평균 차이 | 차이>0.3 | 깜빡임 ONNX → ComfyUI | 강한 변화 | s/frame ONNX → ComfyUI |
|---|---|---|---|---|---|
| fighter | 0.0025 | 0.00% | 0.0166 → 0.0175 (+5%) | 3.53% → 4.12% | 19.4 → **4.2** |
| presenter | 0.0015 | 0.00% | 0.0133 → 0.0144 (+8%) | 1.63% → 2.10% | 19.8 → **5.1** |

(s/frame는 NOVA 전체 처리: 트라이맵·후처리·가장자리 색 추정 포함, 첫 프레임 제외)

- 육안: `figures/greenscreen_fighter_100.jpg`, `figures/greenscreen_presenter_102.jpg` — 합성 결과 구별 불가,
  차이(×10)는 가장자리 1–2 px 테두리에만 있음. 녹색 번짐·구멍 차이 없음.
- 깜빡임은 두 클립 모두 ComfyUI가 5–8% 높음(일관됨). 머리카락 벤치마크(정답 기준 dtSSD)에서는 short 0.065 vs 0.070,
  long 0.169 vs 0.168로 차이가 없었음 → 그린스크린의 날카로운 경계에서만 드러나는 작은 차이.
  가설: 8-bit 마스크 전송의 양자화(±0.5/255)와 MPS fp16. 미검증.

## 결정
- ComfyUI 1280 경로는 그린스크린에서도 기본값과 사실상 같은 매트를 4–5배 빠르게 낸다 → 맥 빠른 고품질 경로 권장 유지.
- 깜빡임 +5–8% 때문에 기본값 교체는 보류. 다음: 마스크를 16-bit로 받는 보조 노드(8-bit 전송 제거)로 깜빡임 차이가
  사라지는지 확인 → 사라지면 맥 기본 후보.

## 후속 실험 (23:20–00:20): 깜빡임 +5–8%의 원인

### 가설 1: 8-bit 마스크 전송 → 기각
NOVA 노드 `NovaMaskPNG16`(MASK → 반올림 16-bit PNG, base64로 history에 반환; ComfyUI import 없음) 추가.
**같은 추론**에서 8-bit(PreviewImage)와 16-bit를 동시에 받아 비교(파일 중계, screen 프리셋 동일 크롭).
| | fighter 깜빡임 | presenter 깜빡임 |
|---|---|---|
| ONNX 기본 | 0.0166 | 0.0133 |
| ComfyUI 직접 렌더(8-bit) | 0.0175 | 0.0144 |
| 중계 8-bit (직접 렌더와 동일 → 중계 검증) | 0.0175 | 0.0144 |
| 중계 16-bit | 0.0176 | 0.0144 |
→ 전송 깊이는 원인이 아님.

### 가설 2: fp16 → 가능성 낮음(직접 검증은 못 함)
ComfyUI BiRefNet은 가중치를 fp16으로 저장하지만 `manual_cast`가 입력(fp32) dtype으로 캐스팅해 계산.
`--fp32-text-enc` 재시작 실험은 설정 변경 권한이 거부되어 수행하지 않음.

### 가설 3: 리샘플링 → 확인
ComfyUI `encode_image`: 입력을 bicubic+antialias로 size×size 축소, 출력 **logit을 bicubic으로** 원래 크기로
확대한 뒤 sigmoid. NOVA ONNX: PIL bilinear 축소, sigmoid 후 PIL bilinear 확대.
시험: NOVA가 크롭을 미리 1280×1280 bilinear로 줄여 보냄(ComfyUI는 크기가 같으면 리사이즈 생략), 1280 마스크를
16-bit로 받아 ONNX와 같은 코드로 bilinear 확대.
| | fighter 깜빡임 / 강한 변화 | presenter 깜빡임 / 강한 변화 | ONNX와 경계 차이 f / p |
|---|---|---|---|
| ONNX 기본 | 0.0166 / 3.53% | 0.0133 / 1.63% | — |
| ComfyUI 리샘플링 | 0.0175 / 4.12% | 0.0144 / 2.10% | 0.0025 / 0.0015 |
| **NOVA 리샘플링 + 16-bit** | **0.0167 / 3.55%** | **0.0134 / 1.72%** | **0.0004 / 0.0007** |

정답 벤치마크(머리카락, MAE / gross / dtSSD):
| | short | long |
|---|---|---|
| ONNX 기본 | 0.0406 / 3.38% / 0.0701 | 0.0953 / 4.96% / 0.1677 |
| ComfyUI 리샘플링(+8-bit 보정) | 0.0379 / 3.12% / 0.0650 | 0.0950 / 5.08% / 0.1689 |
| NOVA 리샘플링 + 16-bit | 0.0407 / 3.40% / 0.0703 | 0.0957 / 5.02% / 0.1685 |

### 해석
- 깜빡임 차이는 리샘플링 때문. NOVA 리샘플링 + 16-bit는 ONNX 기본을 사실상 재현(런타임 동등성 확보).
- 부수 발견: ComfyUI식 리샘플링(bicubic, logit 확대)은 짧은 머리 정답 MAE를 7% 줄이고 정답 기준 dtSSD도
  낮추지만, 참조 없는 깜빡임(Farneback)은 5–8% 늘림. 두 지표가 엇갈림 → ONNX 경로에 bicubic/logit 확대를
  알고리즘 옵션으로 넣어 별도 실험할 가치 있음(제공자 버전 올림 필요).
- 속도: 중계 기준 4.4 s/frame(1280 이미지 업로드 포함).

### 결정
- NOVA: `NOVA_COMFYUI_MASK_BITS=16`, `NOVA_COMFYUI_BIREFNET_RESAMPLE=nova` 추가(테스트 4개).
  권장 "parity" 프로필 = SIZE 1280 + MASK_BITS 16 + RESAMPLE nova + HR-2K normfold.
- 실제 NOVA 경로 종단 확인: `scripts/run_comfyui_parity_check.sh`(사용자 실행 대기).

### 종단 확인 (2026-11-29 00:10, 사용자 맥 터미널, `scripts/run_comfyui_parity_check.sh`)
NOVA의 실제 ComfyUI 백엔드(parity 프로필: 1280, 16-bit, NOVA 리샘플링)로 두 클립 렌더.
- 파일 중계 결과와 픽셀 차이 최대 0 (fighter) / 1 코드값 (presenter) → 중계 측정이 실제 경로를 대표함.
- 깜빡임 0.0167 / 0.0134 (ONNX 0.0166 / 0.0133), ONNX와 경계 차이 0.0004 / 0.0007.
- 속도(NOVA 전체 처리, 첫 프레임 제외): **4.8 / 5.5 s/frame** (ONNX 19.4 / 19.8) → 4.0배 / 3.6배.
결론: parity 프로필은 맥에서 기본 ONNX와 같은 결과를 약 4배 빠르게 낸다.
