# 2026-11-28 — BiRefNet 매팅 가중치를 ComfyUI(MPS)에서: 품질 동등, 6.7배 빠름

## 연구 질문
NOVA 기본 매팅(BiRefNet HR-2K, ONNX, 맥 CPU 18–19 s/frame)을 ComfyUI 코어 BiRefNet 노드(MPS)로
돌리면 같은 품질을 더 빠르게 얻을 수 있는가? ComfyUI의 입력 차이(1024 고정, ImageNet 정규화 없음)를
가중치 변환으로 보정할 수 있는가?

## 조건
- MacBook Pro 14 M1 Pro 16 GB; Comfy Desktop, ComfyUI 0.46.2, PyTorch 2.12.1, MPS,
  실행 옵션 `--enable-manager --gpu-only` (없으면 CPU fp16로 실행됨).
- 가중치 (모두 MIT, `03_AI/08_BIREFNET_MATTING_LICENSE_RECORD.md`):
  - HR-2K: BiRefNet_HR-matting-epoch_135 (2048 학습) — NOVA ONNX(`birefnet_hr2k_matting_1280.onnx`)의
    이름 있는 initializer 676개에서 복원 (+ ONNX가 하나로 합친 Swin `relative_position_index` 23개 복원).
  - HR 1024: BiRefNet-matting-epoch_100.pth (GitHub release v1, 885,082,437 B,
    SHA-256 a8293f66…85ef6c = 라이선스 기록과 일치). torch 없이 numpy로 읽음(제한 unpickler).
- 변환: `02_Source/tools/convert_birefnet_for_comfyui.py` — ImageNet 정규화를 backbone patch_embed(정확)와
  decoder ipt_blk1–5 conv1(가장자리 1픽셀 근사)에 접어 넣음("normfold"). 비교용 미접힘("raw")도 생성.
  ComfyUI 로드 시 누락 키 12개(`conv_ms_spvn_*`, `gdt_convs_pred_*`)는 학습 전용 보조 헤드로 추론 forward에 미사용.
- 데이터·지표: 이전 항목과 동일(키잉 정답 short_hair 100–121, long_hair 180–203; 경계 ±24 px, 행 45–1030;
  MAE / gross>0.3 / dtSSD). NOVA hair 프리셋 파이프라인 동일, 추론만 ComfyUI(파일 중계로 실행).

## 결과
| 런타임 / 가중치 | short_hair MAE / gross / dtSSD | long_hair MAE / gross / dtSSD | s/frame |
|---|---|---|---|
| ONNX HR-2K @1280, CPU (현재 기본) | **0.0406** / 3.38% / **0.070** | **0.0953** / 4.96% / **0.168** | 18–19 |
| ONNX HR @1024, CPU (11-26 기록) | 0.0401 / 3.15% / 0.077 | 0.1036 / 7.03% / 0.178 | 14 |
| ComfyUI HR-2K @1024 normfold, MPS | 0.0489 / 3.89% / 0.084 | 0.0964 / **4.72%** / 0.169 | **2.7** |
| ComfyUI HR-2K @1024 raw(미접힘) | 0.0553 / 4.73% / 0.093 | 0.1041 / 5.78% / 0.179 | 2.7 |
| ComfyUI HR @1024 normfold, MPS | 0.0410 / **3.09%** / 0.076 | 0.1044 / 7.22% / 0.179 | **2.7** |
| ComfyUI 일반 BiRefNet(Comfy-Org) | 0.0343 / 2.33% / 0.073 | 0.1620 / 20.34% / 0.330 | 2.0 |

- **런타임 동등성**: ComfyUI HR 1024 normfold ≈ ONNX HR 1024 (short 0.0410 vs 0.0401, long 0.1044 vs 0.1036;
  ≤2%). 정규화 접기가 핵심(미접힘은 8–13% 나쁨).
- **해상도 효과**: HR-2K 가중치는 1024에서 short_hair가 20% 나빠짐 — 11-26 기록(HR-2K@1024가 짧은 머리에서
  열세)과 같은 방향. ComfyUI는 1024 고정이라 1280을 쓸 수 없음.
- **속도**: 2.7 s/frame (첫 프레임 4–10 s 로드) — 기본값 대비 **6.7배**.
- 시각 확인: `figures/comfy_hrweights_long_hair_192.jpg` — ComfyUI HR-2K는 기본값과 거의 같은 가닥 분리,
  HR 1024는 가닥 사이를 더 채움.

## 해석과 한계
- 단일 가중치로 두 클립 모두 기본값과 같지는 않음: 긴 머리는 HR-2K, 짧은 머리는 HR 1024가 기본값과 동등.
- 1280 실행은 ComfyUI 코어 설정 파일(`birefnet.json`, image_size 1024)을 고쳐야 하므로 시도하지 않음(사용자 설치본 수정 회피).
- 8-bit 마스크 전송, MPS fp16 연산의 영향은 위 수치에 포함됨.
- 2클립 46프레임. 그린스크린·모션블러 클립 추가 필요.

## 결정
- 기본값은 유지(ONNX HR-2K 1280). 맥에서 빠른 미리보기/반복 작업용으로 ComfyUI 런타임 + HR-2K normfold 권장.
- NOVA ComfyUI 런타임의 모델 자동 선택: matting+hr+normfold 우선(테스트 추가).
- 다음: (1) ComfyUI에서 1280 지원 방법(업스트림 노드 옵션 요청 또는 NOVA 측 커스텀 해상도) 검토,
  (2) 클립별 가중치 선택 대신 HR-2K normfold + NOVA 후처리로 짧은 머리 격차를 줄일 수 있는지.

## 재현
```bash
python 02_Source/tools/convert_birefnet_for_comfyui.py ~/.nova_layer/models/matting/birefnet_hr2k_matting_1280.onnx \
  ~/ComfyUI-Installs/juicefx/ComfyUI/models/background_removal/birefnet_hr2k_matting_normfold.safetensors
python 02_Source/tools/convert_birefnet_for_comfyui.py BiRefNet-matting-epoch_100.pth \
  .../background_removal/birefnet_matting_1024_normfold.safetensors --sha256 a8293f66…
NOVA_BIREFNET_RUNTIME=comfyui NOVA_COMFYUI_BIREFNET_MODEL=birefnet_hr2k_matting_normfold.safetensors \
  python 02_Source/tools/comfyui_matting_benchmark.py render --runtime comfyui ...
```
(본 세션은 맥 localhost 접근 제약으로 `scripts/comfy_bridge.py` 파일 중계 + 브라우저 API 호출로 실행; 그래프 동일.)

## 추가 실험 (같은 날 22:05–22:30): 1280 실행 + 8-bit 디코드 보정

### 1280 실행
ComfyUI 코어는 BiRefNet 입력을 1024로 고정(`comfy/background_removal/birefnet.json`)하지만 네트워크는
크기 무관(Swin 패딩)이다. ComfyUI 코드를 import하지 않는 NOVA 보조 노드 `NovaBiRefNetResolution`
(`02_Source/comfyui_nodes/nova_birefnet_resolution`, 로드된 모델 객체를 얕은 복사 후 `image_size`만 변경)을
`custom_nodes`에 설치하고, NOVA에서 `NOVA_COMFYUI_BIREFNET_SIZE=1280`으로 선택.

### 8-bit 전송 편향 발견
1280 비교 시트에서 ComfyUI 결과의 피사체 내부가 옅은 회색으로 보임. 측정: 내부(정답 >0.99, 40 px 침식) 평균
0.9995, 최솟값 0.992–0.996 (ONNX는 정확히 1.0). 경계 근처(마스크 안쪽 0–60 px)에서 ComfyUI 출력에 255 코드가 0개.
원인: ComfyUI `PreviewImage`가 `(255*x).astype(uint8)`로 **버림** 저장 → 포화된 시그모이드(1 바로 아래)가 254,
모든 값이 평균 −0.5/255 치우침. 보정(`decode_comfyui_mask_8bit`): 코드 v → (v+0.5)/255, 0→0, 254·255→1.

### 결과 (HR-2K normfold, MPS)
| 설정 | short MAE / gross / dtSSD | long MAE / gross / dtSSD | s/frame* |
|---|---|---|---|
| ONNX HR-2K @1280 CPU (기본) | 0.0406 / 3.38% / 0.070 | 0.0953 / 4.96% / 0.168 | 18–19 |
| ComfyUI @1024, v/255 | 0.0489 / 3.89% / 0.084 | 0.0964 / 4.72% / 0.169 | 2.9 |
| ComfyUI @1280, v/255 | 0.0400 / 3.15% / 0.065 | 0.0958 / 5.10% / 0.169 | 4.1 |
| **ComfyUI @1280, 중간값 디코드** | **0.0379 / 3.12% / 0.065** | **0.0950** / 5.08% / 0.169 | 4.1 |

\* 브라우저 중계(이미지 내려받기·업로드·폴링 포함) 평균, 첫 프레임 제외; 중앙값 2.3 s(1024) / 3.3 s(1280).

- 짧은 머리 격차는 해상도 때문이었음이 확인됨(1024 → 1280에서 0.0489 → 0.0400).
- 디코드 보정 후 두 클립 모두 기본값과 같거나 좋음(short −7%, long −0.3%), 깜빡임은 short −7%, long 동일.
  gross는 long에서 +0.12%p(5.08 vs 4.96)로 약간 높음.
- 시각: `figures/comfy_1280_short_hair_110.jpg`, `figures/comfy_1280_long_hair_192.jpg`(보정 전 출력; 내부 회색 확인용).

### 결정
- 맥에서 ComfyUI 런타임 + HR-2K normfold + `NOVA_COMFYUI_BIREFNET_SIZE=1280`을 **빠른 고품질 경로**로 권장
  (기본 ONNX 대비 약 4.5배 빠름, 품질 동등). 기본값 변경은 그린스크린·모션블러 클립 확인 후 결정.
- 크기는 노드 설치 여부에 따라 자동으로 바뀌지 않음(명시적 환경변수; 결과가 조용히 바뀌지 않도록).
- 모델 지문에 크기 포함(`comfyui:<file>@1280`), 메타데이터에 `alpha_decode: truncated_midpoint_v1`.
