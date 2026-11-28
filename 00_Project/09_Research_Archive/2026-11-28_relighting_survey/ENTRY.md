# 2026-11-28 — Beeble 대안: 재조명용 패스(Normal / Albedo) 공개 모델 조사

## 연구 질문
Beeble(SwitchLight)이 제공하는 재조명 패스(normal, albedo 등)를 NOVA에서 합법적으로 얻을 방법은?

## 검토한 경로와 결론
1. **Beeble 리버스 엔지니어링(REA)**: 하지 않음. Beeble EULA가 리버스 엔지니어링·디컴파일·
   구조/알고리즘 탐색을 금지(https://docs.beeble.ai/legal/eula). 결과물의 상업 사용 위험도 큼.
2. **공개 논문**: SwitchLight (Kim et al., CVPR 2024, arXiv 2402.18848) — normal·albedo·roughness·
   reflectivity를 추정하는 inverse rendering 후 신경 재조명. 아이디어 참고는 가능, 가중치 비공개.
3. **Beeble 공식 유료 경로** (2026-11-28 확인):
   - API Build: 선불 USD 크레딧, 최소 충전 $50, 무료 체험 없음. 1080p 영상 30프레임당 $0.30.
     공개 가격은 SwitchX API만; VFX 패스 생성 API 제공 여부 불명. 공개 앱은 "Powered by Beeble" 표기.
   - 클라우드 Creator: 월 $19, 540 크레딧, VFX Pass Generator 포함, API 미포함.
   - 소유자 계정 없음 → 현재 보류. 비교가 필요할 때 클라우드 1개월 사용 검토.
4. **공개 모델 (진행)**.

## 공개 모델 후보 (라이선스 확인 2026-11-28; 상업 사용 전 원문 재확인 필요)
| 모델 | 출력 | 라이선스 | 실행 위치 | 비고 |
|---|---|---|---|---|
| MoGe-2 normal / MoGe-3 (Microsoft) | normal, 깊이, 점군 | 코드 MIT; MoGe-2 normal 가중치 MIT(재배포본 표기), MoGe-3 가중치 카드 확인 필요 | **ComfyUI 코어**(`LoadMoGeModel`/`MoGeInference`/`MoGeRender`), 맥 가능 | 1순위 normal 후보 |
| Marigold V2 (Huawei Bayer Lab, SIGGRAPH Asia 2026) | normal, **선형 RGB albedo**, 깊이 | 가중치 Apache-2.0, 베이스 Qwen-Image-Edit-2509 라이선스 별도 | **ComfyUI 코어**(템플릿), 1024²에 약 17 GB VRAM → **PC 3090** | 1순위 albedo 후보, 맥 16 GB 불가 |
| Lotus | normal/깊이 | 확인 필요 | ComfyUI 코어 | 보조 후보 |
| Careaga & Aksoy, Colorful Intrinsic (TOG 2024) | albedo, 컬러 셰이딩, 잔차 | 학술 전용·특허 출원 | — | 연구 비교용만 |
| DSINE (CVPR 2024) | normal | Imperial College 자체 라이선스(제한) | — | 연구 비교용만 |
| HyDen MoGe-v2 normal (Meta, ICLR 2026) | normal | FAIR 비상업 | — | 제외 |
| DiffusionRenderer / UniRelight (NVIDIA) | G-buffer, 재조명 | 비상업 | — | 제외 |

## 다음 단계
1. 맥: MoGe-3 normal을 ComfyUI 코어 노드로 벤치마크 인물 프레임에 실행, NOVA "VFX Passes / Relight
   Preview"(Base Color + Normal + Alpha)로 확인.
2. PC(3090): Marigold V2 albedo + normal.
3. 정답이 없으므로 평가는 (a) 시각 검토, (b) 프레임 간 안정성(dtSSD류), (c) 재조명 미리보기 품질로.

## 실행 기록 (2026-11-28 저녁, 맥)
- MoGe-3 (`moge_3_vitg_fp16.safetensors`, 2.33 GB, Comfy-Org 재배포)를 Comfy Desktop 템플릿 "기하 추정: MoGe 3"로 설치.
- 첫 실행 실패: `MoGeInference` → `"compute_index_ranges_weights" not implemented for 'Half'`.
  원인: ComfyUI가 MoGe(및 BiRefNet)를 `text_encoder_device()`에 올리는데, 맥(VRAM 상태 SHARED)에서는 이것이
  **CPU**이고 dtype은 fp16 → CPU에서 fp16 antialias 보간 미지원. 같은 원인으로 BiRefNet이 CPU fp16(13.8 s/frame)로 돌았음.
- 해결 후보: ComfyUI 실행 옵션 `--gpu-only`(모델을 MPS에 올림) 또는 `--fp32-text-enc`(CPU fp32, 느림).
  Comfy Desktop 서버 설정 변경이 필요해 소유자 승인 대기.

### 결과 (`--gpu-only` 적용 후, ComfyUI 0.46.2, MPS)
- 설정: MoGe-3 ViT-G fp16, resolution_level 9, refine_steps 3, 입력 1920×1080 전체 프레임, 출력 `normal_opengl`.
- 속도: **80–117 s/frame** (첫 프레임 모델 로드 포함). 실사용에는 느림 → 낮은 해상도·정제 단계 비교 필요.
- short_hair(인물 상반신, 100–105): 얼굴·안경·재킷 주름·손 형태가 분명한 normal. NOVA Lambert 미리보기
  (`app/relighting.py`, base color = 원본 플레이트, alpha = 키 정답)로 좌/우 조명 방향이 자연스럽게 바뀜.
  그림 `figures/moge3_short_hair_100.jpg`, `figures/moge3_relight_short_hair_103.jpg`.
- long_hair(얼굴 클로즈업, 180–185): **실패**. normal이 거의 평평하고 격자 무늬(타일링) 아티팩트가 생기며,
  재조명 미리보기 얼굴에 격자가 그대로 보임. 원인 후보: 화면을 채우는 클로즈업, 키잉 합성 플레이트의
  낮은 대비/헤이즈(`I + (1-a)(crowd - clean_plate)`), 하단 레터박스. 실제 원본 플레이트로 재확인 필요.
  그림 `figures/moge3_relight_long_hair_183.jpg`.
- 프레임 간 평균 법선 각도 변화(피사체 영역, 움직임 보정 없음): short 5.9°, long 3.1°(평평해서 낮음).
  실제 움직임이 섞여 있어 깜빡임의 상한값일 뿐 — 흐름(flow) 보정 지표 필요.
- 한계: albedo가 없어서 base color에 원래 조명이 남아 있음(재조명 효과가 약해 보임) → Marigold V2 albedo(PC) 필요.

### 부수 발견: `--gpu-only`로 ComfyUI BiRefNet이 MPS에서 **약 2.0 s/frame**
- 같은 크롭(short_hair 100–104)으로 재측정: 9.2 s(첫 프레임, 로드 포함), 이후 2.6 / 2.0 / 2.0 / 1.9 s.
  기본 설정(CPU fp16) 13.8 s, NOVA 기본 HR-2K ONNX CPU 18–19 s와 비교해 7–9배 빠름.
- 의미: 일반 가중치는 머리카락에 부적합했지만, **BiRefNet_HR-matting 가중치를 ComfyUI(MPS)에서 돌릴 수 있다면**
  맥 매팅 속도가 크게 개선될 가능성. 단 ComfyUI는 1024 고정·ImageNet 정규화 없음 → 품질 실측 필요.
