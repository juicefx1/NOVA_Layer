# 2026-11-29 — 빠른 움직임 정답 벤치마크(합성): 넓은 경계는 "움직임"이 아니라 "모양 변화"에 필요

## 질문
v2 규칙의 "빠른 움직임 → 48 px 경계"는 정답 클립 1개(날리는 긴 머리)에 기댔다. 블루스크린 없이 빠른 움직임 정답을 만들어 검증.

## 방법 (`02_Source/tools/build_motion_benchmark.py`)
키를 딴 피사체(알파 a, 프리멀티 전경 P = I − (1−a)C)를 비스크린 플레이트 위에서 수평으로 0/8/24/48 px/프레임 이동,
셔터 0.5프레임을 16개 하위 위치로 나눠 평균(모션 블러): alpha_t = mean(shift(a)), comp = mean(shift(P)) + (1−alpha_t)·BG.
alpha_t(블러 포함)가 정확한 정답. 입력 마스크 = alpha_t > 0.5. 소스: flyaway(잔머리 여성), man(남성 짧은 머리), 각 12프레임.
비교: default 8 px / 48 px(motion 프리셋 엔진 설정) × 시간 평활 없음/standard. ComfyUI parity 경로.

## 결과 (경계 MAE)
| 속도 px/f | flyaway 8 px | flyaway 48 px | man 8 px | man 48 px |
|---|---|---|---|---|
| 0 | **0.0825** | 0.1317 | **0.0606** | 0.1222 |
| 8 | **0.0895** | 0.1563 | **0.0625** | 0.1255 |
| 24 | **0.0997** | 0.1912 | **0.0689** | 0.1368 |
| 48 | **0.1008** | 0.1972 | **0.0784** | 0.1568 |
평활 standard: MAE 동일, dtSSD 0–1% 낮음. dtSSD는 대체로 8 px가 낮음(예외: 8 px/f에서 48 px가 낮음).
→ **강체 이동 + 모션 블러에서는 모든 속도에서 8 px가 약 절반의 오차.**

## 판별 신호: 모양 변화
연속 프레임 마스크를 중심 정렬한 뒤의 1 − IoU(`deformation`, 연속 프레임 쌍만):
long_hair 0.059 (SAM 마스크 기준 별도 계산 0.067), 그 외 실제 클립 0.002–0.010, 합성 클립 0.011–0.027(정지 man은 슬레이트 줄 잡음).
중심 이동(shift)은 합성 고속 클립에서 0.058–0.070으로 long_hair(0.018)보다 커서 판별 신호가 될 수 없음.
간격 있는 프레임 쌍을 포함하면 값이 부풀어(messy 0.040) 오판 → `analyze_shot(frame_numbers=...)`로 연속 쌍만 사용.

## 결정: shot_rules_v3
- 모양 변화 ≥ 0.035 → 48 px + 평활 standard + bilinear; 그 외 → 8 px(빠른 강체 이동 포함), 이동 시 평활 standard.
- in-sample: 실제 7 + 합성 8 = 15개 정답 테스트 모두에서 더 나은 경계 영역을 선택.
- 한계: 모양 변화 양성 사례는 실제 1개(long_hair)뿐; 합성은 강체 이동만 재현(머리카락 날림 없음). Motion 프리셋(48 px)도
  강체 모션 블러에는 손해라는 근거 → 프리셋 변경은 사용자 결정 대기.

## 후속 결정 (2026-11-29 08:35, "다음 할 수 있는 것 진행" — 제안한 기본안으로 진행)
- Motion 프리셋: 48 → 8 px (+ 평활 standard 유지). 새 프리셋 `flying_hair`: 48 px + 평활 standard (+ HR이면 edge colour).
- Screen 48 px, Hair 8 px 유지. 기존 레시피는 바뀌지 않음. 벤치마크 도구 `--preset`에 flying_hair 추가.


## Addendum: real-motion candidate rejected (yukjo RGBA)

- Candidate: `04_Assets/yukjo_composite/LIE_112_046_0020_foreground_RGBA_ProRes4444.mov`
  (1280x720, yuva444p12le, 209 frames).
- Contact sheet check: the alpha comes from an AI-generated composite, not a key or roto. The subject
  is a car (rigid) with a person behind the glass; blurred passers-by in front are also in the alpha.
- Decision: not usable as ground truth (no hair, no non-rigid silhouette, alpha not trustworthy).
  A real positive case for "deformation" still needs a final matte from a past show (roto or key).
