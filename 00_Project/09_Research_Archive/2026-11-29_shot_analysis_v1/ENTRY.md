# 2026-11-29 — 샷 분석 + 설정 추천 v1 (오케스트레이션 첫 단계)

## 목적
장면에 따라 유리한 옵션을 고르는 오케스트레이션의 첫 구현: 측정 → 규칙 → 이유와 함께 추천 → 아티스트가 적용.

## 구현
- 레시피 항목 `matting_input_resample` (bilinear | bicubic, Schema 1.7→1.8, 마이그레이션, 지문에서 기본값 생략,
  스냅샷 수용 버전 1.8 추가). ONNX와 ComfyUI parity 경로 모두 적용, 렌더 진단에 `input_resample` 기록.
- `app/shot_analysis.py`: 특징 — 스크린 색 비율(피사체 둘레 15–80 px), 경계 고주파 에너지 비(edge_detail),
  크롭/모델 배율, 연속 프레임 마스크 중심 이동·IoU. 규칙 `shot_rules_v1`.
- UI: Matte Edge Settings에 Input resize, Analyze shot, Apply recommendations.

## 검증 (in-sample, `logs/shot_eval.log`)
| 클립 | 측정된 최선(입력 리사이즈) | 추천 |
|---|---|---|
| short_hair | bicubic (−5%) | hair + bicubic ✓ |
| long_hair | 동일 | motion + bilinear (동률) |
| kb 합성 5개 | bicubic ≤ bilinear (MAE) | hair/default + bicubic ✓ |
| fighter, presenter (그린) | bilinear (bicubic 깜빡임 +2–5%) | screen + bilinear ✓ |
| kb 원본 플레이트 5개 | (스크린) | screen + bilinear |
- 스크린 판정: 실제 스크린 0.40–1.00, 합성 배경의 푸른 하늘 0.33–0.34 → 기준 0.38, 0.30–0.45는 borderline 표시.
  색 기준값을 바꿔도 분리되지 않음(`scripts/screen_thr.py`).

## 한계
- 기준값을 같은 9개 클립으로 정함(별도 검증 세트 없음) → 새 클립으로 검증 필요.
- 정답으로 직접 검증한 것은 Input resize 선택뿐. 프리셋 추천(특히 longback의 default, long_hair의 motion)은
  기존 시험 결과에 기댄 것이고 이 벤치마크들로는 아직 검증 안 함.
- 다음: 프리셋별 정답 점수 측정, 새 샷으로 held-out 검증, SAM 3.1 트래커/런타임 추천 추가, NOVA Comp와 공유.
