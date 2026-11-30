# NOVA Layer 연구 아카이브 (Research Archive)

KAIST 박사 논문을 위한 연구 기록 백업입니다. 실험마다 **질문 → 조건 → 방법 → 결과(수치·그림) → 판단 →
재현 방법**을 한 폴더에 남기고, 원본 로그와 작은 결과 파일(JSON, 비교 이미지)을 함께 보관합니다.

Purpose: a complete, citable record of NOVA Layer research for a PhD thesis (KAIST). Every
experiment gets one dated folder with an `ENTRY.md` (question, setup, method, results,
decision, reproduction) plus raw logs and small artefacts.

## 규칙 (Claude/다른 도구 포함, 모든 세션 공통)

1. 실험·측정·설계 결정이 있으면 같은 날 `YYYY-MM-DD_<주제>/ENTRY.md`를 만든다 (템플릿: `_TEMPLATE.md`).
2. 수치는 원본 로그에서 그대로 옮기고, 로그 파일을 `logs/`에 같이 둔다. 작은 그림은 `figures/`.
3. 음성 결과(안 된 것, 기각한 방법)도 반드시 남긴다. 이전 결론이 뒤집히면 새 항목에서 명시한다.
4. 하드웨어·소프트웨어 버전, git 커밋, 모델 파일명/해시, 데이터 프레임 범위를 적는다.
5. **올리지 않는 것**: 모델 가중치, 원본 플레이트(LIE/GIFT 등 사내 소스, 배포 금지), API 키.
   비교 이미지는 논문 사용 전 소스 사용 허가를 확인한다.
6. 상세 기술 기록은 기존대로 `00_Project/01_Implementation/` trial record에 쓰고, 여기서는 연구 관점
   요약과 원자료를 보관하며 서로 링크한다.

## 백업 위치

- 이 폴더(git 추적) → GitHub `juicefx1/NOVA_Layer` 푸시 시 원격 백업.
- claude.ai 프로젝트 "NOVA_Layer"의 `claude/research_log.md` (요약 사본, 기기와 무관하게 열람).
- 대용량 결과(렌더 시퀀스)는 git 제외(`06_Test/benchmarks/*`); 외장 SSD에 별도 보관 권장.

## 색인 (Index)

| 날짜 | 항목 | 핵심 결과 |
|---|---|---|
| 2026-07 ~ 2026-11-27 | 이전 기록: `00_Project/01_Implementation/*.md`, `HANDOFF.md` §4–§7 | BiRefNet HR-2K 기본값, 트라이맵, 시간 스무딩, 연구용 prior 융합 등 |
| 2026-11-28 | [ComfyUI 추론 런타임과 SAM 3.1 트래킹](2026-11-28_comfyui_runtime/ENTRY.md) | ComfyUI BiRefNet은 머리카락 부적합; SAM 3.1(7프레임 청크)이 SAM 2.1 Tiny보다 마스크·최종 알파 모두 소폭 우수 |
| 2026-11-28 | [윈도우 실패 원인과 플랫폼 결정](2026-11-28_windows_persistence/ENTRY.md) | 저장 계층이 POSIX 전용 → 테스트 실패 14→687 재현; PC는 ComfyUI 서버로 |
| 2026-11-28 | [Beeble·재조명 패스 조사](2026-11-28_relighting_survey/ENTRY.md) | 리버스 엔지니어링 불가(EULA); MoGe-3 normal은 인물 상반신 양호·클로즈업 실패, 80–117 s/frame; `--gpu-only`로 ComfyUI BiRefNet 2 s/frame |
| 2026-11-28 | [BiRefNet 매팅 가중치를 ComfyUI(MPS)에서](2026-11-28_birefnet_matting_in_comfyui/ENTRY.md) | 정규화 접기 변환으로 ONNX와 ≤2% 동등; HR-2K@1024는 긴 머리 기본값과 동등(0.0964 vs 0.0953), 2.7 s/frame(6.7배). 추가: 보조 노드로 1280 + 8-bit 버림 보정 → short 0.0379 / long 0.0950(기본 0.0406/0.0953), 4.1 s/frame |
| 2026-11-28 | [그린스크린: ComfyUI HR-2K 1280 vs 기본 ONNX](2026-11-28_greenscreen_comfyui/ENTRY.md) | 매트 사실상 동일(경계 차이 0.002), 4–5배 빠름, 깜빡임 +5–8% → 원인은 리샘플링(8-bit 아님); NOVA 리샘플링+16-bit로 ONNX 재현(깜빡임 0.0167/0.0134 vs 0.0166/0.0133) |
| 2026-11-29 | [BiRefNet 입·출력 리샘플링](2026-11-29_birefnet_resampling/ENTRY.md) | 짧은 머리 이득은 입력 bicubic에서(MAE −5%), 출력 확대는 무관; 그린스크린 깜빡임 +2–5% → 장면별 선택 후보 |
| 2026-11-29 | [04_Assets로 정답 벤치마크 5개 추가](2026-11-29_keyed_benchmarks_from_assets/ENTRY.md) | 키+재합성 도구; bicubic 입력이 7개 중 6개에서 MAE 소폭 개선; spill 영역은 정답 신뢰 낮음 |
| 2026-11-29 | [샷 분석 + 설정 추천 v1](2026-11-29_shot_analysis_v1/ENTRY.md) | 레시피 Input resize(Schema 1.8) + Analyze shot; 입력 리사이즈 추천이 9개 클립 측정과 일치(in-sample) |
| 2026-11-29 | [프리셋 검증 → shot_rules_v2](2026-11-29_preset_validation/ENTRY.md) | 48 px 영역은 빠른 긴 머리에만 유리; v2 규칙이 클립별 최선과 거의 같음(0.0559 vs 0.0558), hair 프리셋 대비 −24% (in-sample) |
| 2026-11-29 | [빠른 움직임 합성 정답 → shot_rules_v3](2026-11-29_motion_benchmarks/ENTRY.md) | 강체 이동+블러는 모든 속도에서 8 px가 약 절반 오차; 넓은 경계는 모양 변화(날리는 머리)에만 — 15개 정답 테스트 모두 맞춤(in-sample) |
| 2026-11-29 | [키 정답 유효성 보정](2026-11-29_keyed_benchmark_validity/ENTRY.md) | 차창 테두리 채점 제외(green 오차 0.084→0.057, 순위 불변); longback "spill" 진단 철회(실제는 배경 유사물체 누출) |
| 2026-11-29 | [첫 held-out 검증: 바람 머리 → 규칙 v4](2026-11-29_heldout_windhair/ENTRY.md) | 사전 등록 예측(v3: 48 px) 실패 — 8 px 0.0836 vs 48 px 0.1142; **정정: 같은 샷의 다른 구간 + 이상적 마스크 편향 → v4는 잠정** |
| 2026-11-29 | [셔터 비율 측정 1차](2026-11-29_shutter_estimation/ENTRY.md) | 블러 폭이 속도에 비례(합성: 셔터 0.50/0.43 vs 실제 0.5); 한 샷 안에서는 경계 고유 부드러움 때문에 아직 추정 불가 |
| 2026-11-29 | [물리 모션 블러 알파](2026-11-29_physical_motion_blur_alpha/ENTRY.md) | 셔터×이동으로 경계 알파 계산: 48 px/f에서 깜빡임 −11~14%, 정확도 −2%; 실제 파이터 클립 강한 변화 −10%; 제품 반영 보류 |
| 2026-11-29 | [비행 공 요소 프로토타입](2026-11-29_flying_ball_prototype/ENTRY.md) | 레퍼런스 없이 물리 계산(크기·궤적·셔터 블러·회전): 145 km/h는 투명도 12–28% 줄, 60 km/h는 43–56%; 조명 어두움 등 과제 |
| 2026-11-29 | [실제와 비슷한 마스크로 재검증 → v5](2026-11-29_model_mask_validation/ENTRY.md) | 모델 마스크(IoU 0.95–0.98)에서 긴 머리 2클립 48 px 승, 짧은 머리 8 px 승 → v4 철회, 모양 변화 규칙 복원(평균 0.0796 vs 최선 0.0791 vs 항상 8 px 0.0880) |
| 2026-11-29 | [코어+헤어 매트 결합 · 컬러 알파 판정](2026-11-29_core_fringe_fusion/ENTRY.md) | 영역 분할(8 px 코어 + 48 px 바깥)·max·컬러 알파 선택 모두 이득 없음(평균 0.097–0.131 vs 0.095); 픽셀별 오라클은 −28% → 학습형 선택기 과제 |
| 2026-11-29 | [스크린 샷: AI 코어 + 컬러 키 머리 띠](2026-11-29_screen_key_fusion/ENTRY.md) | 키를 섞으면 잡음 증가(원본 키 깜빡임 3배); 깜빡임 감소는 단순 평활 대조군과 같거나 못함, 평활은 정확도 손해(4/5) → 비채택; 내부 포켓은 이 구간에 없음 |
| 2026-11-29 | [잔머리: 회수 요인과 샷별 학습 매트](2026-11-29_fine_hair/ENTRY.md) | 48 px가 잔머리 회수(긴 머리 0.82)하지만 가짜 알파 동반; 샷 간 학습 실패, **샷 안 1프레임 학습**은 경계 MAE 0.0817 vs v5 0.0886 vs 8 px 0.0969(짧은 머리·man·flyaway는 오라클보다 좋음, 빠른 긴 머리는 48 px에 짐) |
| 2026-11-30 | [원본 EXR, 선형광 정답, 마스크 품질 규칙 후보](2026-11-30_exr_linear_truth/ENTRY.md) | 원본 키는 잡음 30–45% 적음; **Log 공간 키는 반투명 머리카락 알파를 크게 과소평가**(바람 머리 0.35 vs 선형 0.61, 남자 샷은 동일) → 기존 벤치마크의 농도 해석 재검토 필요; 청록 스크린 despill·정답 코어 덩어리 버그 수정(기존 kb 영향 ≤0.004); CG 렌더는 머리카락 정답으로 부적합; 정답 3종(무비·log·선형)에서 8/48 px 순위 동일; **실제 SAM 마스크로 v6 기각**(0.1089 vs v5 0.0835), 항상 8 px 0.0774가 v5보다 나음(경계선 0.036·0.037 오판); 101_012 새 구간 7개(SAM 모양 변화 0.026–0.073)에서도 **8 px가 7/7 정확**(48 px는 깜빡임만 6/7 우세) → SAM 마스크 16실행 중 48 px 정확도 우세 1회; **107_012 실제 컴포지터 매트**로 정확한 정답 벤치마크 3개: 8 px 3/3 소폭 우세(0.028 vs 0.029), 키 정답의 벽 가장자리·불투명 가장자리 오차(≈0.07) 확인 → 실 추적 마스크 19실행 중 8 px 18회 우세; BIB(ALEXA 35 ACES 원본) 블루스크린 4구간: 8 px 2, 동률 1, **걸어가며 머리 움직이는 뒷모습은 48 px −11%**; 전체 23실행 정책 평균 항상 8 px 0.0764 vs v5 0.0809 vs 오라클 0.0748, 2차 신호(ext·gap·dis)로도 48 px 경우 분리 실패; 정답 도구 구멍 메우기 버그 수정; **규칙 v6 반영(항상 8 px 추천)**; 101_004 실제 군중 플레이트 + 외주 로토: 8 px 0.089/0.207 vs 48 px 0.200/0.510 (그룹 마스크에선 48 px가 사람 일부를 지움, SAM 드리프트가 상한); **사람별 자동 분리(SAM 3.1 "person:N") + 개별 추적·매팅**: 그룹 대비 −13% / −26% (0.077 / 0.153), 그룹 크롭의 가장자리 침식 사라짐; v6 후보(v5 + 마스크 거부 면적) 0.1148 vs v5 0.1217, SAM 검증 전 |
