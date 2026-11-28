# 2026-11-28 — 윈도우 PC에서의 대량 테스트 실패 원인과 플랫폼 결정

## 연구 질문
윈도우(RTX 3090 Ti)에서 NOVA Layer 테스트가 대부분 실패한 원인은 무엇이며, 어떻게 지원할 것인가?

## 조건
- PC 실패 로그는 저장소에 없음(원인 추정 → 재현 실험으로 확인).
- 재현 환경: 리눅스(클라우드 작업 공간), Python 3.12, PySide6 offscreen, NOVA 커밋 `d351404`.

## 방법
1. 코드 정적 조사: `adapters/persistence/`(약 5,900줄)가 POSIX 전용 기능에 의존 —
   `fcntl.flock`/`F_FULLFSYNC`, 디렉터리 fd 기반 `unlinkat/rmdir`(`dir_fd`), `O_DIRECTORY|O_NOFOLLOW`,
   디렉터리 fsync, 열린 잠금 파일 삭제. 없으면 "fail closed"(안전하게 거부)하도록 설계.
2. 윈도우 조건 모사: pytest 플러그인(`scripts/winsim_plugin.py`)으로 `fcntl=None`,
   `_HANDLE_RELATIVE_REMOVAL_SUPPORTED=False`만 바꾸고 오프라인 테스트 전체 실행
   (torch/cv2 의존 테스트와 UI 테스트 제외, 동일 범위로 기준 실행과 비교).

## 결과
| 실행 | 실패+에러 |
|---|---|
| 기준(리눅스 그대로) | 14 (환경 특이: macOS 런처, 패키징, 깊이 백엔드 등) |
| 윈도우 조건 모사 | **687** |
가장 많이 실패한 파일: project_asset_transactions(57), host_clip_render(41),
object_workflow_store_durability(38), project_store_durability_integration(32), media_flow(27) …
전체 목록: `data/windows_sim_failures.txt`.
실제 윈도우에는 추가 차이(경로, 디렉터리 open 불가, 열린 파일 rename/삭제 불가)가 있어 실패는 더 많을 수 있음.

## 해석
저장·잠금 계층 하나가 대량 실패의 원인. 이 계층은 POSIX 의미론(열린 파일 삭제, 디렉터리 핸들 기준
조작)으로 원자성·크래시 내구성을 보장하도록 설계되어, 윈도우 포팅은 잠금 모델 재설계에 가깝고 실제
윈도우 검증이 필요(수일 규모).

## 결정 (소유자 선택, 2026-11-28)
- NOVA 데스크톱 앱은 맥에서 실행. 윈도우 PC는 **ComfyUI 추론 서버**(LAN, `NOVA_COMFYUI_URL`).
- 윈도우용 NOVA 앱 보류. 향후 필요 시 WSL2(코드 수정 없음) 우선 검토.
- 기록: CLAUDE.md §2, HANDOFF.md §9, `05_Documents/User/PC_COMFYUI_SERVER.md`.

## 재현
```bash
cd 02_Source
PYTHONPATH=src:<archive>/scripts QT_QPA_PLATFORM=offscreen \
  python -m pytest -p winsim_plugin -m "not real_model and not real_host" tests --ignore=tests/ui
```
