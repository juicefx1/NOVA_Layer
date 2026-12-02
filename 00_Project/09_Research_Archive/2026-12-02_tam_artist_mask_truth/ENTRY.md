# 2026-12-02 — 회사 샷 서버의 아티스트 마스크 → 실사 플레이트 정답 (TAM_102_231_2100)

## 연구 질문 / 가설
샷 DB의 병목은 "정답이 있는 실사 샷 수"다. 회사 샷 서버(`/Volumes/shot`, TAM 프로젝트)의
`comp/comp/mask/` 아티스트 마스크를 정답으로 쓰면 실사 플레이트 위 머리카락 정답을 늘릴 수 있는가.

## 배경 (왜 지금)
LOSO 결과(샷 DB v0) 27구간으로는 설정 추천이 always-8을 못 이긴다. 정답 종류별 학습이 현실적
경로인데 실사 플레이트 + 아티스트 머리카락 알파는 kr_(벤더 로토) 두 구간뿐이었다.

## 조건
- 보안: 서버는 **이름만 스캔**(폴더/파일 이름, 프레임 수, 바이트 크기). 서버에는 아무것도 쓰지
  않았고 이미지는 클라우드로 보내지 않았다. 픽셀 통계와 벤치마크 생성은 Mac 안(SSD)에서만.
- 데이터: `TAM_102_231_2100` main1 v001 EXR 1001–1139(ARRI ALEXA 35, ACES2065-1 선형, 4608×3164)
  + 마스크 v008 네 요소(8-bit RGBA TIFF, A=매트, RGB=흰색 프리멀트): tamiya(인물 본체),
  tamiya_hair(머리카락, 반투명 73–75%, 70%가 본체 밖), miggi(작은 2차 요소), etc_01(머리 부근 요소).
  사용자가 SSD `Matte_data/TAM_102_231_2100/{v001,mask}`로 복사(38 GB).
- 모델/소프트웨어: SAM 2.1 Small 추적, BiRefNet HR-2K 1280(ComfyUI fast 런타임), 샷 DB 스크립트.

## 방법
1. 서버 이름 스캔(`shot_top.txt`, `comp_tree.txt`, VM 홈에만 둠): 1950 샷 폴더 중 comp 672,
   `comp/comp/mask/` 보유 105샷, 인물 이름 마스크(tamiya/miggi/goto/fg) 31샷, 그중 마스크 프레임
   수가 플레이트와 같은 13샷을 1순위로 보고(아래 "후보 목록").
2. 빌더 `scripts/build_tam_benchmark.py`: AP0→AP1, 위쪽 16:9 크롭(4608×2592) → 1920×1080(area),
   첫 프레임 중앙 휘도 0.10으로 노출 정규화, LogC3 인코딩(kr_/kbb_와 같은 플랫 로그 룩).
   정답 = max(tamiya, tamiya_hair) A; valid = miggi·etc_01(6 px 팽창) 제외(인물과의 앞뒤 불명).
3. 구간: `kr_tam_231_2100_a` 1001–1024, `kr_tam_231_2100_b` 1100–1123 (miggi가 커지는 구간).
   1080p에서 인물 불투명 약 58–60k px(화면 2.8%), 반투명 18k px(31%) — 머리카락 비중이 큼.
4. 실행: `Claude outputs/run_tam_231_2100.command` (click·det 추적 + 8 px, det 마스크에 48 px).
5. 샷 DB: `build_shot_db.py`에 `231_2100 → TAM_102_231_2100` 추가(정답 종류 vendor_roto와 같은
   kr_ 접두사: 실루엣 레이어 + 페더 방식의 아티스트 로토).

## 지표 정의
샷 DB와 동일: edge MAE(정답 경계 밴드), mask IoU, missed/extra px, valid 안에서만.

## 결과 — 부정적: 이 마스크는 인물 매트가 아니다
`run_tam_231_2100.command` (19:04–19:5x, SAM 2.1 Small + BiRefNet HR 8 px):

| 창 | truth 마스크로 매트(상한) edge / 놓침 px | click 추적 IoU / edge / 과잉 px | det |
|---|---|---|---|
| a 1001–1024 | 0.220 / 27,845 | 0.081 / 0.548 / 270,487 | 클릭 지점에 사람 검출 없음(3개 검출) → click과 동일 |
| b 1100–1123 | 0.209 / 27,084 | 0.077 / 0.479 / 226,263 | 동일 |

다른 샷의 truth 상한은 edge 0.03–0.07이므로 정답 자체를 의심했다. 수치 진단: 정답↔매트 ±24 px 이동 IoU
0.475→최고 0.509(정렬 문제 아님); 정답 몸통의 49%가 매트에서 빠지지만 5 px 안쪽은 4%만 빠짐(정답이
플레이트에 보이는 것보다 넓음). 사용자 허락 후 1080 확인 이미지(`06_Test/reports/tam_check/`)를 보니
**`tamiya`·`tamiya_hair` 마스크는 배우가 아니라 머리에서 뻗어 나가는 CG 생물(기생 촉수) 요소의 매트**다:
배우의 머리 부분만 겹치고 나머지는 벽·천장 위에 그려진 CG 형태. 즉 TAM의 `comp/comp/mask/<캐릭터>` 요소는
CG/FX 합성용 홀드아웃·요소 매트이고, 플레이트 분리 정답이 아니다. SAM이 클릭(정답 중앙)에서 벽 348k px를
잡은 것도 같은 이유.

**쓸 수 있었던 것**: 같은 샷의 `comp/roto/images/png/{Shinichi_Hair, Shinichi_hand, Shinichi_shoulder,
tamiya, window_frame, building}` — DEX 로토 아티스트의 실제 배우 파트 로토(PNG, 63–139프레임)와
`comp/roto/images/jpg/*_DEX_roto_v00x` 미리보기. 사용자가 처음 복사했다가 지운 폴더. 다음에 TAM에서
정답을 찾을 때는 `comp/comp/mask/`가 아니라 **`comp/roto/images/png/`**(배우 이름 파트)를 봐야 한다.

## 해석과 한계
- 이름만으로는 "캐릭터 이름 = 배우 로토"로 읽혔지만 이 작품에서는 캐릭터 이름이 CG 생물 요소를 뜻했다.
  서버 후보 목록(아래)의 1순위 13샷도 같은 종류일 가능성이 높다 → 후보 순위는 `comp/roto/images/png/`
  기준으로 다시 세워야 한다(이름 스캔은 `comp/roto/*` 하위를 아직 안 봤다).
- 생성한 `kr_tam_231_2100_a/b`는 샷 DB에 넣지 않고 `06_Test/benchmarks/_to_delete/`로 옮겼다
  (`build_shot_db.py`의 샷 매핑도 되돌림). 빌더는 TIFF RGBA 요소 → 정답 변환이 맞으므로 로토 PNG에
  재사용 가능(요소 이름·경로만 바꾸면 됨).
- SAM 클릭 규칙(정답 중앙)은 CG 요소 정답에서는 무의미하므로 위 추적 수치는 추적기 평가가 아니다.

## 결정
TAM_102_231_2100의 `_mask` 요소는 정답에서 제외. TAM 서버 정답 후보는 `comp/roto/images/png/` 기준으로
다시 스캔(이름만)한 뒤 사용자가 복사. 플레이트 변환(ACES AP0 → 1080 LogC3)은 검증됨(클리핑 0%, 룩 일치).

## 후보 목록 (서버, 이름만; 사용자가 복사하면 같은 빌더로 추가)
1순위(마스크 프레임 = 플레이트 프레임): 102_229_0400 tamiya 374, 103_347_3400 tamiya 393,
102_241_1000 tamiya 198, 102_231_1200 tamiya+miggi 123, 106_627_0100 tamiya 88, 106_628_0500 tamiya 49,
103_346_0100 goto 257, 103_347_3300 goto 115, 103_347_1900 goto 56, 104_418_0100 fg_01 111,
102_231_0100 miggi 274, 102_227_0400 miggi 169. 2순위(프레임 수 불일치, 리타임/부분 구간):
102_231_0700 tamiya+tamiya_hair 280/310, 104_450_1200 448/630, 104_450_0800 170/205.
`comp/comp/src/`의 hair/alpha/holdout EXR은 중간 결과물, onyx_* PNG는 AI 매트로 보여 정답에서 제외.

## 재현 명령
```
cd 06_Test/benchmarks
python3 ../../00_Project/09_Research_Archive/2026-12-02_tam_artist_mask_truth/scripts/build_tam_benchmark.py kr_tam_231_2100_a 1001 24
python3 ../../00_Project/09_Research_Archive/2026-12-02_tam_artist_mask_truth/scripts/build_tam_benchmark.py kr_tam_231_2100_b 1100 24
open "Claude outputs/run_tam_231_2100.command"   # ComfyUI 먼저
```
## 관련 기록
2026-12-01_shot_db, 2026-12-01_bib_new_screen_truth(ACES 변환 출처), 2026-11-30_exr_linear_truth(kr_ 빌더).
