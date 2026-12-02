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

## 2차: 배우 로토(`comp/roto/images/png`)로 다시 (같은 날 저녁)
서버가 `/opt/mach/tam`으로 다시 연결됨(이름만 스캔 유지). `comp/roto/`가 있는 21샷 중 배우 파트 로토가
있는 샷: 231_2100(Shinichi_Hair·hand·shoulder, tamiya, building, window_frame; 139), 224_0900(DEX_roto
body·arm·reflection·Wall EXR; 38), 108_2600(roto_man, etc_01/02; 145), 212A_0300(cloth·hand; 91),
231_1900·231_1700·108_2100(이름 없는 roto_01/02·roto1-3). 나머지는 JPG 미리보기·MOV뿐.
- 231_2100 roto PNG 4요소(450 MB)와 231_1900 1040–1087(플레이트 + roto_02, 2.5 GB)를 서버 → SSD
  `Matte_data/<shot>/`로 복사(VM 안에서 cp, 클라우드 전송 없음; 백그라운드 프로세스는 호출이 끝나면 죽으므로
  160 s 단위 재개형 chunk 스크립트로).
- 헤더·알파 통계: 231_2100 `Shinichi_Hair`는 플레이트 해상도(4608×3164) RGBA, 반투명 28–31%, 전경의
  크게 디포커스된 남자 머리(사용자 허락 후 확인 이미지로 봄). `tamiya`·hand·shoulder는 3840×2160(다른
  리포맷, 배치가 경사도 검사로도 불명확: y0 144/114/204 비슷) → 보류. 231_1900·1700의 `roto_01`은 배경
  컷아웃(화면 93%, 프리멀트 RGB), **`roto_02`가 인물**(22%, 하드 1–4%). 확인 이미지: 1900은 배우의
  미디엄 클로즈업(긴 검은 머리, 밝은 흐린 복도), 로토 정렬 정확.
- 빌더 `scripts/build_tam_roto_benchmark.py`(SHOT, VALID=hair|full 환경변수): 머리 요소는 valid = 요소
  24 px 팽창 − 어두운 비정답(재킷) 6 px 팽창(머리/머리카락 가장자리만 채점); 전신 로토는 전체 프레임.
- 창: `kr_tam_231_2100_hair_a`(1001–1024)·`_b`(1100–1123), `kr_tam_231_1900_a`(1040–1063)·`_b`(1064–1087).
  1900: 불투명 374k px(화면 18%), 반투명 4k. 실행: `Claude outputs/run_tam_231.command`(~70분).
  `build_shot_db.py`에 231_2100·231_1900 매핑 추가.

## 2차 결과 (`run_tam_231.command`, 20:49–22:55, SAM 2.1 Small + BiRefNet HR-2K, edge MAE / valid 안)

| 창 | truth 상한 8 px | click 8 px | **det 8 px** | det 48 px | det IoU | 첫 프레임 클릭 vs 검출 |
|---|---|---|---|---|---|---|
| kr_tam_231_1900_a 배우 클로즈업 | 0.0336 | 0.489 | **0.0335** | 0.0337 | 0.990 | 클릭 1,830 px(마커 점) / 검출 374k |
| kr_tam_231_1900_b | — | — | **0.0356** | 0.0350 | 0.989 | 클릭 931 px / 검출 375k |
| kr_tam_231_2100_hair_a 디포커스 머리 | 0.060 | 0.082 | **0.077** | **0.434** | 0.982 | 둘 다 머리(29만 px) |
| kr_tam_231_2100_hair_b | 0.066 | 0.123 | 0.120 | 0.423 | 0.984 | 〃 |

- 실사 배우 클로즈업(긴 검은 머리, 밝은 흐린 복도): 사람 검출 추적 + 8 px = 정답 마스크 상한과 동일
  (0.0335 vs 0.0336). 클릭은 얼굴 트래킹 마커 점(1–2k px)만 잡아 완전 실패 → person snap 근거 추가.
- 디포커스 전경 머리: 8 px는 상한과 0.017–0.054 차이(추적 마스크가 흐린 halo 안쪽으로 들어감; b 창은
  놓침 6.3k px). **48 px는 0.43으로 붕괴**: 확인 이미지(`06_Test/reports/tam_check/hair_m8_m48_1001.jpg`)에서
  머리 경계 안쪽에 폭 ~40 px의 알파 0 고리가 생기고 오른쪽 배우 코트로 번짐. 크게 디포커스된 어두운
  피사체에서 넓은 띠는 BiRefNet이 흐린 경계 영역을 배경으로 판단하는 사례 → always-8 근거.
- 샷 DB 31구간 / 15샷(TAM 2샷 추가). LOSO(`evaluate_shot_db.py`): always-8 **0.0805**, k-NN 0.0815,
  rule v5 0.0962, oracle 0.0790(여지 1.9%); 48 px가 이긴 창 5개(1900_b가 0.0006 차로 추가, 의미 없음);
  오차 예측 ridge ρ **0.666**(27구간 0.57 → 상승), k-NN 0.10.

## 결정 (2차)
TAM 배우 로토 두 샷을 샷 DB에 편입(kr_, vendor_roto 종류). 다음 데이터: 224_0900(DEX body·arm EXR,
38프레임), 108_2600(roto_man 145), 212A_0300(cloth·hand) 순으로 같은 빌더로 추가 가능. 2100의
`tamiya`(배우 하드 실루엣, UHD 리포맷)는 배치가 풀리면 추가. 디포커스 머리에서 8 px가 상한에 못 미치는
간격(추적 마스크가 halo 안쪽)은 "마스크 바깥 팽창 후 매트" 실험 후보.

## 3차 (같은 날 밤): 다음 후보 자료 판정
- **TAM_102_224_0900**: DEX_roto body·arm EXR(플레이트 해상도, 하드), 빠르게 도는 남자(심한 모션 블러), 로토는
  1001–1026만 있고 머리·목은 제외 → `kr_tam_224_0900`(1001–1024, VALID=notop: 정답 bbox 위 12%의 경계 24 px
  밴드를 제외). 38프레임 플레이트 + 로토를 SSD로 복사. 실행 파일 `run_tam_224.command`(~18분, 미실행).
  주의: 하드 로토 위 모션 블러라 soft 지표는 의미 없음, edge만 참고.
- **TAM_101_108_2600 roto_man, TAM_102_212A_0300 cloth·hand**: 3840×2160(UHD 리포맷). 로토 RGB는 평탄(209)이라
  색으로 정합 불가; 경사도 탐색(스케일 0.6–1.0, 오프셋 격자)은 s=1.0, (0,1000) 크롭이 최고였지만 차이가 작고
  확인 이미지로도 확정 못 함 → **보류**. 정합을 풀려면 컴프 Nuke 스크립트(`_2d/works/` 아래, shot 폴더에는
  없음)의 Reformat/Crop 노드를 읽어야 한다. 2100 `tamiya`(UHD)도 같은 처리.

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
