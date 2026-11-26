# 연구용 모델 평가 · 맥 렌더 시간 측정 런북

비상업 연구용(MatAnyone 2, VideoMaMa, GVM, ZIM) 평가와 HR-2K 모델의 맥 속도 측정 절차.
결과는 `00_Project/01_Implementation/20261126_RESEARCH_PRIOR_FUSION.md`에 기록한다.

## 0. 정답 벤치마크

`06_Test/benchmarks/`(git 제외, 내부 플레이트이므로 외부 공유 금지):

| 폴더 | 내용 | 프레임 |
|---|---|---|
| `long_hair` | LIE_101 긴머리 날림을 키잉해 LIE_103 군중 위에 합성 | 180–203 |
| `short_hair` | 그린매트 presenter를 키잉해 군중 위에 합성 (옆 사람 머리 번짐) | 100–121 |

각 폴더: `frames`(합성), `masks`(선택 마스크), `keyer`(정답 알파), `hr2k`(NOVA HR-2K),
`ma2_720`(MatAnyone 2). 점수:

```bash
cd 02_Source
python tools/research_fusion_benchmark.py --truth ../06_Test/benchmarks/long_hair/keyer \
  --masks ../06_Test/benchmarks/long_hair/masks --detail ../06_Test/benchmarks/long_hair/hr2k \
  --prior ../06_Test/benchmarks/long_hair/<모델 폴더> --frames 180-203 --rows 45:1030
```

현재 기준(낮을수록 좋음): long_hair HR-2K 0.0953 / 4.96%, short_hair HR-2K 0.0406 / 3.38%,
short_hair + MatAnyone 2 veto 0.0338 / 2.68%.

## 1. Hugging Face 열기 (사람이 해야 함)

Claude 작업 환경은 huggingface.co 접속이 막혀 있다. claude.ai(웹)에서 로그인한 뒤
개인 플랜이면 **Settings → Capabilities**, Team/Enterprise면 관리자가 **Organization
settings → Capabilities**에서 허용 도메인에 `huggingface.co`, `cdn-lfs.huggingface.co`,
`cas-bridge.xethub.hf.co`를 추가한다. 또는 PC에서 직접 내려받아도 된다(아래 2).

## 2. VideoMaMa / GVM 평가 (RTX 3090 PC)

두 모델 모두 Stable Video Diffusion 기반이라 CUDA GPU가 필요하다(맥·클라우드 CPU 불가).
NOVA와 **별도 가상환경**에 설치한다.

```bat
:: VideoMaMa
git clone https://github.com/cvlab-kaist/VideoMaMa && cd VideoMaMa
python -m venv .venv && .venv\Scripts\activate && pip install -e .
huggingface-cli download stabilityai/stable-video-diffusion-img2vid-xt --local-dir checkpoints\svd
huggingface-cli download SammyLim/VideoMaMa --local-dir checkpoints\VideoMaMa
:: GVM
git clone https://github.com/aim-uofa/GVM && cd GVM
python -m venv .venv && .venv\Scripts\activate && pip install -r requirements.txt && pip install -e .
huggingface-cli download geyongtao/gvm --local-dir data\weights
```

NOVA 쪽 환경 변수(NOVA 가상환경에서):

```bat
set NOVA_ENABLE_RESEARCH_MODELS=1
set NOVA_VIDEOMAMA_REPO=C:\...\VideoMaMa
set NOVA_VIDEOMAMA_PYTHON=C:\...\VideoMaMa\.venv\Scripts\python.exe
set NOVA_VIDEOMAMA_BASE_MODEL=C:\...\VideoMaMa\checkpoints\svd
set NOVA_VIDEOMAMA_UNET=C:\...\VideoMaMa\checkpoints\VideoMaMa
set NOVA_GVM_REPO=C:\...\GVM
set NOVA_GVM_PYTHON=C:\...\GVM\.venv\Scripts\python.exe
set NOVA_GVM_WEIGHTS=C:\...\GVM\data\weights
cd 02_Source
python tools\research_external_benchmark.py ..\06_Test\benchmarks\long_hair videomama
python tools\research_external_benchmark.py ..\06_Test\benchmarks\long_hair gvm
```

각 실행이 끝나면 점수 명령을 출력한다. short_hair도 같은 방식. `prior` 줄이 모델 단독,
`veto` 등은 HR-2K와의 결합이다. NOVA의 VideoMaMa/GVM 연결 코드는 아직 실제로 돌려 본 적이
없으므로, 첫 실행에서 오류가 나면 로그(`<벤치마크>\_<모델>_work`)와 함께 알려 준다.

## 3. 맥 렌더 시간 측정

Claude가 쓰는 맥 쪽 셸은 메모리 3.9 GB의 Linux VM이라 맥 앱·CoreML 속도를 잴 수 없다.
맥 터미널에서:

```bash
cd ~/Desktop/NOVA_Layer/02_Source && source .venv/bin/activate
# 모델만: CPU vs CoreML 지연시간과 CPU 대비 차이
python tools/benchmark_onnx_providers.py ~/.nova_layer/models/matting/birefnet_hr2k_matting_1280.onnx --runs 3
python tools/benchmark_onnx_providers.py ~/.nova_layer/models/matting/birefnet_hr_matting_1024.onnx --runs 3
```

그다음 앱에서 머리카락 샷 하나를 "Hair" 프리셋으로 24프레임 렌더하고, 렌더 대화상자의
총 시간과 프레임 수를 기록한다. CoreML 차이가 허용치 안이면 `NOVA_ONNX_PROVIDER=coreml`로
한 번 더 렌더해 비교한다. 결과(맥 기종/메모리, 두 모델의 CPU·CoreML ms, 24프레임 총 시간)를
알려 주면 문서와 기본값에 반영한다.

### 측정 결과 (2026-11-26, MacBook Pro 14 M1 Pro 16 GB, onnxruntime 1.28)

| 모델 | CPU s/프레임 | CoreML s/프레임 | CoreML 첫 준비 |
|---|---|---|---|
| HR-2K 1280 (기본) | **18.3** | 52.6 (2.9배 느림) | 571 s |
| HR 1024 | 14.3 | **11.7** (1.2배 빠름) | 582 s |

두 모델 모두 CoreML 54조각으로 나뉜다. HR-2K는 CPU↔CoreML 왕복 때문에 CoreML이 느리므로
**맥 기본은 CPU 유지**(`NOVA_ONNX_PROVIDER` 설정 불필요). 24프레임 hair 샷: 추론만 약 7–8분.
CoreML 첫 준비는 약 10분이고 디스크 여유가 수 GB 필요하다(디스크가 차면 실패).
`benchmark_onnx_providers.py`는 이제 CPU보다 빠를 때만 recommend를 표시한다.
