# ComfyUI 연동 (BiRefNet 매팅을 ComfyUI에서 실행)

NOVA Layer는 ComfyUI를 **별도 프로그램**으로 두고 HTTP API로만 사용합니다. ComfyUI 코드나
커스텀 노드를 NOVA에 넣지 않습니다(ComfyUI와 대부분의 노드는 GPL-3.0). ComfyUI v0.34부터
**코어에 들어 있는 노드만** 쓰므로 커스텀 노드 설치는 필요 없습니다.

| 단계 | ComfyUI 코어 노드 | 상태 |
|---|---|---|
| 매팅(알파) | `LoadBackgroundRemovalModel` + `RemoveBackground` (BiRefNet Swin-L, 입력 1024 고정) | **구현됨** (`NOVA_BIREFNET_RUNTIME=comfyui`) |
| 트래킹(마스크 전파) | `SAM3_VideoTrack`, `SAM3_TrackToMask` (SAM 3 / 3.1) | **구현됨** (`NOVA_TRACKER=comfyui_sam3`) |
| 첫 프레임 선택(포인트/박스) | `SAM3_Detect` | 다음 단계 |

NOVA의 크롭 → 트라이맵 → 바깥/안쪽 폴오프 → 엣지 색 추정 → 시간 스무딩 파이프라인은 그대로이고,
**추론 한 단계만** ComfyUI(맥: MPS, PC: CUDA)에서 돕니다. 같은 코드가 두 컴퓨터에서 동작합니다.

## 1. 준비 (한 번만)

1. ComfyUI Desktop을 실행합니다(주소 `http://127.0.0.1:8188`).
2. BiRefNet 가중치를 ComfyUI 모델 폴더에 넣습니다:
   `~/ComfyUI-Installs/juicefx/ComfyUI/models/background_removal/birefnet.safetensors`
   (Comfy-Org 배포본: `https://huggingface.co/Comfy-Org/BiRefNet` → `background_removal/birefnet.safetensors`, 약 444 MB; BiRefNet 원본은 MIT — 라이선스 기록은 `03_AI/08_BIREFNET_MATTING_LICENSE_RECORD.md`에 추가).
   ComfyUI 화면의 템플릿 "BiRefNet: Remove Background"를 열면 다운로드 안내가 나옵니다.
3. 이름에 `matting`이 들어간 가중치(예: BiRefNet_HR-matting)를 같이 넣으면 NOVA가 그것을 먼저 고릅니다.
   특정 파일을 쓰려면 `NOVA_COMFYUI_BIREFNET_MODEL=파일이름.safetensors`.

## 2. 점검

```bash
cd 02_Source && source .venv/bin/activate
python tools/comfyui_matting_benchmark.py probe
```

`READY`가 나오면 사용할 수 있습니다. 노드가 `MISSING`이면 ComfyUI를 v0.34 이상으로 업데이트하고,
모델이 `NONE`이면 1-2단계를 확인합니다.

## 3. NOVA에서 사용

```bash
export NOVA_BIREFNET_RUNTIME=comfyui          # 기본값 onnx
# export NOVA_COMFYUI_URL=http://127.0.0.1:8188   # 다른 주소/포트일 때만
nova-layer   # 또는 평소 실행 방법
```

알파 모드는 그대로 **BiRefNet**을 고릅니다. 이 환경변수가 있으면 추론만 ComfyUI로 갑니다.
ComfyUI가 꺼져 있으면 ONNX로 몰래 바꾸지 않고 `BACKEND_UNAVAILABLE` 오류를 냅니다.
렌더 진단 정보에 `runtime: comfyui`, 장치(`mps`/`cuda`), 모델 이름, ComfyUI 버전이 기록됩니다.

## 3b. SAM 3.1 트래킹 (선택 사항, 기본은 SAM 2.1)

1. `sam3.1_multiplex_fp16.safetensors`(약 1.6 GB)를 `ComfyUI/models/checkpoints/`에 넣습니다
   (Comfy-Org 재배포본 `https://huggingface.co/Comfy-Org/sam3.1`, 원본은 Meta SAM 3.1 — Meta SAM 라이선스,
   상업 사용 전 `03_AI/`에 라이선스 기록 필요).
2. `export NOVA_TRACKER=comfyui_sam3` 후 NOVA 실행. 진단 창에 "SAM 3 (ComfyUI)"가 보이면 됩니다.
   준비가 안 되면 SAM 2나 Mock으로 바꾸지 않고 시작 시 오류를 냅니다.
3. 동작: 마스터 마스크(와 수정 키프레임)에서 앞뒤 양방향으로 추적합니다. ComfyUI 트래커는 첫 프레임에서
   앞으로만 가므로, 각 프레임을 가장 가까운 키프레임에 배정해 정방향/역순으로 따로 돌립니다.
   긴 구간은 `NOVA_COMFYUI_SAM3_CHUNK`(기본 7) 프레임 단위로 나누고, 다음 덩어리는 앞 덩어리의 마지막
   마스크로 다시 시작합니다(그 프레임은 provenance에 `chunk_restart: true`).
4. 비교: `python tools/comfyui_matting_benchmark.py track --frames … --masks … --truth … --out … --range 100-121 --master 100`
   → 프레임별 IoU와 프레임당 시간(`track_report.json`).

## 4. 품질·속도 비교 (채택 전 필수)

```bash
B=../06_Test/benchmarks/short_hair
python tools/comfyui_matting_benchmark.py render --runtime comfyui \
    --frames $B/frames --masks $B/masks --out $B/comfy_birefnet --range 100-121
python tools/comfyui_matting_benchmark.py score --truth $B/keyer --masks $B/masks \
    --detail $B/hr2k --detail $B/comfy_birefnet --range 100-121 --rows 45:1030
```

`long_hair`(180-203)도 같은 방식으로 합니다. 기준값(HR-2K 1280, ONNX): short hair MAE 0.0406,
long hair 0.0953. `render_report.json`에 프레임당 시간이 남습니다(맥 CPU ONNX: 18.3 s).

## 맥 실측 결과 (2026-11-28, M1 Pro 16 GB)

- **BiRefNet(ComfyUI)**: 머리카락에는 **쓰지 않습니다.** 긴 머리 정답 비교에서 MAE 0.162(기본값 HR-2K 0.095),
  큰 오류 20%(5%) — 머리카락 가닥이 없는 덩어리 마스크입니다. 짧은 머리 인물은 오히려 0.034(0.041)로 좋았습니다.
  속도는 프레임당 13.8초로, ComfyUI가 맥에서 이 노드를 GPU가 아닌 **CPU(fp16)**로 돌리기 때문에 빠르지 않습니다.
- **SAM 3.1 트래킹(ComfyUI)**: 한 번에 7프레임까지만 추적되고 8번째 프레임부터 빈 마스크가 나옵니다(두 클립 모두 동일).
  그래서 기본 청크를 7로 잡았고, 이 설정으로 정답 대비 IoU 짧은 머리 0.990, 긴 머리 0.950, 프레임당 약 4.4초입니다.
  SAM 2.1과의 비교는 아직입니다.

## 맥에서는 `--gpu-only` 권장 (2026-11-28)

Comfy Desktop은 맥에서 VRAM 상태를 SHARED로 잡아 BiRefNet·MoGe 같은 모델을 **CPU fp16**에 올립니다
(BiRefNet 13.8 s/frame, MoGe는 fp16 보간 미지원 오류). 인스턴스 창(상단 juicefx) → **Startup Args**에
`--gpu-only`를 추가하고 재시작하면 MPS에서 실행됩니다: BiRefNet **약 2 s/frame**, MoGe-3 정상 동작.
16 GB 맥에서 대형 생성 모델은 메모리가 부족할 수 있으니 그때는 옵션을 지우세요.

**주의 (2026-11-29 확인): `--gpu-only`에서는 SAM 3.1 트래킹이 깨집니다.** 두 번째 프레임이 타일 모양으로
나오고 그 뒤로 빈 마스크가 됩니다(long_hair 포함, 11-28 옵션 없이 실행할 때는 정상). 옵션을 빼고 재시작하자
같은 그래프가 7프레임 모두 IoU 0.967–0.975로 정상 동작했습니다. 그래서 작업에 따라 옵션을 바꿉니다:
- SAM 3.1 트래킹 → `--gpu-only` 없이
- BiRefNet 매팅을 빠르게(MPS), MoGe-3 → `--gpu-only` 추가
한 인스턴스로 둘을 동시에 빠르게 쓸 수는 아직 없습니다(인스턴스를 둘로 나누는 방법은 미시험).

## 머리카락용 매팅 가중치를 ComfyUI에서 쓰기 (2026-11-28 실측)

Comfy-Org `birefnet.safetensors`(일반 배경 제거) 대신 NOVA의 매팅 가중치를 변환해 넣습니다.
ComfyUI는 입력을 정규화하지 않으므로 변환 시 ImageNet 정규화를 가중치에 접어 넣습니다(필수).

```bash
cd 02_Source && source .venv/bin/activate
python tools/convert_birefnet_for_comfyui.py ~/.nova_layer/models/matting/birefnet_hr2k_matting_1280.onnx \
  ~/ComfyUI-Installs/juicefx/ComfyUI/models/background_removal/birefnet_hr2k_matting_normfold.safetensors
```
### 1280으로 실행하기 (권장)
ComfyUI 코어는 1024 고정입니다. 1024에서는 짧은 머리가 약 20% 나빠지므로 NOVA 보조 노드로 1280을 씁니다.

1. `02_Source/comfyui_nodes/nova_birefnet_resolution` 폴더를 `ComfyUI/custom_nodes/`에 복사하고 ComfyUI 재시작.
2. NOVA 실행 전에 `export NOVA_COMFYUI_BIREFNET_SIZE=1280`.

2026-11-28 실측(맥 MPS): 짧은 머리 0.0379, 긴 머리 0.0950 — 기본 ONNX(0.0406 / 0.0953)와 같거나 좋고,
프레임당 약 4초(기본 18–19초). 노드가 없는데 1280을 요청하면 NOVA는 다른 크기로 바꾸지 않고 오류를 냅니다.
크기를 지정하지 않으면 1024(코어 노드만 사용).

### 앱에서 켜기 (2026-11-29)
**Matte Edge Settings → Inference (this computer)** 에서 `ComfyUI fast (same result, needs ComfyUI running)`를
고르고 **Check**로 준비 상태를 확인한 뒤 Save. 이 선택은 프로젝트가 아니라 이 컴퓨터에 저장되며
(`~/.nova_layer/settings.json`), 아래 parity 프로필 환경변수를 앱 안에서 설정합니다. NOVA를 켜기 전에
`NOVA_BIREFNET_RUNTIME` 등을 직접 지정했다면 그 값이 우선하고, 이 항목은 잠깁니다.
ComfyUI가 꺼져 있으면 미리보기·렌더가 ONNX로 몰래 바뀌지 않고 오류를 냅니다.

### 기본값과 같은 결과가 필요할 때: parity 프로필 (권장)
ComfyUI는 이미지 크기 변환을 NOVA와 다르게(bicubic) 해서 그린스크린에서 깜빡임이 5–8% 늘어납니다.
아래 설정이면 NOVA가 크기 변환을 직접 하고 마스크를 16비트로 받아, 기본 ONNX와 사실상 같은 결과를 냅니다.
```bash
export NOVA_BIREFNET_RUNTIME=comfyui
export NOVA_COMFYUI_BIREFNET_MODEL=birefnet_hr2k_matting_normfold.safetensors
export NOVA_COMFYUI_BIREFNET_SIZE=1280
export NOVA_COMFYUI_MASK_BITS=16
export NOVA_COMFYUI_BIREFNET_RESAMPLE=nova
```
16비트 마스크도 같은 NOVA 노드 폴더(`NovaMaskPNG16`)에 들어 있습니다. 2026-11-28 실측: 머리카락 0.0407 / 0.0957
(기본 0.0406 / 0.0953), 그린스크린 깜빡임 0.0167 / 0.0134 (기본 0.0166 / 0.0133), 프레임당 약 4–5초(기본 18–20초).
NOVA는 이름에 matting·hr·normfold가 있는 파일을 자동으로 고릅니다.

## 알아둘 차이

- ComfyUI 코어 BiRefNet은 **1024 고정**입니다. 현재 기본값 HR-2K는 1280에서 돌리므로 같은 조건이 아닙니다.
- ComfyUI는 BiRefNet 입력에 ImageNet 정규화를 하지 않습니다(`birefnet.json`: mean 0, std 1).
  Comfy-Org 가중치는 그 전처리에 맞춰져 있을 수 있지만, 원본 BiRefNet(HR-matting 등) 가중치를 넣으면
  품질이 떨어질 수 있습니다. **벤치마크로 확인하기 전에는 결론 내리지 않습니다.**
- 알파는 8-bit PNG로 돌아옵니다(단계 1/255, 오차 대비 무시할 수준이지만 진단에 기록).
- Comfy-Org `birefnet.safetensors`는 일반 배경 제거(DIS) 가중치로 보이며, 매팅 전용이 아닙니다.
