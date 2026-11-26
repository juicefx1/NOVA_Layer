# Windows + NVIDIA GPU 설정 (CUDA)

NOVA Layer는 실행하는 장치에 맞춰 엔진을 자동으로 고른다. 같은 프로젝트를 Mac과 Windows에서
열 수 있고, 어떤 장치와 모델로 만들었는지는 렌더 진단(provenance)에 남는다.

| 부분 | Mac (Apple Silicon) | Windows + NVIDIA |
|---|---|---|
| SAM 2 클릭 분리·추적 | Apple MPS, SAM 2.1 Tiny | CUDA, 설치된 가장 큰 SAM 2.1 (Large 권장), bfloat16 |
| SAM 2 영상 프레임·상태 | 시스템 메모리 | VRAM 16GB 이상이면 GPU에 유지 (더 빠름) |
| 매팅 (ViTMatte, BiRefNet) | CPU (CoreML은 확인 후 옵트인) | CUDA (`onnxruntime-gpu`) |
| 깊이 (Depth Anything) | MPS | CUDA |

## 설치

1. NVIDIA 드라이버를 최신으로 업데이트한다.
2. Python 3.12 가상환경에서 CUDA용 PyTorch를 먼저 설치한다.
   ```bat
   pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
   ```
3. NOVA Layer를 설치한다. 매팅은 `[matting]` 대신 `[matting-cuda]`를 쓴다(둘 다 설치하지 않는다).
   ```bat
   set SAM2_BUILD_CUDA=0
   pip install -e "02_Source[desktop,ai,matting-cuda,depth]"
   ```
   `SAM2_BUILD_CUDA=0`은 SAM 2의 선택적 CUDA 확장 빌드를 건너뛴다(Visual Studio 빌드 도구 없이
   설치 가능; 작은 구멍 메우기 후처리만 빠진다).
4. SAM 2.1 Large 체크포인트(`sam2.1_hiera_large.pt`)를 `03_AI/models/`에 둔다.
   Tiny/Small만 있으면 그중 가장 큰 것을 쓴다.
5. 확인:
   ```bat
   python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   nova-video-benchmark
   ```
   앱의 진단 화면에 "SAM 2.1 Large ready on NVIDIA GeForce RTX ... (24 GB)"가 보이면 된다.

## 머리카락 매팅 모델 (BiRefNet HR-2K)

Mac과 같은 모델 파일을 쓴다. `~/.nova_layer/models/matting/`(Windows:
`%USERPROFILE%\.nova_layer\models\matting\`)에 있는 것 중 가장 좋은 것을 자동으로 고른다:
`birefnet_hr2k_matting_1280.onnx` > `birefnet_hr_matting_1024.onnx` > lite.

- Mac의 `birefnet_hr2k_matting_1280.onnx`(886 MB)를 그대로 복사하면 결과가 같다(권장 기본).
- 3090(24 GB)에서는 원래 학습 해상도인 2048 변환을 시험할 수 있다. 변환은 앱 설치와
  별개로 한 번만 한다:
  ```bat
  git clone https://github.com/ZhengPeng7/BiRefNet
  python 02_Source\tools\prepare_birefnet_onnx.py --birefnet-repo BiRefNet ^
    --source-revision <git rev-parse HEAD> --weights BiRefNet_HR-matting-epoch_135.pth ^
    --backbone swin_v1_l --size 2048 --output birefnet_hr2k_matting_2048.onnx
  ```
  2048 파일은 아직 자동 선택 목록에 없다. `NOVA_BIREFNET_ONNX_MODEL`로 지정해 비교하고,
  정답 벤치마크(`tools/research_fusion_benchmark.py`)에서 1280보다 좋으면 기본값으로 올린다.
  Mac과 해상도가 다르면 `nova-render-parity`는 당연히 FAIL이다(모델 지문이 다름).

## 환경 변수

| 변수 | 기본값 | 설명 |
|---|---|---|
| `NOVA_TORCH_DEVICE` | `auto` | `auto`(CUDA → MPS), `cuda`, `mps`, `cpu`. 요청한 장치가 없으면 조용히 바꾸지 않고 오류를 낸다 |
| `NOVA_SAM2_CHECKPOINT` | 플랫폼 기본값 | 특정 체크포인트 강제 |
| `NOVA_SAM2_CUDA_BF16` | `1` | `0`이면 bfloat16 대신 float32 (결과 비교용) |
| `NOVA_SAM2_OFFLOAD` | `auto` | `1`이면 영상 프레임·상태를 시스템 메모리에 둔다 (VRAM이 부족할 때) |
| `NOVA_ONNX_PROVIDER` | `auto` | 매팅 실행 장치: `auto`(CUDA 있으면 CUDA), `cuda`, `cpu`, `coreml` |

## Mac과 결과 비교 (`nova-render-parity`)

코드는 하나이고 장비마다 실행 장치만 다르므로, 같은 설정으로 렌더한 결과는 거의 같아야 한다.
기준 샷 하나를 두 장비에서 같은 레시피로 렌더한 뒤 렌더 폴더(`renders/vNNNN`)끼리 비교한다.

```bash
nova-render-parity --a mac/renders/v0003 --b pc/renders/v0003 --output parity.json
```

- 먼저 `color_policy.json`의 설정 차이(알고리즘, provider 버전, 모델 지문, 경계 폭 등)를
  출력한다. 설정이 다르면 같은 조건 비교가 아니다. 실행 장치(CPU/CoreML/CUDA) 차이는
  참고로만 표시한다.
- 경계 픽셀의 평균 알파 차이 ≤ 0.005, 0.1 이상 차이 나는 픽셀 비율 ≤ 0.05%, RGB 평균 차이
  ≤ 0.01이면 PASS(종료 코드 0), 아니면 FAIL(1), 오류는 2.
- 기본 기준은 엄격하다(inner falloff 수정 전후처럼 약 900px의 국소 변화도 FAIL로 잡힌다).
  실제 Mac/PC 한 쌍을 처음 측정한 뒤 정상 범위를 확인하고, 필요하면 `--max-edge-mean`,
  `--max-strong-share`로 조정해 이 문서에 기록한다.
- SAM 2 추적을 각 장비에서 다시 돌리면 마스크 자체가 달라질 수 있다. 매팅만 비교하려면
  같은 마스크(같은 프로젝트 파일)로 렌더한다.

## 참고

- 이 CUDA 경로는 가짜 torch로 만든 자동 테스트로만 검증했다. 실제 GPU에서 처음 쓸 때
  `nova-video-benchmark` 결과와 짧은 실제 샷 하나를 Mac 결과와 비교한다.
- bfloat16은 RTX 30xx 이후 GPU에서만 켜진다. 결과가 이상하면 `NOVA_SAM2_CUDA_BF16=0`으로 비교한다.
- SAM 3.1은 아직 지원하지 않는다(Windows 전용 선택 엔진으로 검토 중).
