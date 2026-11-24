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

## 환경 변수

| 변수 | 기본값 | 설명 |
|---|---|---|
| `NOVA_TORCH_DEVICE` | `auto` | `auto`(CUDA → MPS), `cuda`, `mps`, `cpu`. 요청한 장치가 없으면 조용히 바꾸지 않고 오류를 낸다 |
| `NOVA_SAM2_CHECKPOINT` | 플랫폼 기본값 | 특정 체크포인트 강제 |
| `NOVA_SAM2_CUDA_BF16` | `1` | `0`이면 bfloat16 대신 float32 (결과 비교용) |
| `NOVA_SAM2_OFFLOAD` | `auto` | `1`이면 영상 프레임·상태를 시스템 메모리에 둔다 (VRAM이 부족할 때) |
| `NOVA_ONNX_PROVIDER` | `auto` | 매팅 실행 장치: `auto`(CUDA 있으면 CUDA), `cuda`, `cpu`, `coreml` |

## 참고

- 이 CUDA 경로는 가짜 torch로 만든 자동 테스트로만 검증했다. 실제 GPU에서 처음 쓸 때
  `nova-video-benchmark` 결과와 짧은 실제 샷 하나를 Mac 결과와 비교한다.
- bfloat16은 RTX 30xx 이후 GPU에서만 켜진다. 결과가 이상하면 `NOVA_SAM2_CUDA_BF16=0`으로 비교한다.
- SAM 3.1은 아직 지원하지 않는다(Windows 전용 선택 엔진으로 검토 중).
