# 윈도우 PC를 ComfyUI 추론 서버로 쓰기 (2026-11-28 결정)

## 결정과 이유

- **NOVA Layer 데스크톱 앱은 맥에서 실행합니다.** 윈도우 PC는 RTX 3090 Ti로 무거운 추론만 맡는
  **ComfyUI 서버**로 씁니다. 맥의 NOVA가 LAN으로 PC의 ComfyUI에 작업을 보냅니다.
- 이유: 윈도우에서 테스트가 대량으로 실패한 원인은 프로젝트 저장·잠금 계층(`adapters/persistence/`,
  약 5천 줄)입니다. 이 계층은 맥/리눅스에만 있는 동작(파일 잠금 `fcntl`, 폴더 핸들 기반 삭제, 열린 파일
  삭제, 폴더 fsync)에 기대며, 없으면 안전하게 멈추도록 되어 있습니다. 리눅스에서 이 두 가지만 꺼도
  오프라인 테스트 실패가 14건 → 687건으로 늘어나 원인이 재현됩니다. 윈도우로 포팅하는 대신, 이미 만든
  ComfyUI 연동을 그대로 써서 PC의 GPU를 활용합니다.
- 윈도우용 NOVA 앱(`WINDOWS_NVIDIA_SETUP.md`)은 보류합니다. 나중에 필요하면 WSL2(윈도우 안의 리눅스,
  CUDA 지원)에서 코드 수정 없이 실행하는 방법이 가장 간단합니다.

## PC 쪽 준비 (한 번만)

1. **ComfyUI Portable(Windows NVIDIA)** 를 권장합니다. ComfyUI Desktop도 되지만, 데스크톱 앱은 창을
   닫으면 서버도 꺼지고 서버 용도로 권장되지 않습니다.
2. 실행 옵션에 LAN 접속을 켭니다 (`run_nvidia_gpu.bat` 끝에 추가):
   `--listen 0.0.0.0 --port 8188`
   (Desktop을 쓸 경우: 설정 → 서버 구성 → 네트워크 → Listen Address `0.0.0.0`, 포트 확인.)
3. 모델을 넣습니다 (맥과 같은 파일):
   - `models/checkpoints/sam3.1_multiplex_fp16.safetensors` (SAM 3.1, 1.63 GB)
   - `models/background_removal/birefnet.safetensors` (선택, 머리카락 매팅에는 비권장)
4. 윈도우 방화벽: 8188 포트 인바운드를 **맥의 IP만** 허용하세요. ComfyUI에는 로그인/인증이 없어서
   같은 네트워크의 누구나 작업을 보내고 파일을 올릴 수 있습니다. 공용·회사 네트워크에 그대로 열지 마세요.
5. PC의 IP 확인: 명령 프롬프트에서 `ipconfig` → IPv4 주소 (예: `192.168.0.20`).

## 맥 쪽 설정

```bash
export NOVA_COMFYUI_URL=http://192.168.0.20:8188      # PC 주소
cd ~/Desktop/NOVA_Layer/02_Source && source .venv/bin/activate
python tools/comfyui_matting_benchmark.py probe        # READY 확인, device: cuda 표시
export NOVA_TRACKER=comfyui_sam3                       # SAM 3.1 트래킹을 PC에서
nova-layer
```

- 렌더/트래킹 기록(provenance)에 ComfyUI 주소, 장치(`cuda`), 모델 이름, ComfyUI 버전이 남습니다.
- PC가 꺼져 있거나 연결이 안 되면 맥 로컬로 몰래 바꾸지 않고 오류를 냅니다. 맥 로컬 ComfyUI로 돌아가려면
  `NOVA_COMFYUI_URL`을 지우면 됩니다(기본 `http://127.0.0.1:8188`).
- 매팅 기본값(BiRefNet HR-2K ONNX)은 맥 CPU에서 그대로 돕니다. ComfyUI 코어의 BiRefNet은 일반 배경 제거
  가중치라 머리카락에 맞지 않습니다(`COMFYUI_INTEGRATION.md` 실측 결과).

## PC에서 처음 확인할 것

1. `probe`가 `device cuda`로 READY인지.
2. SAM 3.1을 한 번에 길게 돌렸을 때도 맥처럼 7프레임 뒤에 끊기는지
   (`NOVA_COMFYUI_SAM3_CHUNK=48`로 `track` 실행). CUDA에서 끊기지 않으면 PC에서는 청크를 키웁니다.
3. 프레임당 시간(맥 MPS: 약 4.4초)과 1080p 프레임 업로드 시간(LAN 속도에 따라).
