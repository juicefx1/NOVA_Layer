# Smart Layer 알파 작업 흐름 — 개발판 2026-09-14

Smart Layer 작업 화면에서 기존 영상 선택·확정·전파 결과를 연속 알파로 처리할 수 있습니다. Object Workflow의 별도 프로젝트 형식으로 옮길 필요가 없습니다.

1. 영상을 Import하고 Master Frame에서 Object Select로 대상을 선택합니다. 빠진 부분은 Shift 클릭 또는 Include로 보완합니다. Include/Exclude 모드에서는 빈 곳을 드래그해 일정 간격의 가이드 포인트를 그릴 수도 있습니다. 기존 포인트 위에서 드래그하면 그 포인트만 이동합니다.
2. 제안 마스크를 검토하고 Accept합니다. Propagate 후 Start/Master/End 등 필요한 프레임을 검증합니다.
3. **Advanced → Alpha**에서 처리 방식을 선택합니다. Color/Neural matting을 고른 뒤 **Matte Edge Settings…**에서 경계 영역(0–64 px), 보정 강도(0–1), 확정 전경·배경 보존 여부를 조절할 수 있습니다.
4. **Run Background Removal**로 현재 프레임의 체크무늬 합성 미리보기를 확인합니다.
5. **Render**를 눌러 선택된 방식으로 전체 범위를 처리한 뒤 **Export**합니다. Advanced의 **Process Clip (BG Removal)**도 전체 프레임 처리 경로입니다.

| 선택 | 동작 | 준비 사항 |
|---|---|---|
| Alpha: Mask refine | 기존 마스크 기반 작업. 기본 Render는 기존 마스크 렌더를 유지하며, Advanced Background Removal은 기존 플러그인의 보정 경로를 사용합니다. | 추가 모델 불필요 |
| Alpha: Color matting | 확인된 마스크 경계의 전경·배경 RGB 통계와 색 혼합 비율을 이용해 연속 알파를 추정합니다. 주변 색 변화와 잡음에 따라 경계를 국소적으로 정제하며, 내부·외부의 확정 픽셀은 유지합니다. | 추가 모델 불필요, CPU 처리 |
| Alpha: Neural matting | 기존 Neural ONNX 매팅 엔진을 사용합니다. | 호환 ONNX 모델과 onnxruntime 필요 |

Neural 모델이 없으면 사용 불가 이유를 표시하며 Color Matting이나 가짜 추론으로 대체하지 않습니다. 모델은 `NOVA_MATTING_ONNX_MODEL` 또는 기존 매팅 모델 검색 경로로 지정할 수 있습니다. 임의의 ONNX 파일이 모두 호환되는 것은 아닙니다.

모드 선택은 Smart Layer에 저장되어 프로젝트를 다시 열어도 복원됩니다(2026-09-28부터). 레이어 생성 전의 선택은 다음 레이어에 적용됩니다. 원본 마스크는 변경하지 않습니다. 새 렌더에는 처리 설정과 실제 엔진·알고리즘 기록이 별도로 남으며, 나중에 모드를 바꿔도 과거 기록은 바뀌지 않습니다. 이전 렌더의 미기록 설정은 알 수 없는 상태로 보존합니다. 체크무늬는 미리보기 배경이며 PNG 출력에는 포함되지 않습니다. 모드 변경은 진행 중인 처리가 끝난 뒤 가능합니다.

영상 프로젝트는 이제 Schema 1.4로 저장합니다. 이전 0.9–1.3 파일은 읽을 수 있지만, 1.4로 저장한 파일은 구버전 앱에서 열 수 없습니다. 내용이 다른 영상을 재연결해 승인하면 현재 오브젝트 확인·검증은 무효화되어 다시 확인해야 합니다. 과거 증거와 렌더 기록은 보존됩니다. 모델 파일은 프로젝트에 포함하지 않으므로 다른 컴퓨터에서는 별도로 준비해야 합니다. 모델이 없어도 저장된 설정과 기존 결과는 유지됩니다. Matte Edge Settings는 기존 레시피의 매팅 파라미터를 변경하며 과거 렌더는 바꾸지 않습니다. 새 렌더 전에 현재 프레임 미리보기를 확인하세요. Mask refine 모드에서는 이 설정이 적용되지 않습니다.

추적 완료 후 타임라인에서 중간 프레임을 선택하고 Advanced → Correct Current Frame…을 열면 해당 프레임에 Include/Exclude/Region 보정을 줄 수 있습니다. Apply Correction은 현재 프레임의 마스크만 바꾸며, 인접 프레임은 다시 추적해야 갱신됩니다. 보정 마스크는 다음 추적의 키프레임으로 사용됩니다. 중간 마스크를 보정하거나 취소하면 시작·끝 프레임의 기존 승인이 해제됩니다. 마스터 프레임의 확인은 유지되며, 전체 범위를 다시 승인하려면 시작·끝을 각각 검토해야 합니다.

보정을 취소하려면 해당 프레임에서 Advanced → Remove Current Mask Correction…을 선택하고 확인하세요. 최초 보정 전 추적 마스크가 복원되며, 보정 PNG와 증거 기록은 이력으로 남습니다. 인접 프레임을 다시 맞추려면 추적을 재실행하세요. 이전 추적 마스크 파일이 없으면 취소가 중단되며 기존 보정이 유지됩니다.

Color Matting은 신경망 추론이 아닙니다. 전경과 배경의 색이 비슷하거나 처음 선택한 마스크에 대상이 빠져 있으면 경계 품질에 한계가 있습니다. 실제 머리카락·블러·투명 물체의 최종 품질은 원본 위 합성과 알파 확인으로 판단해야 합니다. 이 기능은 사람의 품질 승인을 자동으로 대신하지 않습니다.

Include/Exclude 드래그는 실시간으로 마스크를 칠하는 기능이 아닙니다. 한 번의 드래그에서 최대 64개의 가이드 포인트를 만들고, **Generate**를 다시 눌러 새 제안을 확인해야 합니다. 드래그만으로 기존에 Accept한 마스크가 바뀌거나 승인되지는 않습니다.

자동 골격 감지는 별도 외부 포즈 모델이 설정되어야 하며, 이번 알파 기능 추가로 모델이 설치되지는 않습니다. 수동 Bone 가이드는 기존대로 사용할 수 있습니다.

## 2026-09-14 로컬 Neural Matting / Pose 설치

이 Mac에는 실제 ViTMatte Small ONNX와 MediaPipe Pose Lite 모델을 설치했다.
앱을 다시 시작하면 Pose는 자동 선택된다. 알파는 Advanced → Alpha →
Neural ONNX를 선택한 뒤 미리보기/Render로 실행한다. 현재 개발판에서는 선택이 레이어에 저장된다.
모델은 `~/.nova_layer/models/matting/neural_matting.onnx` 및
`~/.nova_layer/models/pose/pose_landmarker_lite.task`에 있으며 추론은 로컬에서 실행한다.

ViTMatte는 512×512 고정 입력이다. 영상의 비율을 유지해 축소하고 배경 패딩을 넣으며,
출력 패딩을 제거한 뒤 원래 크기로 보간한다. 출력 크기가 원본과 같아도
모델의 세부 묘사 해상도는 512 입력에 제한된다. 실제 640×360 영상 5프레임에서
SAM2 선택 → 검토 → 전파 → Neural 알파 → PNG 내보내기를 검증했다.
머리카락·모션 블러·긴 클립의 최종 품질 승인은 별도 시각 검토가 필요하다.

Pose는 사람용 2D 관절 제안이며 가려지거나 신뢰도가 낮은 관절을 생략한다.
목과 골반 중심은 양쪽 관절의 중점이다. 실제 거리나 깊이 신뢰도로 해석하지 않는다.
수동 Bone 가이드와 제안 Accept 검토 절차를 그대로 사용한다.

다른 환경에서는 `.[depth,pose,matting]` 의존성과 모델을 별도로 준비해야 한다.
변환 도구 `02_Source/tools/prepare_vitmatte_onnx.py`는 명시적으로 실행할 때만
고정 리비전의 원본을 다운로드하고 해시 및 PyTorch/ONNX 수치 일치를 검증한다.
변환에는 `.[depth,model-tools]`가 필요하며 앱 실행 중에는 다운로드하지 않는다.

## 샷 전환이 있는 영상

전파 전에 선택 구간에서 강한 화면 전환을 검사한다. 전환이 발견되면
`Possible shot change between frames …` 안내와 함께 전파를 중단한다.
Range Start/End를 한 샷으로 좁히고 대상을 다시 확인한 뒤 전파한다.
각 샷은 별도 프로젝트 또는 독립적인 가설로 작업하고, 이전 샷의 선택을
다른 카메라 화면에 그대로 이어 붙이지 않는다.

전파 중 연속된 두 마스크가 거의 겹치지 않으면, 면적이 같더라도 해당 프레임을
낮은 신뢰도로 표시해 아티스트 검토가 필요하도록 한다. 빠른 정상 움직임도
검토 대상으로 표시될 수 있으며, 이 신호만으로 대상이 바뀌었다고 단정하거나
마스크를 자동 삭제하지 않는다.

현재 연결된 221프레임 테스트 영상은 0–120과 121–220 두 구간으로 나뉜다.
이 번호는 앱의 0부터 시작하는 프레임 번호다. 전체를 한 번에 처리하면
파일 내보내기는 성공해도 후반부에 배경과 다른 인물이 섞이는 문제가 재현됐다.
새 검사는 그 전환을 추적 시작 전에 차단한다. 이 검사는 강한 하드 컷용이며,
디졸브·비슷한 구도의 편집·빠른 카메라 움직임을 완벽히 구별하지는 못한다.
최종 결과는 계속 직접 확인해야 한다.

Master Frame을 변경하면 기존 확정 마스크와 활성 전파 결과를 재사용하지 않는다.
새 프레임에서 Generate → 검토 → Accept를 거쳐야 한다. 이전 증거 기록과
버전별 렌더 파일은 보존된다. 같은 Master를 유지한 채 Range End를 줄이는
경우에는 기존 확정 대상을 사용할 수 있다.

두 번째 샷의 자동 Depth 제안에는 바닥과 다른 인물이 포함될 수 있다.
Accept 전에 마스크를 확인하고, Region을 대상 주변으로 좁힌 뒤 Include/Exclude로
보정하고 Generate를 다시 실행한다. 검증에서는 몸통·머리·다리 Include와
옆 인물 Exclude를 사용했다. 검토 없이 초기 제안을 일괄 승인하지 않는다.

범위를 줄여도 이전 렌더 버전은 기록으로 남는다. 새 범위의 전파와 렌더를
완료한 뒤 새 버전을 확인·내보내며, 이전 전체 구간 렌더와 혼동하지 않는다.

같은 Master를 유지하고 Range Start/End만 변경하면 승인된 마스터만 활성 결과로
남는다. 이전 전파·프레임 검증·시간별 골격 보정·추출 미리보기는 초기화된다.
새 범위에서 Propagate 후 필요한 프레임을 다시 검토해야 Render할 수 있다.
렌더 목록에는 저장된 프레임 범위가 표시되며 현재 범위와 다르면 Historical이
붙는다. Historical 렌더의 Verify/Export는 저장 당시 범위의 결과를 사용한다.

## 2026-11 경계 품질 개선: 고해상도 타일 매팅과 가장자리 색 제거

### Neural 매팅 타일 처리 (자동)

ViTMatte처럼 입력 크기가 고정된 모델은 이전에 프레임 전체를 512 안에 축소해
알파를 계산했다(1080p → 512×288). 이제 경계(unknown) 영역만 원본 해상도의
512 조각으로 나눠 추론하고 겹치는 부분을 부드럽게 합친다. 머리카락과 얇은 경계의
디테일이 원본 해상도로 남는다. 프레임 크기로만 결정되므로 한 샷은 항상 같은
방식이며, 이 방식의 렌더 기록에는 `neural_onnx_matting_tiled_v1`이 남는다.

- 조각 수만큼 추론하므로 CPU에서는 프레임당 시간이 늘어난다.
- 조각이 32개를 넘으면 필요한 만큼만 처리 해상도를 낮춘다(이전 방식보다 낮아지지 않음).
- 이전 방식: 환경 변수 `NOVA_MATTING_TILE_MODE=global`. 항상 타일: `tiled`.

### 추천 설정 프리셋 (Matte Edge Settings → Preset)

샷 종류를 고르면 검증된 설정이 아래 항목에 채워진다(알파 모드는 바꾸지 않는다). 채운 뒤에도
각 항목을 직접 고칠 수 있고, 고치면 Preset 표시가 Custom으로 돌아간다.

| 프리셋 | Edge region | Edge colour | Temporal smoothing |
|---|---|---|---|
| Hair / natural background | 8px (2026-11-29 변경, 이전 48px) | 켬 | Off |
| Blue / green screen | 48px | HR 모델이면 켬, lite면 끔 | Off |
| Fast motion / motion blur | 8px (2026-11-29 변경, 이전 48px) | HR 모델이면 켬, lite면 끔 | Standard |
| Flying hair / changing silhouette (신규) | 48px | HR 모델이면 켬, lite면 끔 | Standard |
| Defaults | 8px | 끔 | Off |

HR 모델(`birefnet_hr_matting_1024.onnx`)이 설치돼 있는지는 자동으로 확인한다. 머리카락이
중요한 샷은 알파 모드를 "BiRefNet HR matting"으로 두고 프리셋을 쓴다.

### 가장자리 색 제거 (Matte Edge Settings → Edge colour)

반투명 경계 픽셀에는 원래 배경색이 섞여 있어, 새 배경에 합성하면 테두리가 비친다
(halo). **Remove background colour from edges**를 켜면 경계 픽셀의 피사체 색을
다시 추정해(Fast Multi-Level Foreground Estimation, 선형 광에서 계산) 원래 배경색을
뺀다.

- Color/Neural 매팅 모드에만 적용된다. Mask refine 모드에서는 효과가 없다.
- 완전 불투명 픽셀은 원본 값 그대로, 완전 투명 픽셀은 원본 RGB 그대로 둔다.
- 출력은 계속 straight alpha다. Nuke 등에서는 기존처럼 Premult 후 합성한다.
- 1080p 기준 프레임당 약 0.3초, 4K 약 1.5초(피사체 크기에 따라 다름).
- 설정은 레시피에 저장된다(Project Schema 1.5). 1.4 이하 프로젝트는 자동으로
  열리며 기존 레시피는 원본 RGB(`source`)로 유지된다. 기존 렌더는 바뀌지 않으니
  새로 렌더해 비교한다.

### 모션 기반 추적 선택 (SAM2 전파, 기본 켜짐)

SAM2는 추적 중 프레임마다 후보 마스크 3개를 만들고 점수가 가장 높은 것을 고른다.
비슷한 인물이나 물체가 가까이 있으면 점수가 더 높은 방해물로 넘어갈 수 있다.
이제 대상의 박스 움직임을 칼만 필터로 예측하고, SAM 점수(85%)와 예측 위치 일치도(15%)를
섞어 후보를 고른다(SAMURAI 방식, Apache-2.0 아이디어를 NOVA에 맞게 재구현).

- 15프레임 연속 안정적으로 추적된 뒤에만 개입한다. 그전에는 SAM2 원래 선택을 따른다.
- 정방향·역방향 전파는 각각 따로 시작하고, Master와 보정 키프레임에서 기준을 다시 잡는다.
- 대상이 사라진 프레임이나 빈 마스크에서는 예측을 갱신하지 않는다.
- 모션 선택이 SAM2와 다른 후보를 고른 프레임은 전파 결과 provenance에
  `motion_override: true`로 기록된다. 해당 프레임을 우선 검토한다.
- 끄기: 환경 변수 `NOVA_SAM2_TRACKING_SELECTION=sam2`.

검증 상태: 인물 1명 샷(SAM2.1 tiny, CPU, 31프레임)에서 6프레임이 다르게 선택됐고,
차이는 경계 3~4% 수준이었다(앞 프레임 마스크와 더 이어지는 후보 선택). 비슷한 대상이
섞이는 샷(GIFT 0140 등)에서의 효과는 아직 측정하지 않았다. 두 설정으로 같은 샷을
전파한 뒤 `nova-sequence-quality`로 비교하는 것을 권장한다.

### BiRefNet HR 매팅 (알파 모드: "Alpha: BiRefNet HR matting")

BiRefNet(MIT)은 고해상도 이미지에서 머리카락·얇은 경계의 소프트 알파를 추정하는
모델이다. 원래 트라이맵 없이 화면의 두드러진 대상을 모두 분리하는 모델이므로,
NOVA는 다음과 같이 대상을 제한한다.

1. 확정된 대상(트라이맵 전경 + 경계 영역) 주변만 여유를 두고 잘라낸다.
2. 잘라낸 영역을 모델 해상도(1024×1024)로 추론한다.
3. 결과는 경계 영역에만 쓰이고, 확정 전경/배경은 그대로 유지된다
   (Matte Edge Settings의 Known regions가 켜진 경우). 옆 사람이 섞여 들어오지 않는다.

모델 준비(한 번만):

```bash
git clone https://github.com/ZhengPeng7/BiRefNet ~/src/BiRefNet
python 02_Source/tools/prepare_birefnet_onnx.py \
  --birefnet-repo ~/src/BiRefNet --source-revision "$(git -C ~/src/BiRefNet rev-parse HEAD)" \
  --weights 03_AI/models/birefnet/BiRefNet_lite-matting-epoch_110.pth \
  --output ~/.nova_layer/models/matting/birefnet_lite_matting_1024.onnx
```

또는 `NOVA_BIREFNET_ONNX_MODEL`에 ONNX 경로를 지정한다. 변환 도구는 PyTorch 원본과
ONNX 출력을 비교해 오차가 0.01을 넘으면 실패한다(2026-11-24 lite 변환: 최대 1.8e-5).
`[ai]` 의존성(torch)과 BiRefNet 저장소의 requirements(timm, einops, kornia)가 필요하다.

**HR 모델(권장).** BiRefNet 원본 matting 가중치(Swin-L, `BiRefNet-matting-epoch_100.pth`)를
변환한 `birefnet_hr_matting_1024.onnx`(930MB)가 `03_AI/models/birefnet/`에 있다.
`~/.nova_layer/models/matting/`에 복사하면 lite보다 **우선 사용**된다(둘 다 있으면 HR).

```bash
cp 03_AI/models/birefnet/birefnet_hr_matting_1024.onnx ~/.nova_layer/models/matting/
```

- 2026-11-25 비교(`06_Test/reports/birefnet_trial/lite_vs_hr.jpg`): 빠른 움직임으로 흐려진
  머리 윗부분(LIE_103 f129/f131)을 lite는 반투명하게 낮춰 잡아 얼룩·청록 기운이 생겼지만,
  HR은 깨끗하게 분리했다. 블루스크린 머리카락은 가닥(불투명)과 틈(투명)을 훨씬 분명하게
  나눈다. 깨끗한 프레임은 lite와 거의 같다.
- 비용: CPU 2코어 기준 프레임당 약 30~38초(lite의 약 5배), 메모리 약 6GB.
  Mac에서는 CoreML 벤치마크로 확인하고, Windows 3090에서는 CUDA로 실행된다.
- HR로 렌더하면 빠른 움직임 샷의 Edge colour 문제(위 항목)도 줄어든다.
- 직접 변환: 위 명령에서 `--weights .../BiRefNet-matting-epoch_100.pth --backbone swin_v1_l
  --output ~/.nova_layer/models/matting/birefnet_hr_matting_1024.onnx`. 메모리 7GB 환경에서도
  `--stage export` 후 `--stage verify`로 나눠 실행하면 된다(최대 오차 8.3e-5).

- 렌더 기록 알고리즘: `birefnet_crop_matting_v3`, 모델 지문이 함께 저장된다.
- 경계 영역 밖을 바로 0으로 자르지 않고, 같은 폭(Edge region 값)만큼 거리에 따라 서서히
  0으로 줄인다. 밴드보다 길게 뻗은 머리카락이 직선으로 잘리지 않는다.
- **머리카락 샷 권장 설정 (2026-11-29 개정):** 정적인 머리카락은 Edge region 8px(Hair 프리셋),
  머리카락이 마스크 밖으로 날려 모양이 바뀌는 샷은 48px(Flying hair 프리셋). 정답 벤치마크에서 48px는 그 경우에만 유리했다.
  - 자연 배경(하늘·실내 등): Edge colour(가장자리 색 제거)를 켜면 경계 halo가 줄어든다.
  - **블루/그린스크린:** HR 모델이면 Edge colour를 **켠다**. HR은 알파가 정확해서 반투명
    머리카락의 스크린 색이 거의 0으로 빠진다(푸른 기운: 켬 +1~4, 끔 +13~17, 단순
    despill은 −15로 과하게 빠짐; `hair_plate/hair_edge_colour_hr.jpg`). lite 모델이면 끄고
    합성 단계에서 despill한다. lite는 모션 블러가 있는 가는 머리카락의 알파를 낮게 잡아,
    색 제거가 스크린 색을 과하게 빼고 반대색(블루스크린 → 주황)으로 넘어간다.
  - **빠른 움직임으로 경계가 크게 흐려진 샷:** Edge colour를 끈다. 모션 블러 부분은 BiRefNet이
    알파를 낮게 잡는 경향이 있고, 이때 가장자리 색 추정이 그 오차를 키워 정수리 등에 짙은
    청록·남색 얼룩을 만든다(LIE_103 f129). 원본 색이 더 자연스럽다.
- 속도: lite 모델, CPU 기준 프레임당 약 5~6초(검증 VM). Mac에서는 별도로 측정한다.
- 가장자리 색 제거(Edge colour)와 함께 쓰면 경계 halo까지 정리된다.
- 첫 실측(07_Build first-shot 프레임 2): 색상 매팅보다 반투명 픽셀이 적게(2,818 대 10,555)
  나와 경계가 더 또렷했다. 품질 우열은 아직 육안 검토 전이다
  (`06_Test/reports/birefnet_trial/birefnet_vs_color_frame2.png`).


화면 위아래(또는 좌우)의 검은 레터박스 띠는 자동으로 감지해 확실한 배경으로 처리한다
(provider 1.6.0, 렌더 진단의 `letterbox_bars`). 리뷰용 comp처럼 띠에 슬레이트 글자가 있어도
감지되며, 피사체 마스크가 띠 안으로 들어가거나 화면 전체가 어두운 장면이면 건너뛴다.
경계 밴드와 falloff 거리는 정확한 유클리드 거리로 계산한다(provider 1.5.0). 예전 팔각형 근사는
모델 알파가 밴드 밖까지 클 때 수직·45° 직선 계단을 남겼다(`hair_plate/stairs_fix.jpg`).
경계 밴드 양쪽 끝은 잘라내지 않고 부드럽게 이어 붙인다. 바깥쪽은 밴드 폭만큼 0으로, 안쪽(확실한
전경)은 밴드 폭의 1/4만큼 1로 서서히 바뀐다. 그래서 빠르게 움직여 흐려진 머리 윗부분에 호 모양
경계가 생기지 않고, 반투명 머리카락 속에 흰 조각이 박히지 않는다(provider 1.4.0).
### 매팅 가속 (CoreML / CUDA)

Neural·BiRefNet 매팅은 ONNX Runtime으로 실행된다. 기본값(`auto`)은 NVIDIA GPU가 있으면
CUDA, 없으면 CPU다. Apple GPU(CoreML)는 모델별로 결과를 확인한 뒤 켜는 옵트인이다.

1. 렌더할 Mac에서 비교한다.
   ```bash
   python 02_Source/tools/benchmark_onnx_providers.py ~/.nova_layer/models/matting/birefnet_lite_matting_1024.onnx
   ```
   CPU 대비 속도와 최대 알파 차이를 표로 보여 준다. 차이가 허용치(기본 0.002) 이하이면
   `recommend: yes`로 표시된다.
2. 권장된 경우 `NOVA_ONNX_PROVIDER=coreml`로 NOVA를 실행한다(`cuda`, `cpu`도 가능).
   CoreML은 GPU 저정밀 누적을 끈 MLProgram 형식으로 실행하고, 지원하지 않는 연산은 CPU로
   처리된다. 요청한 가속기가 없으면 조용히 CPU로 바꾸지 않고 오류를 낸다.
3. 실제 사용 장치는 렌더 진단의 `execution_provider`에 기록된다.

### 알파 떨림 줄이기 (Matte Edge Settings → Temporal smoothing)

빠르게 날리는 머리카락처럼 프레임마다 알파가 미세하게 떨리면 Matte Edge Settings에서
**Temporal smoothing**을 Standard 또는 Strong으로 바꾸고 클립을 렌더한다(기본값 Off).
렌더 안에서 각 프레임을 한 프레임 늦게 처리하며, 결과와 설정은 렌더 진단의
`temporal_smoothing` 항목에 남는다. 한 프레임 미리보기에는 적용되지 않는다. OpenCV가 없으면
조용히 건너뛰지 않고 렌더가 오류로 멈춘다. 프로젝트 Schema는 1.6이 된다.

이미 내보낸 RGBA/알파 시퀀스에는 같은 처리를 별도 명령으로 적용할 수 있다. 앞뒤 프레임의 알파를 움직임(optical flow)만큼 옮겨 현재 프레임과 섞되,
움직임 추정이 믿을 만하고 값 차이가 작은 곳만 섞는다. 실제로 바뀐 부분은 그대로 둔다.

```bash
nova-temporal-smooth --source 원본프레임폴더 --alpha 알파폴더 --output 결과폴더 --strength 0.8 --tau 0.3
```

- 기본값(0.5 / 0.12)은 렌더의 Standard, 0.8 / 0.3은 Strong과 같다.
- RGBA 입력은 RGB를 그대로 두고 알파만 바꾼다. 결과 폴더의 JSON에 프레임별 변화량이 남는다.
- 정답이 있는 테스트에서 떨림 오차를 38~41% 줄였고, 떨림이 없을 때는 거의 바꾸지 않았다.
  느린 샷에서는 독립 지표로 떨림이 18% 줄었다. 딱딱한 경계는 움직이지 않는다(픽셀당 최대 약 0.11 변화).
  실제 머리카락 플레이트에서는 개선이 독립 지표로 확실히 확인되지는 않았으므로, 납품 전
  컴프에서 움직이는 경계를 반드시 확인한다.

## 2026-11-29 샷 분석과 설정 추천 (Analyze shot)

**Matte Edge Settings → Analyze shot**: 확정된 마스크가 있는 프레임 몇 장(연속 프레임 쌍 3개)에서
스크린 색(피사체 주변 15–80 px 링), 경계의 미세 디테일, 움직임(마스크 중심 이동·겹침)을 재고,
프리셋과 **Input resize**를 이유·근거(연구 기록 이름)와 함께 추천합니다. **Apply recommendations**를 누르면
위 칸들이 채워지고, Save해야 반영됩니다. 자동으로 바뀌는 것은 없습니다.

- **Input resize** (BiRefNet 전용, Schema 1.8 레시피 항목): `Bilinear (steadier)` 기본 / `Bicubic (sharper edges)`.
  키잉 정답 7개 클립 중 6개에서 bicubic이 경계 오차가 낮았고(짧은 머리 −5%), 그린스크린에서는 깜빡임이 2–5% 늘었습니다.
- 현재 규칙(`shot_rules_v1`): 스크린이 둘레의 38% 이상 → screen 프리셋 + bilinear; 빠른 움직임 → motion + bilinear;
  그 외 자연 배경 → hair(디테일 많음) 또는 default + bicubic. 둘레 30–45%는 "borderline"으로 표시되니 직접 확인하세요.
- 한계: 규칙 기준값은 9개 클립에서 정했습니다(같은 클립으로 확인, 별도 검증 세트 없음). 프리셋 추천은 기존 시험 결과를
  따르지만, 이 9개 클립의 정답으로 직접 검증한 것은 Input resize뿐입니다.

### 규칙 v2 (2026-11-29, 프리셋 검증 후)
정답 벤치마크로 확인해 보니 **48 px 경계 영역(hair/screen/motion 프리셋)은 빠르게 날리는 긴 머리에서만 유리**했고,
다른 모든 샷에서는 기본 8 px가 더 정확했습니다(예: 짧은 머리 0.0322 vs 0.0407, 실제 SAM 마스크로도 같음).
그래서 Analyze shot은 이제 프리셋이 아니라 설정별로 추천합니다.
- 빠른 움직임: Edge region 48 px + Temporal smoothing Standard + Input resize Bilinear
- 그 외: Edge region 8 px + 평활 Off + Bicubic (스크린이면 Bilinear, Edge colour 추정 켬)
- 스크린 샷에서 경계가 시간적으로 흔들리면 48 px가 더 안정적이었습니다(정확도는 8 px가 높음).
이 결과에 따라 **Hair 프리셋을 8 px로 바꿨습니다**(Screen·Fast motion은 48 px 유지). 이전 프로젝트의 레시피 값은
그대로이며, 프리셋을 다시 고를 때만 새 값이 들어갑니다.

### 규칙 v3 (2026-11-29, 빠른 움직임 검증 후)
키를 딴 피사체를 0–48 px/프레임으로 움직이고 모션 블러를 물리적으로 합성한 정답 클립으로 확인한 결과,
**빠르게 움직여도 모양이 그대로면 8 px가 약 절반의 오차**였습니다. 48 px가 유리했던 것은 머리카락이 날려
**실루엣 모양이 프레임마다 바뀌는** 경우뿐입니다. Analyze shot은 이제 연속 프레임의 "모양 변화"(중심을 맞춘 뒤 마스크
차이)가 3.5% 이상일 때만 48 px를 추천하고, 움직이기만 하면 8 px + 시간 평활 Standard를 추천합니다.

### 프리셋 정리 (2026-11-29)
- **Fast motion**: 48 → **8 px** + 시간 평활 Standard (빠른 강체 움직임·모션 블러에서 48 px는 오차가 약 2배).
- **Flying hair / changing silhouette** (신규): 48 px + 시간 평활 Standard. 머리카락·천이 마스크 밖으로 날려 모양이 바뀌는 샷용.
- Hair 8 px, Screen 48 px, Defaults 8 px는 그대로. Analyze shot의 "모양 변화" 판정이 Flying hair에 해당하는 설정을 추천합니다.

### 규칙 v4 (2026-11-29, 처음 보는 클립으로 검증 후)
규칙을 만들 때 쓰지 않은 바람에 날리는 긴 머리 클립(LIE_101_012)으로 검증했습니다. v3는 모양 변화 4.0%로 48 px를
추천했지만 실제로는 **8 px가 27% 더 정확**했습니다(0.0836 vs 0.1142). 48 px가 이긴 클립은 지금까지 1개뿐이므로
Analyze shot은 이제 **항상 8 px를 추천**하고, 모양 변화가 크면 시간 평활 Standard와 함께 "가닥이 잘리면 Flying hair
프리셋을 시도하라"는 안내만 합니다. Flying hair 프리셋은 수동 선택용으로 남겨 둡니다.

### 규칙 v5 (2026-11-29, 실제와 비슷한 마스크로 재검증 — v4 철회)
v4의 근거였던 검증은 키에서 잘라 낸 **이상적인 마스크**를 써서 8 px에 유리했습니다. 트래커처럼 경계가 2 px 정도 어긋난
모델 마스크(IoU 0.95–0.98)로 다시 재니, 모양이 변하는 긴 머리 두 클립에서 48 px가 이겼고(0.101 vs 0.132, 0.131 vs 0.141)
짧은 머리 클립에서는 8 px가 이겼습니다. 그래서 Analyze shot은 다시 **모양 변화 3.5% 이상이면 48 px**를 추천합니다
(5개 중 4개 클립에서 더 나은 쪽, 평균 오차 0.0796 — 클립별 최선 0.0791, 항상 8 px 0.0880).

### 규칙 v6 (2026-11-30, 실제 SAM 마스크·원본 정답으로 최종 검증)
v5의 근거는 트래커를 흉내 낸 대용 마스크였습니다. 실제 SAM 2.1 마스크로 23개 구간을 다시 재니
(키 정답, 촬영 원본 선형 키, 컴포지터 작업 매트 정답) **8 px가 20개에서 더 정확**했고, 평균 경계 오차는
항상 8 px 0.0764, v5 규칙 0.0809, 구간별 최선 0.0748이었습니다. 48 px는 몸에서 떨어져 움직이는 긴 머리 3구간에서만
이겼고, 모양 변화나 마스크 밖 알파 양으로는 그 경우를 미리 가려내지 못했습니다.
그래서 Analyze shot은 이제 **항상 8 px**를 추천합니다. 모양이 크게 변하는 샷에서는 시간 평활(Standard)을 함께 추천하고,
"깜빡임이 거슬리면 Flying hair(48 px)를 고르라"는 안내를 붙입니다 — 48 px는 대부분의 구간에서 깜빡임이 15–25% 적었습니다.



## 2026-11-30 사람별 매팅 (Subjects: Each person separately)

**Matte Edge Settings → Subjects**: 여러 사람을 한 번에 선택한 레이어(군중, 그룹 로토 대체)에 씁니다.
- **Together (one subject)** — 기본값. 선택 전체를 하나로 매팅합니다.
- **Each person separately (crowds)** — 렌더할 때 선택이 가장 큰 프레임에서 ComfyUI의 SAM 3.1로 사람을 찾아
  선택 안의 사람별로 나누고(사람으로 안 잡힌 가방 등은 따로 한 조각), 조각마다 추적·매팅한 뒤 합칩니다.
  추적 결과는 확정된 선택(+8 px) 밖으로 나가지 않습니다.
- 근거: 기차역 군중 실제 플레이트에서 외주 로토 대비 경계 오차 −13% / −26%. 한 번에 자르면 사람 하나하나가
  낮은 해상도로 매팅돼 가장자리가 깎였습니다.
- **2026-12-01 갱신 (per_person_v2)**: 사람별 조각만 합치면 추적이 놓친 사람(예: 아이 뒤 검은 코트의 어른)이
  구멍으로 빠지고 프레임 전체 오차가 25% 나빠졌습니다. 그래서 이제 렌더할 때 **선택 전체도 함께 매팅해 사람별 결과와
  합칩니다**(더 진한 쪽). 군중 두 구간에서 Together 대비 가장자리 −32% / −31%, 프레임 전체 −32% / −29%,
  놓친 피사체 픽셀 −67% / −46%. 대신 사람 사이 배경에 알파가 조금 더 남고(+23% / +46%), 9명 샷에서 약 12배 느립니다.
  군중 로토 대체에는 이 옵션을 권장합니다.
- 조건과 한계: ComfyUI에 SAM 3 체크포인트가 있어야 하고(없으면 렌더가 이유와 함께 멈춥니다), 사람 수만큼
  느려집니다. 단일 프레임 미리보기는 지금처럼 함께 매팅합니다. 가려졌다가 다시 나타나는 사람은 아직 다시 찾지 않습니다.
- 프로젝트 스키마 1.9 (이 항목 추가). 이전 프로젝트는 자동으로 "Together"가 됩니다. NOVA Comp는 1.9 스냅샷을 받습니다.
