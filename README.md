# Paradex 1 운영 브랜치

`rig/paradex1`은 mainpc와 capture12·13·14·15·16·18의 촬영 코드를 함께 관리한다.
팀 기본 브랜치는 별도로 유지한다. 실험용 replay, 정책 추론, BHand 식별, 오프라인 처리와 구형 촬영 GUI는 기존 브랜치에서 찾을 수 있다.

## 실행 경로

| 기능 | 진입점 | 참고 |
| --- | --- | --- |
| 카메라 데몬 | `src/camera/server_daemon.py` | [Aravis 및 GStreamer](docs/camera/aravis_gstreamer_capture_pc.md) |
| 원격 뷰어 | `src/camera/live_viewer.py` | [단일 화면과 그리드](docs/manual/camera-live-viewer.md) |
| 사람 손 촬영 | `src/dataset_acquisition/hri/capture_hand.py` | [텍스트 기록](docs/manual/capture-text-annotation.md) |
| 로봇 촬영 | `src/dataset_acquisition/hri/capture_robot.py` | [프리셋과 사용법](docs/manual/robot-capture.md), [MANUS 및 VIVE](docs/manual/vive-manus-receiver.md), [페달과 Allegro](docs/manual/allegro_v5_manus_vive.md), [양손 배선](docs/manual/inspire-bimanual-wiring.md) |
| 카메라 단독 사진·영상 | `src/camera/capture.py` | [사용법](#카메라-단독-촬영) |
| 단발 RGB 및 C2R | `src/object6d/image_remote.py` | `src/validate/robot/validate_c2r.py` |
| 보정 상태 확인 | `src/calibration/extrinsic/check.py` | [ChArUco 검사와 판정 기준](docs/manual/check-calibration.md) |
| 보정 | `src/calibration/{intrinsic,extrinsic,handeye/xarm,allinone}` | PySpin 보정 및 복구 도구는 유지 |
| NAS 큐 | `src/util/upload_video/process.py` | [서비스와 큐](src/util/upload_video/UPLOAD_QUEUE.md), [검증과 SSD 정리](docs/manual/safe-video-upload.md) |

xArm, Allegro V5, Wuji, Inspire DFTP 및 F1 경로를 포함한다. 입력은 MANUS·VIVE와 키보드·페달을 사용한다.
Allegro의 기본 30 Hz는 명령 갱신 빈도다. 관절 속도 제한으로 해석하면 안 된다.

## 카메라 단독 촬영

mainpc에서 robot 환경과 capture PC 데몬을 준비한다. 다른 촬영 세션이 종료된 뒤 저장소 루트에서 아래 명령 중 하나를 실행한다. 로봇, MANUS, VIVE, 페달은 필요 없다.

```bash
python src/camera/capture.py image
python src/camera/capture.py video --duration 10
python src/camera/capture.py video --capture_root my_dataset --name scene1
```

- 실행 즉시 한 회차를 시작한다. `--dry-run`은 저장 예정 경로만 표시한다.
- 사진은 카메라당 한 장씩 NAS의 `~/shared_data/capture/camera_only/image/<번호>/raw/images/<시리얼>.png`에 저장한다. 하드웨어 동기 없이 JPEG를 디코딩해 PNG로 저장한다.
- 영상은 기존 CaptureSession의 30 Hz 동기 촬영을 사용한다. 시작 검증 후 지정 시간 동안 녹화하므로 실제 길이는 조금 다를 수 있다. 시간을 생략하면 Enter 또는 Ctrl+C로 저장하고 종료한다.
- 기본 영상 메타데이터 경로는 `~/shared_data/capture/camera_only/video/<번호>/`다. 영상은 SSD에 기록한 뒤 업로드 큐에서 별도로 전송한다. 두 모드 모두 cam_param과 C2R.npy를 저장한다.
- 시작 실패 시에도 진단을 위해 생성된 폴더는 남긴다. 같은 이름으로 다시 실행하면 다음 번호를 쓴다.

## 환경과 전환

- mainpc는 기존 robot 환경과 ROS 오버레이, capture PC는 flir_env 및 시스템 GI를 사용한다. 소스 체크아웃에서 실행한다. setup.py만으로 장비 환경이 구성되지는 않는다.
- 각 호스트의 system/current는 Git에서 제외한다. system/paradex1은 참고용이며 실제 장비별 설정을 덮어쓰지 않는다.
- 운영 전환 시 데몬과 사용자 서비스, 셸 명령 및 editable 설치가 참조하는 경로를 함께 확인한다. 동일 장비에 데몬이나 제어 프로세스를 중복 실행하지 않는다.
- 기존 모듈명 paradex.dataset_acqusition과 CLI 경로는 외부 스크립트 호환을 위해 유지한다.

## 장비 없는 검사

저장소 루트에서 해당 환경을 활성화한 뒤 실행한다.

```bash
# mainpc
PYTHONPATH="$PWD:$PWD/src/util/upload_video" python -m pytest -q tests src/util/upload_video/test_{store,dashboard}.py
node --test tests/test_live_viewer_grid.mjs

# capture PC에서 GI와 cv2를 모두 import할 수 있는 환경
PYTHONPATH="$PWD" python -m unittest discover -s tests -p 'test_aravis_tracker_stream.py'
PYTHONPATH="$PWD" python -m unittest discover -s tests -p 'test_aravis_gstreamer_capture.py'
```

## capture PC 배포

mainpc의 temp_id 계정에서 `~/paradex-rig`의 rig/paradex1 커밋을 사용한다.
공통 설정 원본은 `system/paradex1/{camera,pc,charuco_info,optional_cameras,network.capture}.json`이다.
mainpc의 network.json과 각 호스트의 hecalib는 그대로 둔다.
공통 파일 변경은 커밋 전에도 system/current와 사용자별 optional_cameras.json에 반영된다.
코드 변경은 먼저 커밋한다. 데몬이 모두 켜져 있으면 배포 중 미리보기가 잠시 끊긴다.
모두 꺼져 있으면 그대로 유지한다. 배포 동안 새 세션을 시작하지 않는다.

- `deploy-capturepc --check`로 6대의 저장소, 설정, 업로더 잠금, 마운트와 카메라 점유를 확인한다.
- `deploy-capturepc`로 SSH와 rsync를 사용해 Git 이력 한 단계만 포함한 체크아웃을 배포한다.
- 각 capture PC의 기존 저장소 전체는 `~/.local/state/paradex/releases/<배포번호>/previous`에 남는다.
  mainpc의 배포 기록은 `~/.local/state/paradex/deploy/<배포번호>`에 있다.
- 장애 시 자동 복구를 시도한다. SSH 단절이나 촬영 점유로 복구가 중단되면 해당 배포번호의 previous와 previous.json을 확인한다.
- 최초 이전에만 `--bootstrap`을 사용한다. 이후 로컬에서 변경한 추적 파일이 있으면 배포를 거부한다.
