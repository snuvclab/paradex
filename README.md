# Paradex 1 운영 브랜치

`rig/paradex1`은 mainpc와 capture12·13·14·15·16·18의 촬영 코드를 함께 관리한다.
팀 기본 브랜치는 별도로 유지한다. 실험용 replay, 정책 추론, BHand 식별, 오프라인 처리와 구형 촬영 GUI는 기존 브랜치에서 찾을 수 있다.

## 실행 경로

| 기능 | 진입점 | 참고 |
| --- | --- | --- |
| 카메라 데몬 | `src/camera/server_daemon.py` | [Aravis 및 GStreamer](docs/camera/aravis_gstreamer_capture_pc.md) |
| 원격 뷰어 | `src/camera/live_viewer.py` | [단일 화면과 그리드](docs/manual/camera-live-viewer.md) |
| 사람 손 촬영 | `src/dataset_acquisition/hri/capture_hand.py` | [텍스트 기록](docs/manual/capture-text-annotation.md) |
| 로봇 촬영 | `src/dataset_acquisition/hri/capture_robot.py` | [MANUS 및 VIVE](docs/manual/vive-manus-receiver.md), [페달과 Allegro](docs/manual/allegro_v5_manus_vive.md), [양손 배선](docs/manual/inspire-bimanual-wiring.md) |
| 단발 RGB 및 C2R | `src/object6d/image_remote.py` | `src/validate/robot/validate_c2r.py` |
| 보정 | `src/calibration/{intrinsic,extrinsic,handeye/xarm,allinone}` | PySpin 보정 및 복구 도구는 유지 |
| NAS 큐 | `src/util/upload_video/process.py` | [서비스와 큐](src/util/upload_video/UPLOAD_QUEUE.md), [검증과 SSD 정리](docs/manual/safe-video-upload.md) |

xArm, Allegro V5, Wuji, Inspire DFTP 및 F1 경로를 포함한다. 입력은 MANUS·VIVE와 키보드·페달을 사용한다.
Allegro의 기본 30 Hz는 명령 갱신 빈도다. 관절 속도 제한으로 해석하면 안 된다.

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
