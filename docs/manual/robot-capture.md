# 로봇 촬영 CLI

mainpc의 `~/paradex-rig`에서 robot 환경을 사용한다. 기존 CLI 이름과 옵션을 유지한다.
아래 예시는 모두 장비를 열지 않는 설정 확인용이다. `--dry-run`을 제거하면 촬영 대기 중에도 텔레옵이 실행될 수 있다.
실행 전 다른 제어 세션이 없는지, 장비 구성·동작 공간·비상정지 상태가 맞는지 확인한다.

```bash
cd ~/paradex-rig
conda activate robot
cli=src/dataset_acquisition/hri/capture_robot.py
python "$cli" --help
python "$cli" --help-all
python "$cli" --robot allegro --pedal --capture_root trial --name test --dry-run
python "$cli" --robot wuji --retarget hybrid --pedal --no-camera --name test --dry-run
python "$cli" --robot inspire_bimanual --dynamic-name --dry-run
python "$cli" --robot inspire_f1 --tactile --no-arm --no-vive --name test --dry-run
```

## 프리셋과 기존 옵션

| 프리셋 | 기존 옵션 | 기본 매핑 | `--retarget` 선택지 |
|---|---|---|---|
| allegro | `--hand allegro_v5` | calibrated | calibrated, direct, dexpilot, legacy-0818 |
| wuji | `--hand wuji` | optimization | optimization, direct, hybrid |
| inspire | `--hand inspire_dftp` | calibrated | calibrated, manus, dexpilot |
| inspire_bimanual | `--hand inspire_dftp --hand-side bimanual` | calibrated | calibrated, manus, dexpilot |
| inspire_f1 | `--hand inspire_f1` | 기존 F1 매핑 | 별도 선택 없음 |

- `--robot` 생략 시 기존 기본값은 오른손 Allegro V5와 xArm이다. `--no-arm`은 `--arm none`과 같다.
- 혼합 양손은 기존 옵션을 쓴다. 예를 들어 `--hand-side bimanual --hand-left inspire_dftp --hand-right allegro_v5 --allegro-retarget dexpilot --inspire-retarget manus`로 각 손을 설정한다. `--hand-left none`은 왼손을 끈다.
- Inspire DFTP 오른손 단독은 기본 USB다. 왼손·양손은 기존 Modbus TCP 경로를 쓴다. IP와 인터페이스는 system/current/network.json에서 읽는다.
- Allegro V5는 기본 촉각 기록과 30 Hz 목표 갱신을 유지한다. 목표 갱신 빈도는 관절 속도 제한이 아니다.
- `--preview`는 녹화와 미리보기를 함께 켠다. `--no-camera`는 동기 발생기와 타임스탬프 장치도 열지 않는다.
- 한 손은 `--pedal`로 가운데 페달을 사용하며 양손은 항상 가운데 페달을 사용한다. `--solo`는 외측 페달에 촬영 시작·저장과 주석 입력을 연결한다. 한 손에서 가운데 페달도 쓰려면 `--solo --pedal`을 함께 준다.
- 키보드는 c로 녹화 시작, s로 저장, q로 종료한다. 저장 직후 무결성 확인과 주석 입력이 이어진다. `--dynamic-name`으로 다음 회차의 이름을 바꿀 수 있다.

## 설정 변경

낮은 우선순위부터 `configs/capture/default.yaml` → 선택한 프리셋 → `--config` 파일 → 반복 가능한 `--set` → 명시적인 CLI 옵션 순서로 적용한다. `--set` 값은 YAML 문법으로 읽는다. 손을 바꿀 때는 프리셋을 함께 바꾸고 다른 계열의 매핑 설정이 남아 있지 않은지 확인한다.

```yaml
# trial.yaml
recording:
  capture_root: trial
  name: test
control:
  pedal: true
camera:
  preview: true
hand:
  tactile: true
retargeting:
  method: calibrated
  command_rate_hz: 30
```

```bash
python "$cli" --robot allegro --config trial.yaml --set retargeting.command_rate_hz=60 --dry-run
```

설정 검사는 ROS, USB, 카메라 연결 여부나 실제 보정 파일을 검증하지 않는다.
실제 촬영에는 기존 드라이버, 카메라 데몬과 장비별 보정 설정이 필요하다.

## 코드 위치

`paradex/dataset_acqusition/robot_capture/`에서 arguments.py는 CLI, config.py와 validation.py는 설정 병합·검증을 맡는다.
robots/는 장비별 옵션을 기존 CaptureSession 인자로 변환한다. cli.py가 장치 수명과 정리를 관리하고
input_control.py, preview.py, recorder.py가 각각 입력, 시각화, 회차 관리를 맡는다.
실시간 제어는 기존 capture.py에, 텍스트 주석은 text_annotation.py에 있다.

## 회차별 설정 기록

`capture_robot.py`는 녹화 시작 요청 시 해당 회차 폴더에 두 파일을 먼저 기록한다.
기존 번호의 폴더가 이미 있거나 기록에 실패하면 덮어쓰지 않고 녹화 전에 중단한다.
시작 중 실패해도 두 파일은 남을 수 있으므로 영상 저장 완료 여부는 별도로 확인한다.

- `capture_config.yaml`의 arguments는 프리셋, 사용자 YAML, --set, CLI를 병합한 값이다. hands는 좌우 손 선택, middle_pedal은 실제 가운데 페달 사용 여부, session은 이벤트 객체를 제외한 CaptureSession 생성 인자다. 이 파일은 실험 기록용이며 --config 입력 스키마와 다르다.
- `capture_metadata.json`은 Python 실행 파일과 스크립트를 포함한 argv, 복사용 command, 작업 경로, Git 커밋·브랜치·수정 여부, 요청 시각, 이름과 회차 번호를 담는다. --dynamic-name으로 바꾼 이름은 회차마다 갱신하며 argv는 최초 명령 그대로 유지한다.
