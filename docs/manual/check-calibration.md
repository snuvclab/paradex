# ChArUco 카메라 보정 확인

mainpc에서 다른 촬영을 종료하고 capture PC 데몬을 준비한다. 기존 ChArUco 보드를 작업 영역에 놓고 여러 카메라에서 잘 보이도록 고정한다.
일반 사진은 하드웨어 동기 없이 순차적으로 도착할 수 있으므로 저장이 끝날 때까지 보드를 움직이지 않는다.

```bash
cd ~/paradex-rig
conda activate robot
python src/calibration/extrinsic/check.py
```

기본 동작은 활성 카메라별로 전체 해상도 사진 한 장을 찍는 것이다.
사진과 report.json은 `~/shared_data/calibration_checks/<시각>/` 아래에 저장한다. 기존 보정값을 변경하지 않는다.
`~/shared_data/cam_param`의 날짜 이름 폴더 중 intrinsics.json과 extrinsics.json이 모두 있는 최신 폴더를 사용한다.
특정 기준을 쓰려면 `--cam-param 20261224_101520`을 지정한다.

## 결과 해석

한 카메라를 검사할 때 그 카메라의 코너는 삼각측량에서 제외한다. 다른 두 대 이상으로 동일한 코너의 공간 위치를 추정하고 검사 대상 카메라의 왜곡 보정된 픽셀 좌표와 비교한다.
표의 points는 비교한 코너 수, median과 p95는 오차의 중앙값과 95백분위수다.

- PASS (종료 코드 0) — 평가 대상 모두 비교점 8개 이상, 중앙값 2px 이하. 관측된 영역에서 카메라 간 정합이 양호하다.
- CHECK (1) — 기준 초과 카메라가 있다. 보드 흔들림·반사·가림을 줄이고 다른 위치에서도 반복한다. 같은 카메라가 계속 높으면 고정 상태와 렌즈를 점검하고 재보정한다.
- INCONCLUSIVE (2) — 재보정 필요 여부를 판단할 관측이 부족하다. 가려진 카메라를 향해 보드를 돌린 뒤 다시 확인한다. CHECK와 동시에 발생할 수 있으므로 개별 행도 본다.

기존 검증 도구의 2px 경고 기준을 사용하며 `--threshold`와 `--min-points`로 조정한다.
사진을 받지 않은 선택 카메라는 검사 밖이다. 전체 리그가 함께 이동하거나 로봇 베이스가 움직인 경우는 검출할 수 없다. 절대 좌표계와 C2R은 별도로 검증한다.

## 보드 방향을 바꿔 확인하기

```bash
python src/calibration/extrinsic/check.py --shots 3
```

첫 촬영은 즉시 진행한다. 이후 안내가 뜨면 보드 자세를 바꾸고 정지시킨 뒤 Enter를 누른다. 각 자세의 오차를 따로 계산한 뒤 카메라별로 합친다.

기존 원본 사진만 사용할 때는 아래처럼 실행한다. 카메라에 연결하지 않는다. 각 디렉터리는 한 자세의 왜곡 보정 전 `<시리얼>.png` 사진을 담아야 한다.

```bash
python src/calibration/extrinsic/check.py \
  --images ~/shared_data/extrinsic/20261224_101520/{0,9}/images
```

오프라인 결과를 저장하려면 `--report 새파일.json`을 추가한다.
