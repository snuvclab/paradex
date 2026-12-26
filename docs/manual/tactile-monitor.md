# 촉각 장갑(26채널) 실시간 모니터

센서 고정, 배선 접촉 불량, 데이터 끊김을 녹화 중에 바로 알려준다. 표준 라이브러리와 numpy만 쓴다.

## 실행

`robot` conda 환경, `~/paradex`에서:

```bash
# 캡처와 함께: capture_hand.py 를 평소처럼 켜고 다른 터미널에서
python src/util/tactile_monitor.py --open

# 캡처 없이 장갑만 점검 (배선 확인 등). capture_hand.py 는 꺼야 함
python src/util/tactile_monitor.py --port auto --open

# 이미 저장된 에피소드 점검
python src/util/tactile_monitor.py --check ~/shared_data/capture/261223_tactile_capture

# 저장된 에피소드를 화면에 재생
python src/util/tactile_monitor.py --replay ~/shared_data/capture/261223_tactile_capture/right/cutting_cable_tie/2
```

화면: <http://127.0.0.1:8797> (이 PC에서만 열림). 순서는 상관없고, 모니터를 끄거나 켜도 캡처에는 영향이 없다.

## 화면

- y축은 0~32767 고정이다. 캡처 프로그램 그래프는 y축이 자동이라 17000에 고정된 채널도 정상처럼 보인다.
- 칸을 클릭하면 크게 보이고, 마우스를 올리면 값이 나온다. 가로선은 기준값(손을 뗐을 때 값)이다.
- `이상 시 소리`를 켜면 이상이 생길 때 삑 소리가 난다.
- 녹화를 멈추면 그 에피소드의 이상 여부가 기록에 남는다.
- `기준값 다시 잡기`: 장갑을 낀 날마다 손을 떼고 3초 뒤 한 번 누르는 것을 권장한다.

## 판정 기준

| 상태 | 조건 |
|---|---|
| 이상: 최댓값 고정 | 32767이 3초 이상이고 그중 1초 이상 다른 채널 접촉 없음, 또는 12초 이상 |
| 이상: 중간값 고정 | 기준값보다 5000 이상 높은 값이 4초 동안 거의 안 변하고 다른 채널 접촉 없음 |
| 이상: 급점프 반복 | 한 샘플(20 ms)에 12000 넘게 오르는 일이 10초에 3회 이상 |
| 이상: 값 멈춤 | 같은 값이 5초 이상 반복 |
| 이상: 데이터 끊김 | 1초 이상 샘플 없음 |
| 주의 | 32767이 1.5초 이상, 또는 급점프 1회 이상 |

이상은 3초 동안 정상이어야 풀린다. 기준은 `paradex/io/tactile/tactile_health.py` 위쪽 상수로 바꾼다.

## 한계

- 한 채널만 오래 세게 누르면 이상으로 나올 수 있다. 손을 떼도 남아 있으면 고장이다.
- 기준값이 2000 정도 천천히 오르는 변화는 잡지 못한다.
- 채널 번호는 1부터다. `tactile.npy`의 열은 번호 - 1.

## 구조

시리얼 포트는 한 프로그램만 읽을 수 있다. 그래서 `HumanTactileRecorder`가 읽은 샘플을
`127.0.0.1:17326` UDP로도 보내고 모니터가 그것을 받는다. 전송 실패는 무시되며 저장 데이터는 그대로다.

이벤트 로그: `~/.local/state/paradex/tactile-monitor/events-YYYYMMDD.jsonl`, 기준값: 같은 폴더의 `rest.json`.
