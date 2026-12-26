import json
import socket
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "util"))

import tactile_monitor
from paradex.io.tactile.human_tactile_recorder import HumanTactileRecorder, MonitorTap
from paradex.io.tactile.tactile_health import DEFAULT_REST, FAULT, FULL_SCALE, OK, TactileHealth, check_recording

RATE = 50


def quiet(seconds):
    """Hands-off glove with a little noise."""
    n = int(seconds * RATE)
    noise = np.random.default_rng(0).integers(-60, 60, (n, 26))
    return np.arange(n) / RATE, np.array(DEFAULT_REST) + noise


def press(x, channel, start, stop, value):
    a, b = int(start * RATE), int(stop * RATE)
    ramp = np.linspace(DEFAULT_REST[channel], value, 10)
    x[a : a + 10, channel] = ramp
    x[a + 10 : b, channel] = value
    x[b : b + 10, channel] = ramp[::-1]


def test_quiet_glove_has_no_fault():
    assert check_recording(*quiet(20)) == {}


def test_firm_grip_with_several_channels_is_not_a_fault():
    t, x = quiet(20)
    for channel in (1, 3, 7):
        press(x, channel, 5, 11, FULL_SCALE)
    assert check_recording(t, x) == {}


def test_stuck_at_full_scale():
    t, x = quiet(20)
    x[250:, 10] = FULL_SCALE
    found = check_recording(t, x)
    assert list(found) == [10]
    assert "32767" in found[10]["reasons"][0]


def test_stuck_at_half_scale_stays_flagged_while_hand_works():
    t, x = quiet(30)
    x[:, 10] += 17000 - DEFAULT_REST[10]
    for start in range(8, 28, 4):
        press(x, 3, start, start + 2, 15000)
    found = check_recording(t, x)
    assert list(found) == [10]
    assert found[10]["seconds"] > 24


def test_repeated_jumps_flag_wiring_but_one_jump_does_not():
    t, x = quiet(20)
    x[300, 25] = FULL_SCALE
    assert check_recording(t, x) == {}
    x[[350, 400], 25] = FULL_SCALE
    assert "배선" in check_recording(t, x)[25]["reasons"][0]


def test_frozen_value():
    t, x = quiet(20)
    x[300:, 5] = 2400
    assert "멈춤" in check_recording(t, x)[5]["reasons"][0]


def test_fault_clears_after_recovery():
    t, x = quiet(30)
    x[:500, 10] = FULL_SCALE
    health = TactileHealth()
    seen = [health.update(a, b) and health.status[10] for a, b in zip(t, x)]
    assert FAULT in seen
    assert health.status[10] == OK


def test_monitor_reports_episode_verdict_and_disconnect(tmp_path, monkeypatch):
    monitor = tactile_monitor.Monitor(tmp_path)
    t, x = quiet(10)
    x[:, 10] = FULL_SCALE
    rec = "/data/right/cutting_cable_tie/3/raw/human_tactile"
    for a, b in zip(t, x):
        monitor.feed(a, b.tolist(), rec)
    monitor.feed(t[-1] + 0.02, x[-1].tolist(), None)
    texts = [e["text"] for e in monitor.events]
    assert "녹화 끝: cutting_cable_tie/3 이상 있음 (ch11)" in texts

    monkeypatch.setattr(monitor, "last_arrival", time.monotonic() - 5)
    monitor.tick()
    assert not monitor.snapshot(0, 0)["connected"]
    assert "데이터 끊김" in monitor.events[-1]["text"]


def test_rest_reset_skips_faulty_channel_and_persists(tmp_path):
    monitor = tactile_monitor.Monitor(tmp_path)
    t, x = quiet(5)
    x += 500
    x[:, 10] = 17000
    for a, b in zip(t, x):
        monitor.feed(a, b.tolist())
    assert "ch11" in monitor.reset_rest()["message"]
    rest = tactile_monitor.load_rest(tmp_path / "rest.json")
    assert rest[10] == DEFAULT_REST[10]
    assert rest[0] == pytest.approx(DEFAULT_REST[0] + 500, abs=60)


def test_recorder_copies_samples_to_the_monitor_address():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
        receiver.bind(("127.0.0.1", 0))
        receiver.settimeout(2)
        recorder = HumanTactileRecorder(port="unused", baud_rate=115200)
        recorder.monitor_tap = MonitorTap(receiver.getsockname())

        class OnePacket:
            def readline(self):
                recorder.exit_event.set()
                return (",".join(map(str, range(26))) + "\n").encode()

        recorder.ser = OnePacket()
        recorder._read_loop()
        assert json.loads(receiver.recv(8192))["x"] == list(range(26))


def test_tap_failure_never_reaches_the_recorder():
    tap = MonitorTap()
    tap.sock.close()
    tap.send(0.0, [0] * 26)
