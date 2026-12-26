import json
from pathlib import Path
import subprocess
import sys
from threading import Event
from unittest.mock import Mock, call

import pytest

from paradex.dataset_acqusition.robot_capture import cli, recorder
from paradex.dataset_acqusition.robot_capture.config import parse


def options(*argv):
    args, hands = parse(["--dry-run", *argv])
    return cli.session_options(args, hands)


@pytest.mark.parametrize(
    "preset,old",
    [
        ("allegro", []),
        ("wuji", ["--hand", "wuji"]),
        ("inspire", ["--hand", "inspire_dftp"]),
        ("inspire_f1", ["--hand", "inspire_f1"]),
        ("inspire_bimanual", ["--hand", "inspire_dftp", "--hand-side", "bimanual"]),
    ],
)
def test_legacy_parity(preset, old):
    assert options("--robot", preset) == options(*old)


@pytest.mark.parametrize(
    "mode,legacy", [("direct", "wuji_direct"), ("hybrid", "wuji_hybrid"), ("optimization", "wuji")]
)
def test_wuji(mode, legacy):
    assert options("--robot", "wuji", "--retarget", mode) == options("--hand", legacy)


def test_precedence(tmp_path):
    path = tmp_path / "experiment.yaml"
    path.write_text(
        """
camera: {enabled: false}
control: {pedal: true}
hand: {tactile: false}
retargeting: {command_rate_hz: 20, method: direct}
"""
    )
    base = ["--robot", "allegro", "--config", str(path)]
    cfg = options(*base)
    assert not cfg["camera"] and not cfg["tactile"] and not cfg["require_left_control"]
    assert cfg["hand_command_rate_hz"] == 20 and cfg["allegro_retarget"] == "direct"
    base.extend(["--set", "retargeting.command_rate_hz=60"])
    assert options(*base)["hand_command_rate_hz"] == 60
    cfg = options(*base, "--allegro-command-rate-hz", "15", "--preview", "--tactile")
    assert cfg["hand_command_rate_hz"] == 15 and cfg["camera"] and cfg["tactile"]


def test_bimanual_disable_and_force_override():
    opts = options(
        "--robot",
        "inspire_bimanual",
        "--set",
        "hand.right.type=null",
        "--set",
        "inspire.left.force_limits=[100,200,300,400,500,600]",
    )
    assert opts["hand_right"] is None and opts["hand_left"] == "inspire_dftp"
    assert opts["hand_kwargs"]["left"]["force_limits"] == [100, 200, 300, 400, 500, 600]


@pytest.mark.parametrize(
    "flags",
    [
        ["--set", "control.pedal=maybe"],
        ["--set", "inspire.left.force_limits=[2]"],
        ["--set", "retargeting.command_rate_hz=.nan"],
        ["--set", "hand.typo=true"],
        ["--robot", "wuji", "--retarget", "dexpilot"],
        ["--robot", "inspire_f1", "--retarget", "direct"],
        ["--hand-side", "bimanual", "--hand-left", "wuji", "--retarget", "direct"],
    ],
)
def test_bad_settings(flags):
    with pytest.raises(SystemExit) as err:
        options(*flags)
    assert err.value.code == 2


def test_duplicate_key(tmp_path):
    path = tmp_path / "duplicate.yaml"
    path.write_text("control:\n  pedal: true\n  pedal: false\n")
    with pytest.raises(SystemExit):
        options("--config", str(path))


def test_dry_run_has_no_driver_imports(tmp_path):
    path = Path(__file__).resolve().parents[1] / "src/dataset_acquisition/hri/capture_robot.py"
    code = """
import runpy,sys
sys.argv = [sys.argv[1], '--robot', 'wuji', '--pedal', '--dry-run']
runpy.run_path(sys.argv[0], run_name='__main__')
assert 'paradex.dataset_acqusition.capture' not in sys.modules
assert 'paradex.io.streamdeck_pedal' not in sys.modules
assert 'rclpy' not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    assert json.loads(result.stdout)["middle_pedal"]


def test_dynamic_episode_loop(monkeypatch, tmp_path):
    args, hands = parse(["--name", "first", "--dynamic-name", "--capture_root", "trial"])
    session, reader = Mock(), Mock()
    session.teleop.side_effect = ["start", "stop", "start", "exit"]
    reader.prompt_text.return_value = "second"
    events = {key: Event() for key in ("save", "stop", "exit")}
    events["stop"].set()
    session.start.side_effect = lambda _: assert_clear(events["stop"])
    check = Mock()
    monkeypatch.setattr(recorder, "check_episode", check)
    (tmp_path / "capture/trial/second/4").mkdir(parents=True)
    refresh = Mock()
    from paradex.dataset_acqusition.robot_capture.metadata import CaptureRecord
    import yaml

    argv = ["--name", "first", "--dynamic-name", "--capture_root", "trial"]
    record = CaptureRecord(args, hands, cli.session_options(args, hands), argv)
    recorder.run(session, args, hands, reader, events, {}, refresh, tmp_path, record)
    for name, index in (("first", 0), ("second", 5)):
        episode = tmp_path / "capture/trial" / name / str(index)
        config = yaml.safe_load((episode / "capture_config.yaml").read_text())
        info = json.loads((episode / "capture_metadata.json").read_text())
        assert config["arguments"]["name"] == info["name"] == name
        assert info["argv"][2:] == argv and info["episode"] == index
        assert config["session"]["hand_command_rate_hz"] == 30
        assert config["session"]["tactile"] is True
        with pytest.raises(FileExistsError):
            record.save(episode, name, index)
    assert session.start.call_args_list == [
        call("capture/trial/first/0"),
        call("capture/trial/second/5"),
    ]
    assert session.stop.call_count == check.call_count == reader.annotate.call_count == 2
    assert all(c.kwargs["loop_callback"] is refresh for c in session.teleop.call_args_list)


def assert_clear(event):
    assert not event.is_set()


def test_finish_on_error():
    session = Mock(save_path="test")
    session.stop.side_effect = RuntimeError("flush error")
    with pytest.raises(RuntimeError):
        cli.finish(session)
    session.end.assert_called_once()


def test_record_keeps_exact_cli_and_merged_settings(tmp_path):
    import yaml
    from paradex.dataset_acqusition.robot_capture.metadata import CaptureRecord

    path = tmp_path / "my config.yaml"
    path.write_text("control: {pedal: true}\nretargeting: {command_rate_hz: 20}\n")
    argv = [
        "--robot",
        "allegro",
        "--config",
        str(path),
        "--name",
        "테스트 1",
        "--set",
        "retargeting.command_rate_hz=50",
        "--allegro-command-rate-hz",
        "60",
        "--allegro-teleop-log",
        "test.npz",
    ]
    args, hands = parse(argv)
    record = CaptureRecord(args, hands, cli.session_options(args, hands), argv)
    path.unlink()
    record.save(tmp_path / "0", args.name, 0)
    config = yaml.safe_load((tmp_path / "0/capture_config.yaml").read_text())
    metadata = json.loads((tmp_path / "0/capture_metadata.json").read_text())
    assert config["middle_pedal"] is True
    assert config["session"]["hand_command_rate_hz"] == 60
    assert config["session"]["allegro_teleop_diagnostic_path"] == "test.npz"
    assert metadata["argv"][2:] == argv
    assert metadata["name"] == "테스트 1"
