from unittest.mock import Mock, call

import pytest

from src.camera import capture


@pytest.mark.parametrize("args", [
    ["video", "--duration", "0"], ["video", "--duration", "nan"],
    ["image", "--duration", "1"], ["image", "--name", ".."],
    ["video", "--capture_root", "/tmp"],
])
def test_invalid_options(args):
    with pytest.raises(SystemExit):
        capture.parse_args(args)


def test_reserve(tmp_path):
    group = tmp_path / "scene"
    assert capture.reserve(group, True) == group / "0"
    assert not group.exists()
    assert capture.reserve(group, False) == group / "0"
    assert capture.reserve(group, False) == group / "1"


def test_photo(tmp_path):
    controller = Mock()
    controller.preflight.return_value = {"pcs": {"pc": {"cameras": {"123": {}}}}}
    folder = tmp_path / "raw/images"
    folder.mkdir(parents=True)
    (folder / "123.png").write_bytes(b"test")
    capture.photo(controller, "capture/foo/0", tmp_path, lambda: False)
    assert controller.method_calls == [
        call.preflight(), call.start("image", False, "shared_data/capture/foo/0/raw"),
        call.stop(), call.end(),
    ]


def test_missing_image(tmp_path, monkeypatch):
    controller = Mock()
    controller.preflight.return_value = {"pcs": {"pc": {"cameras": {"123": {}}}}}
    monkeypatch.setattr(capture, "time", Mock(monotonic=Mock(side_effect=[0, 6])))
    with pytest.raises(RuntimeError, match="123"):
        capture.photo(controller, "capture/foo/0", tmp_path, lambda: False)
    controller.end.assert_called_once()


def test_video_stop_after_start():
    session = Mock()
    capture.video(session, "capture/foo/0", 60, Mock(side_effect=[False, True]))
    assert session.method_calls == [call.start("capture/foo/0"), call.stop(), call.end()]


def test_video_duration(monkeypatch):
    session = Mock()
    monkeypatch.setattr(capture, "time", Mock(monotonic=Mock(side_effect=[0, 0, 1])))
    capture.video(session, "capture/foo/0", 1, lambda: False)
    assert session.method_calls == [call.start("capture/foo/0"), call.stop(), call.end()]


def test_stop_failure_still_releases_controller():
    session = Mock()
    session.stop.side_effect = RuntimeError("stop failed")
    with pytest.raises(RuntimeError, match="stop failed"):
        capture.video(session, "capture/foo/0", 10, Mock(side_effect=[False, True]))
    session.end.assert_called_once()
