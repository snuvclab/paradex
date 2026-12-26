from threading import Thread

import pytest

from paradex.io.camera_system import aravis_timestamp, timestamp_monitor


@pytest.mark.parametrize("cam_type", ["aravis", "unsupported"])
def test_camera_connection_error_reaches_caller_instead_of_hanging(monkeypatch, cam_type):
    def fail(_name):
        raise OSError("camera unavailable")

    monkeypatch.setattr(aravis_timestamp, "load_timestamp_monitor", fail)
    errors = []

    def connect():
        try:
            timestamp_monitor.TimestampMonitor(cam_type=cam_type, name="test")
        except Exception as exc:
            errors.append(exc)

    # Daemon wrapper makes a regression failure bounded even if the constructor hangs.
    caller = Thread(target=connect, daemon=True)
    caller.start()
    caller.join(timeout=2.0)
    assert not caller.is_alive(), "TimestampMonitor constructor hung after connection failure"
    assert len(errors) == 1
    assert isinstance(errors[0], RuntimeError)
    assert "test" in str(errors[0])
    assert isinstance(errors[0].__cause__, (OSError, NotImplementedError))


def test_successful_connection_still_releases_camera(monkeypatch):
    released = []

    class Camera:
        def release(self):
            released.append(True)

    monkeypatch.setattr(aravis_timestamp, "load_timestamp_monitor", lambda _name: Camera())
    monitor = timestamp_monitor.TimestampMonitor(name="test")
    monitor.end()
    assert released == [True]
    assert not monitor.capture_thread.is_alive()


def test_stop_collects_last_inflight_trigger(monkeypatch, tmp_path):
    import numpy as np
    from threading import Event
    entered, release = Event(), Event()

    class Camera:
        def start(self):
            self.frames = iter([1, 2, 3, None])

        def get_timestamp(self, timeout_ms):
            entered.set()
            assert release.wait(2)
            frame = next(self.frames)
            if frame:
                return {"frameID": frame, "pc_time": frame / 30}

        def stop(self):
            pass

        release = stop

    monkeypatch.setattr(aravis_timestamp, "load_timestamp_monitor", lambda _: Camera())
    monitor = timestamp_monitor.TimestampMonitor(name="test")
    try:
        monitor.start(tmp_path, warmup_frames=1)
        assert entered.wait(2)
        monitor.event["start"].clear()
        release.set()
        assert monitor.event["stop"].wait(2)
        assert np.load(tmp_path / "hardware_frame_id.npy").tolist() == [2, 3]
    finally:
        release.set()
        monitor.end()
