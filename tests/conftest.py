"""Compatibility for the Viser websocket teardown race in the robot environment."""
import atexit

import pytest


@pytest.fixture(autouse=True)
def finish_viser_shutdown(request, monkeypatch):
    if request.node.path.name not in {
        "test_allegro_pinch_calibration.py",
        "test_inspire_dftp_pose_ui.py",
    }:
        return
    try:
        from viser.infra._infra import WebsockServer
    except ImportError:
        return
    original = WebsockServer.stop

    def stop(server):
        # Viser signals shutdown before flushing buffers. The loop may already
        # have exited by the time set_done() schedules its last callback.
        try:
            original(server)
        except RuntimeError as exc:
            if (str(exc) != "Event loop is closed"
                    or not server._stop_event.is_set()
                    or not server._background_event_loop.is_closed()):
                raise
            server._server_thread.join(timeout=1)
            if server._server_thread.is_alive():
                raise
        # Viser also registered this bound method for interpreter shutdown.
        atexit.unregister(server.stop)

    monkeypatch.setattr(WebsockServer, "stop", stop)
