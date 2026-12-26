from types import SimpleNamespace

import pytest

from paradex.visualization.visualizer.viser import ViserViewer


@pytest.mark.parametrize("near,far", [(0.001, 5), (0.0001, 0.5), (20, 2000), (0.01, 1000)])
def test_camera_controls_accept_current_planes_on_connect_and_reconnect(monkeypatch, near, far):
    callbacks = []
    server = SimpleNamespace(
        gui=SimpleNamespace(configure_theme=lambda **kwargs: None),
        scene=SimpleNamespace(
            set_up_direction=lambda value: None,
            set_background_image=lambda value: None,
            world_axes=None,
        ),
        on_client_connect=callbacks.append,
    )
    monkeypatch.setattr("paradex.visualization.visualizer.viser.viser.ViserServer", lambda **kwargs: server)
    viewer = ViserViewer.__new__(ViserViewer)
    viewer.server_host = "127.0.0.1"
    viewer.server_port = 0
    viewer.up_direction = [0, 0, 1]
    viewer.load_saved_view_on_connect = False
    viewer.load_server()

    for _ in range(2):
        controls = {}
        camera = SimpleNamespace(near=near, far=far)

        def add_slider(label, **kwargs):
            assert kwargs["min"] <= kwargs["initial_value"] <= kwargs["max"]
            handle = SimpleNamespace(value=kwargs["initial_value"])
            handle.on_update = lambda callback: setattr(handle, "callback", callback)
            controls[label] = handle
            return handle

        client = SimpleNamespace(camera=camera, gui=SimpleNamespace(add_slider=add_slider))
        callbacks[0](client)
        assert controls["Near"].value == near
        assert controls["Far"].value == far
        controls["Near"].value = 0.002
        controls["Near"].callback(None)
        assert camera.near == 0.002
