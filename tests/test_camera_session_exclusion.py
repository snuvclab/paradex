from types import SimpleNamespace

from paradex.io.camera_system.camera_server_daemon import camera_server_daemon


class SelectionLoader:
    def __init__(self):
        self.camera_names = ['26256735', '25452066', 'other']
        self.cameralist = [SimpleNamespace(name=name) for name in self.camera_names]
        self.saved = []
        self.ended = []

    def prepare(self, *args):
        pass

    def activate(self):
        pass

    def stop(self):
        pass

    def end(self):
        self.ended = [camera.name for camera in self.cameralist]

    def save_snapshot(self, path):
        self.saved.extend(camera.name for camera in self.cameralist)


def test_excluded_cameras_are_not_saved_and_next_session_restores_them():
    loader = SelectionLoader()
    server = camera_server_daemon(backend='pyspin', loader=loader, start_threads=False)

    def command(action, **kwargs):
        reply = server.execute_command(dict(action=action, controller_name='test', **kwargs))
        assert reply['status'] == 'ok', reply
        return reply

    try:
        assert command('register')['camera_exclusion_supported']
        command('prepare', excluded_cameras=['26256735', '25452066'])
        command('start')
        command('snapshot', save_path='unused')
        assert loader.saved == ['other']
        command('stop')
        # A second trajectory (bimanual) retains exactly the same selection.
        command('prepare', excluded_cameras=['26256735', '25452066'])
        assert loader.camera_names == ['other']
        command('end')
        assert len(loader.camera_names) == 3
        command('register')
        command('prepare')
        command('start')
        command('snapshot', save_path='unused')
        assert loader.saved[1:] == ['26256735', '25452066', 'other']
    finally:
        server.close()
    assert loader.ended == ['26256735', '25452066', 'other']


def test_shutdown_releases_excluded_camera_objects_too():
    loader = SelectionLoader()
    server = camera_server_daemon(backend='pyspin', loader=loader, start_threads=False)
    try:
        server.execute_command(dict(action='register', controller_name='test'))
        reply = server.execute_command(dict(
            action='prepare', controller_name='test', excluded_cameras=['26256735']
        ))
        assert reply['status'] == 'ok'
        assert '26256735' not in loader.camera_names
    finally:
        server.close()
    assert len(loader.ended) == 3
