from paradex.utils.file_io import find_latest_index


def test_find_latest_index_ignores_diagnostic_files_and_other_directories(tmp_path):
    (tmp_path / "9").mkdir()
    (tmp_path / "11").mkdir()
    (tmp_path / "notes").mkdir()
    (tmp_path / "allegro_teleop_20261109_183525.npz").touch()
    (tmp_path / "100").touch()

    assert find_latest_index(tmp_path) == "11"


def test_find_latest_index_returns_minus_one_without_numbered_directory(tmp_path):
    assert find_latest_index(tmp_path / "missing") == -1
    (tmp_path / "allegro_teleop.npz").touch()
    assert find_latest_index(tmp_path) == -1
