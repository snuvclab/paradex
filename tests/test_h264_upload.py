import time
import os
import subprocess
from unittest.mock import patch
import pytest
from paradex.video.safe_raw_video_processor import SafeUploader


@pytest.mark.parametrize("mode", ["success", "keep", "failed", "changed"])
def test_h264_passthrough(tmp_path, mode):
    root = tmp_path / "captures1"
    path = root / "capture/test/0/raw/videos/123.avi"
    path.parent.mkdir(parents=True)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=128x128:rate=30",
            "-frames:v",
            "15",
            "-c:v",
            "libx264",
            "-bf",
            "0",
            "-threads",
            "1",
            str(path),
        ],
        check=True,
    )
    os.utime(path, (time.time() - 120,) * 2)
    before = path.read_bytes()
    u = SafeUploader(
        home=tmp_path,
        roots=[root],
        publish=False,
        reserve_bytes=0,
        keep_raw=mode == "keep",
    )
    (item,) = u.discover()

    def fail(*args):
        if mode == "failed":
            raise OSError("transfer failed")
        result = publish(*args)
        if mode == "changed":
            os.utime(path, None)
        return result

    publish = u.publish_file
    u.publish_file = fail
    with patch.object(u, "encode", side_effect=AssertionError), patch.object(
        u, "space", side_effect=AssertionError
    ):
        u.process_one(*item)
    dest = tmp_path / "shared_data/capture/test/0/videos/123.avi"
    if mode != "failed":
        assert dest.read_bytes() == before
    else:
        assert not dest.exists()
    if mode == "success":
        assert not path.exists()
    else:
        assert path.read_bytes() == before
