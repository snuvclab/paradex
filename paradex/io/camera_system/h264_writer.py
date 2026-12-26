"""One FFmpeg VAAPI writer per Aravis camera. Never publish an unfinished AVI."""

import os
from pathlib import Path
import subprocess
import uuid


class H264Writer:
    def __init__(self, path, width, height, fps):
        device = os.getenv(
            "PARADEX_VAAPI_DEVICE", "/dev/dri/by-path/pci-0000:00:02.0-render"
        )
        if not os.access(device, os.R_OK | os.W_OK):
            raise PermissionError(
                f"Intel VAAPI access required on {device}. Check render group or device ACL."
            )
        self.path = Path(path)
        if self.path.exists():
            raise FileExistsError(path)
        self.partial = self.path.with_name(
            f".{self.path.name}.{uuid.uuid4().hex}.partial"
        )
        cmd = [
            "/usr/bin/ffmpeg",
            "-hide_banner",
            "-nostdin",
            "-loglevel",
            "error",
            "-n",
            "-xerror",
            "-filter_threads",
            "1",
            "-vaapi_device",
            device,
            "-f",
            "rawvideo",
            "-pixel_format",
            "nv12",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            str(fps),
            "-i",
            "pipe:0",
            "-vsync",
            "0",
            "-vf",
            "hwupload",
            "-c:v",
            "h264_vaapi",
            "-qp",
            "16",
            "-g",
            "30",
            "-bf",
            "0",
            "-f",
            "avi",
            str(self.partial),
        ]
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("LD_PRELOAD", "LD_LIBRARY_PATH")
        }
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, bufsize=0, env=env)

    def close(self, complete, frames):
        self.proc.stdin.close()
        try:
            code = self.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
            raise
        if not complete:
            return
        if code or not frames:
            raise RuntimeError(
                f"H.264 encoder failed: exit={code}, frames={frames}, {self.partial}"
            )
        count = subprocess.check_output(
            [
                "/usr/bin/ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_frames",
                "-of",
                "csv=p=0",
                str(self.partial),
            ],
            timeout=10,
        )
        if int(count) != frames:
            raise RuntimeError(
                f"H.264 frame mismatch for {self.partial}: {count!r} vs {frames}"
            )
        # Link rather than replace so even a concurrent recording cannot be overwritten.
        os.link(self.partial, self.path)
        self.partial.unlink()
