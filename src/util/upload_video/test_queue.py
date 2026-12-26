"""Isolated tests for the queue and the actual capture worker with temporary SSD/NAS trees."""

import tempfile
import os
import subprocess
import time
from pathlib import Path
from unittest.mock import patch
import unittest
import capture_worker as w


class WorkerTest(unittest.TestCase):
    def test_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            state = home / "state"
            for p in ("captures1", "captures2", "shared_data", "state"):
                (home / p).mkdir()
            mounts = {home / k for k in ["captures1", "captures2", "shared_data"]}
            a = home / "captures1/capture/test/a/0/raw/videos/123.avi"
            b = home / "captures2/capture/test/b/0/raw/videos/456.avi"
            a.parent.mkdir(parents=True)
            b.parent.mkdir(parents=True)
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
                    "10",
                    "-c:v",
                    "mjpeg",
                    "-threads",
                    "1",
                    str(a),
                ],
                check=True,
            )
            b.write_bytes(a.read_bytes())
            for path in (a, b):
                os.utime(path, (time.time() - 120,) * 2)
            with patch.object(w, "HOME", home), patch.object(
                w, "STATE", state
            ), patch.object(w, "LOCK", state / "lock"), patch.object(
                Path, "home", return_value=home
            ), patch.object(
                Path, "is_mount", lambda p: p in mounts
            ):
                data = w.inventory()
                self.assertEqual(len(data["files"]), 2)
                one, two = [{str(p.relative_to(home)): w.signature(p)} for p in (a, b)]
                with w.LOCK.open("a") as fd:
                    w.fcntl.flock(fd, w.fcntl.LOCK_EX)
                    self.assertTrue(w.busy())
                    for op in ("delete", "upload"):
                        self.assertTrue(w.dispatch(op, one)["busy"])
                self.assertTrue(a.exists())
                with b.open("ab"):
                    with self.assertRaises(RuntimeError):
                        w.dispatch("delete", two)
                result = w.dispatch("upload", one)
                self.assertFalse(result["error"], result)
                self.assertTrue(
                    (home / "shared_data/capture/test/a/0/videos/123.avi").exists()
                )
                self.assertFalse(a.exists())
                self.assertFalse(w.dispatch("upload", one)["error"])
                dest = home / "shared_data/capture/test/a/0/videos/123.avi"
                dest.write_bytes(b"invalid")
                with self.assertRaises(RuntimeError):
                    w.dispatch("upload", one)
                self.assertTrue(b.exists())
                another = b.with_name("789.avi")
                another.write_bytes(b"untouched")
                with self.assertRaises(ValueError):
                    w.dispatch("delete", two)
                self.assertTrue(b.exists())
                another.unlink()
                b.write_bytes(b"new")
                with self.assertRaises(RuntimeError):
                    w.dispatch("delete", two)
                os.utime(b, (time.time() - 120,) * 2)
                w.dispatch("delete", w.inventory()["files"])
                self.assertFalse(b.parents[2].exists())
                self.assertFalse((home / "shared_data/capture/test/b").exists())


if __name__ == "__main__":
    unittest.main()
