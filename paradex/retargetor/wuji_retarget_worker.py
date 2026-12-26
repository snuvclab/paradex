"""Run the vendor Wuji optimizer in its own process.

Inside capture_robot the NLopt objective is a Python callback, so every
iteration competes for the GIL with the ROS receiver and camera threads: a
4.7 ms solve took 30 ms median and up to ~0.4 s, which showed up as ~300 ms
of teleop latency.  A separate process has its own interpreter and GIL.

Protocol over stdin/stdout: the parent writes 63 float64 (21x3 keypoints),
the worker answers 20 float64 joint angles (NaN on failure).  A plain
subprocess is used instead of multiprocessing because capture_robot.py has no
``__main__`` guard, so a spawn-based child would re-run the capture script.
"""

import os
import sys
import threading

import numpy as np

IN_BYTES = 21 * 3 * 8
OUT_BYTES = 20 * 8


def _read_exact(stream, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def main():
    config_path, side = sys.argv[1], sys.argv[2]
    # Keep the protocol on a private fd; anything the vendor code prints goes to stderr.
    proto_out = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    proto_in = sys.stdin.buffer

    from paradex.retargetor.hand_regargetor import _import_wuji_retargeter

    retargeter = _import_wuji_retargeter().from_yaml(config_path, side)
    proto_out.write(b"R")  # ready
    while True:
        raw = _read_exact(proto_in, IN_BYTES)
        if raw is None:
            return
        kp = np.frombuffer(raw, dtype=np.float64).reshape(21, 3)
        try:
            q = np.asarray(retargeter.retarget(kp), dtype=np.float64).reshape(20)
        except Exception as exc:
            print(f"Wuji retarget worker: {exc}", file=sys.stderr, flush=True)
            q = np.full(20, np.nan)
        proto_out.write(q.tobytes())


class WujiRetargetProcess:
    """Drop-in for ``Retargeter`` exposing only ``retarget(keypoints)``."""

    def __init__(self, config_path, side, repo_root):
        import subprocess

        env = dict(os.environ)
        env["PYTHONPATH"] = str(repo_root) + os.pathsep + env.get("PYTHONPATH", "")
        self._proc = subprocess.Popen(
            [sys.executable, "-m", "paradex.retargetor.wuji_retarget_worker", str(config_path), side],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=str(repo_root), env=env, bufsize=0,
        )
        self._lock = threading.Lock()
        if _read_exact(self._proc.stdout, 1) != b"R":
            code = self._proc.poll()
            raise RuntimeError(f"Wuji retarget worker failed to start (exit {code})")

    def retarget(self, keypoints):
        kp = np.ascontiguousarray(np.asarray(keypoints, dtype=np.float64).reshape(21, 3))
        with self._lock:
            if self._proc.poll() is not None:
                raise RuntimeError("Wuji retarget worker exited")
            self._proc.stdin.write(kp.tobytes())
            raw = _read_exact(self._proc.stdout, OUT_BYTES)
        if raw is None:
            raise RuntimeError("Wuji retarget worker closed its output")
        return np.frombuffer(raw, dtype=np.float64).astype(np.float32)

    def close(self):
        try:
            self._proc.stdin.close()
            self._proc.wait(timeout=2.0)
        except Exception:
            self._proc.kill()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
