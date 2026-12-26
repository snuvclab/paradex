"""Run on a capture machine via SSH stdin. Never modify a repository in place."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

operation, tag, host = sys.argv[1:]
home = Path.home()
if home.name != host:
    raise RuntimeError("SSH account mismatch")
repo = home / "paradex"
slot = home / ".local/state/paradex/releases" / tag
stage, old = slot / "next", slot / "previous"
optional = home / ".config/paradex/optional_cameras.json"
common = ["pc.json", "camera.json", "charuco_info.json", "network.json"]


def git(path, *args):
    return subprocess.check_output(["git", "--no-optional-locks", "-C", path, *args], text=True).strip()


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def report(path, exceptions):
    current = path / "system/current"
    return dict(branch=git(path, "branch", "--show-current"), head=git(path, "rev-parse", "HEAD"),
                dirty=bool(git(path, "status", "--porcelain")),
                config=[fingerprint(current / f) for f in common] + [fingerprint(exceptions)])


def check_host():
    global upload_lock
    lock_path = home / ".local/state/paradex/safe-upload/uploader.lock"
    if lock_path.exists():
        upload_lock = lock_path.open("rb")
        fcntl.flock(upload_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for mount in ("shared_data", "captures1", "captures2"):
        path = home / mount
        if not path.is_mount() or not os.access(path, os.W_OK) or shutil.disk_usage(path).free < 1024**3:
            raise RuntimeError(f"Missing, read-only or full: {path}")
    if not os.access("/dev/dri/renderD128", os.R_OK | os.W_OK):
        raise RuntimeError("VAAPI render device unavailable")
    for proc in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = proc.read_bytes().split(b"\0")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if not args or b"python" not in args[0]:
            continue
        if any(b"upload_video/" in a or b"safe_raw_video_processor" in a for a in args[1:]):
            raise RuntimeError("Upload in progress")
        if operation in ("switch", "restore") and any(a.endswith(b"server_daemon.py") for a in args):
            raise RuntimeError("Camera daemon still running")


def replace_optional(source):
    temp = optional.with_name("optional-" + tag + ".tmp")
    shutil.copyfile(source, temp)
    temp.replace(optional)


if operation == "restore":
    if old.is_dir():
        check_host()
        if repo.exists():
            repo.rename(slot / "failed")
        old.rename(repo)
        replace_optional(slot / "previous.json")
elif operation == "check":
    check_host()
    print(json.dumps(report(repo, optional)))
elif operation == "prepare":
    check_host()
    if repo.is_symlink() or not (repo / ".git").is_dir() or shutil.disk_usage(home).free < 1024**3:
        raise RuntimeError("Expected standalone checkout and at least 1 GiB free")
    stage.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(optional, slot / "previous.json")
    shutil.copytree(repo / "system/current", stage / "system/current", symlinks=True)
elif operation == "verify":
    git(stage, "fsck", "--connectivity-only")
    env = dict(os.environ, PYTHONPATH=str(stage))
    subprocess.run([sys.executable, "-B", "src/camera/server_daemon.py", "--help"],
                   cwd=stage, env=env, check=True, stdout=subprocess.DEVNULL)
    print(json.dumps(report(stage, slot / "optional.json")))
elif operation == "switch":
    check_host()
    repo.rename(old)
    stage.rename(repo)
    replace_optional(slot / "optional.json")
else:
    raise ValueError(operation)
