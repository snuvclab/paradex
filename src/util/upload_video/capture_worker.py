"""Sent over SSH on stdin. No resident service or inbound port on capture PCs."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path.home() / "paradex"))
from paradex.video.safe_raw_video_processor import (
    SafeUploader,
    file_hash,
    confined_file,
    has_open_writer,
    signature,
)

HOME = Path.home()
STATE = HOME / ".local/state/paradex/safe-upload"
LOCK = STATE / "uploader.lock"
DISKS = ("captures1", "captures2")


def busy():
    if not LOCK.exists():
        return False
    st = LOCK.stat()
    for line in Path("/proc/locks").read_text().splitlines():
        cols = line.split()
        if len(cols) >= 6 and cols[1] == "FLOCK":
            a, b, inode = cols[5].split(":")
            if (int(a, 16), int(b, 16), int(inode)) == (
                os.major(st.st_dev),
                os.minor(st.st_dev),
                st.st_ino,
            ):
                return True
    return False


def disk(name):
    if name not in DISKS:
        raise ValueError("Invalid disk")
    root = HOME / name
    if root.resolve() != root or not root.is_mount():
        raise RuntimeError(name + " SSD mount unavailable")
    return root


def progress():
    running = busy()
    latest = STATE / "latest.json"
    if not latest.exists():
        return ({} if running else None), {}, None
    info = json.loads(latest.read_text())
    path = STATE / "runs" / info["run"] / "progress.json"
    if not path.exists():
        return ({} if running else None), {}, None
    data = json.loads(path.read_text())
    errors = {
        k: v["message"][:400]
        for k, v in data["jobs"].items()
        if v["status"] == "failed" or v.get("cleanup_error")
    }
    if not running:
        return None, errors, dict(summary=data["summary"], run=data["run"])
    return (
        dict(
            summary=data["summary"],
            run=data["run"],
            active={
                k: [v["status"], v["progress"], v["message"]]
                for k, v in data["jobs"].items()
                if v["status"] in ("pending", "processing", "uploading")
            },
        ),
        errors,
        None,
    )


def inventory():
    disks, files = {}, {}
    for name in DISKS:
        root = disk(name)
        usage = shutil.disk_usage(root)
        disks[name] = dict(total=usage.total, used=usage.used, free=usage.free)
        for folder, dirs, names in os.walk(root):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            if not folder.endswith("/raw/videos"):
                continue
            for filename in names:
                if not filename.endswith(".avi") or filename.startswith("."):
                    continue
                path = Path(folder) / filename
                try:
                    confined_file(path, root)
                    sig = signature(path)
                    if (
                        sig[0] == root.stat().st_dev
                        and len(path.relative_to(root).parts) >= 4
                    ):
                        files[str(path.relative_to(HOME))] = sig
                except FileNotFoundError:
                    continue
    current, errors, last = progress()
    return dict(
        disks=disks,
        files=files,
        progress=current,
        last=last,
        errors=errors,
        now=time.time(),
    )


def validate(key, sig, check_writer=True):
    parts = Path(key).parts
    if (
        len(parts) < 5
        or parts[-3:-1] != ("raw", "videos")
        or not key.endswith(".avi")
        or any(x.startswith(".") for x in parts)
    ):
        raise ValueError("Invalid recording path")
    root = disk(parts[0])
    path = HOME / key
    confined_file(path, root)
    if signature(path) != sig or sig[0] != root.stat().st_dev:
        raise RuntimeError("File changed: " + key)
    if time.time() - sig[3] / 1e9 < 60 or (check_writer and has_open_writer(path)):
        raise RuntimeError("Recording active or younger than 60 seconds: " + key)
    return path, root


def discard(files):
    # Only allow complete, unchanged video-only episodes. Never follow links,
    # remove unrelated metadata or recursively delete a user-provided path.
    episodes = set()
    for key, sig in files.items():
        path, root = validate(key, sig)
        episode = path.parents[2]
        episodes.add((episode, root))
    for episode, root in episodes:
        for p in episode.rglob("*"):
            if p.is_symlink() or p.stat().st_dev != root.stat().st_dev:
                raise ValueError("Link or other filesystem: " + str(p))
            if not p.is_dir() and str(p.relative_to(HOME)) not in files:
                raise ValueError("Unselected file in episode: " + str(p))
    with (STATE / "manual-deletions.jsonl").open("a") as log:
        for key, sig in files.items():
            path, _ = validate(key, sig)
            for event in ("intent", "deleted"):
                log.write(json.dumps([time.time(), event, key, sig]) + "\n")
                log.flush()
                os.fsync(log.fileno())
                if event == "intent":
                    validate(key, sig)
                    path.unlink()
    for episode, root in episodes:
        for p in [episode / "raw/videos", episode / "raw", episode]:
            try:
                p.rmdir()
            except OSError:
                pass
    return dict(message="SSD 영상 %d개 삭제 완료" % len(files))


def upload(files):
    nas = HOME / "shared_data"
    if not nas.is_mount():
        raise RuntimeError("NAS mount unavailable")
    roots = [disk(d) for d in DISKS]
    remaining = {}
    completed = 0
    for key, sig in files.items():
        try:
            path, root = validate(key, sig, check_writer=False)
        except FileNotFoundError:
            # A remote run may have completed and deleted a previously verified
            # source while the scheduler was offline. Never infer success from
            # the filename alone.
            path = HOME / key
            root = disk(Path(key).parts[0])
            record = (
                STATE
                / "verified"
                / (hashlib.sha256(key.encode()).hexdigest() + ".json")
            )
            if path.is_symlink() or path.exists() or not record.is_file():
                raise RuntimeError("Missing unverified source: " + key)
            saved = json.loads(record.read_text())
            dest = nas / path.relative_to(root).parents[2] / "videos" / path.name
            confined_file(dest, nas)
            before = signature(dest)
            if (
                saved.get("source_signature") != sig
                or saved.get("source") != str(path)
                or saved.get("destination") != str(dest)
                or not saved.get("verified_at")
                or saved.get("recovered_needs_review")
                or file_hash(dest) != saved.get("sha256")
                or signature(dest) != before
            ):
                raise RuntimeError("Cannot verify prior NAS upload: " + key)
            completed += 1
            continue
        remaining[key] = sig
        if any(
            (other / path.relative_to(root)).exists()
            for other in roots
            if other != root
        ):
            raise ValueError("Duplicate serial across disks: " + key)
    if not remaining:
        return dict(error=False, message=f"NAS 검증 완료 · {completed}개 복구")

    class Selected(SafeUploader):
        def discover(self):
            result = []
            for key, sig in remaining.items():
                self.jobs[key] = dict(
                    video_path=str(HOME / key),
                    status="pending",
                    progress=0,
                    current_frame=0,
                    total_frames=0,
                    message="Queued",
                )
                result.append((key, HOME / key, HOME / Path(key).parts[0]))
            return result

        def process_one(self, key, source, root):
            try:
                validate(key, files[key])
            except Exception as exc:
                self.update(key, status="failed", message=str(exc))
                return
            super().process_one(key, source, root)

    uploader = Selected(state=STATE, workers=2, publish=False, keep_raw=False)
    uploader.run_all()
    issues = [
        k + ": " + j["message"]
        for k, j in uploader.jobs.items()
        if j["status"] != "completed" or j.get("raw_retained")
    ]
    return dict(
        error=bool(issues),
        message="%d/%d 검증 및 정리 완료. " % (len(files) - len(issues), len(files))
        + " | ".join(issues)[:1500],
    )


def dispatch(action, files):
    if action == "scan":
        return inventory()
    if action not in ("upload", "delete") or not files:
        raise ValueError("Empty or invalid action")
    STATE.mkdir(parents=True, exist_ok=True)
    with LOCK.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return dict(busy=True)
        return upload(files) if action == "upload" else discard(files)
