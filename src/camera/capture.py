"""One camera-only episode per invocation, with no robot or teleop drivers."""
import argparse
import math
from pathlib import Path
import select
import signal
import sys
import time

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["image", "video"])
    parser.add_argument("--capture-root", "--capture_root", default="camera_only")
    parser.add_argument("--name", help="Episode group (default: image or video)")
    parser.add_argument("--duration", type=float, help="Video seconds after startup validation; otherwise Enter stops")
    parser.add_argument("--dry-run", action="store_true", help="Show destination without opening cameras or writing files")
    args = parser.parse_args(argv)
    if args.duration is not None and (args.mode != "video" or not math.isfinite(args.duration) or args.duration <= 0):
        parser.error("--duration requires video and a finite positive number of seconds")
    if args.name is None:
        args.name = args.mode
    for value in (args.capture_root, args.name):
        if not value.strip() or value in (".", "..") or "/" in value or "\\" in value:
            parser.error("Use a single directory name for --capture-root and --name")
    return args


def reserve(group, dry_run):
    entries = group.iterdir() if group.exists() else ()
    index = max((int(p.name) for p in entries if p.name.isdecimal()), default=-1) + 1
    while True:
        path = group / str(index)
        if dry_run:
            return path
        try:
            path.mkdir(parents=True, exist_ok=False)
            return path
        except FileExistsError:
            index += 1


def photo(controller, relative, output, cancelled):
    try:
        health = controller.preflight()
        if cancelled():
            raise InterruptedError("Cancelled before exposure")
        controller.start("image", False, f"shared_data/{relative}/raw")
        controller.stop()
    finally:
        controller.end()
    images = output / "raw" / "images"
    expected = {serial for pc in health["pcs"].values() for serial in pc["cameras"]}
    # Remote NFS directory entries may not be visible immediately.
    deadline = time.monotonic() + 5
    while True:
        missing = expected - {p.stem for p in images.glob("*.png") if p.stat().st_size}
        if not missing:
            break
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Missing images: {sorted(missing)}")
        time.sleep(0.2)
    print(f"Verified {len(expected)} non-empty PNG files in {images}")


def video(session, relative, duration, cancelled):
    try:
        if cancelled():
            raise InterruptedError("Cancelled before recording")
        session.start(str(relative))
        try:
            if duration is None:
                print("Recording. Press Enter or Ctrl+C to save.", flush=True)
                while not cancelled() and not select.select([sys.stdin], [], [], 0.1)[0]:
                    pass
            else:
                deadline = time.monotonic() + duration
                while not cancelled():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    time.sleep(min(0.1, remaining))
        finally:
            session.stop()
    finally:
        session.end()


def main(argv=None):
    args = parse_args(argv)
    from paradex.utils.path import shared_dir
    base = Path(shared_dir)
    group = base / "capture" / args.capture_root / args.name
    if group.resolve() != base.resolve() / group.relative_to(base):
        raise SystemExit("Refusing redirected capture directory")
    if args.dry_run:
        print("Dry run:", args.mode, reserve(group, True))
        return
    if args.mode == "video" and args.duration is None and not sys.stdin.isatty():
        raise SystemExit("Non-interactive video requires --duration")
    if not base.is_mount():
        raise SystemExit(f"NAS is not mounted at {base}")
    from paradex.calibration.utils import save_current_camparam, save_current_C2R

    output = reserve(group, False)
    relative = output.relative_to(base)
    print("Episode:", output, flush=True)
    save_current_C2R(str(output))
    stopped = False

    def cancel(signum, frame):
        nonlocal stopped
        stopped = True

    previous = {sig: signal.signal(sig, cancel) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        if args.mode == "image":
            from paradex.io.camera_system.remote_camera_controller import remote_camera_controller
            save_current_camparam(str(output))
            photo(remote_camera_controller("camera_photo"), relative, output, lambda: stopped)
        else:
            from paradex.dataset_acqusition.capture import CaptureSession
            video(CaptureSession(camera=True), relative, args.duration, lambda: stopped)
            print("Video files remain on capture SSDs until queued for NAS upload.")
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    main()
