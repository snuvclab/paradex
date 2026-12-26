"""Check the latest rig calibration against still ChArUco views. No calibration writes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import math
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import cv2

from paradex.calibration.extrinsic_validation import (
    aggregate_reprojection_errors,
    calculate_reprojection_errors,
    summarize_reprojection_errors,
)
from paradex.calibration.utils import cam_param_dir, load_current_camparam
from paradex.image.aruco import detect_charuco, merge_charuco_detection
from paradex.utils.path import shared_dir


def latest():
    root = Path(cam_param_dir)
    for directory in sorted(root.iterdir(), reverse=True):
        try:
            datetime.strptime(directory.name, "%Y%m%d_%H%M%S")
        except ValueError:
            continue
        if all((directory / name).is_file() for name in ("intrinsics.json", "extrinsics.json")):
            return directory.name
    raise FileNotFoundError(f"No complete calibration under {root}")


def observe(path, intrinsics, extrinsics):
    serial = path.stem
    if serial not in intrinsics or serial not in extrinsics:
        return "NO_CALIBRATION", None
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return "UNREADABLE", None
    params = intrinsics[serial]
    if image.shape != (params["height"], params["width"]):
        return "SIZE_MISMATCH", None
    points = merge_charuco_detection(detect_charuco(image))
    if not len(points["checkerIDs"]):
        return "NO_BOARD", None
    return "DETECTED", {"corners": points["checkerCorner"], "ids": points["checkerIDs"]}


def evaluate(folders, intrinsics, extrinsics, threshold, minimum, expected=()):
    serials = set(expected)
    shots, error_sets = [], []
    for folder in folders:
        files = sorted(folder.glob("*.png"))
        if not files:
            raise ValueError(f"No <serial>.png files in {folder}")
        observations, details = {}, {}
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = pool.map(lambda p: observe(p, intrinsics, extrinsics), files)
            for path, (status, points) in zip(files, results):
                serial = path.stem
                serials.add(serial)
                details[serial] = {"status": status}
                if points is not None:
                    observations[serial] = points
                    details[serial]["detected"] = len(points["ids"])
        # Never triangulate across different board placements.
        errors = calculate_reprojection_errors(observations, intrinsics, extrinsics)
        for serial, values in errors.items():
            details[serial]["matched"] = len(values)
        shots.append({"images": str(folder.resolve()), "observations": details})
        error_sets.append(errors)

    stats = summarize_reprojection_errors(aggregate_reprojection_errors(error_sets))
    rows = {}
    for serial in sorted(serials):
        row = stats.get(serial, {"count": 0})
        if row["count"] < minimum:
            reasons = {
                shot["observations"].get(serial, {}).get("status", "MISSING_IMAGE")
                for shot in shots
            }
            row["status"] = "INCONCLUSIVE"
            row["reason"] = (
                "TOO_FEW_SHARED_CORNERS" if "DETECTED" in reasons else ", ".join(sorted(reasons))
            )
        else:
            row["status"] = "CHECK" if row["median"] > threshold else "PASS"
        rows[serial] = row
    states = {row["status"] for row in rows.values()}
    verdict = "CHECK" if "CHECK" in states else ("PASS" if states == {"PASS"} else "INCONCLUSIVE")
    return dict(
        verdict=verdict,
        median_threshold_px=threshold,
        min_points=minimum,
        cameras=rows,
        shots=shots,
    )


def snapshots(output, count):
    from paradex.io.camera_system.remote_camera_controller import remote_camera_controller
    from src.camera.capture import photo

    folders = []
    for i in range(count):
        if i:
            input("Move the board to cover other cameras. Hold still and press Enter: ")
        folder = output / f"shot_{i+1}"
        folder.mkdir()
        photo(
            remote_camera_controller("charuco_check"),
            folder.relative_to(shared_dir),
            folder,
            lambda: False,
        )
        folders.append(folder / "raw/images")
    return folders


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--images",
        type=Path,
        nargs="+",
        help="Offline directories containing original <serial>.png images",
    )
    source.add_argument(
        "--shots", type=int, default=1, help="Number of board placements, default 1"
    )
    parser.add_argument("--cam-param", help="Timestamp folder under shared_data/cam_param")
    parser.add_argument(
        "--threshold", type=float, default=2.0, help="Median reprojection error in px"
    )
    parser.add_argument("--min-points", type=int, default=8)
    parser.add_argument(
        "--report", type=Path, help="Offline JSON output. Live checks always save a report."
    )
    args = parser.parse_args(argv)
    if (
        not math.isfinite(args.threshold)
        or args.threshold <= 0
        or args.min_points < 1
        or args.shots < 1
    ):
        parser.error("Specify a positive threshold, min-points and shots")
    version = args.cam_param or latest()
    if Path(version).name != version or version in (".", ".."):
        parser.error("Expected calibration folder name")
    intrinsics, extrinsics = load_current_camparam(version)
    print(f"Reference: {Path(cam_param_dir) / version}", flush=True)
    folders = args.images
    report_path = args.report
    expected = set()
    if not folders:
        from paradex.io.camera_system.camera_preflight import optional_serials
        from paradex.utils.system import get_pc_list, get_camera_list

        if report_path:
            parser.error("--report applies to offline checks only")
        if not Path(shared_dir).is_mount():
            parser.error("NAS not mounted")
        expected = {s for pc in get_pc_list() for s in get_camera_list(pc)} - optional_serials()
        output = (
            Path(shared_dir) / "calibration_checks" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        )
        output.mkdir(parents=True, exist_ok=False)
        report_path = output / "report.json"
        print("Hold the board still. Saving images to", output, flush=True)
        folders = snapshots(output, args.shots)
    cv2.setNumThreads(1)
    report = evaluate(folders, intrinsics, extrinsics, args.threshold, args.min_points, expected)
    report["cam_param"] = str(Path(cam_param_dir) / version)
    report["unobserved_calibrated_cameras"] = sorted(
        (set(intrinsics) & set(extrinsics)) - set(report["cameras"])
    )
    if report["unobserved_calibrated_cameras"]:
        print("Outside check (no input):", ", ".join(report["unobserved_calibrated_cameras"]))
    print("serial       status          points  median     p95 (px)")
    for serial, row in report["cameras"].items():
        text = f"{serial:12} {row['status']:14} {row['count']:6}"
        if row["count"]:
            text += f" {row['median']:7.2f} {row['p95']:7.2f}"
        print(text, row.get("reason", ""))
    print(
        report["verdict"],
        {
            "PASS": "Relative camera geometry agrees in the observed area.",
            "CHECK": "Repeat with another stationary board pose. Persistent high errors warrant recalibration.",
            "INCONCLUSIVE": "Insufficient coverage. Try --shots 3 or check the listed images and calibration.",
        }[report["verdict"]],
    )
    if report_path:
        with report_path.open("x") as out:
            json.dump(report, out, indent=2, allow_nan=False)
        print("Report:", report_path)
    return {"PASS": 0, "CHECK": 1, "INCONCLUSIVE": 2}[report["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
