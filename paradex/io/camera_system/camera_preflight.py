"""Pre-trigger checks. Explicit site exceptions can be removed after repairs."""

import json
import logging
import os
import time
from pathlib import Path


def optional_serials():
    p = Path.home() / ".config/paradex/optional_cameras.json"
    return set(json.loads(p.read_text())) if p.exists() else set()


def speed(nic):
    try:
        return int((Path("/sys/class/net") / nic / "speed").read_text())
    except (OSError, ValueError):
        return -1


def skip_degraded(inventory):
    disabled = {}
    optional = optional_serials()
    for item in inventory:
        serial = item["serial"]
        if serial in optional and speed(item["nic"]) in (10, 100):
            disabled[serial] = item["nic"]
            logging.warning("Camera %s disabled: %s below 1 Gbps", serial, item["nic"])
    return disabled


def local_check(loader, streaming):
    links = {row["serial"]: row["nic"] for row in loader.camera_inventory}
    before = {x["name"]: x["frame_count"] for x in loader.get_status_list()}
    if streaming:
        time.sleep(0.20)
    cameras = {}
    for row in loader.get_status_list():
        serial = row["name"]
        nic = links.get(serial, "unknown")
        state = row["state"]
        fresh = row["frame_count"] > before.get(serial, 0) if streaming else None
        cameras[serial] = dict(
            nic=nic, mbps=speed(nic), state=state, frames_advancing=fresh
        )
    device = os.getenv(
        "PARADEX_VAAPI_DEVICE", "/dev/dri/by-path/pci-0000:00:02.0-render"
    )
    gpu = os.getenv("PARADEX_RECORD_CODEC", "h264") != "h264" or os.access(
        device, os.R_OK | os.W_OK
    )
    disabled = {s: dict(nic=n, mbps=speed(n)) for s, n in loader.disabled_links.items()}
    return dict(status="ok", cameras=cameras, disabled=disabled, encoder_ready=gpu)


def summarize(replies, expected, excluded=()):
    optional = optional_serials()
    issues = []
    healthy = total = 0
    for pc, configured in expected.items():
        report = replies.get(pc, {})
        serials = set(configured) - set(excluded)
        total += len(serials)
        if report.get("status") != "ok" or not report.get("encoder_ready"):
            issues.append(f"{pc}: {report.get('msg','encoder unavailable')}")
        active = set(report.get("cameras", {})) - set(excluded)
        if not active or active - serials:
            issues.append(f"{pc}: check camera inventory {sorted(active)}")
        missing = serials - active
        if missing - optional:
            issues.append(f"{pc}: missing {sorted(missing-optional)}")
        good = 0
        for serial in sorted(active):
            cam = report["cameras"][serial]
            if (
                cam["mbps"] < 1000
                or cam["frames_advancing"] is False
                or cam["state"] not in ("CAPTURING", "PREPARED", "READY")
            ):
                issues.append(f"{pc}/{serial}: {cam}")
            else:
                good += 1
        healthy += good
        text = f"[Preflight] {pc} {good}/{len(serials)} ready"
        if missing:
            text += f" [WARNING] missing {sorted(missing)}"
        if report.get("disabled"):
            text += f" disabled {report['disabled']}"
        print(text, flush=True)
    print(f"[Preflight] {healthy}/{total} ready, minimum 1000 Mbps", flush=True)
    if issues or not healthy:
        raise RuntimeError(
            "Camera preflight failed before trigger: " + " | ".join(issues)
        )
    return dict(healthy=healthy, configured=total, pcs=replies, excluded=list(excluded))
