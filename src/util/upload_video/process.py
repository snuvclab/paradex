"""Paradex capture queue. Opening the dashboard only inventories SSDs."""

import argparse
from queue_store import QueueStore
import hashlib
import json
import logging
from pathlib import Path
import subprocess
import threading
import time
import uuid

from flask import Flask, abort, jsonify, render_template, request
from werkzeug.serving import make_server

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2**20
PCS = ["capture%d" % n for n in (12, 13, 14, 15, 16, 18)]
SCRIPT = Path(__file__).with_name("capture_worker.py").read_text()
lock = threading.RLock()
inventory = {}
queue = []
store = None


def transition(item, status, message=""):
    updated = dict(item, status=status, message=message)
    if status in ("done", "failed"):
        updated.pop("files", None)
    if store:
        store.save([updated])
    item.clear()
    item.update(updated)


refresh = {pc: threading.Event() for pc in PCS}
wake = {pc: threading.Event() for pc in PCS}
allowed = {"127.0.0.1", "100.120.27.53"}
hosts = set()


def remote(pc, action, files=None):
    if pc not in PCS:
        raise ValueError("Unknown host")
    script = SCRIPT + "\nprint(json.dumps(dispatch(%r, %r)))\n" % (action, files)
    proc = subprocess.run(
        [
            "ssh",
            "-T",
            "-oBatchMode=yes",
            "-oConnectTimeout=5",
            "-oServerAliveInterval=15",
            "-oServerAliveCountMax=3",
            pc,
            "~/anaconda3/envs/flir_env/bin/python -B -",
        ],
        input=script,
        capture_output=True,
        text=True,
        timeout=45 if action == "scan" else None,
    )
    if proc.returncode:
        raise RuntimeError(proc.stderr.strip()[-450:] or "SSH connection interrupted")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def rows(pc, data):
    groups = {}
    errors = data.pop("errors", {})
    active = (data["progress"] or {}).get("active", {})
    for key, sig in sorted(data.pop("files").items()):
        disk, path = key.split("/", 1)
        folder = path.rsplit("/", 3)[0]
        r = groups.setdefault(
            (disk, folder),
            dict(
                pc=pc,
                disk=disk,
                path=folder,
                files={},
                size=0,
                mtime=0,
                active=[],
                issues=[],
            ),
        )
        r["files"][key] = sig
        r["size"] += sig[2]
        r["mtime"] = max(r["mtime"], sig[3] / 1e9)
        if key in errors:
            r["issues"].append(Path(key).name + " · " + errors[key])
        if key in active:
            r["active"].append(active[key])
    data["rows"] = []
    for r in groups.values():
        r["id"] = hashlib.sha256(
            (pc + json.dumps(r["files"], sort_keys=True)).encode()
        ).hexdigest()
        r["recent"] = data["now"] - r["mtime"] < 60
        data["rows"].append(r)
    data["rows"].sort(key=lambda x: -x["mtime"])
    if data["progress"]:
        data["progress"].pop("active", None)
    return data


def monitor(pc):
    while True:
        refresh[pc].clear()
        try:
            data = rows(pc, remote(pc, "scan"))
        except Exception as e:
            data = dict(error=str(e), rows=[], disks={}, progress=None)
        with lock:
            inventory[pc] = data
        wake[pc].set()
        refresh[pc].wait(12)


def worker(pc):
    while True:
        wake[pc].wait(15)
        wake[pc].clear()
        with lock:
            item = next(
                (q for q in queue if q["pc"] == pc and q["status"] == "waiting"), None
            )
            data = inventory.get(pc)
            if not item:
                continue
            if not data or data.get("error") or data["progress"] is not None:
                if item["action"] == "delete":
                    transition(item, "failed", "PC 상태 변경으로 삭제 취소")
                continue
            transition(item, "running")
        try:
            result = remote(pc, item["action"], item["files"])
        except Exception as exc:
            result = dict(error=True, message=str(exc))
        with lock:
            if result.get("busy"):
                transition(
                    item,
                    "waiting" if item["action"] == "upload" else "failed",
                    "기존 작업이 실행 중입니다",
                )
            else:
                transition(
                    item, "failed" if result.get("error") else "done", result["message"]
                )
            # Retire old rows immediately, before the next scan.
            data = inventory[pc]
            data["rows"] = [r for r in data["rows"] if r["id"] not in item["ids"]]
        refresh[pc].set()


@app.before_request
def restrict():
    if request.remote_addr not in allowed or request.host not in hosts:
        abort(403)
    if request.method == "POST" and (
        request.headers.get("X-Paradex") != "queue"
        or not request.is_json
        or request.headers.get("Origin") != "http://" + request.host
    ):
        abort(403)


@app.after_request
def headers(response):
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@app.get("/")
def home():
    return render_template("queue.html")


@app.get("/api/state")
def state():
    with lock:
        pcs = {}
        for pc in PCS:
            data = inventory.get(pc, dict(rows=[], disks={}, progress=None))
            pcs[pc] = dict(
                data,
                rows=[
                    dict(
                        {k: v for k, v in r.items() if k != "files"},
                        count=len(r["files"]),
                    )
                    for r in data["rows"]
                ],
            )
        return jsonify(
            pcs=pcs, queue=[{k: v for k, v in q.items() if k != "files"} for q in queue]
        )


@app.post("/api/action")
def action():
    body = request.get_json()
    op = body.get("action")
    if op == "refresh":
        for event in refresh.values():
            event.set()
        return jsonify(ok=True)
    with lock:
        if op == "cancel":
            for item in queue:
                if (
                    item["id"] == body.get("id")
                    and item["status"] == "waiting"
                    and item["action"] == "upload"
                ):
                    if store:
                        store.cancel(item)
                    queue.remove(item)
                    return jsonify(ok=True)
            return jsonify(error="이미 시작된 작업입니다."), 409
        ids = body.get("ids", [])
        if op not in ("upload", "delete") or not ids or not isinstance(ids, list):
            abort(400)
        selected = {
            r["id"]: r for d in inventory.values() for r in d["rows"] if r["id"] in ids
        }
        pending = {
            i for q in queue if q["status"] in ("waiting", "running") for i in q["ids"]
        }
        occupied = {
            (q["pc"], path)
            for q in queue
            if q["status"] in ("waiting", "running")
            for path in q["paths"]
        }
        if any(
            (r["pc"], r["disk"] + "/" + r["path"]) in occupied
            for r in selected.values()
        ):
            return jsonify(error="이미 등록된 경로입니다."), 409
        if len(selected) != len(ids) or pending.intersection(ids):
            return (
                jsonify(error="목록이 변경됐거나 이미 대기 중입니다. 다시 선택하세요."),
                409,
            )
        if op == "delete" and body.get("confirm") != "DELETE " + str(len(ids)):
            return jsonify(error="삭제 확인 문구를 확인하세요."), 400
        batches = {}
        for r in selected.values():
            pc = r["pc"]
            d = inventory[pc]
            if r["active"] or r["recent"] or time.time() - d["now"] > 60:
                return (
                    jsonify(
                        error="촬영·처리 중이거나 오래된 목록입니다. 갱신 후 다시 시도하세요."
                    ),
                    409,
                )
            if op == "delete" and (
                d["progress"] is not None
                or any(
                    q["pc"] == pc and q["status"] in ("waiting", "running")
                    for q in queue
                )
            ):
                return jsonify(error=pc + " 작업이 끝난 후 삭제할 수 있습니다."), 409
            batches.setdefault(pc, []).append(r)
        added = []
        for pc, group in batches.items():
            added.append(
                dict(
                    id=uuid.uuid4().hex,
                    pc=pc,
                    action=op,
                    status="waiting",
                    ids=[r["id"] for r in group],
                    size=sum(r["size"] for r in group),
                    paths=[r["disk"] + "/" + r["path"] for r in group],
                    files={k: v for r in group for k, v in r["files"].items()},
                    message="",
                )
            )
        if store:
            store.save(added)
        queue.extend(added)
        for pc in batches:
            wake[pc].set()
        return jsonify(ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8082)
    parser.add_argument(
        "--allow",
        action="append",
        default=[],
        help="Additional allowed Tailscale client IP",
    )
    args = parser.parse_args()
    allowed.update(args.allow)
    addresses = ["127.0.0.1"]
    try:
        addresses.append(
            subprocess.check_output(["tailscale", "ip", "-4"], text=True).split()[0]
        )
    except (OSError, subprocess.CalledProcessError, IndexError):
        print("Tailscale unavailable, localhost only")
    allowed.update(addresses)
    hosts.update("%s:%d" % (ip, args.port) for ip in addresses + ["localhost"])
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    servers = [make_server(ip, args.port, app, threaded=True) for ip in addresses]
    store = QueueStore(Path.home() / ".local/state/paradex/upload-queue/jobs.sqlite3")
    queue.extend(store.restore())
    for pc in PCS:
        for target in (monitor, worker):
            threading.Thread(target=target, args=(pc,), daemon=True).start()
    for server in servers[1:]:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    print(
        "Paradex • " + "  ".join("http://%s:%d" % (ip, args.port) for ip in addresses),
        flush=True,
    )
    servers[0].serve_forever()
