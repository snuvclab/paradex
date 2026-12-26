"""Live health monitor for the 26-channel human tactile glove.

    python src/util/tactile_monitor.py                      # while capture_hand.py runs
    python src/util/tactile_monitor.py --port auto          # glove only, no capture running
    python src/util/tactile_monitor.py --replay EPISODE     # play back a saved episode
    python src/util/tactile_monitor.py --check CAPTURE_DIR  # report on saved episodes

Manual: docs/manual/tactile-monitor.md
"""

import argparse
import glob
import json
import os
import socket
import sys
import threading
import time
import webbrowser
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from paradex.io.tactile.human_tactile_recorder import (  # noqa: E402
    MONITOR_ADDRESS,
    HumanTactileRecorder,
    MonitorTap,
)
from paradex.io.tactile.tactile_health import (  # noqa: E402
    DEFAULT_REST,
    FAULT,
    FULL_SCALE,
    NUM_CHANNELS,
    TactileHealth,
    check_recording,
)

STATE_DIR = Path.home() / ".local/state/paradex/tactile-monitor"
PAGE = Path(__file__).with_name("tactile_monitor.html")
HISTORY_S = 60
STALE_S = 1.0
REST_WINDOW_S = 3.0
REST_LIMIT = 9000     # a hands-off channel above this is faulty, not at rest
REST_MAX_RANGE = 1500


def load_rest(path):
    try:
        rest = json.loads(path.read_text())["rest"]
        if len(rest) == NUM_CHANNELS:
            return [float(v) for v in rest]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return list(DEFAULT_REST)


def episode_name(save_path):
    """'.../right/cutting_cable_tie/3/raw/human_tactile' -> 'cutting_cable_tie/3'"""
    parts = Path(save_path).parts
    if parts[-2:] == ("raw", "human_tactile"):
        parts = parts[:-2]
    return "/".join(parts[-2:])


class Monitor:
    """Turns the sample stream into channel states, events and episode verdicts."""

    def __init__(self, state_dir=STATE_DIR):
        self.lock = threading.Lock()
        self.state_dir = Path(state_dir)
        self.rest_path = self.state_dir / "rest.json"
        self.health = TactileHealth(load_rest(self.rest_path))
        self.samples = deque(maxlen=HISTORY_S * 60)
        self.seq = 0
        self.events = deque(maxlen=300)
        self.event_seq = 0
        self.last_arrival = None
        self.connected = False
        self.recording = None
        self.recording_faults = {}

    def feed(self, t, x, rec=None):
        if len(x) != NUM_CHANNELS:
            return
        with self.lock:
            self.last_arrival = time.monotonic()
            if not self.connected:
                self.connected = True
                self._event("info", "데이터 수신 시작", t)
            if rec != self.recording:
                self._finish_recording(t)
                self._start_recording(rec, t)
            self.seq += 1
            self.samples.append((self.seq, t, [int(v) for v in x]))
            for c, status, reason in self.health.update(t, x):
                text = f"ch{c + 1} {reason}" if reason else f"ch{c + 1} 정상 복귀"
                self._event(status, text, t, c)
                if status == FAULT and self.recording:
                    self.recording_faults.setdefault(c, reason)

    def tick(self):
        """Notice a stream that has gone silent."""
        with self.lock:
            if self.connected and time.monotonic() - self.last_arrival > STALE_S:
                self.connected = False
                where = f" (녹화 중: {episode_name(self.recording)})" if self.recording else ""
                self._event(FAULT, f"데이터 끊김{where}: USB 케이블과 캡처 프로그램 확인", time.time())
                # The recorder has no more samples to save, so the episode is truncated.
                if self.recording:
                    self.recording_faults["stream"] = "데이터 끊김"

    def _start_recording(self, rec, t):
        self.recording = rec
        self.recording_faults = {}
        if rec:
            for c, status in enumerate(self.health.status):
                if status == FAULT:
                    self.recording_faults[c] = self.health.reason[c]
            self._event("info", f"녹화 시작: {episode_name(rec)}", t)

    def _finish_recording(self, t):
        if not self.recording:
            return
        name = episode_name(self.recording)
        if self.recording_faults:
            what = ", ".join(
                f"ch{k + 1}" if isinstance(k, int) else self.recording_faults[k]
                for k in sorted(self.recording_faults, key=lambda k: (isinstance(k, str), k))
            )
            self._event(FAULT, f"녹화 끝: {name} 이상 있음 ({what})", t)
        else:
            self._event("ok", f"녹화 끝: {name} 이상 없음", t)

    def _event(self, level, text, t, channel=None):
        self.event_seq += 1
        event = {"id": self.event_seq, "t": t, "level": level, "text": text, "channel": channel}
        self.events.append(event)
        clock = time.strftime("%H:%M:%S", time.localtime(t))
        mark = {"fault": "[이상]", "watch": "[주의]", "ok": "[정상]"}.get(level, "[안내]")
        print(f"{clock} {mark} {text}", flush=True)
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            log = self.state_dir / time.strftime("events-%Y%m%d.jsonl", time.localtime(t))
            with open(log, "a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")
        except OSError as exc:
            print(f"이벤트 로그 저장 실패: {exc}", file=sys.stderr)

    def snapshot(self, since, since_event):
        with self.lock:
            new = [s for s in self.samples if s[0] > since] if since < self.seq else []
            rate = 0.0
            if self.connected and len(self.samples) > 1:
                tail = list(self.samples)[-100:]
                span = tail[-1][1] - tail[0][1]
                rate = (len(tail) - 1) / span if span > 0 else 0.0
            return {
                "seq": self.seq,
                "connected": self.connected,
                "rate": round(rate, 1),
                "recording": episode_name(self.recording) if self.recording else None,
                "status": self.health.status,
                "reason": self.health.reason,
                "rest": [int(v) for v in self.health.rest],
                "t": [round(s[1], 3) for s in new],
                "x": [s[2] for s in new],
                "events": [e for e in self.events if e["id"] > since_event],
            }

    def reset_rest(self):
        """Take the last few hands-off seconds as the new rest levels."""
        with self.lock:
            if not self.connected:
                return {"ok": False, "message": "데이터가 들어오지 않아 기준값을 못 잡음"}
            end = self.samples[-1][1]
            window = np.array([s[2] for s in self.samples if end - s[1] <= REST_WINDOW_S])
            if len(window) < 50:
                return {"ok": False, "message": "데이터가 아직 부족함. 3초 뒤 다시 시도"}
            level = np.median(window, axis=0)
            usable = (level < REST_LIMIT) & (np.ptp(window, axis=0) < REST_MAX_RANGE)
            self.health.set_rest(np.where(usable, level, self.health.rest))
            skipped = [f"ch{c + 1}" for c in np.flatnonzero(~usable)]
            message = "기준값 저장됨" + (f". 값이 높거나 흔들려 제외: {', '.join(skipped)}" if skipped else "")
            try:
                self.state_dir.mkdir(parents=True, exist_ok=True)
                self.rest_path.write_text(json.dumps({"saved": time.time(), "rest": self.health.rest.tolist()}))
            except OSError as exc:
                message = f"이번 실행에만 적용됨, 저장 실패: {exc}"
            self._event("info", message, end)
            return {"ok": True, "message": message}


def make_server(monitor, port):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, body, kind="application/json"):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path, _, query = self.path.partition("?")
            if path == "/":
                self._send(PAGE.read_bytes(), "text/html")
            elif path == "/api/state":
                args = dict(p.split("=", 1) for p in query.split("&") if "=" in p)
                try:
                    since, event = int(args.get("since", 0)), int(args.get("event", 0))
                except ValueError:
                    self.send_error(400)
                    return
                self._send(monitor.snapshot(since, event))
            else:
                self.send_error(404)

        def do_POST(self):
            # The custom header keeps other web pages from triggering this.
            if self.path != "/api/rest" or self.headers.get("X-Tactile-Monitor") != "1":
                self.send_error(404)
                return
            self._send(monitor.reset_rest())

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def receive(sock, monitor):
    sock.settimeout(0.3)
    while True:
        try:
            packet = json.loads(sock.recv(8192))
            monitor.feed(float(packet["t"]), packet["x"], packet.get("rec"))
        except socket.timeout:
            pass
        except (ValueError, KeyError, TypeError) as exc:
            print(f"잘못된 패킷 무시: {exc}", file=sys.stderr)
        monitor.tick()


def find_port(port):
    if port != "auto":
        return port
    found = sorted(glob.glob("/dev/serial/by-id/*Arduino*"))
    if len(found) == 1:
        return found[0]
    listing = "\n".join(f"  {p} -> {os.path.realpath(p)}" for p in found) or "  (없음)"
    sys.exit(f"Arduino 포트를 하나로 정할 수 없음. --port 로 직접 지정:\n{listing}")


def port_users(port):
    """PIDs (of this user) that already hold the serial port open."""
    device, users = os.path.realpath(port), []
    for fd in glob.glob("/proc/[0-9]*/fd/*"):
        try:
            if os.path.realpath(fd) == device:
                users.append(int(fd.split("/")[2]))
        except OSError:
            continue
    return sorted(set(users) - {os.getpid()})


def load_episode(path):
    path = Path(path)
    folder = path if (path / "tactile.npy").exists() else path / "raw" / "human_tactile"
    return folder, np.load(folder / "time.npy"), np.load(folder / "tactile.npy")


def replay(episode, speed):
    """Send a saved episode through the same path as live samples."""
    folder, times, samples = load_episode(episode)
    tap = MonitorTap()
    began = time.time()
    for t, x in zip(times, samples):
        due = began + (t - times[0]) / speed
        time.sleep(max(0.0, due - time.time()))
        tap.send(began + float(t - times[0]), x.tolist(), folder)
    tap.send(began + float(times[-1] - times[0]) + 0.02, samples[-1].tolist())  # ends the "recording"
    print("재생 끝")


def check_episode(job):
    """Return ``(needs_attention, report_text)`` for one saved episode."""
    folder, rest = job
    name = episode_name(folder)
    try:
        _, times, samples = load_episode(folder)
    except (OSError, ValueError) as exc:
        return True, f"[오류] {name}: 읽기 실패 ({exc})"
    if len(times) < 2:
        return True, f"[이상] {name}: 샘플 {len(times)}개"
    problems = [
        f"ch{c + 1} {f['start']:.0f}초부터 {f['seconds']:.0f}초간 {' / '.join(f['reasons'])}"
        for c, f in sorted(check_recording(times, samples, rest).items())
    ]
    gap = float(np.diff(times).max())
    if gap > STALE_S:
        problems.append(f"데이터 공백 {gap:.1f}초")
    try:
        camera = np.load(folder.parent / "timestamps" / "timestamp.npy")
        missing = float(camera[-1] - times[-1])
        if missing > STALE_S:
            problems.append(f"카메라보다 {missing:.0f}초 먼저 끊김")
    except (OSError, ValueError, IndexError):
        pass
    head = f"[{'이상' if problems else '정상'}] {name} ({times[-1] - times[0]:.0f}초)"
    return bool(problems), "\n       ".join([head] + problems)


def check(root, state_dir=STATE_DIR):
    rest = load_rest(Path(state_dir) / "rest.json")
    folders = sorted(Path(root).glob("**/human_tactile"))
    if not folders:
        sys.exit(f"human_tactile 폴더 없음: {root}")
    bad = 0
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        for needs_attention, report in pool.map(check_episode, [(f, rest) for f in folders]):
            bad += needs_attention
            print(report)
    print(f"\n{len(folders)}개 중 {bad}개 확인 필요")


def main():
    parser = argparse.ArgumentParser(description="Human tactile glove live health monitor")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--port", help="read the glove directly (serial port or 'auto'); capture must be stopped")
    source.add_argument("--replay", metavar="EPISODE", help="play back a saved episode folder")
    source.add_argument("--check", metavar="DIR", help="report on every saved episode below DIR, then exit")
    parser.add_argument("--speed", type=float, default=1.0, help="replay speed")
    parser.add_argument("--baud-rate", type=int, default=1000000)
    parser.add_argument("--http-port", type=int, default=8797)
    parser.add_argument("--open", action="store_true", help="open the page in a browser")
    args = parser.parse_args()

    if args.check:
        check(args.check)
        return
    if args.speed <= 0:
        parser.error("--speed must be positive")

    port = None
    if args.port:
        port = find_port(args.port)
        users = port_users(port)
        if users:
            sys.exit(
                f"{port} 를 다른 프로그램이 사용 중 (PID {', '.join(map(str, users))}).\n"
                "capture_hand.py 가 켜져 있으면 --port 없이 실행하면 됨."
            )
    if args.replay:
        load_episode(args.replay)  # fail early on a wrong path

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind(MONITOR_ADDRESS)
        monitor = Monitor()
        server = make_server(monitor, args.http_port)
    except OSError as exc:
        sys.exit(f"시작 실패: 모니터가 이미 켜져 있거나 포트 사용 중 ({exc})")
    threading.Thread(target=receive, args=(sock, monitor), daemon=True).start()

    url = f"http://127.0.0.1:{args.http_port}"
    print(f"tactile 모니터: {url}  (종료 Ctrl-C)")
    if args.open:
        webbrowser.open(url)

    recorder = None
    if port:
        recorder = HumanTactileRecorder(port, args.baud_rate)
        recorder.connect()
    elif args.replay:
        threading.Thread(target=replay, args=(args.replay, args.speed), daemon=True).start()
    else:
        print("capture_hand.py 의 데이터를 기다리는 중")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if recorder is not None:
            recorder.close()


if __name__ == "__main__":
    main()
