"""ZMQ camera-agent server used on every capture PC."""

from __future__ import annotations

import threading
import time
import traceback
import json
import socket
import struct
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Optional
from urllib.parse import parse_qs, unquote, urlparse

import zmq

from paradex.io.camera_system.camera_loader import CameraLoader


# /stream_small and /frame_small: how long a request waits for the first
# tracker JPEG (the branch only encodes while a client is connected).
TRACKER_FIRST_FRAME_TIMEOUT_S = 1.0


class camera_server_daemon:
    """Serve the legacy camera ZMQ protocol with a selectable local backend.

    ``aravis-gstreamer`` is the default backend.  It owns only local camera
    discovery/configuration/pipelines; it intentionally has no UTG900E code.
    ``pyspin`` remains available as an explicit rollback backend.
    """

    def __init__(
        self,
        backend: str = "aravis-gstreamer",
        loader=None,
        loader_factory: Optional[Callable[[], object]] = None,
        start_threads: bool = True,
        preview_port: int = 5484,
    ):
        self.backend = backend
        self._loader_factory = loader_factory or self._make_loader_factory(backend)
        self.camera_loader = loader if loader is not None else self._loader_factory()
        self._camera_inventory = None

        self.ping_port = 5480
        self.monitor_port = 5481
        self.command_port = 5482
        self.connection_port = 5483
        self.preview_port = int(preview_port)
        self.ctx = zmq.Context()
        self.current_controller = None
        self.state = "idle"
        self._threads = []
        self._shutdown_event = threading.Event()
        self._close_lock = threading.Lock()
        self._camera_lock = threading.RLock()
        self._preview_server = None
        self._idle_stream_active = False

        if start_threads:
            self._start_threads()

    @staticmethod
    def _make_loader_factory(backend: str) -> Callable[[], object]:
        normalized = backend.lower().replace("_", "-")
        if normalized == "pyspin":
            return CameraLoader
        if normalized in ("aravis", "aravis-gstreamer"):
            from paradex.io.camera_system.aravis_gstreamer import AravisGStreamerCameraLoader

            return AravisGStreamerCameraLoader
        raise ValueError("Unknown camera backend {!r}; use pyspin or aravis-gstreamer".format(backend))

    def _start_threads(self):
        self._start_idle_stream()
        for target in (self.pingpong_thread, self.monitor_thread, self.command_thread):
            thread = threading.Thread(target=target, daemon=True)
            thread.start()
            self._threads.append(thread)
        self._start_preview_server()

    def _start_preview_server(self):
        daemon = self

        class PreviewHandler(BaseHTTPRequestHandler):
            def _send_json(self, status, payload):
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _serve_tracker_stream(self, path, stream):
                """Opt-in downscaled tracker JPEGs (PARADEX_TRACKER_STREAM_WIDTH).

                ``/stream_small/<serial>?max_fps=`` has /stream's framing and
                semantics; ``/frame_small/<serial>`` returns one JPEG with
                X-Frame-Id.  Frame ids equal /stream's for the same frame.
                """

                prefix = "/stream_small/" if stream else "/frame_small/"
                serial = unquote(path[len(prefix) :])
                interval = 0.0
                if stream:
                    try:
                        max_fps = float(parse_qs(urlparse(self.path).query).get("max_fps", ["30"])[0])
                        if not 0 < max_fps <= 30:
                            raise ValueError("out of range")
                    except (ValueError, TypeError):
                        self._send_json(400, {"error": "max_fps must be in (0, 30]"})
                        return
                    interval = 1.0 / max_fps
                loader = daemon.camera_loader
                client = getattr(loader, "tracker_stream_client", None)
                if client is None or daemon._tracker_stream_info() is None:
                    self._send_json(404, {"error": "tracker stream disabled", "serial": serial})
                    return
                with client(serial) as wait_frame:
                    frame = None
                    if wait_frame is not None:
                        frame = wait_frame(None, TRACKER_FIRST_FRAME_TIMEOUT_S)
                    if frame is None:
                        self._send_json(404, {"error": "frame unavailable", "serial": serial})
                        return
                    if not stream:
                        _seq, frame_id, jpeg = frame
                        self.send_response(200)
                        self.send_header("Content-Type", "image/jpeg")
                        self.send_header("Content-Length", str(len(jpeg)))
                        self.send_header("X-Frame-Id", str(frame_id))
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        self.wfile.write(jpeg)
                        return
                    self.connection.settimeout(2.0)
                    try:
                        # One write per frame and no Nagle delay on its tail.
                        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    except (OSError, AttributeError):
                        pass
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("X-Stream-Format", "frame-id:u64,send-monotonic-ns:u64,jpeg-size:u32;network-order")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    next_send = 0.0
                    last_seq = None
                    try:
                        while not daemon._shutdown_event.is_set() and daemon.camera_loader is loader:
                            if frame is None:
                                remaining = next_send - time.monotonic()
                                if remaining > 0:
                                    daemon._shutdown_event.wait(min(remaining, 0.05))
                                    continue
                                frame = wait_frame(last_seq, 0.05)
                                if frame is None:
                                    continue
                            last_seq, frame_id, jpeg = frame
                            frame = None
                            self.wfile.write(struct.pack("!QQI", int(frame_id), time.monotonic_ns(), len(jpeg)) + jpeg)
                            next_send = time.monotonic() + interval
                    except (OSError, TimeoutError):
                        # Disconnected/slow clients must not block camera capture.
                        pass
                    self.close_connection = True

            def do_GET(self):
                path = urlparse(self.path).path
                if path.startswith("/stream_small/") or path.startswith("/frame_small/"):
                    self._serve_tracker_stream(path, path.startswith("/stream_small/"))
                    return
                if path.startswith("/stream/"):
                    try:
                        max_fps = float(parse_qs(urlparse(self.path).query).get("max_fps", ["30"])[0])
                        if not 0 < max_fps <= 30:
                            raise ValueError("out of range")
                    except (ValueError, TypeError):
                        self._send_json(400, {"error": "max_fps must be in (0, 30]"})
                        return
                    interval = 1.0 / max_fps
                    next_send = 0.0
                    # Experimental cached-JPEG push; snapshot API stays unchanged.
                    # PySpin re-encodes per get_frame call and is not supported here.
                    if not daemon._uses_aravis_backend():
                        self._send_json(409, {"error": "stream requires cached Aravis JPEGs"})
                        return
                    serial = unquote(path[len("/stream/") :])
                    get_frame = getattr(daemon.camera_loader, "get_frame", None)
                    frame = get_frame(serial) if get_frame is not None else None
                    if frame is None:
                        self._send_json(404, {"error": "frame unavailable", "serial": serial})
                        return
                    self.connection.settimeout(2.0)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("X-Stream-Format", "frame-id:u64,send-monotonic-ns:u64,jpeg-size:u32;network-order")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    previous = None
                    try:
                        while not daemon._shutdown_event.is_set():
                            remaining = next_send - time.monotonic()
                            if remaining > 0:
                                daemon._shutdown_event.wait(min(remaining, 0.05))
                                continue
                            frame = get_frame(serial)
                            if frame is not None and frame[0] != previous:
                                frame_id, jpeg = frame
                                self.wfile.write(struct.pack("!QQI", int(frame_id), time.monotonic_ns(), len(jpeg)))
                                self.wfile.write(jpeg)
                                previous = frame_id
                                next_send = time.monotonic() + interval
                            else:
                                daemon._shutdown_event.wait(0.002)
                    except (OSError, TimeoutError):
                        # Disconnected/slow clients must not block camera capture.
                        pass
                    self.close_connection = True
                    return
                if path == "/cameras":
                    self._send_json(
                        200,
                        {
                            "backend": daemon.backend,
                            "state": daemon.state,
                            "cameras": daemon.camera_loader.get_status_list(),
                            "tracker_stream": daemon._tracker_stream_info(),
                        },
                    )
                    return
                if path.startswith("/preview/"):
                    serial = unquote(path[len("/preview/") :])
                    get_preview = getattr(daemon.camera_loader, "get_preview", None)
                    jpeg = get_preview(serial) if get_preview is not None else None
                    if jpeg is None:
                        self._send_json(404, {"error": "preview unavailable", "serial": serial})
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(jpeg)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(jpeg)
                    return
                if path.startswith("/frame/"):
                    serial = unquote(path[len("/frame/") :])
                    get_frame = getattr(daemon.camera_loader, "get_frame", None)
                    frame = get_frame(serial) if get_frame is not None else None
                    if frame is None:
                        self._send_json(404, {"error": "frame unavailable", "serial": serial})
                        return
                    frame_id, jpeg = frame
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(jpeg)))
                    self.send_header("X-Frame-Id", str(frame_id))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(jpeg)
                    return
                self._send_json(404, {"error": "not found"})

            def log_message(self, _format, *_args):
                return

        self._preview_server = ThreadingHTTPServer(("0.0.0.0", self.preview_port), PreviewHandler)
        thread = threading.Thread(
            target=self._preview_server.serve_forever,
            name="camera-preview-http",
            daemon=True,
        )
        thread.start()
        self._threads.append(thread)
        print("[Info] Preview image API listening on port {}.".format(self.preview_port))

    def _uses_aravis_backend(self):
        normalized = self.backend.lower().replace("_", "-")
        return normalized in ("aravis", "aravis-gstreamer")

    def _tracker_stream_info(self):
        """/cameras' ``tracker_stream`` field: None unless the opt-in stream is on."""

        if not self._uses_aravis_backend():
            return None
        size_fn = getattr(self.camera_loader, "tracker_stream_size", None)
        size = size_fn() if size_fn is not None else None
        if size is None:
            return None
        settings = getattr(self.camera_loader, "settings", None)
        return {
            "width": int(size[0]),
            "height": int(size[1]),
            "jpeg_quality": getattr(settings, "tracker_stream_jpeg_quality", None),
            "stream": "/stream_small/<serial>",
            "frame": "/frame_small/<serial>",
        }

    def _start_idle_stream(self):
        """Keep Aravis frames available on the HTTP port between sessions."""

        if (
            not self._uses_aravis_backend()
            or self._idle_stream_active
            or self._shutdown_event.is_set()
        ):
            return
        self.camera_loader.start("stream", False, None, 30)
        self._idle_stream_active = True
        self.state = "idle"
        print("[Info] Aravis idle frame stream is active.")

    def _stop_idle_stream(self):
        if not self._idle_stream_active:
            return
        self.camera_loader.stop()
        self._idle_stream_active = False

    def _release_controller(self):
        # A preflight-only session still owns the controller but never
        # replaced the idle preview pipeline. Keep that stream running.
        with self._camera_lock:
            try:
                if not self._idle_stream_active:
                    self.camera_loader.stop()
            finally:
                self.current_controller = None
            self._restore_session_cameras()
            self._start_idle_stream()
            self.state = "idle"

    def _select_session_cameras(self, excluded_cameras):
        """Select loaded cameras after stopping streams; preserve them for restore."""
        if self._camera_inventory is None:
            if not excluded_cameras:
                return
            self._camera_inventory = list(zip(
                self.camera_loader.camera_names, self.camera_loader.cameralist
            ))
        excluded = {str(serial) for serial in excluded_cameras}
        selected = [(name, camera) for name, camera in self._camera_inventory
                    if str(name) not in excluded]
        if not selected:
            raise ValueError("No cameras remain on this PC after exclusions")
        self.camera_loader.camera_names = [name for name, _ in selected]
        self.camera_loader.cameralist = [camera for _, camera in selected]

    def _restore_session_cameras(self):
        if self._camera_inventory is not None:
            self.camera_loader.camera_names = [name for name, _ in self._camera_inventory]
            self.camera_loader.cameralist = [camera for _, camera in self._camera_inventory]
            self._camera_inventory = None

    def reload_cameras(self):
        with self._camera_lock:
            self._stop_idle_stream()
            self._restore_session_cameras()
            self.camera_loader.end()
            time.sleep(1)
            self.camera_loader = self._loader_factory()
            self._start_idle_stream()
        print("[Info] {} camera loader reloaded.".format(self.backend))

    def close(self):
        """Finalize cameras and stop all ZMQ resources; safe to call twice."""

        with self._close_lock:
            if self._shutdown_event.is_set():
                return
            print("[Info] Shutting down {} camera agent...".format(self.backend))
            self._shutdown_event.set()
            try:
                with self._camera_lock:
                    self._restore_session_cameras()
                    self.camera_loader.end()
            except Exception:
                print("[Error] Camera cleanup failed during shutdown:")
                traceback.print_exc()
            finally:
                self.current_controller = None
                self.state = "closed"

            if self._preview_server is not None:
                self._preview_server.shutdown()
                self._preview_server.server_close()
                self._preview_server = None

            # command_thread can be waiting on its five-second receive timeout.
            for thread in self._threads:
                thread.join(timeout=6.0)
            self.ctx.destroy(linger=0)
            print("[Info] Camera agent shutdown complete.")

    def pingpong_thread(self):
        socket = self.ctx.socket(zmq.REP)
        socket.setsockopt(zmq.LINGER, 0)
        socket.bind("tcp://*:{}".format(self.ping_port))
        try:
            while not self._shutdown_event.is_set():
                try:
                    socket.recv_string(flags=zmq.NOBLOCK)
                    socket.send_string("pong")
                except zmq.ZMQError:
                    time.sleep(0.1)
        finally:
            socket.close(linger=0)

    def monitor_thread(self):
        socket = self.ctx.socket(zmq.PUB)
        socket.bind("tcp://*:{}".format(self.monitor_port))
        try:
            while not self._shutdown_event.is_set():
                status = {
                    "backend": self.backend,
                    "cameras": self.camera_loader.get_status_list(),
                    "controller": self.current_controller or "None",
                }
                socket.send_json(status)
                time.sleep(0.1)
        finally:
            socket.close(linger=0)

    def _locked_response(self, controller_name):
        if controller_name != self.current_controller and self.current_controller is not None:
            print("[Warning] {} tried to access, but locked by {}".format(controller_name, self.current_controller))
            return {"status": "error", "msg": "locked by {}".format(self.current_controller)}
        return None

    def execute_command(self, cmd):
        action = cmd.get("action")
        controller_name = cmd.get("controller_name")
        locked = self._locked_response(controller_name)
        if locked is not None:
            return locked

        if action == "register":
            self.current_controller = controller_name
            return {"status": "ok", "msg": "registered", "backend": self.backend,
                    "camera_exclusion_supported": True}
        if self.current_controller is None:
            return {"status": "error", "msg": "no active controller"}

        try:
            if action == "preflight":
                from paradex.io.camera_system.camera_preflight import local_check
                with self._camera_lock:
                    return local_check(self.camera_loader, self._idle_stream_active)
            if action == "prepare":
                self.state = "preparing"
                with self._camera_lock:
                    self._stop_idle_stream()
                    self._select_session_cameras(cmd.get("excluded_cameras", []))
                    prepare = getattr(self.camera_loader, "prepare", None)
                    warmup = cmd.get("warmup_frames", 0)
                    if warmup and (warmup != 5 or prepare is None or cmd.get("mode") != "video" or not cmd.get("syncMode")):
                        raise ValueError("Unsupported synchronized video warmup")
                    if prepare is not None:
                        prepare(
                            cmd.get("mode"),
                            cmd.get("syncMode"),
                            cmd.get("save_path"),
                            cmd.get("fps", 30),
                            **({"warmup_frames": warmup} if warmup else {}),
                        )
                self.state = "prepared"
                reply = {"status": "ok", "msg": "prepared"}
                if warmup:
                    reply["warmup_frames"] = warmup
                return reply
            if action == "start":
                self.state = "starting"
                with self._camera_lock:
                    activate = getattr(self.camera_loader, "activate", None)
                    if activate is not None:
                        activate()
                    else:
                        # Preserve the legacy PySpin loader contract.
                        self.camera_loader.start(
                            cmd.get("mode"),
                            cmd.get("syncMode"),
                            cmd.get("save_path"),
                            cmd.get("fps", 30),
                        )
                self.state = "capturing"
                # This is the main-PC barrier: every local pipeline has
                # completed camera setup and state preparation at this point.
                return {"status": "ok", "msg": "ready"}
            if action == "stop":
                self.state = "stopping"
                with self._camera_lock:
                    self.camera_loader.stop()
                    self._idle_stream_active = False
                self.state = "idle"
                reply = {"status": "ok", "msg": "stopped"}
                if cmd.get("frame_report"):
                    reply["cameras"] = self.camera_loader.get_status_list()
                return reply
            if action == "snapshot":
                with self._camera_lock:
                    self.camera_loader.save_snapshot(cmd.get("save_path"))
                return {"status": "ok", "msg": "snapshot saved"}
            if action == "validate":
                with self._camera_lock:
                    self.camera_loader.wait_for_first_frames(cmd.get("timeout"))
                return {"status": "ok", "msg": "frames received"}
            if action == "abort":
                with self._camera_lock:
                    abort = getattr(self.camera_loader, "abort", None)
                    if abort is not None:
                        abort()
                    else:
                        self.camera_loader.stop()
                    self._idle_stream_active = False
                    self._restore_session_cameras()
                    self._start_idle_stream()
                self.state = "idle"
                return {"status": "ok", "msg": "aborted"}
            if action == "end":
                self._release_controller()
                return {"status": "ok", "msg": "ended"}
            if action == "heartbeat":
                errors = self.camera_loader.get_all_errors()
                if not errors:
                    return {"status": "ok", "msg": "heartbeat received"}
                return {"status": "error", "msg": "camera errors detected: {}".format(errors)}
            if action == "reload":
                self.reload_cameras()
                return {"status": "ok", "msg": "cameras reloaded"}
            return {"status": "error", "msg": "unknown action"}
        except Exception as exc:
            self.state = "error"
            print(
                "[Error] Camera command {!r} failed: {}: {}".format(
                    action, type(exc).__name__, exc
                ),
                flush=True,
            )
            traceback.print_exc()
            return {
                "status": "error",
                "msg": "{}: {}".format(type(exc).__name__, exc),
                "traceback": traceback.format_exc(),
            }

    def command_thread(self):
        socket = self.ctx.socket(zmq.REP)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.RCVTIMEO, 5000)
        socket.bind("tcp://*:{}".format(self.command_port))
        try:
            while not self._shutdown_event.is_set():
                try:
                    command = socket.recv_json()
                    socket.send_json(self.execute_command(command))
                except zmq.Again:
                    if self._shutdown_event.is_set():
                        break
                    if self.current_controller is not None:
                        try:
                            self._release_controller()
                        except Exception:
                            traceback.print_exc()
                            self.state = "error"
                            continue
                        self.state = "idle"
                        print("[Error] Command socket timeout. Controller released.")
                except Exception as exc:
                    if self._shutdown_event.is_set():
                        break
                    traceback.print_exc()
                    try:
                        with self._camera_lock:
                            self.camera_loader.stop()
                    except Exception:
                        traceback.print_exc()
                    self.current_controller = None
                    self.state = "error"
                    try:
                        socket.send_json({"status": "error", "msg": "{}: {}".format(type(exc).__name__, exc)})
                    except zmq.ZMQError:
                        pass
        finally:
            socket.close(linger=0)
