"""Capture named MANUS poses and editable Inspire DFTP targets in a URDF viewer."""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
from queue import Empty, Queue
import threading

import numpy as np

from paradex.retargetor.hand_alignment_common import serialize_manus_frame, sha256_file
from paradex.retargetor.hand_regargetor import inspire
from paradex.retargetor.inspire_dftp_calibrated import InspireDFTPCalibration
from paradex.robot.inspire import inspire_action_to_qpos


REPO = Path(__file__).resolve().parents[3]
ACTION_NAMES = ("little", "ring", "middle", "index", "thumb_pitch", "thumb_yaw")
JOINT_SUFFIXES = (
    "thumb_1_joint", "thumb_2_joint", "index_1_joint", "middle_1_joint",
    "ring_1_joint", "little_1_joint",
)


def now():
    return datetime.now(timezone.utc).isoformat()


def valid_action(action):
    values = np.asarray(action, dtype=float)
    if values.shape != (6,) or not np.isfinite(values).all():
        raise ValueError("DFTP target must contain six finite command values.")
    if np.any(values < 0) or np.any(values > 1000):
        raise ValueError("DFTP commands must be within 0..1000.")
    return values


def action_to_preview(action, side, limits):
    """Reuse the existing DFTP display mapping and the selected URDF limits."""
    values = inspire_action_to_qpos(valid_action(action)[None, :])[0]
    return {
        f"{side}_{suffix}": float(np.clip(value, *limits[f"{side}_{suffix}"]))
        for suffix, value in zip(JOINT_SUFFIXES, values)
    }


def hand_camera(bounds, rotation, aspect):
    """Fit the hand's bounding sphere inside both viewport dimensions."""
    bounds = np.asarray(bounds, dtype=float)
    center = bounds.mean(axis=0)
    radius = max(float(np.linalg.norm(bounds[1] - bounds[0]) / 2), 0.01)
    fov = np.deg2rad(45.0)
    half_angle = min(fov / 2, np.arctan(np.tan(fov / 2) * max(float(aspect), 0.1)))
    distance = 1.2 * radius / np.sin(half_angle)
    direction = np.asarray(rotation) @ np.array([0.45, -1.0, -0.25])
    direction /= np.linalg.norm(direction)
    return {
        # Viser moves look_at along with position, so position must be set first.
        "position": center + direction * distance, "look_at": center,
        "up_direction": np.asarray(rotation) @ np.array([0.0, 0.0, -1.0]),
        "fov": fov, "near": 0.001, "far": max(5.0, distance + radius * 4),
    }


def capture_manus(data, side):
    key = side.title()
    frame = data.get(key)
    if frame is None:
        raise ValueError(f"No fresh {side} MANUS frame. Hold the pose and capture again.")
    frame = serialize_manus_frame(frame)
    ergonomics = {name: float(value) for name, value in data.get("ergonomics", {}).get(key, {}).items()}
    if not ergonomics or not np.isfinite(tuple(ergonomics.values())).all():
        raise ValueError("A complete, finite MANUS ergonomics payload is required.")
    raw = valid_action(inspire(
        {name: np.asarray(value) for name, value in frame.items()},
        is_right=side == "right", ergonomics=ergonomics,
    ))
    return {
        "captured_at": now(), "manus_time": float(data["time"]),
        "manus_frame": frame, "manus_ergonomics": ergonomics,
        "source_action_raw": raw.tolist(),
    }


class PoseStore:
    """Numbered records keep user labels independent of filesystem paths."""

    def __init__(self, root, side, urdf_path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.side = side
        self.urdf_path = Path(urdf_path).resolve()
        self.urdf_hash = sha256_file(self.urdf_path)

    def _path(self, pose_id):
        if len(pose_id) != 6 or not pose_id.isascii() or not pose_id.isdigit():
            raise ValueError("Pose id must be six ASCII digits.")
        return self.root / f"{pose_id}.json"

    def list_poses(self):
        return [(path.stem, self.load(path.stem)["name"]) for path in sorted(self.root.glob("[0-9][0-9][0-9][0-9][0-9][0-9].json"))]

    def load(self, pose_id):
        record = json.loads(self._path(pose_id).read_text())
        if record.get("schema_version") != 1 or record.get("hand") != "inspire_dftp":
            raise ValueError("Unsupported DFTP pose record.")
        if record["hand_side"] != self.side:
            raise ValueError("Saved pose belongs to the other hand; select the matching --hand-side.")
        if record["robot"]["urdf_sha256"] != self.urdf_hash:
            raise ValueError("Saved pose URDF differs from the current model.")
        valid_action(record["target_action_raw"])
        return record

    def save(self, capture, name, description, action, preview_qpos, pose_id=None):
        if not name.strip():
            raise ValueError("Enter a pose name before saving.")
        if capture is None:
            raise ValueError("Capture a MANUS pose or load a saved pose before saving.")
        serialize_manus_frame(capture["manus_frame"])
        action = valid_action(action)
        if pose_id is None:
            ids = [int(path.stem) for path in self.root.glob("[0-9][0-9][0-9][0-9][0-9][0-9].json")]
            pose_id = f"{max(ids, default=-1) + 1:06d}"
        path = self._path(pose_id)
        created_at = self.load(pose_id)["created_at"] if path.exists() else now()
        record = {
            "schema_version": 1, "id": pose_id, "hand": "inspire_dftp",
            "hand_side": self.side, "name": name.strip(), "description": description,
            "created_at": created_at, "updated_at": now(),
            "action_order": list(ACTION_NAMES), "action_range": [0, 1000],
            "robot": {"urdf_path": str(self.urdf_path), "urdf_sha256": self.urdf_hash},
            "capture": copy.deepcopy(capture), "target_action_raw": action.tolist(),
            "target_urdf_qpos_rad": dict(preview_qpos),
            "preview_mapping": "paradex.robot.inspire.inspire_action_to_qpos, clipped to URDF limits",
        }
        # Validate the prospective dataset before replacing an existing record.
        records = [self.load(saved_id) for saved_id, _ in self.list_poses() if saved_id != pose_id]
        InspireDFTPCalibration(records + [record], self.side)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        temporary.replace(path)
        return record


class InspireDFTPPoseStudio:
    def __init__(self, *, output, side="left", offline=False, port=8080,
                 drive_hand=False, inspire_interface=None, inspire_ip=None):
        from paradex.visualization.visualizer.viser import ViserViewer

        self.side = side
        self.offline = offline
        self.drive_hand = drive_hand
        self.hand = None
        self.hardware_target_ready = False
        urdf_path = REPO / "rsc/robot" / ("inspire_left.urdf" if side == "left" else "inspire_float.urdf")
        self.store = PoseStore(output, side, urdf_path)
        self.capture = None
        self.pose_id = None
        self.frozen = offline
        self.target = np.full(6, 1000.0)
        self.residual = np.zeros(6)
        self.live_base = self.target.copy()
        self.calibration = self._load_calibration()
        self.lock = threading.RLock()
        self.exit_event = threading.Event()
        self.actions = Queue()
        self.syncing = False
        self.teleop = None
        self.viewer = ViserViewer(
            scene_title=f"Inspire DFTP {side} pose capture", show_player=False,
            server_port=port, load_saved_view_on_connect=False,
        )
        try:
            self.viewer.add_robot("inspire_dftp", str(urdf_path), include_arm_meshes=True)
            self.robot = self.viewer.robot_dict["inspire_dftp"]
            self.limits = self.robot.urdf.get_joint_limits()
            self._build_gui()
            self._render()
            print(f"[DFTP] Pose directory: {self.store.root} ({len(self.store.list_poses())} saved)", flush=True)

            @self.viewer.server.on_client_connect
            def _(client):
                self.focus_hand(client)

            for client in self.viewer.server.get_clients().values():
                self.focus_hand(client)
            if not offline:
                from paradex.io.teleop.vive.receiver import ViveManusROSReceiver

                self.teleop = ViveManusROSReceiver(
                    hand_side=side, require_left_control=False, use_vive=False,
                )
            if drive_hand:
                from paradex.io.robot_controller import get_hand
                from paradex.utils.system import network_info

                settings = network_info.get("inspire_ip", {}).get(side, {})
                host = inspire_ip or settings.get("ip", "192.168.11.210" if side == "left" else "192.168.12.210")
                interface = inspire_interface or settings.get("interface", "enp8s0f3" if side == "left" else "enp8s0f1")
                self.hand = get_hand(
                    "inspire_dftp", ip=True, hand_side=side, host=host,
                    interface=interface,
                    force_limits=[400, 400, 400, 400, 400 if side == "left" else 600, 400],
                )
                self.hardware_status.value = f"Connected {side}: {host} via {interface}; waiting for a target"
                print(f"[DFTP] Physical {side} hand connected: {host} via {interface}")
        except BaseException:
            self.close()
            raise

    def _build_gui(self):
        gui = self.viewer.server.gui
        with gui.add_folder("Pose capture"):
            self.focus_button = gui.add_button("Focus hand")
            self.name_input = gui.add_text("Pose name", initial_value="")
            self.description_input = gui.add_text("Pose description", initial_value="")
            self.new_button = gui.add_button("New pose")
            self.capture_button = gui.add_button("Capture MANUS pose and freeze", disabled=self.offline)
            self.save_button = gui.add_button("Save pose and target", disabled=True)
            self.resume_button = gui.add_button("Resume live preview", disabled=self.offline)
            self.edit_button = gui.add_button("Edit current pose without capture")
            self.status = gui.add_text("Status", initial_value="Capture, adjust target if needed, then save. Names are optional.", disabled=True)
            self.save_feedback = gui.add_markdown(
                f"**{len(self.store.list_poses())} poses saved**\n\n"
                f"Directory: `{self.store.root}`\n\nCapture MANUS, adjust target if needed, then Save. Names are optional."
            )
        with gui.add_folder("Saved poses"):
            self.saved_selector = gui.add_dropdown("Saved pose", options=("No saved poses",))
            self.load_button = gui.add_button("Load selected pose", disabled=True)
        with gui.add_folder("Physical hand"):
            self.hardware_enabled = gui.add_checkbox(
                "Send preview target to real hand", initial_value=self.drive_hand,
                disabled=not self.drive_hand,
            )
            self.hardware_status = gui.add_text(
                "Hardware", initial_value="Simulation only; use --drive-hand to connect", disabled=True,
            )
        with gui.add_folder("Live retargeting corrections"):
            self.calibrated_input = gui.add_checkbox("Use saved pose calibration", initial_value=True)
            gui.add_markdown("Saved poses correct nearby MANUS poses; distant poses use the original mapping. "
                             "Live offsets persist as MANUS moves. Negative closes; positive opens. "
                             "Capture transfers the current offset into the editable target and clears the live offset.")
            self.residual_sliders = []
            for index, name in enumerate(ACTION_NAMES):
                slider = gui.add_slider(f"Offset {name}", min=-1000, max=1000, step=1, initial_value=0)
                self.residual_sliders.append(slider)

                @slider.on_update
                def _(_event, i=index, handle=slider):
                    if _event.client is None:
                        return
                    with self.lock:
                        if not self.syncing and not self.frozen:
                            self.residual[i] = float(handle.value)
                            self.target = np.clip(self.live_base + self.residual, 0, 1000)
                            self._render()
            self.reset_residual_button = gui.add_button("Reset live offsets")
            self.calibration_status = gui.add_text(
                "Calibration", initial_value=f"{len(self.calibration.features)} saved poses", disabled=True,
            )
        with gui.add_folder("DFTP target (0 = closed, 1000 = open)"):
            self.sliders = []
            for index, name in enumerate(ACTION_NAMES):
                slider = gui.add_slider(name, min=0, max=1000, step=1, initial_value=1000, disabled=True)
                self.sliders.append(slider)

                @slider.on_update
                def _(_event, i=index, handle=slider):
                    if _event.client is None:
                        return
                    with self.lock:
                        if not self.syncing and self.frozen:
                            self.target[i] = float(handle.value)
                            self._render()

        for button, action in ((self.new_button, "new"), (self.capture_button, "capture"),
                               (self.save_button, "save"), (self.resume_button, "resume"),
                               (self.load_button, "load"), (self.edit_button, "edit"),
                               (self.reset_residual_button, "reset_residual")):
            @button.on_click
            def _(_event, command=action):
                self.actions.put(command)
        self._refresh_saved()

        @self.focus_button.on_click
        def _(event):
            if event.client is not None:
                self.focus_hand(event.client)

    def focus_hand(self, client):
        with self.lock:
            model = self.robot.urdf
            rotation = model.urdf.get_transform("base_link", model.urdf.base_link)[:3, :3]
            camera = hand_camera(model.scene.bounds, rotation, client.camera.aspect)
            with client.atomic():
                for name, value in camera.items():
                    setattr(client.camera, name, value)

    def _refresh_saved(self):
        options = tuple(f"{pose_id}: {name}" for pose_id, name in self.store.list_poses())
        self.saved_selector.options = options or ("No saved poses",)
        self.load_button.disabled = not options
        self.saved_selector.value = next(
            (label for label in options if label.startswith(f"{self.pose_id}: ")),
            options[0] if options else "No saved poses",
        )

    def _load_calibration(self):
        return InspireDFTPCalibration(
            [self.store.load(pose_id) for pose_id, _ in self.store.list_poses()], self.side,
        )

    def _mapped_action(self, capture):
        source = np.asarray(capture["source_action_raw"], dtype=float)
        if self.calibrated_input.value:
            return self.calibration.apply(source, capture["manus_ergonomics"])
        return source.copy()

    def _render(self):
        self.robot.update_cfg(action_to_preview(self.target, self.side, self.limits))
        self.syncing = True
        try:
            for handle, value in zip(self.sliders, self.target):
                handle.value = float(value)
                handle.disabled = not self.frozen
            for handle, value in zip(self.residual_sliders, self.residual):
                handle.value = float(value)
                handle.disabled = self.frozen
        finally:
            self.syncing = False

    def process_action(self, action):
        with self.lock:
            if action == "new":
                self.capture, self.pose_id = None, None
                self.name_input.value = self.description_input.value = ""
                self.frozen = self.offline
                self.hardware_target_ready = False
                self.save_button.disabled = True
                self.status.value = "New pose. Enter a name, make the MANUS pose, then capture."
            elif action == "capture":
                if self.teleop is None:
                    raise ValueError("MANUS capture is unavailable in offline mode.")
                capture = capture_manus(self.teleop.get_data(), self.side)
                self.capture = capture
                # Preserve slider edits when attaching a source to a manual target.
                if not self.frozen:
                    self.target = np.clip(self._mapped_action(capture) + self.residual, 0, 1000)
                self.residual[:] = 0
                self.frozen = True
                self.hardware_target_ready = True
                self.save_button.disabled = False
                if not self.name_input.value.strip():
                    self.name_input.value = f"{self.side} pose {len(self.store.list_poses()) + 1}"
                self.status.value = "MANUS pose frozen. Edit name, description and target, then save."
                self.save_feedback.content = "**Captured, not saved yet.** Adjust target if needed, then click **Save pose and target**."
            elif action == "edit":
                self.frozen = True
                self.hardware_target_ready = True
                self.save_button.disabled = self.capture is None
                self.status.value = "Edit target with sliders. Capture MANUS to attach a source before saving a new pose."
            elif action == "reset_residual":
                self.residual[:] = 0
                if not self.frozen:
                    self.target = self.live_base.copy()
            elif action == "resume":
                self.frozen = False
                self.hardware_target_ready = False
                self.save_button.disabled = True
                self.status.value = "Live preview. Capture again before saving."
            elif action == "save":
                if not self.frozen:
                    raise ValueError("Capture or load a frozen pose before saving.")
                if not self.name_input.value.strip():
                    self.name_input.value = f"{self.side} pose {len(self.store.list_poses()) + 1}"
                record = self.store.save(
                    self.capture, self.name_input.value, self.description_input.value, self.target,
                    action_to_preview(self.target, self.side, self.limits), self.pose_id,
                )
                self.pose_id = record["id"]
                self.calibration = self._load_calibration()
                self.calibration_status.value = f"{len(self.calibration.features)} saved poses; live preview uses updated calibration"
                self._refresh_saved()
                self.status.value = f"Saved {self.pose_id}: {record['name']}"
                self.save_feedback.content = (
                    f"**Saved {self.pose_id}: {record['name']}**\n\n"
                    f"File: `{self.store._path(self.pose_id)}`\n\n"
                    f"{len(self.store.list_poses())} poses saved on disk. Use New pose to add another."
                )
                print(f"[DFTP] Saved {self.store._path(self.pose_id)}", flush=True)
            elif action == "load":
                record = self.store.load(str(self.saved_selector.value).split(": ", 1)[0])
                self.pose_id, self.capture = record["id"], record["capture"]
                self.target = np.asarray(record["target_action_raw"]).copy()
                self.name_input.value, self.description_input.value = record["name"], record["description"]
                self.frozen = True
                self.hardware_target_ready = True
                self.save_button.disabled = False
                self.status.value = f"Loaded {self.pose_id}. Edit and save, or recapture the MANUS pose."
            self._render()

    def tick(self):
        while True:
            try:
                action = self.actions.get_nowait()
            except Empty:
                break
            try:
                self.process_action(action)
            except Exception as exc:
                self.status.value = str(exc)
                self.save_feedback.content = f"**{action} failed.**\n\n{exc}"
                print(f"[DFTP] {action} failed: {exc}", flush=True)
        with self.lock:
            if not self.frozen and self.teleop is not None:
                self.hardware_target_ready = False
                try:
                    capture = capture_manus(self.teleop.get_data(), self.side)
                    self.live_base = self._mapped_action(capture)
                    self.target = np.clip(self.live_base + self.residual, 0, 1000)
                    self.hardware_target_ready = True
                    self._render()
                    mode = "calibrated" if self.calibrated_input.value else "original"
                    self.status.value = f"Live {self.side} MANUS → {mode} DFTP + independent offsets. Capture to save a target."
                except (ValueError, KeyError, TypeError) as exc:
                    self.status.value = str(exc)
            self._send_hand_target()

    def _send_hand_target(self):
        if self.hand is None:
            return
        if not self.hardware_enabled.value:
            self.hardware_status.value = "Holding last command; preview publishing paused"
            return
        if not self.hardware_target_ready:
            self.hardware_status.value = "Holding last command; waiting for MANUS, Edit current pose, or Load"
            return
        try:
            command = np.rint(valid_action(self.target)).astype(np.int32)
            self.hand.move(command)
            self.hardware_status.value = f"Sending {self.side}: {command.tolist()}"
        except Exception as exc:
            self.hardware_enabled.value = False
            self.hardware_status.value = f"Publishing paused: {exc}"

    def run(self):
        try:
            while not self.exit_event.is_set():
                self.tick()
                self.exit_event.wait(1 / 30)
        finally:
            self.close()

    def close(self):
        self.exit_event.set()
        try:
            if self.teleop is not None:
                self.teleop.end()
                self.teleop = None
        finally:
            try:
                if self.hand is not None:
                    self.hand.end()
                    self.hand = None
            finally:
                self.viewer.server.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hand-side", choices=("left", "right"), default="left")
    parser.add_argument("--output", type=Path, help="Pose directory; defaults to ~/shared_data/retargeter_alignment/inspire_dftp/<side>")
    parser.add_argument("--offline", action="store_true", help="Load and edit saved poses without a MANUS connection")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--drive-hand", action="store_true", help="Send MANUS and edited targets to the physical Inspire hand over IP")
    parser.add_argument("--inspire-interface", help="Physical Ethernet port; overrides the machine's per-side settings")
    parser.add_argument("--inspire-ip", help="Physical hand IP; overrides the machine's per-side settings")
    args = parser.parse_args()
    output = args.output or Path.home() / "shared_data/retargeter_alignment/inspire_dftp" / args.hand_side
    studio = InspireDFTPPoseStudio(
        output=output, side=args.hand_side, offline=args.offline, port=args.port,
        drive_hand=args.drive_hand, inspire_interface=args.inspire_interface, inspire_ip=args.inspire_ip,
    )
    try:
        studio.run()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
