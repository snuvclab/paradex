"""Recapture MANUS anchors, add named poses, and edit Allegro targets.

Run with ``python -m paradex.retargetor.experiment.allegro_pinch_calibration_ui``.
The historical seven-anchor mapper is isolated from the default raw mapper.
Only the experiment directory is written. Pass --drive-hand to also send the
displayed targets to the physical right Allegro V5 hand.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import threading
import time
import xml.etree.ElementTree as ET

import numpy as np

from paradex.retargetor.allegro_alignment import (
    ALLEGRO_RETARGETER_JOINT_NAMES,
    retargeter_action_to_urdf_qpos,
    urdf_qpos_to_retargeter_action,
)
from paradex.retargetor.allegro_v5_calibrated import REVISION, load_historical_mapper
from paradex.retargetor.experiment.allegro_retargeter_alignment_ui import (
    AllegroRetargeterAlignmentStudio,
    _now,
)
from paradex.retargetor.hand_alignment_common import serialize_manus_frame
from paradex.utils.path import shared_dir


ANCHOR_POSES = {
    "pose-000000": "000000",
    "pose-000001": "000001",
    "thumb-index": "000002",
    "thumb-middle": "000003",
    "thumb-ring": "000004",
    "pose-000006": "000006",
    "pose-000007": "000007",
    "pose-000008": "000008",
}

DEFAULT_URDF_DIR = Path(shared_dir) / "allegro_v5"
CALIBRATED_URDF_NAME = "xarm_allegro_v5_calibrated.urdf"


def prepare_hand_preview(source: Path, output_root: Path):
    """Use only the calibrated Allegro subtree and its raw-to-FK mapping."""
    source = source / CALIBRATED_URDF_NAME if source.is_dir() else source
    source = source.resolve(strict=True)
    mapping_path = source.with_suffix(".state_mapping.json")
    mapping = json.loads(mapping_path.read_text())
    expected = [f"joint_{index}_0" for index in range(16)]
    if mapping.get("hand_joint_order") != expected:
        raise ValueError("Calibrated Allegro state mapping has an unexpected joint order.")
    gain = np.asarray(mapping.get("gain"), dtype=float)
    offset = np.asarray(mapping.get("offset_radians"), dtype=float)
    if (gain.shape != (16,) or offset.shape != (16,) or not np.isfinite(gain).all()
            or not np.isfinite(offset).all() or np.any(gain <= 0)):
        raise ValueError("Calibrated Allegro state mapping must contain 16 finite gains and offsets.")

    source_root = ET.parse(source).getroot()
    links = {link.get("name"): link for link in source_root.findall("link")}
    if "palm_link" not in links:
        raise ValueError("Calibrated Allegro URDF has no palm_link.")
    children = {}
    for joint in source_root.findall("joint"):
        children.setdefault(joint.find("parent").get("link"), []).append(joint)
    hand_links = {"palm_link"}
    hand_joints = []
    pending = ["palm_link"]
    while pending:
        for joint in children.get(pending.pop(), ()):
            child = joint.find("child").get("link")
            if child not in links or child in hand_links:
                raise ValueError(f"Invalid Allegro hand joint tree at {child}.")
            hand_links.add(child)
            hand_joints.append(joint)
            pending.append(child)
    actuated = {joint.get("name") for joint in hand_joints if joint.get("type") != "fixed"}
    if actuated != set(expected):
        raise ValueError("Calibrated Allegro URDF does not contain the expected 16 hand joints.")

    preview_root = ET.Element("robot", name="allegro_v5_calibrated_hand")
    for material in source_root.findall("material"):
        preview_root.append(material)
    for link in source_root.findall("link"):
        if link.get("name") in hand_links:
            preview_root.append(link)
    for joint in hand_joints:
        preview_root.append(joint)
    for mesh in preview_root.iter("mesh"):
        filename = Path(mesh.get("filename"))
        if not filename.is_absolute():
            filename = (source.parent / filename).resolve(strict=True)
        mesh.set("filename", str(filename))
    output_root.mkdir(parents=True, exist_ok=True)
    preview_path = output_root / "allegro_v5_calibrated_hand_preview.urdf"
    payload = ET.tostring(preview_root, encoding="utf-8", xml_declaration=True)
    if not preview_path.exists() or preview_path.read_bytes() != payload:
        temporary = preview_path.with_suffix(".tmp")
        temporary.write_bytes(payload)
        temporary.replace(preview_path)
    contract = {
        name: (joint, float(gain[index]), float(offset[index]))
        for index, (name, joint) in enumerate(zip(ALLEGRO_RETARGETER_JOINT_NAMES, expected))
    }
    return preview_path, contract


def next_pose_id(config, pose_ids):
    """Allocate an unused six-digit ID without changing existing pose IDs."""
    used = set(config["anchor_sample_ids"]) | set(pose_ids.values())
    next_number = max((int(value) for value in used if value.isdigit()), default=-1) + 1
    while f"{next_number:06d}" in used:
        next_number += 1
    return f"{next_number:06d}"


def load_pose_ids(config, session):
    """Recover display names, including anchors saved by older UI versions."""
    result = dict(ANCHOR_POSES)
    for label, sample_id in session.get("pose_ids", {}).items():
        if not isinstance(label, str) or not label.strip() or not isinstance(sample_id, str):
            raise ValueError("Saved Allegro pose names or IDs are invalid.")
        if label in result and result[label] != sample_id:
            raise ValueError(f"Saved Allegro pose name conflicts with {label}.")
        if sample_id in result.values() and result.get(label) != sample_id:
            raise ValueError(f"Saved Allegro pose ID {sample_id} has multiple names.")
        result[label] = sample_id
    for sample_id in config["anchor_sample_ids"]:
        if sample_id not in result.values():
            result[f"pose-{sample_id}"] = sample_id
    return result


def replace_anchor(config, mapper, label, frame, ergonomics, target, *, sample_id=None):
    """Replace or append one pose, preserving every other anchor exactly."""
    sample_id = ANCHOR_POSES[label] if sample_id is None else sample_id
    raw = mapper["_allegro_v5_raw"](frame, ergonomics=ergonomics)
    tip = mapper["_allegro_v5_manus_tip_feature"](frame)
    ergonomic = mapper["_allegro_v5_manus_ergonomic_feature"](ergonomics)
    target = np.asarray(target, dtype=float)
    for value, size, name in ((raw, 16, "raw angles"), (tip, 15, "fingertips"),
                              (ergonomic, 6, "ergonomics"), (target, 16, "target")):
        if value is None or np.shape(value) != (size,) or not np.isfinite(value).all():
            raise ValueError(f"Missing or invalid {name}; capture a complete fresh MANUS frame.")
    if (target < mapper["_ALLEGRO_V5_PHYSICAL_LOWER"]).any() or (
        target > mapper["_ALLEGRO_V5_PHYSICAL_UPPER"]
    ).any():
        raise ValueError("Target exceeds the Allegro A model joint limits.")
    result = copy.deepcopy(config)
    is_new = sample_id not in result["anchor_sample_ids"]
    if is_new:
        result["anchor_sample_ids"].append(sample_id)
    index = result["anchor_sample_ids"].index(sample_id)
    for key, value in (("anchor_raw_actions_rad", raw), ("anchor_manus_tip_features_m", tip),
                       ("anchor_manus_ergonomic_features_deg", ergonomic),
                       ("anchor_target_actions_rad", target)):
        if is_new:
            result[key].append(np.asarray(value).tolist())
        else:
            result[key][index] = np.asarray(value).tolist()
    targets = np.asarray(result["anchor_target_actions_rad"])
    result["safe_lower_rad"] = targets.min(axis=0).tolist()
    result["safe_upper_rad"] = targets.max(axis=0).tolist()
    return result


class PinchCalibrationStudio(AllegroRetargeterAlignmentStudio):
    def _focus_hand(self, client):
        bounds = np.asarray(self.robot.scene.bounds, dtype=float)
        center = bounds.mean(axis=0)
        radius = max(float(np.linalg.norm(bounds[1] - bounds[0]) / 2), 0.01)
        fov = np.deg2rad(45.0)
        half_angle = min(fov / 2, np.arctan(np.tan(fov / 2) * max(float(client.camera.aspect), 0.1)))
        distance = 1.2 * radius / np.sin(half_angle)
        direction = np.array([0.45, -1.0, 0.35], dtype=float)
        direction /= np.linalg.norm(direction)
        with client.atomic():
            # Viser moves look_at along with position, so set position first.
            client.camera.position = center + direction * distance
            client.camera.look_at = center
            client.camera.up_direction = np.array([0.0, 0.0, 1.0])
            client.camera.fov = fov
            client.camera.near = 0.001
            client.camera.far = max(5.0, distance + radius * 4)

    def __init__(self, output_root, *, drive_hand=False, hand_speed_rad_s=2.0,
                 urdf_path=DEFAULT_URDF_DIR):
        self.hand_speed_rad_s = float(hand_speed_rad_s)
        if not np.isfinite(self.hand_speed_rad_s) or self.hand_speed_rad_s <= 0:
            raise ValueError("hand_speed_rad_s must be positive and finite")
        self.hardware_ready = False
        self.mapper, base = load_historical_mapper()
        self.calibration_dir = output_root.resolve()
        self.calibration_dir.mkdir(parents=True, exist_ok=True)
        preview_path, preview_contract = prepare_hand_preview(
            Path(urdf_path), self.calibration_dir / "preview_assets"
        )
        physical_lower = self.mapper["_ALLEGRO_V5_PHYSICAL_LOWER"]
        physical_upper = self.mapper["_ALLEGRO_V5_PHYSICAL_UPPER"]
        command_limits = {
            name: (float(physical_lower[index]), float(physical_upper[index]))
            for index, name in enumerate(ALLEGRO_RETARGETER_JOINT_NAMES)
        }
        self.anchor_path = self.calibration_dir / "anchors.json"
        self.session_path = self.calibration_dir / "session.json"
        self.config = json.loads(self.anchor_path.read_text()) if self.anchor_path.exists() else base
        session = json.loads(self.session_path.read_text()) if self.session_path.exists() else {}
        self.captures = session.get("captures", {})
        self.pose_ids = load_pose_ids(self.config, session)
        self.frozen_capture = None
        self.preview_paused = False
        self.save_event = threading.Event()
        self.edit_lock = threading.RLock()
        self._install_config()
        super().__init__(
            urdf_path=preview_path, output_root=self.calibration_dir,
            live=True, simulate=True, hand_name="allegro_v5",
            preview_joint_contract=preview_contract, hand_command_limits=command_limits,
            preview_max_mesh_faces=4000,
        )
        self.focus_hand_button = self.viewer.server.gui.add_button("Focus hand")

        @self.viewer.server.on_client_connect
        def _(client):
            self._focus_hand(client)

        @self.focus_hand_button.on_click
        def _(event):
            if event.client is not None:
                self._focus_hand(event.client)

        for client in self.viewer.server.get_clients().values():
            self._focus_hand(client)
        self.retargeter = self.mapper["allegro_v5"]
        self.capture_button.disabled = False
        self.capture_button.label = "Capture selected MANUS pose"
        self.save_target_button.label = "Save anchor and update preview"
        self.load_target_button.visible = False
        self.retargeter_selector.visible = False
        with self.viewer.server.gui.add_folder("Pose recalibration"):
            self.pose_selector = self.viewer.server.gui.add_dropdown(
                "Pose to edit", options=tuple(self.pose_ids), initial_value="pose-000000"
            )
            self.new_pose_name = self.viewer.server.gui.add_text("New pose name", initial_value="")
            self.new_pose_button = self.viewer.server.gui.add_button("New pose")
            self.delete_pose_confirm = self.viewer.server.gui.add_checkbox(
                "Confirm delete selected pose", initial_value=False
            )
            self.delete_pose_button = self.viewer.server.gui.add_button("Delete selected pose")
            self.show_target_button = self.viewer.server.gui.add_button("Show selected saved target")
            self.edit_pose_button = self.viewer.server.gui.add_button("Edit current pose without capture")
            self.preview_button = self.viewer.server.gui.add_button("Resume calibrated live preview")
            self.calibration_status = self.viewer.server.gui.add_text(
                "Calibration", initial_value=self._saved_status(), disabled=True
            )

        @self.preview_button.on_click
        def _(_event):
            with self.edit_lock:
                self.frozen_capture = None
                self.preview_paused = False
                self.save_target_button.disabled = True
                for slider in self.sliders.values():
                    slider.disabled = True
                self.calibration_status.value = self._saved_status()

        @self.pose_selector.on_update
        @self.show_target_button.on_click
        def _(_event):
            if getattr(self, "_changing_pose_selection", False):
                return
            self.delete_pose_confirm.value = False
            self.show_selected_target()

        @self.new_pose_button.on_click
        def _(_event):
            try:
                self.add_new_pose(self.new_pose_name.value)
            except ValueError as error:
                self.calibration_status.value = str(error)

        @self.delete_pose_button.on_click
        def _(_event):
            try:
                self.delete_selected_pose()
            except ValueError as error:
                self.calibration_status.value = str(error)

        @self.edit_pose_button.on_click
        def _(_event):
            self.edit_current_pose()

        if drive_hand:
            from paradex.io.robot_controller import get_hand

            try:
                self.hand = get_hand("allegro_v5", hand_side="right")
                self.hand.command_paused_event.set()
                self._set_command_status("WAITING FOR ALLEGRO FEEDBACK: PREVIEW → REAL HAND")
                print(f"[calibration] Physical right Allegro enabled: joint command speed limited to {self.hand_speed_rad_s:g} rad/s.")
            except BaseException:
                self.close()
                raise

    def _send_right_hand_command(self):
        """Send the displayed target without replacing it with measured feedback."""
        if self.hand is None:
            return
        feedback = self.hand.get_data()
        stamp = feedback.get("state_monotonic_time")
        measured = np.asarray(feedback.get("qpos"), dtype=float)
        if (not feedback.get("is_connected") or stamp is None
                or not np.isfinite(stamp) or not 0 <= time.monotonic() - stamp <= 0.5
                or measured.shape != (16,) or not np.isfinite(measured).all()):
            self.hand.command_paused_event.set()
            self.hardware_ready = False
            self.allegro_status.value = "WAITING FOR FRESH RIGHT ALLEGRO FEEDBACK"
            self._set_command_status("PHYSICAL PUBLISHING PAUSED: NO FRESH FEEDBACK")
            return
        with self.edit_lock:
            with self.lock:
                self.actual_hand_qpos = retargeter_action_to_urdf_qpos(measured)
            self.actual_feedback_status.value = np.array2string(
                np.asarray(list(self.actual_hand_qpos.values())), precision=3, separator=",",
            )
            if not self.preview_paused and self.latest_manus_action is None:
                self._set_command_status("WAITING FOR VALID RIGHT MANUS; HOLDING LAST TARGET")
                return
            with self.lock:
                target_qpos = dict(self.hand_qpos)
            target = np.asarray(urdf_qpos_to_retargeter_action(target_qpos), dtype=float)
            if (not np.isfinite(target).all()
                    or (target < self.mapper["_ALLEGRO_V5_PHYSICAL_LOWER"]).any()
                    or (target > self.mapper["_ALLEGRO_V5_PHYSICAL_UPPER"]).any()):
                self.hand.command_paused_event.set()
                self.hardware_ready = False
                raise ValueError("Displayed target exceeds Allegro physical joint limits.")
            if not self.hardware_ready:
                self.hand.set_command_slew_rate(self.hand_speed_rad_s, initial_action=measured)
            self.hand.move(target)
            self.hardware_ready = True
            self.hand.command_paused_event.clear()
            self.allegro_status.value = "CONNECTED: PHYSICAL RIGHT ALLEGRO FOLLOWS PREVIEW"
            self._show_command_target(target_qpos)
            self._set_command_status(f"PREVIEW → REAL RIGHT HAND ({self.hand_speed_rad_s:g} rad/s limit)")

    def edit_current_pose(self):
        """Freeze the displayed target for slider control without a MANUS capture."""
        with self.edit_lock:
            self.preview_paused = True
            self.frozen_capture = None
            self.save_target_button.disabled = True
            for slider in self.sliders.values():
                slider.disabled = False
            self.calibration_status.value = "Editing pose without capture. Sliders control the preview and connected hand. Capture MANUS to save an anchor."

    def add_new_pose(self, name):
        """Add a selectable unsaved pose; capture and Save persist it."""
        label = str(name).strip()
        if not label or len(label) > 80:
            raise ValueError("Enter a pose name of 1 to 80 characters.")
        with self.edit_lock:
            if any(label.casefold() == existing.casefold() for existing in self.pose_ids):
                raise ValueError(f"Pose name already exists: {label}")
            sample_id = next_pose_id(self.config, self.pose_ids)
            self.pose_ids[label] = sample_id
            self.pose_selector.options = tuple(self.pose_ids)
            self.pose_selector.value = label
            self.show_selected_target()
            self.new_pose_name.value = ""
            return sample_id

    def delete_selected_pose(self):
        """Remove a user-created pose from the UI and saved interpolation data."""
        with self.edit_lock:
            label = str(self.pose_selector.value)
            if label in ANCHOR_POSES:
                raise ValueError("Built-in Allegro poses cannot be deleted.")
            if label not in self.pose_ids:
                raise ValueError(f"Unknown pose: {label}")
            if not self.delete_pose_confirm.value:
                raise ValueError("Check 'Confirm delete selected pose' first.")
            sample_id = self.pose_ids[label]
            config = copy.deepcopy(self.config)
            if sample_id in config["anchor_sample_ids"]:
                if len(config["anchor_sample_ids"]) <= 7:
                    raise ValueError("At least seven Allegro anchors are required.")
                index = config["anchor_sample_ids"].index(sample_id)
                config["anchor_sample_ids"].pop(index)
                for key in ("anchor_raw_actions_rad", "anchor_manus_tip_features_m",
                            "anchor_manus_ergonomic_features_deg", "anchor_target_actions_rad"):
                    config[key].pop(index)
                targets = np.asarray(config["anchor_target_actions_rad"], dtype=float)
                config["safe_lower_rad"] = targets.min(axis=0).tolist()
                config["safe_upper_rad"] = targets.max(axis=0).tolist()
                pose_ids = {name: pose_id for name, pose_id in self.pose_ids.items() if name != label}
                captures = {name: capture for name, capture in self.captures.items() if name != label}
                session = {"schema_version": 1, "mapper_revision": REVISION,
                           "pose_ids": {name: pose_id for name, pose_id in pose_ids.items()
                                        if pose_id in config["anchor_sample_ids"]},
                           "captures": captures}
                for path, payload in ((self.session_path, session), (self.anchor_path, config)):
                    temporary = path.with_suffix(".tmp")
                    temporary.write_text(json.dumps(payload, indent=2) + "\n")
                    temporary.replace(path)
                self.config, self.captures = config, captures
                self._install_config()
            self.pose_ids.pop(label)
            self._changing_pose_selection = True
            try:
                self.pose_selector.options = tuple(self.pose_ids)
                self.pose_selector.value = next(iter(self.pose_ids))
            finally:
                self._changing_pose_selection = False
            self.delete_pose_confirm.value = False
            self.frozen_capture = None
            self.preview_paused = True
            self.save_target_button.disabled = True
            for slider in self.sliders.values():
                slider.disabled = True
            self.calibration_status.value = f"Deleted {label}. Current hand target is held; select another pose or resume live preview."
            print(f"[calibration] Deleted {label} ({sample_id})")

    def show_selected_target(self):
        with self.edit_lock:
            label = str(self.pose_selector.value)
            self.edit_current_pose()
            sample_id = self.pose_ids[label]
            if sample_id not in self.config["anchor_sample_ids"]:
                self.calibration_status.value = f"New {label}. Adjust the current pose, capture MANUS, then save to add it."
                return
            index = self.config["anchor_sample_ids"].index(sample_id)
            self.set_hand_qpos(retargeter_action_to_urdf_qpos(
                self.config["anchor_target_actions_rad"][index]
            ))
            if label in self.captures:
                self.frozen_capture = copy.deepcopy(self.captures[label])
                self.save_target_button.disabled = False
                self.calibration_status.value = f"Editing saved {label}. Adjust sliders and save; the original MANUS capture is preserved."
            else:
                self.calibration_status.value = f"Editing saved {label}. Adjust sliders without capture, or capture the matching MANUS pose to save an anchor."

    def _saved_status(self):
        saved = ", ".join(self.captures) or "none"
        return f"Saved: {saved}. Select pose, capture, edit sliders, then save."

    def _install_config(self):
        # The historical loader validates the same JSON contract; keep its
        # cache private to this UI, including before the first disk save.
        data = self.mapper["_load_allegro_v5_direct_anchor_data"]()
        for key, config_key in (("raw_features", "anchor_raw_actions_rad"),
                                ("manus_tip_features", "anchor_manus_tip_features_m"),
                                ("manus_ergonomic_features", "anchor_manus_ergonomic_features_deg"),
                                ("targets", "anchor_target_actions_rad"),
                                ("safe_lower", "safe_lower_rad"), ("safe_upper", "safe_upper_rad")):
            data[key] = np.asarray(self.config[config_key], dtype=float)

    def capture_snapshot(self):
        with self.edit_lock:
            manus = self.teleop.get_data()
            frame = manus.get("Right")
            if frame is None:
                raise ValueError("No fresh right MANUS frame available.")
            frame = {name: np.asarray(value).copy() for name, value in frame.items()}
            ergonomics = dict(manus.get("ergonomics", {}).get("Right") or {})
            label = str(self.pose_selector.value)
            sample_id = self.pose_ids[label]
            if sample_id in self.config["anchor_sample_ids"]:
                index = self.config["anchor_sample_ids"].index(sample_id)
                target = self.config["anchor_target_actions_rad"][index]
            else:
                with self.lock:
                    target = urdf_qpos_to_retargeter_action(dict(self.hand_qpos))
            # Validate before freezing or changing the display.
            replace_anchor(self.config, self.mapper, label, frame, ergonomics, target,
                           sample_id=sample_id)
            self.preview_paused = True
            self.frozen_capture = {
                "label": label, "manus_frame": serialize_manus_frame(frame),
                "sample_id": sample_id, "manus_ergonomics": ergonomics, "captured_at": _now(),
            }
            self.set_hand_qpos(retargeter_action_to_urdf_qpos(target))
            for slider in self.sliders.values():
                slider.disabled = False
            self.save_target_button.disabled = False
            self.calibration_status.value = f"Frozen {label}. Adjust target with sliders or keep it, then save."

    def save_edited_target(self):
        # Handle writes in the same loop as capture and live MANUS updates.
        self.save_event.set()

    def _save_anchor(self):
        with self.edit_lock:
            if self.frozen_capture is None:
                raise ValueError("Capture a MANUS pose before saving.")
            capture = copy.deepcopy(self.frozen_capture)
            frame = {name: np.asarray(value) for name, value in capture["manus_frame"].items()}
            with self.lock:
                target = urdf_qpos_to_retargeter_action(dict(self.hand_qpos))
            config = replace_anchor(
                self.config, self.mapper, capture["label"], frame, capture["manus_ergonomics"], target,
                sample_id=self.pose_ids[capture["label"]],
            )
            capture["target_action_rad"] = target
            capture["saved_at"] = _now()
            captures = {**self.captures, capture["label"]: capture}
            for path, payload in (
                (self.session_path, {"schema_version": 1, "mapper_revision": REVISION,
                                     "pose_ids": {label: sample_id for label, sample_id in self.pose_ids.items()
                                                  if sample_id in config["anchor_sample_ids"]},
                                     "captures": captures}),
                (self.anchor_path, config),
            ):
                temporary = path.with_suffix(".tmp")
                temporary.write_text(json.dumps(payload, indent=2) + "\n")
                temporary.replace(path)
            self.config, self.captures = config, captures
            self._install_config()
            self.calibration_status.value = f"Saved {capture['label']}. Resume preview or capture the next pose."
            print(f"[calibration] Saved {capture['label']}: {self.anchor_path}")

    def _poll_manus_input(self):
        with self.edit_lock:
            if self.save_event.is_set():
                self.save_event.clear()
                self._save_anchor()
            if not self.preview_paused:
                super()._poll_manus_input()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(shared_dir) / "retargeter_alignment/allegro/pinch_recalibration")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF_DIR,
                        help="Calibrated xArm + Allegro V5 URDF directory or file; the UI displays only the hand")
    parser.add_argument("--drive-hand", action="store_true",
                        help="Also send preview and edited targets to the physical right Allegro V5")
    parser.add_argument("--hand-speed", type=float, default=2.0, metavar="RAD_PER_SEC",
                        help="Maximum physical joint command speed in rad/s (default: 2.0)")
    args = parser.parse_args()
    if not np.isfinite(args.hand_speed) or args.hand_speed <= 0:
        parser.error("--hand-speed must be positive and finite")
    studio = PinchCalibrationStudio(args.output, drive_hand=args.drive_hand,
                                    hand_speed_rad_s=args.hand_speed, urdf_path=args.urdf)
    try:
        studio.run()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
