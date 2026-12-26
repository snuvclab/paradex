"""Resolve presets without importing drivers, opening devices or reading stdin."""

import argparse
from pathlib import Path
import sys

import yaml

from .arguments import build_parser
from .robots import wuji
from .validation import resolve_hands, validate

CONFIGS = Path(__file__).resolve().parents[3] / "configs/capture"
# Public YAML keys map to the same typed destinations as the original CLI.
KEYS = {
    "arm.type": "arm",
    "arm.servo_api": "xarm_servo_api",
    "hand.type": "hand",
    "hand.side": "hand_side",
    "hand.tactile": "tactile",
    "hand.left.type": "hand_left",
    "hand.right.type": "hand_right",
    "hand.ip": "ip",
    "hand.scale": "hand_scale",
    "control.pedal": "pedal",
    "control.solo": "solo",
    "teleop.vive": "use_vive",
    "teleop.smoothing_ms": "vive_arm_smoothing_ms",
    "teleop.control_mode": "teleop_control_mode",
    "teleop.receiver_mode": "teleop_receiver_mode",
    "recording.name": "name",
    "recording.capture_root": "capture_root",
    "recording.dynamic_name": "dynamic_name",
    "camera.timestamp": "timestamp",
    "camera.preview_port": "camera_preview_port",
    "camera.refresh_interval": "camera_preview_refresh_interval",
    "camera.request_timeout": "camera_preview_request_timeout",
    "visualization.tactile": "visualize_tactile_realtime",
    "retargeting.command_rate_hz": "allegro_command_rate_hz",
    "retargeting.thumb_distal_mapping": "allegro_thumb_distal_mapping",
    "retargeting.thumb_bend_weight": "inspire_thumb_bend_weight",
    "retargeting.thumb_full_bend_deg": "inspire_thumb_full_bend_deg",
}
for side in ("right", "left"):
    for field in ("ip", "interface", "force_limits"):
        KEYS[f"inspire.{side}.{field}"] = f"inspire_{side}_{field}"


class ConfigLoader(yaml.SafeLoader):
    """Do not silently discard a repeated option in a hardware configuration."""

    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep=deep)
        if len(result) != len(node.value):
            raise ValueError(f"Duplicate configuration key at {node.start_mark}")
        return result


def flatten(mapping, prefix=""):
    if not isinstance(mapping, dict):
        raise ValueError("Expected a YAML mapping")
    for key, value in mapping.items():
        if not isinstance(key, str) or "." in key:
            raise ValueError(f"Invalid YAML key {key!r}")
        path = prefix + key
        if isinstance(value, dict):
            if not value or path.count(".") >= 2:
                raise ValueError(f"Invalid mapping at {path}")
            yield from flatten(value, path + ".")
        else:
            yield path, value


def typed(action, value):
    dest = action.dest
    if dest in ("arm", "hand", "hand_left", "hand_right") and value is None:
        return "none"  # distinguish explicitly disabled sides from inherited sides
    if dest.endswith("_force_limits") and isinstance(value, list):
        value = ",".join(map(str, value))
    if isinstance(action.const, bool):
        if type(value) is not bool:
            raise ValueError(f"{dest} requires true or false")
    elif action.type in (int, float):
        if type(value) not in (int, float) or (action.type is int and type(value) is float):
            raise ValueError(f"{dest} requires a {action.type.__name__}")
        value = action.type(value)
    elif not isinstance(value, str):
        raise ValueError(f"{dest} requires a string")
    elif action.type:
        value = action.type(value)
    if action.choices and value not in action.choices:
        raise ValueError(f"{dest} must be one of {action.choices}")
    return value


def retarget(args, hands, method, calibration=None):
    families = set()
    for hand in hands.values():
        if hand in wuji.MODES.values():
            families.add("wuji")
        elif hand in ("inspire", "inspire_dftp"):
            families.add("inspire")
        elif hand == "allegro_v5":
            families.add("allegro")
        elif hand:
            families.add(hand)
    if len(families) != 1 or "inspire_f1" in families:
        raise ValueError("Select one retargetable hand family or use per-hand legacy options")
    family = families.pop()
    if family == "wuji":
        if calibration is not None:
            raise ValueError("Wuji does not accept retargeting.calibration")
        mode = wuji.resolve(method)
        for side, hand in hands.items():
            if hand:
                hands[side] = mode
                setattr(args, "hand_" + side if args.hand_side == "bimanual" else "hand", mode)
        return
    if method is not None:
        choices = (
            ("calibrated", "direct", "dexpilot", "legacy-0818")
            if family == "allegro"
            else ("calibrated", "manus", "dexpilot")
        )
        if method not in choices:
            raise ValueError(f"Invalid {family} method, choose from {choices}")
        setattr(args, family + "_retarget", method)
    if calibration is not None:
        setattr(args, family + "_calibration", calibration)


def parse(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if any(flag in argv for flag in ("-h", "--help", "--help-all")):
        build_parser({}, "--help-all" in argv).parse_args(argv)
    from paradex.utils.system import network_info

    parser = build_parser(network_info)
    # Parse only explicitly supplied flags. Keep defaults separate so an
    # omitted legacy switch never overwrites a configuration value.
    args = parser.parse_args([])
    actions = {}
    for action in parser._actions:
        actions.setdefault(action.dest, action)
        action.default = argparse.SUPPRESS
    parser._defaults.clear()
    flags = vars(parser.parse_args(argv))
    try:
        paths = [CONFIGS / "default.yaml"]
        if flags.get("robot"):
            paths.append(CONFIGS / (flags["robot"] + ".yaml"))
        if flags.get("config"):
            paths.append(Path(flags["config"]).expanduser())
        values = {}
        for path in paths:
            values.update(flatten(yaml.load(path.read_text(encoding="utf8"), Loader=ConfigLoader)))
        for entry in flags.get("overrides", []):
            key, sep, text = entry.partition("=")
            if not sep:
                raise ValueError("--set expects KEY=VALUE")
            values[key] = yaml.safe_load(text)
        enabled = values.pop("camera.enabled")
        preview = values.pop("camera.preview")
        if type(enabled) is not bool or type(preview) is not bool:
            raise ValueError("camera.enabled and camera.preview require booleans")
        args.camera_mode = ("preview" if preview else "capture") if enabled else "off"
        method = values.pop("retargeting.method", None)
        if method is not None and not isinstance(method, str):
            raise ValueError("Expected a retargeting method name")
        calibration = values.pop("retargeting.calibration", None)
        if calibration is not None and not isinstance(calibration, str):
            raise ValueError("Expected a calibration path")
        for key, value in values.items():
            if key not in KEYS:
                raise ValueError(f"Unknown setting: {key}")
            dest = KEYS[key]
            setattr(args, dest, typed(actions[dest], value))
        vars(args).update(flags)
        hands = resolve_hands(args, parser)
        if "retarget" in flags and ("allegro_retarget" in flags or "inspire_retarget" in flags):
            raise ValueError("Use either --retarget or the hand-specific retarget option")
        if {
            "allegro_retarget",
            "inspire_retarget",
            "hand",
            "hand_left",
            "hand_right",
        } & flags.keys():
            method = None
        if {"allegro_calibration", "inspire_calibration"} & flags.keys():
            calibration = None
        method = flags.get("retarget", method)
        if method is not None or calibration is not None:
            retarget(args, hands, method, calibration)
        validate(args, hands, parser)
        return args, hands
    except (OSError, ValueError, argparse.ArgumentTypeError, yaml.YAMLError) as exc:
        parser.error(str(exc))
