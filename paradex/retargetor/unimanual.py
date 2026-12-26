from functools import partial

import numpy as np
from paradex.transforms.coordinate import DEVICE2WRIST,  DEVICE2GLOBAL
from paradex.retargetor.hand_regargetor import (
    allegro_v5,
    inspire,
    allegro,
    inspire_f1,
    kistar,
    robotiq_2f85,
    wuji,
    wuji_direct,
    wuji_hybrid,
)
_HAND_RETARGETORS = {
    "inspire": inspire,
    "inspire_dftp": inspire,
    "allegro": allegro,
    "inspire_f1": inspire_f1,
    "kistar": kistar,
    "allegro_v5": allegro_v5,
    "robotiq_2f85": robotiq_2f85,
    "wuji": wuji,
    "wuji_direct": wuji_direct,
    "wuji_hybrid": wuji_hybrid,
}


def _resolve_hand(name, is_right=True, scale=1.0):
    if name is None:
        return None
    if name not in _HAND_RETARGETORS:
        raise ValueError(f"Invalid hand name: {name}")
    fn = _HAND_RETARGETORS[name]
    if name in ("wuji", "wuji_direct", "wuji_hybrid"):
        return partial(fn, is_right=is_right, scale=scale)
    if name in ("inspire", "inspire_dftp"):
        return partial(fn, is_right=is_right)
    if name == "inspire_f1":
        return partial(fn, is_right=is_right)
    return fn


_INSPIRE_HANDS = ("inspire", "inspire_dftp")
INSPIRE_RETARGET_MODES = ("manus", "calibrated", "dexpilot")


class Retargetor(): # Input is only from Xsens
    def __init__(self, arm_name=None, hand_name=None, hand_side="Right",
                 hand_name_left=None, hand_name_right=None, hand_scale=1.0,
                 teleop_name=None, inspire_retarget="manus",
                 inspire_thumb_bend_weight=0.7, inspire_thumb_full_bend_deg=60.0,
                 allegro_retarget="direct", allegro_thumb_distal_mapping="linear",
                 allegro_calibration=None, inspire_calibration=None):
        self.arm_name = arm_name
        self.teleop_name = teleop_name
        self.hand_name = hand_name
        self.hand_name_left = hand_name_left
        self.hand_name_right = hand_name_right
        self.hand_scale = float(hand_scale)
        if not np.isfinite(self.hand_scale) or self.hand_scale <= 0.0:
            raise ValueError(f"hand_scale must be a positive finite number, got {hand_scale}")
        if inspire_retarget not in INSPIRE_RETARGET_MODES:
            raise ValueError(
                f"inspire_retarget must be one of {INSPIRE_RETARGET_MODES}, got {inspire_retarget}"
            )
        # "manus": MANUS ergonomics mapping plus the thumb lock.
        # "dexpilot": AnyTeleop-style fingertip-vector optimization, no thumb lock.
        self.inspire_retarget = inspire_retarget
        self.inspire_thumb_bend_weight = inspire_thumb_bend_weight
        self.inspire_thumb_full_bend_deg = inspire_thumb_full_bend_deg
        if allegro_retarget not in ("direct", "calibrated", "dexpilot", "legacy-0818"):
            raise ValueError("allegro_retarget must be direct, calibrated, dexpilot or legacy-0818")
        if allegro_thumb_distal_mapping not in ("sine", "linear"):
            raise ValueError("allegro_thumb_distal_mapping must be sine or linear")
        self.allegro_retarget = allegro_retarget
        left = hand_name_left if hand_name_left is not None else hand_name
        if allegro_retarget in ("dexpilot", "calibrated") and (
            (hand_side == "Left" and hand_name == "allegro_v5")
            or (hand_side == "Bimanual" and left == "allegro_v5")
        ):
            raise ValueError(f"Allegro V5 {allegro_retarget} currently supports the right hand only")

        if arm_name not in [None, "xarm", "franka"]:
            raise ValueError("Invalid arm name")
        if hand_side not in ["Right", "Left", "Bimanual"]:
            raise ValueError("Invalid hand side")

        self.hand_side = hand_side

        if self.hand_side == "Bimanual":
            left = hand_name_left if hand_name_left is not None else hand_name
            right = hand_name_right if hand_name_right is not None else hand_name
            self.hand_retargetor = {
                "Left": _resolve_hand(
                    left,
                    is_right=False,
                    scale=self.hand_scale,
                ),
                "Right": _resolve_hand(
                    right,
                    is_right=True,
                    scale=self.hand_scale,
                ),
            }
        else:
            self.hand_retargetor = _resolve_hand(
                hand_name,
                is_right=(self.hand_side != "Left"),
                scale=self.hand_scale,
            )
        if self.allegro_retarget == "direct" and allegro_thumb_distal_mapping == "sine":
            sine_retargeter = partial(allegro_v5, thumb_distal_mapping="sine")
            if self.hand_side == "Bimanual":
                for side, name in (("Left", left), ("Right", right)):
                    if name == "allegro_v5":
                        self.hand_retargetor[side] = sine_retargeter
            elif hand_name == "allegro_v5":
                self.hand_retargetor = sine_retargeter
        if self.allegro_retarget == "legacy-0818":
            from paradex.retargetor.allegro_v5_legacy_0818 import allegro_v5 as legacy_allegro_v5

            if self.hand_side == "Bimanual":
                for side, name in (("Left", left), ("Right", right)):
                    if name == "allegro_v5":
                        self.hand_retargetor[side] = legacy_allegro_v5
            elif hand_name == "allegro_v5":
                self.hand_retargetor = legacy_allegro_v5
        if self.allegro_retarget == "calibrated":
            right_name = hand_name_right if hand_name_right is not None else hand_name
            if (self.hand_side == "Right" and hand_name == "allegro_v5") or (
                self.hand_side == "Bimanual" and right_name == "allegro_v5"
            ):
                from paradex.retargetor.allegro_v5_calibrated import AllegroV5CalibratedRetargeter

                calibrated = AllegroV5CalibratedRetargeter(allegro_calibration)
                if self.hand_side == "Bimanual":
                    self.hand_retargetor["Right"] = calibrated
                else:
                    self.hand_retargetor = calibrated
                print(f"Allegro V5 calibrated anchors: {calibrated.calibration_path}", flush=True)
        if self.inspire_retarget == "dexpilot":
            self._use_inspire_dexpilot(hand_name, hand_name_left, hand_name_right)
        elif self.inspire_retarget == "calibrated":
            self._use_inspire_calibrated(hand_name, hand_name_left, hand_name_right, inspire_calibration)
        right_name = hand_name_right if hand_name_right is not None else hand_name
        if self.allegro_retarget == "dexpilot" and (
            (self.hand_side == "Right" and hand_name == "allegro_v5")
            or (self.hand_side == "Bimanual" and right_name == "allegro_v5")
        ):
            from paradex.retargetor.allegro_v5_dexpilot import AsyncAllegroV5DexPilotRetargeter

            print("Building right Allegro V5 DexPilot retargeter...", flush=True)
            retargeter = AsyncAllegroV5DexPilotRetargeter(scaling_factor=self.hand_scale)
            if self.hand_side == "Bimanual":
                self.hand_retargetor["Right"] = retargeter
            else:
                self.hand_retargetor = retargeter
            print("Allegro V5 DexPilot ready.", flush=True)

        if self.hand_side == "Bimanual":
            if self.arm_name is not None:
                wrist_key_prefix = (
                    self.arm_name + "_vive"
                    if self.teleop_name == "vive"
                    else self.arm_name
                )
                self.device2wrist = {
                    "Left": DEVICE2WRIST[wrist_key_prefix + "_Left"].copy(),
                    "Right": DEVICE2WRIST[wrist_key_prefix + "_Right"].copy(),
                }
                self.device2global = DEVICE2GLOBAL[self.arm_name].copy()
            else:
                left_name = hand_name_left if hand_name_left is not None else hand_name
                right_name = hand_name_right if hand_name_right is not None else hand_name
                self.device2wrist = {
                    "Left": DEVICE2WRIST[left_name].copy(),
                    "Right": DEVICE2WRIST[right_name].copy(),
                }
                self.device2global = np.eye(4)
        elif self.arm_name is not None:
            wrist_key_prefix = (
                self.arm_name + "_vive"
                if self.teleop_name == "vive"
                else self.arm_name
            )
            self.device2wrist = DEVICE2WRIST[
                wrist_key_prefix + "_" + hand_side
            ].copy()
            self.device2global = DEVICE2GLOBAL[self.arm_name].copy()
        else:
            self.device2wrist = DEVICE2WRIST[self.hand_name].copy()
            self.device2global = np.eye(4)

    def _use_inspire_calibrated(self, hand_name, hand_name_left, hand_name_right, calibration_root):
        from pathlib import Path
        from paradex.retargetor.inspire_dftp_calibrated import (
            DEFAULT_CALIBRATION_ROOT, POSE_GLOB, InspireDFTPCalibratedRetargeter,
        )

        names = ({
            "Left": hand_name_left if hand_name_left is not None else hand_name,
            "Right": hand_name_right if hand_name_right is not None else hand_name,
        } if self.hand_side == "Bimanual" else {self.hand_side: hand_name})
        root = Path(calibration_root).expanduser() if calibration_root is not None else DEFAULT_CALIBRATION_ROOT
        for side, name in names.items():
            if name not in _INSPIRE_HANDS:
                continue
            directory = root / side.lower()
            if calibration_root is None and not any(directory.glob(POSE_GLOB)):
                print(f"Inspire {side}: no saved poses in {directory}; keeping original MANUS mapping.", flush=True)
                continue
            calibrated = InspireDFTPCalibratedRetargeter(directory, side.lower())
            if self.hand_side == "Bimanual":
                self.hand_retargetor[side] = calibrated
            else:
                self.hand_retargetor = calibrated
            print(f"Inspire {side} calibrated: {len(calibrated.records)} poses from {calibrated.calibration_path}", flush=True)

    def _use_inspire_dexpilot(self, hand_name, hand_name_left, hand_name_right):
        import time

        print("Building Inspire DexPilot retargeters (takes a few seconds)...", flush=True)
        build_start = time.monotonic()
        from paradex.retargetor.inspire_dexpilot import (
            AsyncInspireDftpDexPilotRetargeter as InspireDftpDexPilotRetargeter,
        )

        if self.hand_side == "Bimanual":
            names = {
                "Left": hand_name_left if hand_name_left is not None else hand_name,
                "Right": hand_name_right if hand_name_right is not None else hand_name,
            }
            for side, name in names.items():
                if name in _INSPIRE_HANDS:
                    self.hand_retargetor[side] = InspireDftpDexPilotRetargeter(
                        is_right=(side == "Right"),
                        scaling_factor=self.hand_scale,
                        wait=False,
                        thumb_bend_weight=self.inspire_thumb_bend_weight,
                        thumb_full_bend_deg=self.inspire_thumb_full_bend_deg,
                    )
            # Workers start in parallel; wait for both before teleop begins.
            for side, name in names.items():
                if name in _INSPIRE_HANDS:
                    self.hand_retargetor[side].wait_ready()
        elif hand_name in _INSPIRE_HANDS:
            self.hand_retargetor = InspireDftpDexPilotRetargeter(
                is_right=(self.hand_side != "Left"),
                scaling_factor=self.hand_scale,
                thumb_bend_weight=self.inspire_thumb_bend_weight,
                thumb_full_bend_deg=self.inspire_thumb_full_bend_deg,
            )
        print(
            f"Inspire DexPilot retargeters ready ({time.monotonic() - build_start:.1f}s); "
            "teleop starting.",
            flush=True,
        )

    def _compute_wrist_pose(self, side, data):
        device2wrist = self.device2wrist[side] if isinstance(self.device2wrist, dict) else self.device2wrist
        init_human = self.init_human_pose[side]
        init_robot = self.init_robot_pose[side]

        if init_human is None:
            init_human = data[side]["wrist"].copy()
            self.init_human_pose[side] = init_human

        delta_R = device2wrist[:3,:3].T @ np.linalg.inv(init_human[:3,:3]) @ data[side]["wrist"][:3,:3] @ device2wrist[:3,:3]
        delta_t_device = data[side]["wrist"][:3,3] - init_human[:3,3]
        delta_t = self.device2global[:3, :3] @ delta_t_device

        robot_wrist_pose = np.zeros((4,4))
        robot_wrist_pose[:3,:3] = init_robot[:3,:3] @ delta_R
        robot_wrist_pose[:3,3] = init_robot[:3,3] + delta_t
        robot_wrist_pose[3,3] = 1

        self.last_arm_pose[side] = robot_wrist_pose.copy()
        return robot_wrist_pose

    def get_arm_action(self, data):
        if self.hand_side == "Bimanual":
            return (self._compute_wrist_pose("Left", data),
                    self._compute_wrist_pose("Right", data))
        return self._compute_wrist_pose(self.hand_side, data)

    def get_action(self, data):
        arm_action = self.get_arm_action(data)
        hand_action = self.get_hand_action(data)
        if self.hand_side == "Bimanual":
            return (*arm_action, *hand_action)
        return arm_action, hand_action

    def get_hand_action(self, data):
        if self.hand_side == "Bimanual":
            rt_left = self.hand_retargetor.get("Left")
            rt_right = self.hand_retargetor.get("Right")
            ergonomics = data.get("ergonomics", {})
            left_name = self.hand_name_left or self.hand_name
            right_name = self.hand_name_right or self.hand_name
            left_kwargs = (
                {"ergonomics": ergonomics.get("Left")}
                if left_name in ("inspire", "inspire_dftp", "allegro_v5")
                else {}
            )
            right_kwargs = (
                {"ergonomics": ergonomics.get("Right")}
                if right_name in ("inspire", "inspire_dftp", "allegro_v5")
                else {}
            )
            hand_action_left = (
                rt_left(data["Left"], **left_kwargs)
                if rt_left is not None and data.get("Left") is not None
                else None
            )
            hand_action_right = (
                rt_right(data["Right"], **right_kwargs)
                if rt_right is not None and data.get("Right") is not None
                else None
            )

            # Keep the left thumb's mapped bend independent of rotation, as
            # in unimanual mode. The old >=750 rotation gate forced it open.
            # Retain the existing right-hand policy.
            if (
                self.inspire_retarget == "manus"
                and right_name in _INSPIRE_HANDS
                and hand_action_right is not None
                and hand_action_right[5] >= 750.0
            ):
                hand_action_right[4] = 1000.0

            return hand_action_left, hand_action_right
        else:
            if self.hand_retargetor is not None and data.get(self.hand_side) is not None:
                kwargs = {}
                if self.hand_name in ("inspire", "inspire_dftp", "allegro_v5"):
                    kwargs["ergonomics"] = data.get("ergonomics", {}).get(
                        self.hand_side
                    )
                hand_action = self.hand_retargetor(
                    data[self.hand_side],
                    **kwargs,
                )
            else:
                hand_action = None

            return hand_action


    def start(self, home_pose):
        def reset_hand_retargeter(retargeter):
            if hasattr(retargeter, "reset"):
                retargeter.reset()

        if isinstance(self.hand_retargetor, dict):
            for retargeter in self.hand_retargetor.values():
                reset_hand_retargeter(retargeter)
        else:
            reset_hand_retargeter(self.hand_retargetor)

        self.start_arm(home_pose)

    def start_arm(self, home_pose):
        """Rebase wrist tracking without touching concurrent hand retargeters."""
        if self.hand_side == "Bimanual":
            self.init_robot_pose = {
                "Left": home_pose["Left"].copy(),
                "Right": home_pose["Right"].copy(),
            }
            self.last_arm_pose = {
                "Left": home_pose["Left"].copy(),
                "Right": home_pose["Right"].copy(),
            }
            self.init_human_pose = {"Left": None, "Right": None}
        else:
            self.init_robot_pose = {self.hand_side: home_pose.copy()}
            self.last_arm_pose = {self.hand_side: home_pose.copy()}
            self.init_human_pose = {self.hand_side: None}

    def stop(self):
        if self.hand_side == "Bimanual":
            self.init_human_pose = {"Left": None, "Right": None}
            self.init_robot_pose = {
                "Left": self.last_arm_pose["Left"].copy(),
                "Right": self.last_arm_pose["Right"].copy(),
            }
        else:
            self.init_human_pose = {self.hand_side: None}
            self.init_robot_pose = {self.hand_side: self.last_arm_pose[self.hand_side].copy()}

    def close(self):
        """Release optimization workers when the capture session ends."""
        retargeters = (
            self.hand_retargetor.values()
            if isinstance(self.hand_retargetor, dict)
            else (self.hand_retargetor,)
        )
        for retargeter in retargeters:
            if hasattr(retargeter, "close"):
                retargeter.close()
